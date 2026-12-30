"""Reconstruct Warp checks from portable evidence, including collected members."""

import hashlib
import math
import re
import zipfile
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path

from . import (
    gpu_record,
    intake_pixels,
    pixelio,
    profiles,
    projections,
    snapshot,
    tilt_statistics,
    warp_plan,
    warp_products,
)
from . import science as s
from .bundle import parse_json
from .geometry import require
from .storage import Record, encode
from .warp_plan import CTF, MOTION, Run


def stored(m: s.Member, profile: str) -> tuple[Run, ...]:
    from .profiles import Ctf, Motion

    files = m.resources()
    if profile == MOTION:
        if "warp-motion.zip" not in files:
            return ()
        params = Motion(dose_weight="warp-dose.zip" in files).model_dump()
    else:
        if "warp-ctf.zip" not in files:
            return ()
        models = [
            h
            for h in m.history
            if h.operation == "ctf" and h.evidence == "warp-ctf.zip"
        ]
        if len(models) != 1 or len(models[0].settings) not in (3, 4):
            raise ValueError("missing global CTF history")
        settings = {s.name: s.value for s in models[0].settings}
        expected = {"fit_phase", "defocus_max_um", "amplitude_contrast"}
        if settings.get("window_px") == 256:
            expected.add("window_px")
        if settings.keys() != expected:
            raise ValueError("invalid Warp CTF history settings")
        params = Ctf.model_validate(settings).model_dump()
    return warp_plan.runs(m, profile, params, stored=True)


def roles(tasks: tuple[Run, ...]) -> dict[str, tuple[str, str]]:
    expected: dict[str, tuple[str, str]] = {}
    for task in tasks:
        expected.update((n, ("native", "unknown")) for n in task.native)
        branch = "weighted" if task.mode == "dose" else "unweighted"
        expected.update((n, ("view", branch)) for n in task.images)
    return expected


def _detector_roles(m: s.Member) -> dict[str, tuple[str, str]]:
    """Separate detector corrections from the new native report companions.

    Only a complete set of registered native products is accounted for
    separately. Unexpected warp-* files still fail the correction check.
    """
    from . import native_results

    actual: dict[str, tuple[str, str]] = {
        a.role: (a.kind, a.branch) for a in m.assets if a.role.startswith("warp-")
    }
    if actual:
        for name in native_results.stored(m):
            actual.pop(name, None)
    return actual


def ledger(m: s.Member) -> tuple[s.Treatment, ...]:
    motion = stored(m, MOTION)
    optics = stored(m, CTF)
    expected = roles((*motion, *optics))
    require(
        expected == _detector_roles(m),
        "missing or unexpected Warp source, branch or native evidence",
    )
    history: tuple[s.Treatment, ...] = ()
    if motion:
        files = m.resources()
        for task in motion:
            require(
                all(
                    files[name].size == 1024 + 4 * math.prod(task.xy)
                    for name in task.images
                ),
                "incorrect Warp image extent",
            )
        require(
            all(
                v.motion
                and v.motion_state == "known"
                and v.image == name
                and v.plane_sha256
                for v, name in zip(m.views, motion[0].images, strict=True)
            ),
            "missing Warp image or frame movement",
        )
        history += warp_plan.history(m, motion)
    if optics:
        require(
            set(m.included) <= {v.id for v in optics[0].views}
            and all(
                v.focus
                and v.focus.evidence == optics[0].archive
                and v.focus.u_A >= v.focus.v_A > 0
                and 1e4 <= v.focus.u_A + v.focus.v_A <= 2e4 * optics[0].defocus_max
                and v.focus.phase_rad is not None
                and (optics[0].phase or v.focus.phase_rad == 0)
                and v.focus.gradient_A_per_A is None
                for v in optics[0].views
            ),
            "incomplete Warp CTF estimates",
        )
        history += warp_plan.history(m, optics)
    return history


def measurements(tasks: tuple[Run, ...], values: Record, timeout_s: int) -> None:
    """Test the compact receipt even if every native asset is unavailable."""
    sections = values.get("warp")
    require(
        isinstance(sections, dict) and sections.keys() == {t.mode for t in tasks},
        "missing Warp measurements",
    )
    assert isinstance(sections, dict)
    board = None
    for task in tasks:
        item = sections[task.mode]
        if not isinstance(item, dict) or item.keys() != {"gpu", "views"}:
            raise ValueError("incomplete Warp measurement record")
        summary = gpu_record.Summary.model_validate(item["gpu"])
        summary.limits(task.profile, timeout_s)
        n = len(task.views)
        # A motion fit uses shift, difference and gradient kernels, followed
        # by a warp and filter per frame. CTF requires at least five per view.
        lower = 3 * n + 2 * sum(task.frame_counts) if task.profile == MOTION else 5 * n
        require(
            summary.kernel_count >= lower and board in (None, summary.uuid),
            "inconsistent Warp GPU measurements",
        )
        board = summary.uuid
        if not isinstance(item["views"], list):
            raise ValueError("missing Warp view measurements")
        for view, row in zip(task.views, item["views"], strict=True):
            if not isinstance(row, dict) or row.get("id") != view.id:
                raise ValueError("changed Warp view measurement order")
            if task.profile == CTF:
                resolution = row.get("resolution_A")
                require(
                    row.keys() == {"id", "resolution_A"}
                    and type(resolution) is float
                    and math.isfinite(resolution)
                    and resolution >= 2 * task.pitch - 0.051,
                    "invalid Warp fit resolution",
                )
            else:
                peak, rms = row.get("parity_peak"), row.get("parity_rms")
                require(
                    row.keys() == {"id", "parity_peak", "parity_rms"}
                    and type(peak) is float
                    and type(rms) is float
                    and 0 <= peak <= 0.005
                    and 0 <= rms <= 0.002
                    and peak / math.sqrt(math.prod(task.xy)) <= rms * (1 + 1e-6)
                    and rms <= peak * (1 + 1e-6),
                    "invalid Warp odd and even residuals",
                )


def execution(
    exe: s.Execution, m: s.Member, params: Record, normal: tuple[s.Setting, ...]
) -> tuple[s.Setting, ...]:
    from .entry_contract import readers

    tasks = stored(m, exe.operation)
    require(
        tasks
        and m.stage == "views"
        and tasks == warp_plan.runs(m, exe.operation, params, stored=True)
        and (exe.operation != CTF or tuple(v.id for v in tasks[0].views) == m.included)
        and (exe.operation != MOTION or not stored(m, CTF)),
        "Warp request differs from output settings or selection",
    )
    builds = exe.builds[: -len(warp_plan.builds())]
    readers(builds, m.acquisition if exe.operation == MOTION else None)
    expected = warp_plan.trace(
        exe.model_copy(
            update={"effective": normal, "builds": builds, "producer": "wedgetomo"}
        ),
        tasks,
    )
    require(
        expected.commands == exe.commands and expected.builds == exe.builds,
        "Warp commands or executable evidence differ",
    )
    return expected.effective


def _planes(
    root: Path, m: s.Member, run: Run, z: zipfile.ZipFile, present: set[str]
) -> tuple[list[list[str]], warp_products.FrameSource]:
    # Keep missing detectors unresolved. Reproduce every available calibrated frame.
    files = m.resources()
    doc = parse_json(z.read("inputs.json").decode("utf8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("views"), list):
        raise ValueError("missing Warp input identities")
    scale = None
    if run.profile == MOTION and m.gain and files[m.gain.asset].path in present:
        acq = m.acquisition
        if not isinstance(acq, s.MovieAcquisition) or not acq.oriented_gain_sha256:
            raise ValueError("missing oriented gain")
        with snapshot.open_asset(root, files[m.gain.asset]) as f:
            scale = intake_pixels.calibration(
                f, run.xy, run.pitch, m.gain, acq.oriented_gain_sha256
            )
    result = []
    for v, row in zip(run.views, doc["views"], strict=True):
        if not isinstance(row, dict) or not isinstance(row.get("plane_sha256"), list):
            raise ValueError("missing Warp frame hashes")
        hashes = row["plane_sha256"]
        require(
            all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes),
            "invalid Warp frame hash",
        )
        if run.profile == CTF:
            require(
                hashes == [v.plane_sha256],
                "Warp CTF source differs from unweighted projection",
            )
        result.append(hashes)

    def available(i: int) -> Iterator[pixelio.Plane] | None:
        view = run.views[i]
        if (
            view.frames
            and scale is not None
            and files[view.frames.movie].path in present
        ):
            return warp_products.input_planes(root, m, run, view, scale)
        return None

    return result, available


def _view(
    root: Path,
    m: s.Member,
    run: Run,
    i: int,
    observed: warp_products.View,
    present: set[str],
) -> str | None:
    row = run.views[i]
    if run.profile == CTF:
        require(
            observed.focus == row.focus, "CTF metadata differs from native Warp fit"
        )
        return None
    if not observed.motion or observed.pixels is None:
        raise ValueError("missing native motion record")
    require(
        observed.motion.path == row.motion,
        "motion trajectory differs from native Warp grid",
    )
    resource = m.resources()[run.images[i]]
    expected = pixelio.plane_sha256(observed.pixels)
    require(
        (expected == row.plane_sha256) == (run.mode == "motion"),
        "incorrect dose branch or corrected view",
    )
    if resource.path in present:
        with snapshot.open_asset(root, resource) as f:
            tilt_statistics.verify(f, (*run.xy, 1), pitch=run.pitch)
            plane = next(pixelio.mrc_planes(f, run.xy, 1, run.pitch))
            require(
                pixelio.plane_sha256(plane) == expected,
                "corrected view differs from native Warp output",
            )
    elif m.frame:
        projections.verify_sum(observed.pixels, m.frame, resource)
    return expected


def _verify_run(
    root: Path,
    m: s.Member,
    run: Run,
    present: set[str],
    attempt: str | None,
    timeout: int | None,
) -> tuple[Record, Record, Record]:
    files = m.resources()
    archive, record, trace = (files[n] for n in run.native)
    with snapshot.open_asset(root, record) as stream:
        raw = stream.read(snapshot.MAX_DOCS + 1)
    require(
        len(raw) <= snapshot.MAX_DOCS
        and hashlib.sha256(raw).hexdigest() == record.sha256,
        "oversized or changed Warp GPU report",
    )
    report = parse_json(raw.decode("utf8"))
    if not isinstance(report, dict) or (encode(report) + "\n").encode() != raw:
        raise ValueError("unexpected Warp GPU report encoding")
    with snapshot.open_asset(root, trace) as stream:
        gpu_record.verify(
            report,
            stream,
            len(run.views),
            attempt,
            timeout_s=timeout,
            profile=run.profile,
            step=run.step,
            frames=sum(run.frame_counts),
        )
    ledger_rows = []
    hashes: Record = {}
    with (
        ExitStack() as stack,
        snapshot.open_asset(root, archive) as source,
        zipfile.ZipFile(source) as z,
    ):
        # Check the ZIP directory before reading any variable length records.
        from . import warp_queue

        warp_queue.check_names(z, run, report["native_worker"]["pid"])
        frames, available = _planes(root, m, run, z, present)
        inputs = warp_products.binding(m, run, report, frames)
        control = None
        if run.mode == "dose":
            prior = stack.enter_context(
                snapshot.open_asset(root, files["warp-motion.zip"])
            )
            control = stack.enter_context(zipfile.ZipFile(prior))
        for i, observed in enumerate(
            warp_products.read(z, run, report, inputs, available, control=control)
        ):
            ledger_rows.append(warp_products.measurement(observed))
            value = _view(root, m, run, i, observed, present)
            if value:
                hashes[run.images[i]] = [value]
    require(len(ledger_rows) == len(run.views), "missing processed Warp projections")
    return report, {"gpu": gpu_record.summary(report), "views": ledger_rows}, hashes


def check(
    root: Path, data: snapshot.Snapshot, present: set[str], measurements: Record | None
) -> None:
    p = data.header.provenance
    exe = (*p.upstream, p.execution)[0]
    for m in data.members.values():
        files = m.resources()
        if exe.operation not in profiles.WARP_KEYS and not _detector_roles(m):
            continue
        require("intake.json" in files, "missing Warp detector intake ledger")
        corrections = ledger(m)
        if not corrections or not any(
            m.history[i : i + len(corrections)] == corrections
            for i in range(len(m.history))
        ):
            raise ValueError("inconsistent Warp calibration or correction sequence")
        for operation in (MOTION, CTF):
            tasks = stored(m, operation)
            if not tasks:
                continue
            direct = exe.operation == operation
            attempt = (*p.transferred_from, p.source)[0].attempt if direct else None
            timeout = None
            if direct:
                limit = next(
                    (r.value for r in exe.resources if r.name == "timeout_s"), None
                )
                if type(limit) is not int:
                    raise ValueError("missing Warp timeout")
                timeout = limit
            if not all(files[n].path in present for run in tasks for n in run.native):
                require(
                    not any(f.path in present for f in m.assets),
                    "partial Warp evidence cannot establish native processing",
                )
                continue
            previous: Record | None = None
            seen: Record = {}
            hashes: Record = {}
            for run in tasks:
                try:
                    report, rows, planes = _verify_run(
                        root, m, run, present, attempt, timeout
                    )
                except (
                    zipfile.BadZipFile,
                    KeyError,
                    IndexError,
                    TypeError,
                    OverflowError,
                ) as exc:
                    raise ValueError("invalid Warp native evidence") from exc
                seen[run.mode] = rows
                hashes.update(planes)
                if previous:
                    require(
                        previous["board"] == report["board"]
                        and previous["capture_end_ns"] <= report["capture_start_ns"]
                        and previous["native_worker"] != report["native_worker"],
                        "conflicting Warp pass identities",
                    )
                previous = report
                attempt = report["attempt"]
                timeout = report["timeout_s"]
            if direct and measurements is not None:
                require(
                    encode(measurements)
                    == encode({"plane_sha256": hashes, "warp": seen}),
                    "published Warp measurements disagree with readback",
                )
