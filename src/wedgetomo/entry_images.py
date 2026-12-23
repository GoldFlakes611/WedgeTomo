"""Check Wedge-produced image bindings and section order during standalone readback."""

import hashlib
import math
import re
from pathlib import Path

from . import pixelio, snapshot
from . import science as s
from .bundle import parse_json
from .geometry import require
from .projections import Stack, image, rigid_plane
from .storage import Record

TILT = {"imod.tilt", "imod.tilt-gpu"}
OPERATIONS = {"wedge.resample", "wedge.stack", "wedge.integrate"} | TILT
TABLES = {"wedge.coordinates", "wedge.rigid-table"}


def _roles(operation: str, m: s.Member) -> set[str]:
    from . import image_steps

    if operation == "wedge.integrate":
        expected = tuple(f"sum-{i:04}.mrc" for i in range(len(m.views)))
        require(
            expected and tuple(v.image for v in m.views) == expected,
            "integrated image roles disagree with exposures",
        )
        return set(expected)
    if operation == "wedge.stack":
        require(
            m.stage == "unaligned"
            and m.stack_ids == m.included
            and m.stack == "stack.mrc"
            and m.views
            and all(v.image and v.plane_sha256 for v in m.views),
            "assembled stack does not match selected view order",
        )
        image_steps.separate_views(
            image_steps._member(
                m,
                stage="views",
                stack=None,
                stack_ids=(),
                assets=tuple(a for a in m.assets if a.role != m.stack),
            )
        )
        return {"stack.mrc"}
    if operation == "wedge.resample":
        require(
            m.stage == "fitted"
            and m.stack
            and m.aligned_ids == m.included
            and m.aligned == "aligned.mrc"
            and m.history
            and m.history[-1] == image_steps.resampling_history(),
            "applied stack does not match selected view order",
        )
        image_steps.fitted_source(
            image_steps._member(
                m,
                aligned=None,
                aligned_ids=(),
                history=m.history[:-1],
                assets=tuple(a for a in m.assets if a.role != m.aligned),
            )
        )
        return {"aligned.mrc"}
    require(
        operation in TILT
        and m.volume
        and m.volume.asset == "reconstruction.mrc"
        and m.density
        and m.aligned,
        "missing reconstruction evidence",
    )
    return {"tilt-input.mrc", "reconstruction.mrc"}


def arguments(execution: s.Execution) -> Record:
    """Restore list-valued settings from the flat portable representation."""
    requested = {
        p.name: p.model_dump(mode="json")["value"] for p in execution.requested
    }
    if execution.operation == "wedge.coordinates" and "points_px" in requested:
        points = requested["points_px"]
        if not isinstance(points, list) or len(points) % 2:
            raise ValueError("invalid portable coordinate pairs")
        requested["points_px"] = [points[i : i + 2] for i in range(0, len(points), 2)]
    return requested


def _execution(execution: s.Execution, m: s.Member) -> None:
    """Recover v1 settings from the request and outputs without opening a producer."""
    from . import image_steps, processing, profiles
    from .entry_contract import SEALS, readers

    operation = execution.operation
    profile = profiles.get(operation)
    requested = arguments(execution)
    params = profile.parameters(requested)
    normal = processing._values(params)
    settings = tuple(p for p in execution.effective if p.name not in SEALS)
    limits = {p.name: p.value for p in execution.resources}
    timeout = limits.get("timeout_s")
    require(
        type(timeout) is int
        and 1 <= timeout <= 3600
        and tuple(map(snapshot.canonical, execution.resources))
        == tuple(
            map(
                snapshot.canonical,
                processing._values({**profile.demand(), "timeout_s": timeout}),
            )
        )
        and execution.adapter == profiles.ADAPTER
        and execution.verdict == "fully-supported"
        and execution.producer == profile.producer
        and not execution.wrappers
        and execution.builds[0].name == "wedgetomo"
        and execution.builds[0].sha256
        and tuple(map(snapshot.canonical, execution.requested))
        == tuple(map(snapshot.canonical, processing._values(requested))),
        "unrecognized image execution, settings or resource record",
    )
    if operation in TILT:
        from . import tilt_job

        if not m.volume or not m.aligned:
            raise ValueError("missing tomographic product")
        volume = m.volume
        stack = Stack.from_member(m, aligned=True)
        cfg = tilt_job.Parameters(
            stack.frame,
            tuple(v.effective_deg for v in stack.views),
            params["thickness_px"],
        )
        tilt_job.check_geometry(cfg)
        applied = m.aligned == tilt_job.INPUT
        files = m.resources()
        parents = tuple(
            dict.fromkeys((files[m.aligned].sha256, files[tilt_job.INPUT].sha256))
        )
        require(
            not (params["ctf"] or params["dose_weight"])
            and volume.shape_xyz == (*cfg.frame.xy, cfg.depth)
            and volume.voxel_A == (cfg.frame.angpix,) * 3
            and volume.origin_A == cfg.origin
            and volume.parents == parents
            and volume.producer == profile.producer
            and volume.filter == s.RAMP
            and volume.weighting == "unweighted"
            and volume.algorithm == "linear filtered backprojection"
            and volume.halves is None
            and m.history
            and m.history[-1] == s.radial_filter()
            and all(
                files[name].sha256 == hashlib.sha256(text.encode("ascii")).hexdigest()
                for name, text in cfg.controls(gpu=operation == "imod.tilt-gpu").items()
            ),
            "fixed reconstruction evidence disagrees with the volume or controls",
        )
        base = execution.model_copy(
            update={"builds": execution.builds[:1], "effective": normal}
        )
        expected = tilt_job._trace(base, cfg, applied)
        require(
            execution.commands == expected.commands
            and execution.builds == expected.builds,
            "native program or command disagrees with the image producer",
        )
        normal = expected.effective
    else:
        builds = ["wedgetomo"]
        if operation == "wedge.exclude":
            by_id = {v.id: v.exclusion for v in m.views}
            require(
                m.stage not in ("context", "volume")
                and m.included
                and all(by_id.get(uid) == params["reason"] for uid in params["ids"]),
                "requested exclusion IDs or reason disagree with published views",
            )
        if operation == "wedge.integrate":
            if not isinstance(m.acquisition, s.MovieAcquisition) or not m.gain:
                raise ValueError("missing integrated movie calibration")
            readers(execution.builds, m.acquisition)
            if m.acquisition.encoding == "tiff-lzw-u16":
                builds.extend(["imagecodecs", "tifffile"])
            factor = params["binning"]
            require(
                m.stage == "views"
                and m.acquisition.binning == factor
                and m.frame
                and m.frame.angpix == factor * m.acquisition.sampling.angpix
                and m.frame.xy == tuple(n // factor for n in m.acquisition.detector_xy)
                and tuple(map(snapshot.canonical, m.history))
                == tuple(
                    map(
                        snapshot.canonical,
                        image_steps.integration_history(m.gain, m.acquisition, factor),
                    )
                ),
                "image settings disagree with movie calibration",
            )
        require(
            not execution.commands
            and [v.name for v in execution.builds] == builds
            and all(v.sha256 for v in execution.builds),
            "unexpected program or command in derived image record",
        )
    # Compare the typed wire values. In Python, bool and int can compare equal.
    require(
        [snapshot.canonical(t) for t in settings]
        == [snapshot.canonical(t) for t in normal],
        "image execution settings disagree with request or physical product",
    )


def check(header: snapshot.Header, member: s.Member) -> None:
    p = header.provenance
    execution = (*p.upstream, p.execution)[0]
    operation = execution.operation
    if operation not in OPERATIONS:
        from .intake_pixels import MANIFEST

        if MANIFEST in member.resources() and (
            operation in TABLES or operation == "wedge.exclude"
        ):
            _execution(execution, member)
            if operation == "wedge.exclude":
                from . import entry_exclusions, profiles

                entry_exclusions.check(
                    member,
                    profiles.Exclusions.model_validate(arguments(execution)),
                    (*p.upstream_pins, p.pins)[0],
                    {a.role: a for a in (*p.upstream_outputs, p.outputs)[0]},
                )
        return
    outputs = {a.role: a for a in (*p.upstream_outputs, p.outputs)[0]}
    files = member.resources()
    roles = _roles(operation, member) | {"record.json"}
    if operation in TILT:
        roles.update({"tilt.in", "angles.tlt", "tilt.log", "tilt-raw.mrc"})
        if operation == "imod.tilt-gpu":
            roles.update({"gpu.json", "kernels.cuda.gz"})
    require(
        len(header.members) == 1 and outputs.keys() == roles,
        "missing or unexpected image product",
    )
    for name in roles - {"record.json"}:
        item = files.get(name)
        output = outputs[name]
        require(
            item is not None
            and (item.path, item.sha256, item.size, item.locator)
            == (output.path, output.sha256, output.size, output.locator),
            f"image product binding disagrees with original output for {name}",
        )
    _execution(execution, member)


def _domain(operation: str, m: s.Member, values: Record) -> None:
    expected = {"plane_sha256"}
    if operation in TILT:
        if not m.volume or not m.density:
            raise ValueError("missing reconstruction density")
        rms = ("rms_error", "interior_rms_error", "anchor_rms_error")
        numbers = ("minimum", "maximum", "peak_error", *rms)
        expected.update(("samples", "resampling_count", *numbers))
        if operation == "imod.tilt-gpu":
            expected.add("gpu")
        require(
            type(values.get("samples")) is int
            and values["samples"] == math.prod(m.volume.shape_xyz)
            and type(values.get("resampling_count")) is int
            and values["resampling_count"] == int(m.aligned == "tilt-input.mrc")
            and all(
                type(values.get(k)) is float and math.isfinite(values[k])
                for k in numbers
            )
            and (values["minimum"], values["maximum"])
            == (m.density.minimum, m.density.maximum)
            and 0 <= values["peak_error"] <= 0.001
            and all(
                0 <= values[k] <= min(0.0002, values["peak_error"] + 1e-15) for k in rms
            ),
            "invalid reconstruction measurements, extrema or resampling count",
        )
    require(values.keys() == expected, "missing or unexpected image measurements")


def _measurements(
    root: Path, operation: str, m: s.Member, record: s.Resource
) -> Record:
    with snapshot.open_asset(root, record) as f:
        raw = f.read(snapshot.MAX_DOCS + 1)
    require(
        len(raw) <= snapshot.MAX_DOCS
        and hashlib.sha256(raw).hexdigest() == record.sha256,
        "missing or changed image product record",
    )
    data = parse_json(raw.decode("utf8"))
    meta = data.get("metadata") if isinstance(data, dict) else None
    require(
        isinstance(meta, dict)
        and meta.get("profile") == operation
        and meta.get("series_id") == m.series
        and meta.get("ordered_ids") == list(m.included)
        and isinstance(meta.get("measurements"), dict),
        "image record disagrees with producer or projection order",
    )
    assert isinstance(meta, dict)
    _domain(operation, m, meta["measurements"])
    if operation == "imod.tilt-gpu":
        from . import cuda_events, gpu_record, requests

        report = m.resources()[cuda_events.REPORT]
        if snapshot.status(root, report) == "verified":
            with snapshot.open_asset(root, report) as f:
                content = f.read(snapshot.MAX_DOCS + 1)
            require(len(content) <= snapshot.MAX_DOCS, "oversized GPU report")
            doc = parse_json(content.decode("utf8"))
            gpu_record.Report.model_validate(doc)
            require(
                "backprojection_calls" in doc["cuda"]
                and {"filter_calls", "device_allocation_peak_bytes", "kernel_count"}
                <= doc["cuda"].keys()
                and requests.receipt(meta["measurements"].get("gpu"))
                == requests.receipt(gpu_record.summary(doc)),
                "scientific measurements disagree with GPU record",
            )
    planes = meta["measurements"].get("plane_sha256")
    if not isinstance(planes, dict) or planes.keys() != _roles(operation, m):
        raise ValueError("missing or unexpected image section records")
    result: Record = meta["measurements"]
    return result


def verify_record(
    root: Path, data: snapshot.Snapshot, present: set[str]
) -> Record | None:
    """Use the original output record even after repeated project transfers."""
    p = data.header.provenance
    operation = (*p.upstream, p.execution)[0].operation
    if operation not in OPERATIONS:
        return None
    m = next(iter(data.members.values()))
    outputs = {a.role: a for a in (*p.upstream_outputs, p.outputs)[0]}
    record = outputs["record.json"]
    if record.path not in present:
        return None
    values = _measurements(root, operation, m, record)
    planes = values["plane_sha256"]
    frame = m.frame
    if not frame:
        raise ValueError("produced image lacks a detector")
    for name, hashes in planes.items():
        if name == "reconstruction.mrc" and m.volume:
            w, h, n = m.volume.shape_xyz
        elif name in ("aligned.mrc", "tilt-input.mrc"):
            w, h = Stack.from_member(m, aligned=True).frame.xy
            n = len(m.included)
        else:
            w, h = frame.xy
            n = len(m.included) if name == "stack.mrc" else 1
        pixelio.bounds((w, h), n)
        require(
            isinstance(hashes, list)
            and len(hashes) == n
            and all(
                isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h) for h in hashes
            ),
            "incomplete image section ledger",
        )
        asset = outputs[name]
        if asset.path not in present:
            continue
        size = w * h * 4
        with snapshot.open_asset(root, asset) as f:
            for i, expected in enumerate(hashes):
                actual = pixelio.read_at(f, 1024 + i * size, size)
                require(
                    hashlib.sha256(actual).hexdigest() == expected,
                    f"output section {i} disagrees with image record for {name}",
                )
    return values


def verify_originals(root: Path, m: s.Member, present: set[str]) -> None:
    """If intake.json is unavailable, still check the original sections supplied."""
    files = m.resources()
    for view in m.views:
        if view.image and files[view.image].path in present:
            image(root, m, view)
    if m.aligned and not m.stack and files[m.aligned].path in present:
        stack = Stack.from_member(m, aligned=True)
        by_id = {v.id: v for v in m.views}
        with snapshot.open_asset(root, stack.asset) as f:
            planes = pixelio.mrc_planes(
                f, stack.frame.xy, len(stack.ids), stack.frame.angpix
            )
            for uid, plane in zip(stack.ids, planes, strict=True):
                require(
                    pixelio.plane_sha256(plane) == by_id[uid].plane_sha256,
                    "original aligned section differs from ledger",
                )


def verify_projections(root: Path, m: s.Member, present: set[str]) -> None:
    """Check retained stacks in gathered and individually published revisions."""
    from . import tilt_statistics

    files = m.resources()
    by_id = {v.id: v for v in m.views}
    if isinstance(m.acquisition, s.MovieAcquisition) and m.frame:
        for v in m.views:
            if v.image and files[v.image].path in present:
                with snapshot.open_asset(root, files[v.image]) as f:
                    tilt_statistics.verify(f, (*m.frame.xy, 1), pitch=m.frame.angpix)
    if m.stack and files[m.stack].path in present and m.frame:
        with snapshot.open_asset(root, files[m.stack]) as f:
            if any(v.image for v in m.views):
                tilt_statistics.verify(
                    f, (*m.frame.xy, len(m.stack_ids)), pitch=m.frame.angpix
                )
            planes = pixelio.mrc_planes(f, m.frame.xy, len(m.stack_ids), m.frame.angpix)
            for uid, plane in zip(m.stack_ids, planes, strict=True):
                require(
                    pixelio.plane_sha256(plane) == by_id[uid].plane_sha256,
                    "source stack disagrees with exposure pixels",
                )
    if not m.aligned or files[m.aligned].path not in present:
        return
    if not (m.stack and m.fit and m.fit.transforms == "intake.json"):
        return
    target = Stack.from_member(m, aligned=True)
    with snapshot.open_asset(root, files[m.aligned]) as f:
        tilt_statistics.verify(
            f, (*target.frame.xy, len(m.aligned_ids)), pitch=target.frame.angpix
        )
    if files[m.stack].path not in present:
        return
    # The original stack and fixed mappings survived. Replay all stored
    # sections, including any exposures excluded after alignment.
    if not m.aligned_ids:
        raise ValueError("missing aligned section order")
    rows = tuple(by_id[i] for i in m.aligned_ids)
    original = Stack.from_member(m, aligned=False)
    src = Stack(original.asset, original.frame, original.ids, rows, True)
    dst = Stack(target.asset, target.frame, target.ids, rows, False)
    for v, plane, actual in zip(rows, src.planes(root), dst.planes(root), strict=True):
        if v.transform is None or v.transform.target != target.frame:
            raise ValueError("inconsistent fitted target frame")
        expected = rigid_plane(plane, v.transform)
        require(
            pixelio.plane_sha256(expected) == pixelio.plane_sha256(actual),
            "aligned section disagrees with original fitted projections",
        )
