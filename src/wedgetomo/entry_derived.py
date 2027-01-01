"""Read back original bindings across task, selection and result publications."""

import hashlib
import math
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import numpy as np

from . import (
    entry_contract,
    image_steps,
    intake_pixels,
    pixelio,
    snapshot,
    tilt_statistics,
)
from . import science as s
from .bundle import parse_json
from .geometry import require
from .intake_pixels import HISTOGRAM, MANIFEST
from .projections import Stack, image, verify_sum
from .storage import Record, digest, encode


def bind(members: tuple[s.Member, ...], execution: s.Execution) -> dict[str, object]:
    """Bind scientific content in the product record independently of the snapshot."""
    if not any(MANIFEST in m.resources() for m in members):
        return {}
    # A staged input acquires its final size only at publication. The whole
    # file digest already commits to all bytes and their length.
    ordered = [entry_contract._token(m, sizes=False) for m in members]
    canonical = execution.model_copy(
        update={
            "effective": tuple(
                t for t in execution.effective if t.name not in entry_contract.SEALS
            )
        }
    )
    return {
        "member_sha256": ordered,
        "execution_sha256": snapshot.fingerprint(snapshot.canonical(canonical)),
    }


def _collection(
    meta: Record,
    execution: s.Execution,
    members: tuple[s.Member, ...],
    pins: dict[str, str],
    missing: tuple[s.Missing, ...],
) -> Record:
    from . import processing, requests

    group = requests.Gather.model_validate(meta)
    values = processing._values(processing._group_values(group))
    require(
        execution.operation == f"wedge.{group.purpose}"
        and execution.producer == "wedgetomo"
        and not execution.wrappers
        and not execution.commands
        and tuple(map(snapshot.canonical, execution.requested))
        == tuple(map(snapshot.canonical, execution.effective[:-2]))
        == tuple(map(snapshot.canonical, values))
        and tuple(v.series for v in group.choices) == tuple(m.series for m in members)
        and group.pins() == pins
        and tuple(group.missing) == missing,
        "scientific selection disagrees with ordered series, revisions or reasons",
    )
    return group.model_dump(mode="json")


def _individual(
    meta: Record,
    execution: s.Execution,
    m: s.Member,
    outputs: dict[str, s.Resource],
) -> tuple[str, Record]:
    from . import entry_images, native_profiles, profiles, requests

    token = meta.get("receipt")
    require(
        isinstance(token, str) and re.fullmatch("[0-9a-f]{64}", token),
        "missing scientific recipe receipt",
    )
    common = {"series_id": m.series, "ordered_ids": list(m.included), "receipt": token}
    op = execution.operation
    if op == "intake":
        files = m.resources()
        return "intake", {
            **common,
            "profile": execution.requested[0].value,
            "format": execution.adapter,
            "input_sha256": files[MANIFEST].sha256,
            "readers": [b.model_dump(mode="json") for b in execution.builds],
            "inputs": {
                name: a.sha256
                for name, a in files.items()
                if name not in (MANIFEST, HISTOGRAM)
            },
        }
    profile = profiles.get(op)
    result: Record = {
        **common,
        "profile": op,
        "products": list(profile.products),
        "checks": dict.fromkeys(requests.POSTCHECKS, "passed"),
    }
    if op in entry_images.OPERATIONS or op in native_profiles.KEYS:
        result["measurements"] = meta.get("measurements")
    elif op in ("wedge.coordinates", "wedge.rigid-table"):
        role = profile.products[0]
        require(
            outputs.keys() == {role, "record.json"}, "missing or unknown table product"
        )
        result["table_sha256"] = outputs[role].sha256
    elif op != "wedge.exclude":
        raise ValueError("unrecognized scientific product")
    return "science-result", result


def check_record(root: Path, data: snapshot.Snapshot, present: set[str]) -> None:
    """A transfer can move paths. Its first producer and members stay unchanged."""
    p = data.header.provenance
    execution = (*p.upstream, p.execution)[0]
    members = tuple(data.members[spec.series] for spec in data.header.members)
    expected = bind(members, execution)
    outputs = {r.role: r for r in (*p.upstream_outputs, p.outputs)[0]}
    record = outputs.get("record.json")
    if not expected and (not record or record.path not in present):
        return
    if not record:
        raise ValueError("missing scientific job record")
    if record.path not in present:
        require(
            not any(a.path in present for m in members for a in m.assets),
            "scientific pixels supplied without their producing job record",
        )
        return
    with snapshot.open_asset(root, record) as f:
        raw = f.read(snapshot.MAX_DOCS + 1)
    require(
        len(raw) <= snapshot.MAX_DOCS
        and hashlib.sha256(raw).hexdigest() == record.sha256,
        "changed scientific job record",
    )
    doc = parse_json(raw.decode("utf8"))
    if not expected:
        require(
            not isinstance(doc, dict)
            or not {"member_sha256", "execution_sha256"}.intersection(doc),
            "scientific record lost its original intake binding",
        )
        return
    from . import catalog, requests

    pins = {pin.role: pin.revision for pin in (*p.upstream_pins, p.pins)[0]}
    if not isinstance(doc, dict) or not isinstance(meta := doc.get("metadata"), dict):
        raise ValueError("missing scientific product metadata")
    if execution.operation in ("wedge.results", "wedge.selection"):
        require(outputs.keys() == {"record.json"}, "unexpected collection product")
        kind = "science-" + execution.operation.removeprefix("wedge.")
        checked = _collection(meta, execution, members, pins, p.missing)
    else:
        require(
            len(members) == 1 and not p.missing,
            "unexpected individual product membership",
        )
        kind, checked = _individual(meta, execution, members[0], outputs)
        if execution.operation != "intake":
            from . import entry_images, processing, profiles

            profile = profiles.get(execution.operation)
            require(pins.keys() == {profile.role}, "unexpected scientific input roles")
            if execution.operation in entry_images.TABLES:
                params = profile.parameters(entry_images.arguments(execution))
                table = processing.mapping(
                    execution.operation, params, members[0], data
                )
                require(
                    snapshot.fingerprint(encode(table) + "\n")
                    == checked["table_sha256"],
                    "table differs from the original physical mappings",
                )
    expected.update(format=catalog.PROFILE, kind=kind, metadata=checked, pins=pins)
    require(
        requests.receipt(doc) == requests.receipt(expected),
        "scientific job record disagrees with members, settings or inputs",
    )


def integrated(
    root: Path, member: s.Member, available: set[str]
) -> tuple[s.Treatment, ...]:
    acq = member.acquisition
    gain = member.gain
    if (
        not isinstance(acq, s.MovieAcquisition)
        or not acq.oriented_gain_sha256
        or not gain
        or not member.frame
    ):
        raise ValueError("missing movie calibration")
    factor = int(acq.binning)
    require(
        1 <= factor <= 8
        and factor == acq.binning
        and all(n % factor == 0 for n in acq.detector_xy)
        and member.frame.xy == tuple(n // factor for n in acq.detector_xy)
        and member.frame.name == "integrated"
        and member.frame.angpix == factor * acq.sampling.angpix
        and acq.prepared
        == s.Sampling(
            angpix=member.frame.angpix,
            origin="derived",
            evidence=MANIFEST,
            reason="Detector sampling times integer binning",
        ),
        "unexpected integrated image sampling",
    )
    files = member.resources()
    scale = None
    if files[gain.asset].path in available:
        with snapshot.open_asset(root, files[gain.asset]) as f:
            scale = intake_pixels.calibration(
                f, acq.detector_xy, acq.sampling.angpix, gain, acq.oriented_gain_sha256
            )

    def from_movie(view: s.Exposure) -> pixelio.Plane:
        if scale is None or not view.frames:
            raise ValueError("missing movie calibration or frames")
        with snapshot.open_asset(root, files[view.frames.movie]) as f:
            frames = intake_pixels.frames(
                f, acq.encoding, acq.detector_xy, view.frames.count, acq.sampling.angpix
            )
            return pixelio.integrate(frames, scale, view.frames.count, factor)

    missing = set()
    for index, view in enumerate(member.views):
        name = f"sum-{index:04}.mrc"
        require(
            view.image == name and view.plane_sha256 and name in files,
            "integrated image order disagrees with exposure ledger",
        )
        if files[name].path in available:
            image(root, member, view)
        if not view.frames:
            raise ValueError("missing original movie identity")
        source = files[view.frames.movie]
        if scale is not None and source.path in available:
            # A self-consistent set of revised checksums can still swap sums.
            # Replay all frames, including any later excluded exposures.
            plane = from_movie(view)
            require(
                pixelio.plane_sha256(plane) == view.plane_sha256,
                "integrated image disagrees with original movie and gain",
            )
            if files[name].path not in available:
                verify_sum(plane, member.frame, files[name])
        if files[name].path not in available:
            missing.add(view.id)
    if (
        member.stack
        and files[member.stack].path not in available
        and missing.intersection(member.stack_ids)
    ):
        # The assembly can still be verified when original frames cover every
        # missing sum. Never retain a movie-sized stack in memory.
        by_id = {v.id: v for v in member.views}
        rows = [by_id[uid] for uid in member.stack_ids]
        if scale is not None and all(
            row.id not in missing
            or (row.frames and files[row.frames.movie].path in available)
            for row in rows
        ):

            def recovered() -> Iterator[pixelio.Plane]:
                for row in rows:
                    yield (
                        from_movie(row)
                        if row.id in missing
                        else image(root, member, row)
                    )

            expected, _ = pixelio.replay_stack(
                member.frame.xy, len(rows), member.frame.angpix, recovered
            )
            require(
                expected == files[member.stack].sha256,
                "assembled stack disagrees with movie projections",
            )
    return image_steps.integration_history(gain, acq, factor)


def _check_recovered(
    path: Path, asset: s.Resource, hashes: tuple[str, ...], measurements: Record | None
) -> None:
    require(
        asset.size == path.stat().st_size and asset.sha256 == digest(path),
        f"rebuilt {asset.role} disagrees with its declared content",
    )
    if measurements is not None:
        require(
            measurements["plane_sha256"].get(asset.role) == list(hashes),
            f"rebuilt {asset.role} disagrees with the image section ledger",
        )


@contextmanager
def _selected_input(
    root: Path,
    member: s.Member,
    available: set[str],
    stack: Stack,
    measurements: Record | None,
) -> Iterator[BinaryIO | None]:
    """Replay the exact selected stack for verification, never to replace a missing asset."""
    files = member.resources()
    inputs = files["tilt-input.mrc"]
    if inputs.path in available:
        with snapshot.open_asset(root, inputs) as f:
            yield f
        return
    if stack.asset.path in available:
        planes = stack.planes(root)
    elif member.stack and files[member.stack].path in available:
        original = Stack.from_member(member, aligned=False)

        sample = image_steps.SAMPLERS[image_steps.alignment_profile(member)]

        def selected() -> Iterator[pixelio.Plane]:
            for view, plane in zip(original.views, original.planes(root), strict=True):
                if not view.transform or view.transform.target != stack.frame:
                    raise ValueError("missing transform for reconstruction input")
                yield sample(plane, view.transform)

        planes = selected()
    else:
        yield None
        return
    # The fixed geometry check bounds this private file to 512 MiB plus a header.
    with TemporaryDirectory(prefix="wedge-selected-") as folder:
        path = Path(folder) / "selected.mrc"
        hashes = pixelio.write_stack(
            path, stack.frame.xy, len(stack.views), stack.frame.angpix, planes
        )
        _check_recovered(path, inputs, hashes, measurements)
        with path.open("rb") as recovered:
            yield recovered


def _check_xyz(
    raw: BinaryIO, volume: s.Volume, result: s.Resource, measurements: Record | None
) -> None:
    """Bind even an absent canonical ledger to the surviving perpendicular samples."""
    w, h, d = volume.shape_xyz
    stored = np.memmap(raw, dtype="<f4", mode="r", offset=1024, shape=(h, d, w))
    planes = (np.ascontiguousarray(stored[:, z, :]) for z in range(d - 1, -1, -1))
    with TemporaryDirectory(prefix="wedge-canonical-") as folder:
        path = Path(folder) / "canonical.mrc"
        hashes = pixelio.write_stack(
            path,
            (w, h),
            d,
            volume.voxel_A[0],
            planes,
            volume=True,
            origin_A=volume.origin_A,
        )
        _check_recovered(path, result, hashes, measurements)


def perpendicular(
    root: Path, member: s.Member, available: set[str], measurements: Record | None
) -> None:
    """Check the exact on-disk permutation without trusting paths from the document."""
    from . import tilt_control, tilt_job

    files = member.resources()
    if not member.volume or not member.aligned or not member.density:
        raise ValueError("missing derived volume")
    volume = member.volume
    stack = Stack.from_member(member, aligned=True)
    width, height = stack.frame.xy
    depth = volume.shape_xyz[2]
    cfg = tilt_job.Parameters(
        stack.frame, tuple(v.effective_deg for v in stack.views), depth
    )
    tilt_job.check_geometry(cfg)
    require(
        volume.asset == tilt_job.VOLUME
        and volume.producer in ("tilt", "tilt-gpu")
        and volume.algorithm == "linear filtered backprojection"
        and volume.weighting == "unweighted"
        and volume.filter == s.RAMP
        and volume.halves is None
        and volume.origin_A == cfg.origin
        and volume.shape_xyz[:2] == stack.frame.xy
        and volume.voxel_A == (stack.frame.angpix,) * 3
        and all(
            name in files for name in ("tilt-raw.mrc", "tilt-input.mrc", "tilt.log")
        )
        and all(
            name in files
            and files[name].sha256 == hashlib.sha256(text.encode("ascii")).hexdigest()
            for name, text in cfg.controls(gpu=volume.producer == "tilt-gpu").items()
        ),
        "inconsistent native reconstruction geometry, controls or algorithm",
    )
    original = stack.asset
    inputs = files["tilt-input.mrc"]
    if inputs.path in available:
        with snapshot.open_asset(root, inputs) as supplied:
            pixelio.generated_layout(
                pixelio.read_at(supplied, 0, 1024),
                cfg.frame.xy,
                len(cfg.angles),
                cfg.frame.angpix,
            )
    require(
        volume.parents == tuple(dict.fromkeys((original.sha256, inputs.sha256))),
        "reconstruction parents differ from selected projections",
    )
    if member.aligned != inputs.role and {original.path, inputs.path} <= available:
        with snapshot.open_asset(root, inputs) as f:
            planes = pixelio.mrc_planes(
                f, stack.frame.xy, len(stack.views), stack.frame.angpix
            )
            for ref, plane in zip(stack.planes(root), planes, strict=True):
                require(
                    pixelio.plane_sha256(plane) == pixelio.plane_sha256(ref),
                    "IMOD input disagrees with selected aligned projections",
                )
    native = files["tilt-raw.mrc"]
    result = files[volume.asset]
    log = files["tilt.log"]
    with _selected_input(root, member, available, stack, measurements) as projections:
        if log.path in available:
            with snapshot.open_asset(root, log) as f:
                text = f.read(snapshot.MAX_DOCS + 1)
            require(
                len(text) <= snapshot.MAX_DOCS
                and hashlib.sha256(text).hexdigest() == log.sha256,
                "invalid IMOD reconstruction log",
            )

            def read_header(asset: s.Resource) -> bytes | None:
                if asset.path not in available:
                    return None
                with snapshot.open_asset(root, asset) as stream:
                    return pixelio.read_at(stream, 0, 1024)

            raw_stats = None
            if native.path not in available and result.path in available:
                with snapshot.open_asset(root, result) as canonical_map:
                    raw_stats = tilt_statistics.from_canonical(
                        canonical_map, volume.shape_xyz
                    )
            tilt_control.check_log(
                text.decode("utf8"),
                width,
                height,
                depth,
                gpu=volume.producer == "tilt-gpu",
                angles=cfg.angles,
                pitch=cfg.frame.angpix,
                headers=(
                    pixelio.read_at(projections, 0, 1024) if projections else None,
                    read_header(native),
                ),
                recovered=(None, raw_stats),
                extrema=(member.density.minimum, member.density.maximum),
            )
        # Even a partial transfer must agree on every available generated file.
        # With no native map the canonical volume still has a physical prediction.
        target = native if native.path in available else result
        if projections is not None and target.path in available:
            with snapshot.open_asset(root, target) as raw:
                observed = tilt_control.sample_stream(
                    projections,
                    raw,
                    cfg.frame,
                    depth,
                    cfg.angles,
                    canonical=target is result,
                )
            if measurements is not None:
                require(
                    all(
                        math.isclose(
                            measurements[key], value, rel_tol=1e-8, abs_tol=1e-12
                        )
                        for key, value in observed.items()
                    ),
                    "reported errors disagree with independent reconstruction",
                )
        else:
            if projections is not None:
                pixelio.mrc_header(
                    projections, cfg.frame.xy, len(cfg.angles), cfg.frame.angpix
                )
                tilt_statistics.verify(projections, (*cfg.frame.xy, len(cfg.angles)))
            if native.path in available:
                with snapshot.open_asset(root, native) as original_map:
                    tilt_control.layout(
                        original_map.read(1024),
                        os.fstat(original_map.fileno()).st_size,
                        cfg.frame,
                        depth,
                    )
                    tilt_statistics.verify(
                        original_map, (width, depth, height), native=True
                    )
    if result.path in available and (
        native.path in available or inputs.path not in available
    ):
        with snapshot.open_asset(root, result) as xyz:
            tilt_statistics.verify(xyz, volume.shape_xyz)
    if native.path not in available:
        return
    if result.path not in available:
        with snapshot.open_asset(root, native) as surviving:
            _check_xyz(surviving, volume, result, measurements)
        return
    pixelio.bounds((width, height), depth)
    with (
        snapshot.open_asset(root, native) as raw,
        snapshot.open_asset(root, result) as canonical,
    ):
        tilt_control.layout(
            raw.read(1024), os.fstat(raw.fileno()).st_size, stack.frame, depth
        )
        require(
            os.fstat(canonical.fileno()).st_size
            == 1024 + 4 * math.prod(volume.shape_xyz),
            "unexpected canonical volume layout",
        )
        # Raw sections are indexed by Y, with each X row stored in reverse Z.
        row = width * 4
        for j in range(height):
            section = pixelio.read_at(raw, 1024 + j * depth * row, depth * row)
            for k in range(depth):
                offset = 1024 + ((depth - 1 - k) * height + j) * row
                require(
                    section[k * row : (k + 1) * row]
                    == pixelio.read_at(canonical, offset, row),
                    "canonical voxels disagree with native perpendicular volume",
                )


def _products(m: s.Member, baseline: s.Member) -> None:
    """Account for all stored images, controls and intermediate products."""
    from . import entry_exclusions, fit_plan, native_results, tilt_job, warp_contract

    expected: dict[str, tuple[str, str]] = {
        r.role: (r.kind, r.branch) for r in baseline.assets
    }
    expected.update(
        (r.role, ("metadata", "unknown")) for r in entry_exclusions.records(m)
    )
    expected.update(native_results.stored(m))
    expected.update(warp_contract.roles(warp_contract.stored(m, "warp.motion")))
    expected.update(warp_contract.roles(warp_contract.stored(m, "warp.ctf")))
    if (
        baseline.stage == "movies"
        and m.stage != "movies"
        and "warp-motion.zip" not in expected
    ):
        for i in range(len(m.views)):
            expected[f"sum-{i:04}.mrc"] = ("view", "unweighted")
    if m.stack and not baseline.stack:
        require(
            baseline.stage in ("movies", "views") and m.stack == "stack.mrc",
            "unexpected assembled stack",
        )
        expected["stack.mrc"] = ("stack", "unweighted")
    key = fit_plan.stored(m)
    if key:
        expected.update(fit_plan.roles(key, volume=bool(m.associated)))
    if m.aligned and not baseline.aligned:
        require(
            (baseline.fit or key)
            and (
                m.aligned == "aligned.mrc" or m.volume and m.aligned == tilt_job.INPUT
            ),
            "unexpected resampled projection role",
        )
        expected[m.aligned] = ("aligned", "unweighted")
    from . import ts_plan

    if ts_plan.ALIGNMENT in m.resources():
        expected[ts_plan.ALIGNMENT] = ("native", "unknown")
    if ts_plan.corrected(m):
        expected[ts_plan.VOLUME] = ("volume", "weighted")
        expected.update(
            (k, ("native", "unknown")) for k in ts_plan.roles(ts_plan.RECONSTRUCT)
        )
    elif m.volume and not baseline.volume:
        expected[tilt_job.VOLUME] = ("volume", "unweighted")
        expected[tilt_job.INPUT] = ("aligned", "unweighted")
        from . import relion_plan

        native = (
            list(relion_plan.PRODUCTS)
            if m.volume.filter == s.DC
            else [tilt_job.RAW, tilt_job.LOG, tilt_job.TILT, tilt_job.ANGLES]
        )
        if m.volume.producer == "tilt-gpu":
            from . import cuda_events

            native.extend((cuda_events.REPORT, cuda_events.TRACE))
        expected.update((name, ("native", "unknown")) for name in native)
    require(
        expected == {r.role: (r.kind, r.branch) for r in m.assets},
        "missing or unexpected scientific product role, kind or branch",
    )


def verify(
    root: Path,
    m: s.Member,
    baseline: s.Member,
    available: set[str],
) -> None:
    """Account for each additional correction since intake, including in sets."""
    from . import warp_contract

    _products(m, baseline)
    from . import native_profiles, native_results

    files = m.resources()
    for op in native_profiles.KEYS:
        role, _archive = native_profiles.products(op)
        if role in files and files[role].path in available:
            native_results.read(root, m, op)
    history = baseline.history
    if (
        baseline.stage == "movies"
        and m.stage != "movies"
        and "warp-motion.zip" not in m.resources()
    ):
        history += integrated(root, m, available)
    history += warp_contract.ledger(m)
    from . import fit_plan

    if key := fit_plan.stored(m):
        history += (fit_plan.history(key),)
    if m.fit and m.aligned:
        profile = image_steps.alignment_profile(m)
        if profile != image_steps.RESAMPLE:
            require(
                m.aligned == "aligned.mrc"
                and m.frame
                and m.frame.xy == (512, 512)
                and Stack.from_member(m, aligned=True).frame.xy == (512, 512),
                "unexpected apodization grid or output",
            )
        history += image_steps.alignment_history(profile)
    if m.volume and not baseline.volume:
        require(m.volume.asset == "reconstruction.mrc", "unrecognized derived volume")
        if m.volume.producer == "WarpWorker2":
            from . import ts_plan

            history += ts_plan.history()
        else:
            history += (
                s.dc_filter() if m.volume.filter == s.DC else s.radial_filter(),
            )
    require(
        [snapshot.canonical(x) for x in history]
        == [snapshot.canonical(x) for x in m.history],
        "correction history disagrees with original intake and applied operations",
    )
