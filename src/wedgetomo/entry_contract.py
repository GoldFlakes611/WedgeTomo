"""Portable intake evidence. Paths may move, ordered exposures and pixel identities may not."""

import hashlib
import json
import math
from pathlib import Path
from typing import BinaryIO

from . import entry, falcon, intake_pixels, intake_records, mdoc, pixelio, snapshot
from . import science as s
from .bundle import parse_json
from .geometry import require
from .intake_pixels import HISTOGRAM, MANIFEST
from .storage import Record, encode

RECORDS = "intake_series_sha256"
PRODUCT = "intake_record_sha256"
SEALS = (PRODUCT, RECORDS)


def _token(m: s.Member, *, sizes: bool = True) -> str:
    """Bind scientific fields and role content independently of the storage locator."""
    fields = m.model_dump(mode="json", exclude={"assets"})
    include = {"role", "kind", "branch", "sha256"}
    if sizes:
        include.add("size")
    fields["assets"] = [a.model_dump(mode="json", include=include) for a in m.assets]
    # /3 carries nested native result dictionaries. Snapshot serialization sorts
    # object keys. Preserve previous byte contracts while making /3 order neutral.
    if m.schema_id == "wedge.series/3":
        return snapshot.fingerprint(
            json.dumps(
                fields,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        )
    return snapshot.fingerprint(encode(fields))


def record(
    execution: s.Execution,
    members: tuple[s.Member, ...],
    outputs: tuple[s.Resource, ...],
) -> s.Execution:
    if not any(MANIFEST in m.resources() for m in members):
        return execution
    seals = tuple(_token(m) if MANIFEST in m.resources() else "-" for m in members)
    product = next((a for a in outputs if a.role == "record.json"), None)
    if not product:
        raise ValueError("missing scientific job record")
    settings = (
        *execution.effective,
        s.Setting(name=PRODUCT, value=product.sha256),
        s.Setting(name=RECORDS, value=seals),
    )
    return s.Execution.model_validate({**execution.model_dump(), "effective": settings})


def chronology(m: s.Member) -> None:
    """Tighter than the historical MDOC precision for the explicit intake format."""
    ledger = m.views
    require(
        {v.acquisition for v in ledger} == set(range(1, len(ledger) + 1)),
        "incomplete intake acquisition permutation",
    )
    mdoc.check_dose(
        ((v.acquisition or 0, v.prior_e_A2, v.dose_e_A2) for v in ledger),
        rel_tol=1.0e-6,
    )
    for v in ledger:
        if v.frames and v.frames.uniform_e_A2 is not None:
            require(
                v.dose_e_A2 is not None
                and math.isclose(
                    v.frames.uniform_e_A2 * v.frames.count, v.dose_e_A2, rel_tol=1.0e-6
                ),
                "uniform frame dose disagrees with intake exposure",
            )
        if v.frames and v.frames.dose_e_A2 is not None:
            require(
                v.dose_e_A2 is not None
                and math.isclose(
                    math.fsum(v.frames.dose_e_A2), v.dose_e_A2, rel_tol=1.0e-6
                ),
                "frame doses disagree with intake exposure",
            )


def _intrinsic(m: s.Member) -> None:
    from . import entry_exclusions

    chronology(m)
    files = m.resources()
    require(files[MANIFEST].kind == "metadata", "missing intake document")
    # A selection or table preserves its member's scientific state. Determine
    # that state from retained products even if the intake file is unresolved.
    if m.volume:
        stage = "volume"
    elif isinstance(m.acquisition, s.FalconAcquisition):
        stage = "context"
    elif m.fit:
        stage = "fitted"
    elif m.aligned:
        stage = "resampled"
    elif m.stack:
        stage = "unaligned"
    elif m.views and all(view.image for view in m.views):
        stage = "views"
    elif isinstance(m.acquisition, s.MovieAcquisition) and not any(
        v.image for v in m.views
    ):
        stage = "movies"
    else:
        raise ValueError("cannot determine the scientific stage from intake products")
    require(m.stage == stage, "intake stage disagrees with retained products")
    if not entry_exclusions.records(m):
        require(
            not (entry_exclusions.derived_selections(m) - {m.included}),
            "derived stack disagrees with original selection",
        )
    ids = tuple(v.id for v in m.views)
    require(
        m.included == tuple(v.id for v in m.views if not v.exclusion),
        "intake selection changed projection order",
    )
    for ordered in (m.stack_ids, m.aligned_ids):
        original = set(ordered)
        require(
            tuple(i for i in ids if i in original) == ordered,
            "stack order disagrees with intake ledger",
        )
    if m.fit and m.fit.transforms == MANIFEST:
        require(
            m.stack == "stack.mrc"
            and m.stack_ids == ids
            and m.fit.method == "source-to-aligned-centered-px"
            and all(
                v.transform is not None
                and v.transform_state == "known"
                and v.projection_A
                for v in m.views
            ),
            "incomplete fitted intake geometry",
        )
    if m.volume and m.volume.asset == "volume.mrc":
        require(
            m.volume.parents == ((files[m.aligned].sha256,) if m.aligned else ())
            and m.density is not None
            and intake_records.HISTORICAL_VOLUME in m.gaps
            and not any(a.kind == "native" for a in m.assets)
            and "tilt-input.mrc" not in files,
            "invalid intake volume parent",
        )
    elif m.volume and m.volume.producer == "WarpWorker2":
        from . import ts_job

        ts_job.metadata(m)
    elif m.volume and m.volume.filter == s.DC:
        from . import relion_plan

        relion_plan.retained(m)
        require(
            m.density
            and m.density.values == "density"
            and m.density.mrc_version == 20141
            and m.density.sampling_source == "header",
            "invalid RELION density metadata",
        )
    elif m.volume:
        require(
            m.volume.asset == "reconstruction.mrc"
            and m.density
            and m.density.values == "density"
            and m.density.mrc_version == 20141
            and m.density.sampling_source == "header"
            and m.volume.producer in ("tilt", "tilt-gpu")
            and m.volume.filter == s.RAMP
            and m.volume.axes_crs == (1, 2, 3)
            and not m.volume.landmarks_A
            and m.history
            and m.history[-1] == s.radial_filter()
            and {"tilt-raw.mrc", "tilt-input.mrc", "tilt.log", "tilt.in", "angles.tlt"}
            <= files.keys(),
            "missing reconstruction evidence, density or fixed geometry",
        )


def readers(builds: tuple[s.Build, ...], acq: object) -> None:
    """Validate the recorded codec profile without requiring an installed decoder."""
    expected: list[tuple[str, str]] = []
    if isinstance(acq, s.FalconAcquisition):
        expected.append(("imagecodecs", pixelio.CODECS))
    if isinstance(acq, s.MovieAcquisition) and acq.encoding == "tiff-lzw-u16":
        expected.extend([("imagecodecs", pixelio.CODECS), ("tifffile", pixelio.TIFF)])
    require(
        builds
        and builds[0].name == "wedgetomo"
        and [(b.name, b.version) for b in builds[1:]] == expected
        and all(b.sha256 and not b.launcher_sha256 for b in builds),
        "recorded reader does not match the qualified decoder profile",
    )


def _direct(
    execution: s.Execution,
    m: s.Member,
    outputs: tuple[s.Resource, ...],
    pins: tuple[s.Pin, ...],
) -> None:
    from .requests import receipt

    files = m.resources()
    acq = m.acquisition
    readers(execution.builds, acq)
    require(
        execution.environment_sha256
        == receipt([b.model_dump(mode="json") for b in execution.builds])
        and not execution.wrappers,
        "intake reader environment differs from recorded builds",
    )
    profile = "eer" if isinstance(acq, s.FalconAcquisition) else m.stage
    native = any(n.startswith("native-") for n in files)
    require(
        native == (execution.adapter == "wedge.intake/2"),
        "native evidence differs from intake version",
    )
    pitch = m.density.grid.angpix if m.density else m.frame.angpix if m.frame else None
    expected: tuple[s.Setting, ...] = (
        s.Setting(name="profile", value=profile),
        s.Setting(name="intake_sha256", value=files[MANIFEST].sha256),
        s.Setting(name="pitch", value=pitch, unit="Å/px"),
    )
    if isinstance(acq, s.FalconAcquisition):
        r = acq.readout
        expected += (
            s.Setting(name="group_size", value=r.group_size, unit="frames"),
            s.Setting(name="allocation", value=r.allocation),
            s.Setting(name="nominal", value=r.nominal_e_A2, unit="e/Å²"),
        )
    if pins:
        require(
            len(pins) == 1 and pins[0].role == "previous", "unexpected intake parent"
        )
        expected += (s.Setting(name="previous_revision", value=pins[0].revision),)
    require(
        pitch
        and execution.adapter in ("wedge.intake/1", "wedge.intake/2")
        and execution.producer == "wedgetomo"
        and execution.verdict == "fully-supported"
        and not execution.commands
        and [snapshot.canonical(x) for x in execution.requested]
        == [snapshot.canonical(x) for x in expected]
        and [snapshot.canonical(x) for x in execution.effective[:-2]]
        == [snapshot.canonical(x) for x in expected],
        "intake profile or settings disagree with series",
    )
    table = {a.role: a for a in outputs}
    require(
        table.keys() == files.keys() | {"record.json"}
        and all(
            (a.path, a.sha256, a.size)
            == (table[n].path, table[n].sha256, table[n].size)
            for n, a in files.items()
        ),
        "intake output bindings do not match series",
    )


def _producer(execution: s.Execution) -> None:
    """Select the contract from the recognized operation, never a supplied version."""
    from . import profiles

    if execution.operation == "intake":
        require(
            execution.adapter in ("wedge.intake/1", "wedge.intake/2"),
            "unsupported intake adapter",
        )
        return
    profile = profiles.REGISTRY.get(execution.operation)
    require(
        execution.adapter == profiles.ADAPTER
        and (
            execution.operation in ("wedge.results", "wedge.selection")
            or profile is not None
            and profile.verdict == "fully-supported"
        )
        and execution.verdict == "fully-supported"
        and not execution.losses,
        "unsupported intake producer operation or adapter version",
    )


def check(header: snapshot.Header, m: s.Member, index: int) -> None:
    from . import entry_exclusions, profiles

    p = header.provenance
    execution = (*p.upstream, p.execution)[0]
    files = m.resources()
    attached = MANIFEST in files
    settings = tuple(t for t in execution.effective if t.name in SEALS)
    outputs = {a.role: a for a in (*p.upstream_outputs, p.outputs)[0]}
    if execution.operation in profiles.REGISTRY or execution.operation in (
        "wedge.results",
        "wedge.selection",
    ):
        require("record.json" in outputs, "missing original scientific job record")
    if (
        any(a.role.startswith(entry_exclusions.PREFIX) for a in m.assets)
        or intake_records.NO_MOVIES in m.gaps
        or intake_records.HISTORICAL_VOLUME in m.gaps
        or (
            not m.acquisition
            and any(
                step.operation == "motion"
                and step.evidence
                and step.evidence in files
                and files[step.evidence].kind == "metadata"
                for step in m.history
            )
        )
    ):
        require(attached, "missing original series intake role")
    # A path is relocatable. The role naming the versioned intake document
    # is part of the format, including in later selections and result sets.
    if isinstance(m.acquisition, s.MovieAcquisition | s.FalconAcquisition):
        require(
            attached and m.acquisition.metadata == MANIFEST,
            "missing original detector intake role",
        )
    if m.fit and m.fit.method == "source-to-aligned-centered-px":
        require(
            attached and m.fit.transforms == MANIFEST,
            "missing original fitted intake role",
        )
    if attached or settings:
        _producer(execution)
    if execution.operation == "intake":
        require(
            attached and len(header.members) == 1 and not p.missing,
            "missing direct intake series",
        )
        _direct(
            execution,
            m,
            (*p.upstream_outputs, p.outputs)[0],
            (*p.upstream_pins, p.pins)[0],
        )
    from . import entry_images

    entry_images.check(header, m)
    if not attached and not settings:
        return
    if attached:
        from . import fit_contract

        _intrinsic(m)
        fit_contract.metadata(m)
        entry_images.sizes(m)
        if isinstance(m.acquisition, s.FalconAcquisition):
            r = m.acquisition.readout
            require(
                r.histogram in files
                and files[r.histogram].size == 1024 + 2 * falcon.PIXELS * len(r.groups),
                "EER histogram size differs from frame groups",
            )
    require(
        tuple(x.name for x in settings) == SEALS
        and execution.effective[-2:] == settings
        and all(x.unit is None for x in settings)
        and "record.json" in outputs
        and outputs["record.json"].sha256 == settings[0].value
        and isinstance(settings[1].value, tuple)
        and len(settings[1].value) == len(header.members)
        and settings[1].value[index] == (_token(m) if attached else "-"),
        "intake series differs from its recorded execution",
    )


def check_histogram(f: BinaryIO, info: falcon.Readout) -> None:
    from . import tilt_statistics

    tilt_statistics.verify(
        f, (*falcon.XY, len(info.groups)), pitch=info.pitch_A, mode=6
    )
    planes = pixelio.mrc_planes(f, falcon.XY, len(info.groups), info.pitch_A, mode=6)
    for group, plane in zip(info.groups, planes, strict=True):
        require(
            pixelio.plane_sha256(plane) == group.sha256
            and int(plane.sum()) == group.events
            and not (plane > group.stop - group.start).any(),
            "EER histogram disagrees with recorded group",
        )


def check_frames(f: BinaryIO, info: falcon.Readout) -> None:
    layout = falcon.layout(f, info.header.frame_count)
    require(
        info.header == layout.header
        and all(
            strip.stamp == frame.timestamp and strip.dose == frame.dose_e_pixel
            for strip, frame in zip(layout.strips, info.frames, strict=True)
        ),
        "EER header or frames changed",
    )


def _original(root: Path, member: s.Member) -> entry.Request:
    from .intake import MAX_MANIFEST

    files = member.resources()
    with snapshot.open_asset(root, files[MANIFEST]) as f:
        raw = f.read(MAX_MANIFEST + 1)
    require(
        len(raw) <= MAX_MANIFEST
        and hashlib.sha256(raw).hexdigest() == files[MANIFEST].sha256,
        "intake document missing or changed",
    )
    parse_json(raw.decode("utf8"))
    doc = entry.Request.model_validate_json(raw)
    require(doc.series == member.series, "changed intake identity")
    for role, source in intake_pixels.files(doc).items():
        asset = files.get(role)
        require(
            asset is not None
            and asset.origin
            and asset.origin.path == source.path
            and (asset.kind, asset.branch, asset.sha256)
            == (source.kind, source.branch, source.sha256),
            "stored pixel bindings differ from intake",
        )
    return doc


def _baseline(
    m: s.Member, doc: entry.Request, root: Path, available: set[str]
) -> s.Member:
    item = doc.source
    if isinstance(item, entry.Eer):
        if not isinstance(m.acquisition, s.FalconAcquisition):
            raise ValueError("missing EER acquisition")
        require(
            m.resources().keys() == {MANIFEST, HISTOGRAM, "movie.eer"},
            "unexpected detector assets",
        )
        r = m.acquisition.readout
        require(
            (
                item.pitch_A,
                item.expected_frames,
                item.group_size,
                item.allocation,
                item.nominal_e_A2,
            )
            == (
                r.pitch_A,
                r.header.frame_count,
                r.group_size,
                r.allocation,
                r.nominal_e_A2,
            ),
            "EER grouping or exposure differs from intake",
        )
        return intake_records.detector(doc.series, item, m.assets, r)
    original = intake_pixels.files(doc)
    assets = tuple(
        a
        for a in m.assets
        if a.role in original or a.role == MANIFEST or a.role.startswith("native-")
    )
    density = m.density if isinstance(item, entry.Volume) else None
    if isinstance(item, entry.Volume):
        require(
            density
            and (density.grid.shape_xyz, density.grid.angpix, density.grid.origin_A)
            == (item.shape_xyz, item.pitch_A, item.origin_A),
            "intake volume geometry differs from original",
        )
    base = intake_records.regular(doc, assets, density)
    if any(a.role.startswith("native-") for a in assets):
        from . import native_input

        if doc.native and all(
            a.path in available for a in assets if a.role.startswith("native-")
        ):
            return native_input.bind(base, doc, root, base.resources())
        return native_input.retained(base, m)
    return base


def match(m: s.Member, baseline: s.Member, *, direct: bool) -> None:
    """Compare immutable original fields while permitting later exclusions and products."""
    if direct or baseline.stage in ("context", "volume"):
        require(m == baseline, "intake metadata differs from source document")
        return
    from . import fit_plan

    generated = fit_plan.stored(m) is not None
    if generated:
        require(
            not (
                baseline.fit
                or baseline.tracks
                or baseline.metrics
                or baseline.associated
            )
            and baseline.stage in ("movies", "views", "unaligned")
            and not any(v.transform or v.projection_A for v in baseline.views),
            "derived fit cannot replace source geometry",
        )
    movies = baseline.stage == "movies" and m.stage != "movies"
    motion = movies and "warp-motion.zip" in m.resources()
    optics = "warp-ctf.zip" in m.resources()
    require(
        m.gain == baseline.gain
        and m.optics == baseline.optics
        and m.axis_deg == baseline.axis_deg
        and (movies and not motion or m.frame == baseline.frame)
        and (movies and not motion or m.acquisition == baseline.acquisition)
        and m.window == baseline.window
        and (
            generated
            or (
                m.tracks == baseline.tracks
                and m.metrics == baseline.metrics
                and m.associated == baseline.associated
                and m.fit == baseline.fit
            )
        )
        and m.hand_evidence == baseline.hand_evidence
        and m.p1_reference_A == baseline.p1_reference_A
        and m.unlocated == baseline.unlocated
        and m.gaps
        == (
            (*baseline.gaps, "Static integration without motion correction")
            if movies and not motion
            else baseline.gaps
        )
        and len(m.views) == len(baseline.views)
        and m.history[: len(baseline.history)] == baseline.history
        and (
            not baseline.stack
            or (m.stack, m.stack_ids) == (baseline.stack, baseline.stack_ids)
        )
        and (
            not baseline.aligned
            or (m.aligned, m.aligned_ids) == (baseline.aligned, baseline.aligned_ids)
        ),
        "original calibration, stack, fit or corrections changed",
    )
    if isinstance(baseline.acquisition, s.MovieAcquisition):
        acq = m.acquisition
        require(
            isinstance(acq, s.MovieAcquisition)
            and acq.model_copy(
                update={"prepared": baseline.acquisition.prepared, "binning": 1.0}
            )
            == baseline.acquisition,
            "movie acquisition changed",
        )
    for v, src in zip(m.views, baseline.views, strict=True):
        restored = v.model_copy(update={"exclusion": src.exclusion})
        if movies:
            restored = restored.model_copy(update={"image": None, "plane_sha256": None})
        if motion:
            restored = restored.model_copy(
                update={"motion": None, "motion_state": src.motion_state}
            )
        if optics:
            restored = restored.model_copy(update={"focus": None})
        if generated and v.transform:
            require(src.exclusion is None, "originally excluded view entered the fit")
            restored = restored.model_copy(
                update={
                    "transform": None,
                    "transform_state": src.transform_state,
                    "projection_A": None,
                }
            )
        require(
            restored == src and (src.exclusion is None or v.exclusion == src.exclusion),
            "exposure identity or original mapping changed",
        )


def verify_assets(
    root: Path,
    m: s.Member,
    available: set[str],
    *,
    provenance: s.Provenance,
    measurements: Record | None = None,
) -> None:
    """Use only verified relative resources. Never open paths named inside a manifest."""
    files = m.resources()
    if MANIFEST not in files:
        return
    from . import entry_derived, entry_exclusions, entry_images

    direct = (*provenance.upstream, provenance.execution)[0].operation == "intake"

    entry_images.verify_projections(root, m, available, measurements)
    if m.volume and m.density and files[m.volume.asset].path in available:
        from . import maps

        grid = m.density.grid
        with snapshot.open_asset(root, files[m.volume.asset]) as f:
            if m.volume.asset == "reconstruction.mrc":
                pixelio.generated_layout(
                    pixelio.read_at(f, 0, 1024),
                    grid.shape_xyz[:2],
                    grid.shape_xyz[2],
                    grid.angpix,
                    origin_A=grid.origin_A,
                )
                f.seek(0)
            actual = maps.inspect_stream(
                f,
                mask=False,
                preserve_pitch=True,
                angpix=grid.angpix,
                origin_A=grid.origin_A,
            )
        require(
            actual == m.density, "transferred density or physical grid differs from MRC"
        )
    if (
        m.volume
        and m.volume.asset != "volume.mrc"
        and m.volume.producer != "WarpWorker2"
    ):
        if m.volume.filter == s.DC:
            from . import relion_job

            relion_job.check(root, m, available, measurements)
        else:
            entry_derived.perpendicular(root, m, available, measurements)
    if isinstance(m.acquisition, s.FalconAcquisition):
        info = m.acquisition.readout
        require(
            info.histogram == HISTOGRAM and info.movie == "movie.eer",
            "unexpected detector roles",
        )
        if files[HISTOGRAM].path in available:
            with snapshot.open_asset(root, files[HISTOGRAM]) as f:
                check_histogram(f, info)
        if files[info.movie].path in available:
            with snapshot.open_asset(root, files[info.movie]) as f:
                counts = files[HISTOGRAM]
                falcon.replay(
                    f,
                    info,
                    missing_digest=None if counts.path in available else counts.sha256,
                )
    supplied = files[MANIFEST].path in available
    if supplied:
        doc = _original(root, m)
    else:
        from . import entry_partial

        doc = entry_partial.represented(m)
        for role, source in intake_pixels.files(doc).items():
            item = files.get(role)
            require(
                item is not None
                and item.origin
                and item.origin.path == source.path
                and (item.sha256, item.kind, item.branch)
                == (source.sha256, source.kind, source.branch),
                "original pixel roles disagree with retained intake fields",
            )
    base = _baseline(m, doc, root, available)
    match(m, base, direct=direct)
    if not direct:
        entry_exclusions.replay(
            root, m, available, base if supplied else None, provenance
        )
        entry_derived.verify(root, m, base, available)
    inputs = {
        name: files[name]
        for name in intake_pixels.files(doc)
        if files[name].path in available
    }
    # Integration replay decodes every supplied movie only when the gain
    # is available. Otherwise check the raw frames independently of the sums.
    replayed = (
        isinstance(doc.source, entry.Movies)
        and m.stage != "movies"
        and "gain.mrc" in inputs
    )
    density = intake_pixels.inspect(root, doc, inputs, pixels=not replayed)
    if density:
        require(
            density == m.density, "transfer disagrees with volume header or statistics"
        )
