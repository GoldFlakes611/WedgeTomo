"""Collect portable values from a provisional revision and its immutable input pins."""

import json
import sqlite3
from pathlib import Path

import numpy as np

from . import catalog, maps, mdoc, metadata, readers
from . import science as s
from .execution import Payload
from .fields import Block, Detector, Mapping, projection
from .geometry import require
from .measured import Transform, read_series
from .snapshot import Snapshot, fingerprint
from .storage import Record, availability, encode, location, one


def artifact_kind(role: str) -> str:
    if role.startswith("exclusion-"):
        return "metadata"
    roles = {
        "raw.mrc": "stack",
        "stack.mrc": "stack",
        "aligned.mrc": "aligned",
        "gain.mrc": "gain",
        "volume.mrc": "volume",
        "reference.mrc": "reference",
        "mask.mrc": "mask",
        "record.json": "metadata",
        "bundle.json": "metadata",
        "tracks.fid": "tracks",
    }
    return roles.get(role, "movie" if role.startswith("movie-") else "native")


def artifacts(db: sqlite3.Connection, revision: str) -> tuple[s.Resource, ...]:
    result = []
    for item in db.execute(
        "SELECT * FROM artifacts WHERE revision=? ORDER BY role", (revision,)
    ):
        role = item["role"]
        kind = artifact_kind(role)
        result.append(
            s.Resource.model_validate(
                dict(
                    role=role,
                    path=item["path"],
                    sha256=item["sha256"],
                    kind=kind,
                    size=item["size"],
                )
            )
        )
    return tuple(result)


def _parameters(raw: Record) -> tuple[s.Setting, ...]:
    # Only simple portable values cross the boundary. Input paths are represented
    # by asset roles. Never serialize arbitrary environment or wrapper dictionaries.
    private = {
        "source",
        "source_files",
        "assets",
        "relink",
        "movies",
        "gain",
        "dependencies",
        "home",
        "path",
        "environment",
        "env",
        "credentials",
        "token",
        "password",
        "secret",
        "config",
    }
    parameters = []
    for key, value in sorted(raw.items()):
        if key in private or isinstance(value, dict):
            continue
        if isinstance(value, list):
            if any(isinstance(v, (dict, list)) for v in value):
                continue
            value = tuple(value)
        parameters.append(s.Setting(name=key, value=value))
    return tuple(parameters)


def _execution(operation: str, plan: Record) -> s.Execution:
    commands = []
    builds: dict[str, s.Build] = {}
    for program, entry in plan.get("software", {}).items():
        if isinstance(entry, dict):
            builds[program] = s.Build(
                name=program,
                version=str(entry.get("version", "unknown")),
                sha256=entry.get("binary_sha256", entry.get("sha256")),
                launcher_sha256=entry.get("sha256"),
            )
        else:
            builds[program] = s.Build(name=program, version=str(entry), sha256=None)
    builds.setdefault(
        "wedgetomo",
        s.Build(
            name="wedgetomo", version=plan.get("wedgetomo", "unknown"), sha256=None
        ),
    )
    for index, args in enumerate(plan.get("commands", ())):
        stdins = plan.get("stdin", [])
        stdin = stdins[index] if index < len(stdins) else None
        if stdin is None and "-StandardInput" in args:
            stdin = {"tiltalign": "fit.in", "tilt": "tilt.in"}.get(Path(args[0]).name)
        # RELION discovery can follow a named symlink to a versioned file.
        # Keep the logical program and pin the resolved binary by digest.
        relay = plan.get("software", {}).get("relion_tomo_reconstruct_tomogram")
        program = Path(args[0]).name
        if (
            isinstance(relay, dict)
            and "discovered_as" in relay
            and args[0] == relay.get("path")
        ):
            program = "relion_tomo_reconstruct_tomogram"
        commands.append(
            s.Command(
                program=program,
                arguments=tuple(
                    Path(v).name if v.startswith("/") else v for v in args[1:]
                ),
                stdin=Path(stdin).name if stdin else None,
            )
        )
    executable = s.LEGACY_PRODUCERS.get(operation, "wedgetomo")
    require(executable in builds, "incomplete native producer identity")
    return s.Execution(
        operation=operation,
        adapter=f"wedgetomo/{builds['wedgetomo'].version}",
        producer=executable,
        builds=tuple(builds.values()),
        environment_sha256=fingerprint(encode(plan.get("software", {}))),
        requested=_parameters(plan.get("requested", {}).get("parameters", {})),
        effective=_parameters(plan.get("effective", {})),
        resources=_parameters(plan.get("resources", {})),
        commands=tuple(commands),
        verdict="fully-supported" if commands else "unverified",
    )


def _pin(db: sqlite3.Connection, role: str, rid: str) -> s.Pin:
    ref = db.execute(
        "SELECT sha256 FROM publications WHERE revision=?", (rid,)
    ).fetchone()
    if ref:
        checksum = ref[0]
    else:
        revision = one(db, "SELECT * FROM revisions WHERE id=?", rid)
        checksum = fingerprint(
            encode([list(revision), [(a.role, a.sha256) for a in artifacts(db, rid)]])
        )
    return s.Pin(role=role, revision=rid, sha256=checksum)


def _ranks(angles: list[float]) -> dict[int, int]:
    return {
        section: rank
        for rank, section in enumerate(
            sorted(range(len(angles)), key=angles.__getitem__)
        )
    }


def _calibration(
    db: sqlite3.Connection, m: Record, outputs: tuple[s.Resource, ...]
) -> Payload:
    rid = m["source"]
    original = json.loads(one(db, "SELECT metadata FROM revisions WHERE id=?", rid)[0])
    raw = Detector(name="prepared", xy=(160, 160), angpix=original["pixel_A"])
    aligned = Detector(name="fiducial-centroid", xy=raw.xy, angpix=raw.angpix)
    rows = list(
        db.execute("SELECT * FROM exposures WHERE series=? ORDER BY section", (rid,))
    )
    ranks = _ranks([row["angle_deg"] for row in rows])
    transforms = {t["uid"]: t for t in m["transforms"]}
    views = []
    observations: list[tuple[int, int, float, float]] = []
    for i, v in enumerate(rows):
        t = transforms.get(v["uid"])
        transform = None
        if t:
            transform = Mapping(
                source=raw,
                target=aligned,
                rigid=Transform(
                    matrix=(1.0, 0.0, 0.0, 1.0), shift_px=(t["dx_px"], t["dy_px"])
                ),
            )
        views.append(
            s.Exposure(
                id=v["uid"],
                exposure=v["uid"],
                section=v["section"],
                acquisition=v["acquisition"],
                tilt_order=ranks[i],
                nominal_deg=v["angle_deg"],
                effective_deg=v["angle_deg"],
                exclusion=v["exclusion"],
                prior_e_A2=v["pre_exposure"],
                reported_defocus_A=v["defocus_A"],
                plane_sha256=v["sha256"],
                transform=transform,
                transform_state="known" if transform else "absent",
                projection_A=projection(v["angle_deg"]),
            )
        )
        observations.extend(
            (j, i, u, w) for j, (u, w) in enumerate(json.loads(v["tracks"]))
        )
    block = Block.pack(
        np.asarray(observations, dtype="<f8"),
        ("observation", "column"),
        "index,index,px,px",
    )
    tracks = s.Tracks(
        block=block.spec.id,
        kind="bead",
        track_ids=tuple(f"bead{i}" for i in range(8)),
        view_ids=tuple(v.id for v in views),
        frame=raw.name,
        residual="IMOD fit.resid in nm",
    )
    op = original["optics"]
    member = s.Member(
        series=original["series"],
        stage="fitted",
        assets=tuple(
            a.model_copy(update={"branch": "unweighted"})
            if a.role in ("raw.mrc", "aligned.mrc")
            else a
            for a in (*artifacts(db, rid), *outputs)
        ),
        frame=raw,
        p1_reference_A=tuple(tuple(p) for p in original["landmarks_A"]),
        views=tuple(views),
        axis_deg=original["axis_deg"],
        stack="raw.mrc",
        stack_ids=tracks.view_ids,
        aligned="aligned.mrc",
        aligned_ids=tuple(transforms),
        projection_ids=tuple(transforms),
        tracks=(tracks,),
        fit=s.Fit(
            model="translation",
            axis_deg=original["axis_deg"],
            method="global fiducial translation",
            producer="tiltalign",
            tracks="tracks.fid",
            transforms="canonical.xf",
            diagnostics="fit.resid",
        ),
        optics=s.Optics(
            voltage_kV=op["voltage_kV"],
            cs_mm=op["cs_mm"],
            amplitude_contrast=op["amplitude_contrast"],
            defocus_hand="negative" if op["hand"] == -1 else "positive",
        ),
        history=(
            s.Treatment(operation="motion", state="applied", model="P1 preparation"),
            s.Treatment(
                operation="alignment", state="estimated", model="fiducial translation"
            ),
            s.Treatment(
                operation="alignment",
                state="applied",
                branch="unweighted",
                model="IMOD newstack",
            ),
        ),
        metrics=(
            s.Metric(
                name="mean residual",
                unit="nm",
                value=m["mean_residual_nm"],
                limit=0.15,
                count=len(transforms) * 8,
                method="tiltalign",
                population="included fiducial observations",
            ),
            s.Metric(
                name="max_translation_error_px",
                value=m["max_translation_error_px"],
                unit="px",
                population="included views",
                count=len(transforms),
                method="Maximum component error against P1 translations",
                limit=0.2,
                worst=(m["worst_translation_uid"],),
            ),
            s.Metric(
                name="max_spot_error_px",
                value=m["max_spot_error_px"],
                unit="px",
                population="projected P1 landmarks",
                count=12 * len(transforms),
                method="Maximum component error of projected extrema",
                limit=0.8,
                worst=tuple(m["worst_spot"]),
            ),
            s.Metric(
                name="max_density_error",
                value=m["max_density_error"],
                unit="density",
                population="aligned pixels",
                count=160 * 160 * len(transforms),
                method="Maximum absolute error against zero-padded integer shift",
                limit=0.004,
                worst=(m["worst_density_uid"],),
            ),
        ),
        gaps=("P1 prepared pixels lack movie trajectories",),
    )
    return Payload((member,), {block.spec.id: block})


def _measured(
    m: Record, outputs: tuple[s.Resource, ...], parent: Snapshot | None
) -> Payload:
    aligned = "alignment" in m["applied"]
    raw = m["source_profile"] == "wedge.serialem-mdoc/1"
    acq = m["acquisition"]
    target = Detector(name="aligned", xy=tuple(m["stack_xy"]), angpix=m["angpix"])
    unknown_grid = aligned and "prepared_xy" not in m
    unlocated: list[s.Unlocated] = []
    frame = (
        target
        if unknown_grid
        else Detector(
            name="detector" if raw else "prepared",
            xy=tuple(m["prepared_xy"] if "prepared_xy" in m else m["stack_xy"]),
            angpix=m["angpix"],
        )
    )
    views = []
    ranks = _ranks([v.get("effective_deg", v["nominal_deg"]) for v in m["views"]])
    resources = {a.role: a for a in outputs}
    names = {a.sha256: a.role for a in outputs}
    if parent:
        for a in parent.assets():
            if a.sha256 not in names:
                role = f"input-{len(resources)}"
                names[a.sha256] = role
                resources[role] = a.model_copy(update={"role": role})

    def lookup(asset: Record, kind: str | None = None) -> str:
        # Preserve declared roles for separate branches with equal pixel bytes.
        local = m.get("assets", {}).get(asset["path"])
        role = local if local in resources else names[asset["sha256"]]
        require(resources[role].sha256 == asset["sha256"], "wrong evidence digest")
        if kind:
            resources[role] = resources[role].model_copy(update={"kind": kind})
        return str(role)

    def sampling(cal: Record) -> s.Sampling:
        return s.Sampling.model_validate({**cal, "evidence": lookup(cal["evidence"])})

    gaps = list(m.get("unknown", ()))
    if raw:
        source = s.Sampling(
            angpix=m["angpix"],
            origin=m["sampling_source"],
            evidence="source.mdoc" if m["sampling_source"] == "MDOC" else None,
        )
        processed = source
        meta = "source.mdoc"
    else:
        source = sampling(acq["sampling"])
        processed = sampling(m["sampling"])
        meta = lookup(acq["metadata"])
    acquisition = s.Acquisition(
        profile=m["source_profile"],
        serialem=raw or acq["metadata"]["path"].lower().endswith(".mdoc"),
        sampling=source,
        prepared=processed,
        binning=m.get("binning", 1),
        metadata=meta,
        detector_xy=tuple(acq["detector_xy"]),
        nominal_axis_deg=acq.get("nominal_axis_deg"),
    )
    hands = tuple(
        s.HandEvidence.model_validate(
            {**item, "hand": label, "evidence": lookup(item["evidence"])}
        )
        for label, key in (("defocus", "defocus_hand"), ("specimen", "physical_hand"))
        if (item := m.get(key))
    )
    fit = None
    metrics: list[s.Metric] = []
    history: list[s.Treatment] = []
    if detail := m.get("fit"):
        fit = s.Fit(
            model=detail["model"],
            axis_deg=detail["axis_deg"],
            method=detail["method"],
            producer=detail["producer"],
            tracks=lookup(detail["tracks"]),
            transforms=lookup(detail["transforms"]),
            diagnostics=lookup(detail["diagnostics"]),
        )
        metrics.append(
            s.Metric(
                name="mean residual",
                unit="nm",
                value=detail["mean_residual_nm"],
                count=detail["observations"],
                method=detail["method"],
                population="reported fit observations",
            )
        )
        gaps.append("native track coordinates and residual distribution not decoded")
    for op in m["applied"]:
        if op == "alignment":
            continue
        evidence = (
            lookup(m[op], "gain" if op == "gain" else None) if m.get(op) else None
        )
        history.append(
            s.Treatment.model_validate(
                dict(
                    operation=op,
                    state="applied",
                    model=m["source_profile"],
                    evidence=evidence,
                )
            )
        )
        if op in ("gain", "motion") and evidence is None:
            gaps.append(f"historical {op} evidence role unavailable")
    if m.get("binning", 1) != 1:
        history.insert(
            next(
                (i for i, t in enumerate(history) if t.operation == "resample"),
                len(history),
            ),
            s.Treatment(
                operation="bin",
                state="applied",
                model=m["source_profile"],
                settings=(s.Setting(name="factor", value=m["binning"]),),
            ),
        )
    if fit:
        history.append(
            s.Treatment(
                operation="alignment",
                state="estimated",
                model=fit.model,
                evidence=fit.transforms,
            )
        )
    if aligned:
        history.append(
            s.Treatment(
                operation="alignment",
                state="applied",
                model=m["source_profile"],
                evidence="aligned.mrc",
            )
        )
    if not raw:
        stack = "aligned.mrc" if aligned else "stack.mrc"
        resources[stack] = resources[stack].model_copy(update={"branch": "unweighted"})
    associated = tuple(
        s.Volume(
            asset=lookup(v["file"], "volume"),
            shape_xyz=tuple(v["shape_xyz"]),
            voxel_A=(v["angpix"],) * 3,
            origin_A=None,
            producer=v["producer"],
            weighting=v["weighting"],
            algorithm=None,
            filter=None,
            parents=(v["stack_sha256"],),
            included=tuple(v["included_ids"]),
        )
        for v in m.get("volumes", ())
    )
    if associated:
        gaps.append("associated volume origins unknown until map inspection")
        gaps.append("no separate reconstruction algorithm or filter reported")
    for i, v in enumerate(m["views"]):
        angle = v.get("effective_deg", v["nominal_deg"])
        transform = None
        if v.get("transform"):
            rigid = Transform.model_validate_json(encode(v["transform"]))
            if unknown_grid:
                unlocated.append(s.Unlocated(view=v["id"], rigid=rigid))
            else:
                transform = Mapping(source=frame, target=target, rigid=rigid)
        focus = None
        if ctf := v.get("ctf"):
            focus = s.Focus(
                u_A=ctf["defocus_u_A"],
                v_A=ctf["defocus_v_A"],
                azimuth_deg=ctf["astigmatism_deg"],
                phase_rad=None,
                gradient_A_per_A=None,
                evidence=lookup(ctf["evidence"]),
            )
        movie = v["role"] if raw else lookup(v["movie"], "movie")
        views.append(
            s.Exposure(
                id=v["id"],
                exposure=v["id"],
                acquisition=v["acquisition"],
                section=v["section"],
                tilt_order=ranks[i],
                nominal_deg=v["nominal_deg"],
                effective_deg=angle,
                exclusion=v.get("exclusion"),
                plane_sha256=v.get("plane_sha256"),
                prior_e_A2=v.get("pre_exposure_e_A2"),
                dose_e_A2=v.get("exposure_e_A2"),
                frames=s.Frames(
                    movie=movie,
                    count=v["frames"],
                    uniform_e_A2=v.get("frame_dose_e_A2"),
                ),
                source_label=v.get("filename")
                if raw
                else Path(v["movie"]["path"]).name,
                acquired_local=v.get("acquired_local"),
                dose_evidence=(
                    lookup(v["dose_evidence"])
                    if v.get("dose_evidence")
                    else meta
                    if v.get("exposure_e_A2") is not None
                    else None
                ),
                reported_defocus_A=v["readout_defocus_um"] * 10000
                if v.get("readout_defocus_um") is not None
                else v.get("reported_defocus_A"),
                transform=transform,
                transform_state="unknown"
                if unknown_grid
                else "known"
                if transform
                else "absent",
                projection_A=projection(angle) if fit else None,
                focus=focus,
            )
        )
    optics = s.Optics.model_validate(
        dict(
            voltage_kV=acq.get("voltage_kv"),
            defocus_hand=(m.get("defocus_hand") or {}).get("result", "unknown"),
            specimen_hand=(m.get("physical_hand") or {}).get("result", "unknown"),
        )
    )
    if unknown_grid:
        gaps.append(
            "historical source grid unknown, original coordinates cannot be evaluated"
        )
    if "gain" in m["applied"] or "gain.mrc" in resources:
        gaps.append("imported gain orientation unknown")
    if "motion" in m["applied"]:
        gaps.append("imported motion trajectories unknown")
    member = s.Member(
        series=m["series_id"],
        stage="acquisition"
        if raw
        else ("resampled" if aligned else "fitted" if fit else "unaligned"),
        acquisition=acquisition,
        fit=fit,
        unlocated=tuple(unlocated),
        metrics=tuple(metrics),
        hand_evidence=hands,
        associated=associated,
        assets=tuple(resources.values()),
        views=tuple(views),
        frame=frame,
        axis_deg=acq.get("nominal_axis_deg"),
        optics=optics,
        stack=None if raw or aligned else "stack.mrc",
        stack_ids=() if raw or aligned else tuple(v.id for v in views),
        aligned="aligned.mrc" if aligned else None,
        aligned_ids=tuple(v.id for v in views) if aligned else (),
        projection_ids=tuple(m["ordered_ids"]),
        history=tuple(history),
        gaps=tuple(gaps),
    )
    return Payload((member,), {})


def _quality(m: Record) -> tuple[s.Metric, ...]:
    results: list[s.Metric] = []
    if measured := m.get("measurements"):
        n = len(measured["positions_A"])
        population = "P1 dark landmarks"
        results.extend(
            (
                s.Metric(
                    name="max_distance_A",
                    value=measured["max_distance_A"],
                    unit="Å",
                    population=population,
                    count=n,
                    method="Maximum Euclidean distance to expected landmark",
                    worst=(measured["worst"],),
                ),
                s.Metric(
                    name="min_contrast",
                    value=measured["min_contrast"],
                    unit="standard deviations",
                    population=population,
                    count=n,
                    method="Minimum mean minus minimum over standard deviation in 11³ box",
                ),
            )
        )
        for axis, value, worst in zip(
            "xyz", measured["max_axes_A"], measured["worst_axes"], strict=True
        ):
            results.append(
                s.Metric(
                    name=f"max_{axis}_A",
                    value=value,
                    unit="Å",
                    population=population,
                    count=n,
                    method="Maximum absolute axis error",
                    worst=(worst,),
                )
            )
        if signal := measured.get("signal"):
            results.append(
                s.Metric(
                    name="max_abs_error",
                    value=signal["max_abs_error"],
                    unit="density",
                    population="P1 reconstructed voxels",
                    count=signal["samples"],
                    method=f"Independent {measured['engine']} backprojection in ZYX order",
                    limit=signal["limit"],
                    worst=tuple(signal["zyx"]),
                )
            )
    if (report := m.get("validation")) and "max_abs" in report:
        for key in ("max_abs", "rms", "exceedances"):
            results.append(
                s.Metric(
                    name=key,
                    value=report[key],
                    unit="voxels" if key == "exceedances" else "density",
                    population="measured reconstructed voxels",
                    count=report["samples"],
                    method=f"Independent {report['engine']} density in ZYX order",
                    limit=report["screen"] if key == "max_abs" else None,
                    worst=tuple(report["worst_zyx"]) if key == "max_abs" else (),
                )
            )
    return tuple(results)


def _filter(
    kind: str, m: Record, outputs: tuple[s.Resource, ...]
) -> tuple[Record, tuple[s.Treatment, ...]]:
    detail = dict(m.get("volume", m))
    if kind == "imod":
        detail.update(producer="tilt", weighting="interval-weighted backprojection")
    elif kind == "relion":
        detail.update(
            producer="relion_tomo_reconstruct_tomogram",
            weighting="unweighted",
            filter=s.DC,
        )
    control = next((a for a in outputs if a.role == "tilt.in"), None)
    if control:
        from .measured_readers import TILT

        if control.sha256 in {fingerprint(readers.TILT), fingerprint(TILT)}:
            detail["filter"] = s.RAMP
            return detail, (s.radial_filter(),)
    if kind == "relion":
        return detail, (s.dc_filter(),)
    return detail, ()


def _volume(
    m: Record,
    kind: str,
    outputs: tuple[s.Resource, ...],
    parent: Snapshot | None,
    rid: str,
) -> Payload:
    prior = next(iter(parent.members.values())) if parent else None
    if kind in ("imod", "relion"):
        pitch = m["pixel_A"]
        axes = (1, -3, 2) if kind == "imod" else (1, 2, 3)
        origin = (-795.0, -795.0, 315.0 if kind == "imod" else -315.0)
        shape = (160, 160, 64)
    else:
        grid = m["grid"]
        axes = (1, 2, 3)
        pitch = grid["angpix"]
        shape = tuple(grid["shape_xyz"])
        origin = tuple(grid.get("origin_A", [0.0, 0.0, 0.0]))
        if "center_xyz_px" in m:
            origin = tuple(-a * pitch for a in m["center_xyz_px"])
    detail, corrections = _filter(kind, m, outputs)
    volume = s.Volume.model_validate(
        dict(
            asset="volume.mrc",
            shape_xyz=shape,
            voxel_A=(pitch,) * 3,
            axes_crs=axes,
            origin_A=origin,
            producer=detail.get("producer"),
            weighting=detail.get("weighting"),
            algorithm=detail.get("algorithm"),
            filter=detail.get("filter"),
            landmarks_A=tuple(
                tuple(p) for p in m.get("measurements", {}).get("positions_A", ())
            ),
            included=prior.included if prior else (),
            parents=(detail["stack_sha256"],)
            if "stack_sha256" in detail
            else tuple(
                a.sha256
                for a in prior.assets
                if a.role == (prior.aligned or prior.stack)
            )
            if prior
            else (),
        )
    )
    if prior:
        files = tuple(a for a in outputs if a.role in ("volume.mrc", "tilt.in"))
        member = s.Member.model_validate(
            {
                **prior.model_dump(),
                "stage": "volume",
                "metrics": (*prior.metrics, *_quality(m)),
                "history": (*prior.history, *corrections),
                "volume": volume,
                "associated": (),
                "gaps": tuple(
                    g
                    for g in prior.gaps
                    if g != "associated volume origins unknown until map inspection"
                ),
                "assets": (*(a for a in prior.assets if a.kind != "volume"), *files),
            }
        )
    else:
        member = s.Member(
            series=m.get("series_id", rid),
            stage="volume",
            volume=volume,
            density=_density(m),
            assets=outputs,
            gaps=("prior projections and corrections unknown",),
        )
    return Payload((member,), dict(parent.blocks) if parent else {})


def _density(m: Record) -> maps.Density | None:
    if "values" not in m:
        return None
    return maps.Density.model_validate_json(
        encode({k: m[k] for k in maps.Density.model_fields})
    )


def _acquisition_context(
    root: Path, db: sqlite3.Connection, rid: str, m: Record, parent: Snapshot | None
) -> None:
    """Carry original dose, readouts and time by checked view identity, never by angle."""
    if parent:
        upstream = parent.members[m["series_id"]]
        files = upstream.resources()
        original = {v.id: v for v in upstream.views}
        for v in m["views"]:
            view = original[v["id"]]
            frames = view.frames
            require(
                frames
                and frames.count == v["frames"]
                and files[frames.movie].sha256 == v["movie"]["sha256"]
                and view.section == v["section"]
                and view.acquisition == v["acquisition"]
                and view.nominal_deg == v["nominal_deg"],
                "inconsistent linked acquisition",
            )
            assert frames
            v.update(
                exposure_e_A2=view.dose_e_A2,
                frame_dose_e_A2=frames.uniform_e_A2,
                acquired_local=view.acquired_local,
                reported_defocus_A=view.reported_defocus_A,
            )
        # A preparation may independently own a second, verified copy of the
        # same sidecar even when the upstream file was lost before migration.
        if "original MDOC not available for frame dose readback" not in upstream.gaps:
            return
        source = m["acquisition"]["metadata"]["path"]
        if source not in m["assets"]:
            m.setdefault("unknown", []).append(
                "original MDOC not available for frame dose readback"
            )
            return
    raw = m["source_profile"] == "wedge.serialem-mdoc/1"
    if raw:
        # ImageFile must match the original spelling, including .MRC. Only
        # recover its basename from the frozen attempt. Re-open managed bytes.
        plan = one(
            db,
            """SELECT a.snapshot FROM attempts a
                     JOIN revisions r ON r.attempt=a.id WHERE r.id=?""",
            rid,
        )
        params = json.loads(plan["snapshot"])["requested"]["parameters"]
        require(params.get("sha256") == m["mdoc_sha256"], "MDOC source pin changed")
        name = Path(params["source"]).name
        role = "source.mdoc"
        pitch = m["angpix"]
    else:
        acq = m["acquisition"]
        source = acq["metadata"]["path"]
        name = Path(source).name
        if not name.lower().endswith(".mdoc"):
            return
        role = m["assets"][source]
        pitch = acq["sampling"]["angpix"]
    row = one(db, "SELECT * FROM artifacts WHERE revision=? AND role=?", rid, role)
    if availability(root, row) != "available":
        m.setdefault("unknown", []).append(
            "original MDOC not available for frame dose readback"
        )
        return
    sidecar = mdoc.read(location(root, row), pitch, recorded_name=name)
    require(
        availability(root, row) == "available" and sidecar.series_id == m["series_id"],
        "changed MDOC during readback",
    )
    for v, movie in zip(m["views"], sidecar.movies, strict=True):
        require(
            v["id"] == movie.id
            and v["section"] == movie.section
            and v["frames"] == movie.frames
            and v["acquisition"] == movie.acquisition
            and v["nominal_deg"] == movie.nominal_deg,
            "source exposure identity mismatch",
        )
        require(
            (
                v.get("exposure_e_A2") is None
                or v["exposure_e_A2"] == movie.exposure_e_A2
            )
            and (
                v.get("acquired_local") is None
                or v["acquired_local"] == movie.acquired_local
            )
            and (
                v.get("frame_dose_e_A2") is None
                or v["frame_dose_e_A2"] == movie.frame_dose_e_A2
            ),
            "inconsistent MDOC readback",
        )
        v.update(
            exposure_e_A2=movie.exposure_e_A2,
            frame_dose_e_A2=movie.frame_dose_e_A2,
            acquired_local=movie.acquired_local,
            readout_defocus_um=movie.readout_defocus_um,
        )


def _legacy(
    root: Path,
    db: sqlite3.Connection,
    rid: str,
    kind: str,
    m: Record,
    pins: dict[str, str],
    outputs: tuple[s.Resource, ...],
) -> Payload:
    if kind == "alignment":
        return _calibration(db, m, outputs)
    if kind == "collection":
        collected = [metadata.load(db, info["revision"]) for info in m["members"]]
        return Payload(
            tuple(member for item in collected for member in item.members.values()),
            {k: b for item in collected for k, b in item.blocks.items()},
        )
    parent = metadata.load(db, pins["alignment"]) if "alignment" in pins else None
    if kind in ("imod", "relion", "tomogram"):
        return _volume(m, kind, outputs, parent, rid)
    if kind == "selection":
        data = metadata.load(db, pins["series"])
        original = data.members[m["series_id"]]
        views = tuple(
            v.model_copy(update={"exclusion": m["excluded"].get(v.id)})
            for v in original.views
        )
        updated = s.Member.model_validate(
            {
                **original.model_dump(),
                "views": views,
                "projection_ids": tuple(m["ordered_ids"]),
                "associated": (),
                "assets": tuple(a for a in original.assets if a.kind != "volume"),
            }
        )
        return Payload((updated,), dict(data.blocks))
    if kind in catalog.MEASURED:
        # Older catalogues omitted the original image grid and evidence roles.
        # Recover them only from a pinned record or its authoritative parent.
        if kind in ("tilt-series", "measured-alignment"):
            row = one(
                db,
                "SELECT * FROM artifacts WHERE revision=? AND role='record.json'",
                rid,
            )
            if availability(root, row) == "available":
                series = read_series(location(root, row), row["sha256"])
                require(
                    series.series_id == m["series_id"]
                    and series.stack.sha256 == m["stack_sha256"],
                    "measured evidence disagrees with project",
                )
                require(
                    tuple(m.get("prepared_xy", series.prepared_xy))
                    == series.prepared_xy,
                    "prepared grid disagrees with evidence",
                )
                m["prepared_xy"] = list(series.prepared_xy)
                for key, ref in (("gain", series.gain), ("motion", series.motion)):
                    if ref is not None:
                        m[key] = ref.model_dump(mode="json")
        prepared = metadata.load(db, pins["series"]) if "series" in pins else None
        if prepared and "prepared_xy" not in m:
            parent_series = prepared.members[m["series_id"]]
            if parent_series.frame and parent_series.stack:
                m["prepared_xy"] = list(parent_series.frame.xy)
        raw_parent = (
            metadata.load(db, pins["acquisition"])
            if "acquisition" in pins
            else prepared
        )
        _acquisition_context(root, db, rid, m, raw_parent)
        return _measured(m, outputs, prepared)
    require(
        kind in ("reference", "mask", "association"),
        "unrecognized historical scientific product",
    )
    # A map or an association cannot assert an acquisition or a fitted tilt series.
    return Payload(
        (
            s.Member(
                series=rid,
                stage="context",
                density=_density(m),
                assets=outputs,
                gaps=(f"{kind} without projection evidence",),
            ),
        ),
        {},
    )


def _bind(asset: s.Resource, table: dict[str, s.Resource]) -> s.Resource:
    if not asset.path.startswith("staged/"):
        return asset
    ref = table[asset.path.removeprefix("staged/")]
    require(
        asset.sha256 == ref.sha256 and asset.size in (None, ref.size),
        "staged resource digest or size mismatch",
    )
    return asset.model_copy(update={"path": ref.path, "size": ref.size})


def bind(member: s.Member, outputs: tuple[s.Resource, ...]) -> s.Member:
    """Replace stage-local role links only after the actual copies were verified."""
    table = {a.role: a for a in outputs}
    assets = tuple(_bind(a, table) for a in member.assets)
    return s.Member.model_validate({**member.model_dump(), "assets": assets})


def inputs(
    db: sqlite3.Connection, source: s.Source, row: sqlite3.Row
) -> dict[str, str]:
    pins = catalog.roles(db, source.attempt)
    if not pins and row["parent"]:
        pins["alignment" if row["kind"] in ("imod", "relion") else "series"] = row[
            "parent"
        ]
    return pins


def check_links(db: sqlite3.Connection, provenance: s.Provenance) -> None:
    """Relational edges and managed assets must agree even on selective reads."""
    source = provenance.source
    row = one(db, "SELECT kind,parent FROM revisions WHERE id=?", source.revision)
    pins = inputs(db, source, row)
    require(
        tuple(_pin(db, k, v) for k, v in pins.items()) == provenance.pins,
        "canonical input pins changed",
    )
    actual = tuple(
        (r["role"], r["path"], r["sha256"], r["size"])
        for r in db.execute(
            "SELECT role,path,sha256,size FROM artifacts WHERE revision=? ORDER BY role",
            (source.revision,),
        )
    )
    require(
        actual == tuple((a.role, a.path, a.sha256, a.size) for a in provenance.outputs),
        "canonical outputs disagree with artifact catalogue",
    )


def capture(
    root: Path, db: sqlite3.Connection, revision: str, payload: Payload | None = None
) -> Snapshot:
    row = one(
        db,
        """SELECT r.*,a.snapshot,j.kind AS operation FROM revisions r JOIN attempts a ON r.attempt=a.id
                JOIN jobs j ON a.job=j.id WHERE r.id=?""",
        revision,
    )
    source = metadata._identity(db, revision)
    plan = json.loads(row["snapshot"])
    pins = inputs(db, source, row)
    outputs = artifacts(db, revision)
    if payload is None:
        payload = _legacy(
            root, db, revision, row["kind"], json.loads(row["metadata"]), pins, outputs
        )
    table = {a.role: a for a in outputs}
    from . import entry_contract

    members = tuple(bind(m, outputs) for m in payload.members)
    execution = payload.execution or _execution(row["operation"], plan)
    if not payload.transferred_from:
        execution = entry_contract.record(execution, members, outputs)
    provenance = s.Provenance(
        source=source,
        execution=execution,
        pins=tuple(_pin(db, role, rid) for role, rid in pins.items()),
        outputs=outputs,
        transferred_from=payload.transferred_from,
        missing=payload.missing,
        upstream=payload.upstream,
        upstream_pins=payload.upstream_pins,
        upstream_outputs=tuple(
            tuple(_bind(a, table) for a in group) for group in payload.upstream_outputs
        ),
    )
    return Snapshot.freeze(provenance, members, payload.blocks)
