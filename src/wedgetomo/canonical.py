"""Collect portable values from a provisional revision and its immutable input pins."""

import json
import sqlite3
from pathlib import Path

import numpy as np

from . import catalog, metadata
from . import science as s
from .execution import Payload
from .fields import Block, Detector, Mapping, projection
from .geometry import require
from .measured import Transform
from .snapshot import Snapshot, fingerprint
from .storage import Record, encode, one


def artifacts(db: sqlite3.Connection, revision: str) -> tuple[s.Resource, ...]:
    result = []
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
    for item in db.execute(
        "SELECT * FROM artifacts WHERE revision=? ORDER BY role", (revision,)
    ):
        role = item["role"]
        kind = roles.get(role, "movie" if role.startswith("movie-") else "native")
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
        commands.append(
            s.Command(
                program=Path(args[0]).name,
                arguments=tuple(
                    Path(v).name if v.startswith("/") else v for v in args[1:]
                ),
                stdin=Path(stdin).name if stdin else None,
            )
        )
    executable = {
        "align": "tiltalign",
        "measured-align": "tiltalign",
        "measured-imod": "tilt",
        "imod": "tilt",
        "relion": "relion_tomo_reconstruct_tomogram",
        "measured-relion": "relion_tomo_reconstruct_tomogram",
    }.get(operation, "wedgetomo")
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
        assets=(*artifacts(db, rid), *outputs),
        frame=raw,
        views=tuple(views),
        axis_deg=original["axis_deg"],
        stack="raw.mrc",
        stack_ids=tracks.view_ids,
        aligned="aligned.mrc",
        projection_ids=tuple(transforms),
        tracks=(tracks,),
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
                count=len(transforms) * 8,
                method="tiltalign",
                population="included fiducial observations",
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
    frame = Detector(
        name="detector" if raw else "prepared",
        xy=tuple(m["prepared_xy"] if "prepared_xy" in m else m["stack_xy"]),
        angpix=m["angpix"],
    )
    target = Detector(name="aligned", xy=tuple(m["stack_xy"]), angpix=m["angpix"])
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
    for i, v in enumerate(m["views"]):
        angle = v.get("effective_deg", v["nominal_deg"])
        transform = None
        if v.get("transform"):
            transform = Mapping(
                source=frame,
                target=target,
                rigid=Transform.model_validate_json(encode(v["transform"])),
            )
        focus = None
        if ctf := v.get("ctf"):
            focus = s.Focus(
                u_A=ctf["defocus_u_A"],
                v_A=ctf["defocus_v_A"],
                azimuth_deg=ctf["astigmatism_deg"],
                phase_rad=None,
                gradient_A_per_A=None,
                evidence=names[ctf["evidence"]["sha256"]],
            )
        movie = v["role"] if raw else names[v["movie"]["sha256"]]
        resources[movie] = resources[movie].model_copy(update={"kind": "movie"})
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
                frames=s.Frames(movie=movie, count=v["frames"]),
                transform=transform,
                transform_state="known" if transform else "absent",
                projection_A=projection(angle) if aligned else None,
                focus=focus,
            )
        )
    treatments = tuple(
        s.Treatment.model_validate(
            dict(operation=op, state="applied", model=m["source_profile"])
        )
        for op in m["applied"]
    )
    optics = s.Optics.model_validate(
        dict(
            voltage_kV=acq.get("voltage_kv"),
            defocus_hand=(m.get("defocus_hand") or {}).get("result", "unknown"),
            specimen_hand=(m.get("physical_hand") or {}).get("result", "unknown"),
        )
    )
    gaps = list(m.get("unknown", ()))
    if aligned and "prepared_xy" not in m:
        gaps.append(
            "historical source dimensions unverified, map only in the reported detector grid"
        )
    if "gain" in m["applied"]:
        gaps.append("imported gain orientation unknown")
    member = s.Member(
        series=m["series_id"],
        stage="acquisition" if raw else ("resampled" if aligned else "unaligned"),
        assets=tuple(resources.values()),
        views=tuple(views),
        frame=frame,
        axis_deg=acq.get("nominal_axis_deg"),
        optics=optics,
        stack=None if raw or aligned else "stack.mrc",
        stack_ids=() if raw or aligned else tuple(v.id for v in views),
        aligned="aligned.mrc" if aligned else None,
        projection_ids=tuple(m["ordered_ids"]),
        history=treatments,
        gaps=tuple(gaps),
    )
    return Payload((member,), {})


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
    volume = s.Volume.model_validate(
        dict(
            asset="volume.mrc",
            shape_xyz=shape,
            voxel_A=(pitch,) * 3,
            axes_crs=axes,
            origin_A=origin,
            algorithm=m.get("algorithm", m.get("producer")),
            filter=m.get("weighting"),
            included=prior.included if prior else (),
            parents=tuple(
                a.sha256 for a in prior.assets if a.kind in ("stack", "aligned")
            )
            if prior
            else (),
        )
    )
    if prior:
        files = tuple(a for a in outputs if a.role == "volume.mrc")
        member = s.Member.model_validate(
            {
                **prior.model_dump(),
                "stage": "volume",
                "volume": volume,
                "assets": (*prior.assets, *files),
            }
        )
    else:
        member = s.Member(
            series=m.get("series_id", rid),
            stage="volume",
            volume=volume,
            assets=outputs,
            gaps=("prior projections and corrections unknown",),
        )
    return Payload((member,), dict(parent.blocks) if parent else {})


def _legacy(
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
            }
        )
        return Payload((updated,), dict(data.blocks))
    if kind in catalog.MEASURED:
        prepared = metadata.load(db, pins["series"]) if "series" in pins else None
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
                assets=outputs,
                gaps=(f"{kind} without projection evidence",),
            ),
        ),
        {},
    )


def bind(member: s.Member, outputs: tuple[s.Resource, ...]) -> s.Member:
    """Replace stage-local role links only after the actual copies were verified."""
    assets = []
    table = {a.role: a for a in outputs}
    for asset in member.assets:
        if asset.path.startswith("staged/"):
            ref = table[asset.path.removeprefix("staged/")]
            require(asset.sha256 == ref.sha256, "staged resource digest mismatch")
            asset = asset.model_copy(update={"path": ref.path, "size": ref.size})
        assets.append(asset)
    return s.Member.model_validate({**member.model_dump(), "assets": tuple(assets)})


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
    db: sqlite3.Connection, revision: str, payload: Payload | None = None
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
            db, revision, row["kind"], json.loads(row["metadata"]), pins, outputs
        )
    provenance = s.Provenance(
        source=source,
        execution=payload.execution or _execution(row["operation"], plan),
        pins=tuple(_pin(db, role, rid) for role, rid in pins.items()),
        outputs=outputs,
        transferred_from=payload.transferred_from,
        missing=payload.missing,
        upstream=payload.upstream,
        upstream_pins=payload.upstream_pins,
    )
    return Snapshot.freeze(
        provenance, tuple(bind(m, outputs) for m in payload.members), payload.blocks
    )
