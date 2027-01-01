"""Verify native tomographic updates against the exact matched reconstruction."""

from __future__ import annotations

import math

import numpy as np

from . import particles as p
from . import (
    relion_movie,
    relion_star,
    selections,
    sta_average,
    sta_files,
    sta_pixels,
    storage,
)
from . import sta_relion as r
from .geometry import require

ANGLES = ("TomoXTilt", "TomoYTilt", "TomoZRot")
TRANSLATION = ("TomoXShiftAngst", "TomoYShiftAngst")
FOCUS = ("DefocusU", "DefocusV", "DefocusAngle", "PhaseShift", "CtfScalefactor")


def unchanged(before: r.Row, after: r.Row, fields: tuple[str, ...]) -> None:
    for label in fields:
        if label in before:
            relion_movie.check(after, **{label: float(before[label])})


def geometry(
    work: sta_files.Work,
    table: str,
    source: r.Source,
    polish: bool,
    args: storage.Record,
) -> storage.Record:
    rows = relion_star.read(work.path / table)["global"]
    require(
        len(rows) == len(source.geometry)
        and {v["TomoName"] for v in rows} == source.geometry.keys(),
        "changed tomogram membership",
    )
    series: storage.Record = {}
    for row in rows:
        name = row["TomoName"]
        old = source.geometry[name]
        unchanged(
            old.global_row,
            row,
            (
                "TomoHand",
                "TomoTiltSeriesPixelSize",
                "TomoSizeX",
                "TomoSizeY",
                "TomoSizeZ",
                "TomoImportFractionalDose",
                "Voltage",
                "AmplitudeContrast",
                "SphericalAberration",
            ),
        )
        local = row["TomoTiltSeriesStarFile"]
        current = relion_star.read(work.path / local)[name]
        require(len(current) == len(old.views), f"{name}: changed tilt membership")
        for index, (a, b) in enumerate(zip(old.views, current, strict=True)):
            require(
                a["MicrographName"] == b["MicrographName"],
                f"{name}: wrong image for tilt {index}",
            )
            unchanged(
                a,
                b,
                (
                    "MicrographPreExposure",
                    "TomoNominalStageTiltAngle",
                    "TomoNominalTiltAxisAngle",
                    "OpticsGroup",
                ),
            )
            if polish:
                unchanged(a, b, FOCUS)
            else:
                unchanged(a, b, (*ANGLES, *TRANSLATION))
                if not args.get("do_defocus"):
                    unchanged(a, b, FOCUS[:4])
                if not args.get("do_scale"):
                    unchanged(a, b, FOCUS[4:])
            for key in (*ANGLES, *TRANSLATION, *FOCUS):
                if key in b:
                    require(
                        math.isfinite(float(b[key])),
                        f"{name}: nonfinite {key} on tilt {index}",
                    )
            require(
                all(label in b for label in (*ANGLES, *TRANSLATION, *FOCUS[:3])),
                f"{name}: incomplete fitted tilt or CTF",
            )
            if args.get("do_scale"):
                require("CtfScalefactor" in b, "missing contrast scale fit")
        scale = [float(v.get("CtfScalefactor", "1")) for v in current]
        series[name] = dict(
            views=len(current),
            tilt_table=local,
            max_abs_defocus_change_A=max(
                abs(float(a[k]) - float(b[k]))
                for k in FOCUS[:2]
                for a, b in zip(old.views, current, strict=True)
            ),
            max_abs_tilt_change_deg=max(
                abs(float(a[k]) - float(b[k]))
                for k in ANGLES
                for a, b in zip(old.views, current, strict=True)
            ),
            max_abs_shift_change_A=max(
                abs(float(a[k]) - float(b[k]))
                for k in TRANSLATION
                for a, b in zip(old.views, current, strict=True)
            ),
            scale_range=[min(scale), max(scale)]
            if any("CtfScalefactor" in v for v in current)
            else None,
            nonpositive_scales=[i for i, s in enumerate(scale) if s <= 0],
        )
        if local not in work.files:
            work.collect(local, "table")
    if table not in work.files:
        work.collect(table, "table")
    return series


def motion_summary(
    work: sta_files.Work,
    path: str,
    source: r.Source,
    data: r.Dataset,
    selected: selections.Resolved,
    *,
    fitted: bool,
) -> storage.Record:
    tracks = sta_pixels.tracks(work.path / path)
    require(
        not fitted or tracks.keys() == set(data.native_ids.values()),
        "wrong fitted trajectory membership",
    )
    maximum = 0.0
    samples = 0
    for uid, row in selected.rows.items():
        track = tracks.get(data.native_ids[uid])
        if track is None or len(track) != len(source.geometry[row.series].views):
            raise ValueError(
                f"missing or incomplete trajectory for {data.native_ids[uid]}"
            )
        for point in track:
            maximum = max(maximum, math.hypot(*sta_pixels.shift(point)))
        samples += len(track)
    return dict(
        fitted=fitted, paths=len(data.native_ids), samples=samples, max_shift_A=maximum
    )


def publish(
    work: sta_files.Work,
    producer: str,
    out: str,
    source: r.Source,
    revision: str,
    data: r.Dataset,
    selected: selections.Resolved,
    binding: storage.Record,
    polish: bool,
) -> r.Dataset:
    opt = out + "optimisation_set.star"
    links = r.single(relion_star.read(work.path / opt))
    args = binding["settings"]
    particles = links[r.PARTICLES]
    table = links[r.TOMOGRAMS]
    motion = links.get(r.MOTION) or None
    moved = polish and not args.get("shift_only")
    trajectories = polish and bool(args.get("motion"))
    aberrations = bool(
        args.get("do_even_aberrations") or args.get("do_odd_aberrations")
    )
    new_geometry = polish or bool(args.get("do_defocus") or args.get("do_scale"))
    require(
        particles
        == (out + "particles.star" if moved or aberrations else data.particle_file)
        and table == (out + "tomograms.star" if new_geometry else data.tomograms)
        and motion == (out + "motion.star" if trajectories else data.motion),
        "incomplete or mismatched tomographic update",
    )
    summary = geometry(work, table, source, polish, args)
    traces = None
    if motion:
        traces = motion_summary(
            work, motion, source, data, selected, fitted=trajectories
        )
        if trajectories:
            work.collect(motion, "trajectory")
    native = relion_star.read(work.path / particles)
    ids = {v: k for k, v in data.native_ids.items()}
    require(
        len(ids) == len(selected.rows) == len(native["particles"]),
        "changed fitted particle count",
    )
    changes = {}
    distances = []
    for row in native["particles"]:
        uid = ids.pop(row["TomoParticleName"], None)
        if not uid:
            raise ValueError("unexpected fitted particle name")
        particle = selected.rows[uid]
        pose = r.pose(row)
        xyz, units = r.coordinates(row)
        if not (
            pose
            and particle.pose
            and units == "centered-A"
            and row["TomoName"] == particle.series
            and int(row["RandomSubset"]) == particle.half
        ):
            raise ValueError(f"{uid}: changed frame or independent half")
        require(
            np.allclose(pose.matrix(), particle.pose.matrix(), atol=1e-6, rtol=0),
            f"{uid}: changed particle orientation",
        )
        if particle.class_id and "ClassNumber" in row:
            require(
                int(row["ClassNumber"]) == particle.class_id, "changed particle class"
            )
        displacement = math.dist(particle.position(), pose.position(xyz))
        distances.append(displacement)
        if moved:
            require(
                pose.origin_A == (0.0, 0.0, 0.0),
                "expected shifts absorbed into the fitted position",
            )
            changes[uid] = p.Delta(
                image="invalidated",
                xyz_A=xyz,
                pose=particle.pose.model_copy(update={"origin_A": pose.origin_A}),
            )
        else:
            require(displacement <= 0.001, f"{uid}: unexpected position change")
            changes[uid] = p.Delta(image="invalidated")
    optics = native["optics"]
    groups = r.optics_by_number(optics)
    for before in data.optics:
        after = groups[before["OpticsGroup"]]
        unchanged(
            before,
            after,
            (
                "TomoTiltSeriesPixelSize",
                "Voltage",
                "AmplitudeContrast",
                "SphericalAberration",
            ),
        )
        for label in ("OddZernike", "EvenZernike"):
            if label in after:
                require(
                    all(
                        math.isfinite(float(v))
                        for v in after[label].strip("[]").split(",")
                    ),
                    "nonfinite optical aberration",
                )
    if moved or aberrations:
        work.collect(particles, "table")
    work.collect(opt, "table")
    # Preserve summaries and primary tables. Intermediate fits in temp/
    # are reconstructible and retire with the private native workspace.
    for path in sorted((work.path / out).iterdir()):
        if path.is_file():
            work.collect(path.relative_to(work.path).as_posix(), "diagnostic")
    step = "RELION Bayesian polishing" if polish else "RELION CTF refinement"
    return r.Dataset(
        tree=work.tree,
        origin=producer,
        detector=source.detector,
        tomograms=table,
        motion=motion,
        history=(*source.history, step),
        frames=data.frames,
        optimisation_set=opt,
        particle_file=particles,
        particles=sta_average.member(work, revision, selected, step, changes),
        native_ids=data.native_ids,
        optics=tuple(optics),
        general=native.get("general", [{}])[0],
        provenance={
            **binding,
            "series": revision,
            "geometry": summary,
            "motion": traces,
            "max_position_change_A": max(distances),
            "native_links": dict(links),
        },
        reuse=dict(
            incremental_image_bytes=0,
            reason="Detector fit. Re-evaluate extraction keys on the fitted geometry and motion.",
        ),
        next_operations=("relion-average", "relion-extract", "select"),
    )
