"""Replay fitted, explicitly reviewed spheres on a registered RELION display."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field, JsonValue

from . import particles as p
from . import (
    relion_movie,
    relion_star,
    selections,
    sta_assets,
    sta_files,
    sta_jobs,
    sta_movies,
    sta_native,
    sta_options,
    sta_preparation,
    storage,
)
from .capacity import MIB
from .geometry import Point, require
from .measured import Name, Positive, Record, Sha
from .recipes import AnalysisRequest, Recipe


class Sphere(Record):
    id: Name
    center_xyz: Point
    radius_px: Positive
    half: p.Half | None = None


class Decision(Record):
    display: Name
    sha256: Sha
    population: Name
    reason: Name
    spacing_A: Positive
    spheres: tuple[Sphere, ...] = Field(min_length=1)


class Sample(Record):
    format: Literal["wedge.spheres/1"] = "wedge.spheres/1"
    tree: sta_files.Tree
    particles: selections.Population
    annotation: Name
    source_table: Name
    optimisation_set: Name
    counts: dict[Name, int]
    radius_error_A: float
    normal_error: float
    next_operations: tuple[Name, ...] = ("select", "relion-extract")


class Shell(Record):
    sphere: Sphere
    center_A: Point
    radius_A: Positive
    count: int = Field(gt=0)


def geometry(
    decision: Decision, frame: p.Frame, pitch_A: float, shape: p.Triple
) -> list[Shell]:
    require(
        len({s.id for s in decision.spheres}) == len(decision.spheres),
        "duplicate sphere ID",
    )
    require(
        len({s.center_xyz for s in decision.spheres}) == len(decision.spheres),
        "coincident annotation centres",
    )
    require(
        len(set(frame.pitch_crs_A)) == 1 and frame.axes_crs == (1, 2, 3),
        "need an isotropic RELION tomogram frame",
    )
    # The pinned sphere program uses (size/2 - 1) at the original pitch.
    # Keep the actual native result in centred Angstroms.
    origin = (np.asarray(frame.grid_crs) / 2 - 1) * frame.pitch_crs_A[0]
    result = []
    for s in decision.spheres:
        require(
            all(0 <= x < n for x, n in zip(s.center_xyz, shape, strict=True)),
            "sphere centre outside the displayed tomogram",
        )
        radius = s.radius_px * pitch_A
        n = int(((radius / decision.spacing_A) ** 2 - 0.02657319) / 0.07726122)
        require(n > 1, "sphere too small for target spacing")
        result.append(
            Shell(
                sphere=s,
                center_A=p.point(np.asarray(s.center_xyz) * pitch_A - origin),
                radius_A=radius,
                count=n,
            )
        )
    return result


def check(
    rows: list[dict[str, str]],
    shells: list[Shell],
    frame: p.Frame,
    population: str,
    source: str,
    sha256: str,
) -> tuple[selections.Population, float, float]:
    require(len(rows) == sum(x.count for x in shells), "incomplete sphere sampling")
    largest = angle = 0.0
    counts: Counter[str] = Counter()
    out = []
    for i, row in enumerate(rows):
        relion_movie.check(
            row, TomoName=frame.series, AngleTiltPrior=90.0, AnglePsiPrior=0.0
        )
        point = np.asarray(
            [float(row["CenteredCoordinate" + a + "Angst"]) for a in "XYZ"]
        )
        pose = p.Pose(
            subtomogram_deg=p.point(
                np.array(
                    [float(row["TomoSubtomogram" + a]) for a in ("Rot", "Tilt", "Psi")]
                )
            ),
            angles_deg=p.point(
                np.array([float(row["Angle" + a]) for a in ("Rot", "Tilt", "Psi")])
            ),
        )
        normal = pose.matrix()[:, 2]
        candidates = []
        for shell in shells:
            offset = point - np.asarray(shell.center_A)
            error = abs(float(np.linalg.norm(offset)) - shell.radius_A)
            direction = float(np.linalg.norm(offset / shell.radius_A - normal))
            if error <= 0.001 and direction <= 5e-6:
                candidates.append((shell, error, direction))
        require(len(candidates) == 1, f"no unique radial pose at native row {i}")
        shell, error, direction = candidates[0]
        largest = max(largest, error)
        angle = max(angle, direction)
        sid = shell.sphere.id
        counts[sid] += 1
        identifier = p.identity(
            "sphere", sid, *(row["CenteredCoordinate" + a + "Angst"] for a in "XYZ")
        )
        native: dict[str, JsonValue] = dict(row)
        native["sphere"] = sid
        out.append(
            p.Observation(
                source=source,
                row=i,
                native_id=identifier,
                frame=frame.series,
                coordinates=p.point(point),
                units="centered-A",
                pose=pose,
                half=shell.sphere.half,
                native=native,
            )
        )
    require(
        dict(counts) == {x.sphere.id: x.count for x in shells}, "sphere count mismatch"
    )
    return (
        selections.Population(
            picks=p.Picks(
                population=population,
                source_sha256=sha256,
                frames={frame.series: frame},
                observations=tuple(out),
            )
        ),
        largest,
        angle,
    )


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    state = sta_movies.parent(root, c, req)
    spec = Decision.model_validate_json(storage.encode(req.settings))
    display = sta_assets.load(root, c.pins["series"], "volume", name=spec.display)
    require(
        display.file.sha256 == spec.sha256, "sphere decision and displayed map disagree"
    )
    frame = state.frame
    if frame is None:
        raise ValueError("missing tomogram frame")
    table, local = sta_preparation.references(state)
    source = state.tree.need(table)
    row = relion_star.read(source.locate(root, table, verify=True))["global"][0]
    relion_movie.check(
        row, TomoName=state.series, TomoReconstructedTomogramDenoised=spec.display
    )
    pitch = float(row["TomoTomogramBinning"]) * float(row["TomoTiltSeriesPixelSize"])
    require(
        math.isclose(display.grid().angpix, pitch, rel_tol=1e-5),
        "incompatible display binning",
    )
    shells = geometry(spec, frame, pitch, display.header.dimensions_xyz)
    path = "Fit/annotations/" + state.series + "_spheres.star"
    selected = "Fit/particles.star"
    opt = "Fit/optimisation_set.star"
    opts = sta_options.Options(
        tool="spheres",
        values={
            "annotations-directory": "Fit/annotations",
            "output-directory": "Fit",
            "tilt-series-star-file": table,
            "spacing-angstroms": spec.spacing_A,
        },
    )
    launch = sta_native.relion(sta_native.native_arguments(opts))
    count = sum(s.count for s in shells)

    def run(work: sta_files.Work) -> Sample:
        sta_preparation._base(work, state, {spec.display})
        rows: list[dict[str, str | float]] = [
            {
                "TomoName": frame.series,
                "CoordinateX": s.center_xyz[0],
                "CoordinateY": s.center_xyz[1],
                "CoordinateZ": s.center_xyz[2],
                "SphereRadius": s.radius_px,
            }
            for s in spec.spheres
        ]
        (work.path / path).parent.mkdir(parents=True)
        (work.path / path).write_bytes(relion_star.encode("spheres", rows))
        launch.run(work)
        links = relion_star.read(work.path / opt)["optimisation_set"][0]
        relion_movie.check(links, TomoParticlesFile=selected, TomoTomogramsFile=table)
        poses = relion_star.read(work.path / selected)["particles"]
        ref = work.collect(selected, "table")
        data, radial, normal = check(
            poses, shells, frame, spec.population, work.revision, ref.sha256
        )
        work.collect(path, "selection")
        work.collect(opt, "table")
        return Sample(
            tree=work.tree,
            particles=data,
            annotation=path,
            source_table=table,
            optimisation_set=opt,
            counts={s.sphere.id: s.count for s in shells},
            radius_error_A=radial,
            normal_error=normal,
        )

    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, [spec.display, table, local]),
            count=count,
            convention="native annotation XYZ in zero-based display pixels, centre (N/2 - 1) at tilt pitch",
            shells=[x.model_dump(mode="json") for x in shells],
            next=["select", "relion-extract"],
        ),
        [launch],
        run,
        retained=8 * MIB + count * 4096,
        memory=512 * MIB + count * 32768,
    )
