"""One native Warp template search and its explicit score and hand decisions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import mrcfile
import numpy as np
from pydantic import Field

from . import particles as p
from . import (
    relion_star,
    selections,
    sta_assets,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_native,
    sta_particles,
    sta_warp_tilt,
    storage,
)
from . import science as s
from . import sta_warp as w
from .capacity import MIB
from .geometry import require
from .measured import Name, Record, Size
from .recipes import AnalysisRequest, Recipe


class Match(Record):
    population: Name
    devices: sta_devices.Request
    diameter_A: Size
    symmetry: Name
    flip_x: bool
    subdivisions: int = Field(default=3, ge=1, le=4)
    whiten: bool = True
    peaks: Size = 2000


class Search(Record):
    format: Literal["wedge.warp-match/1"] = "wedge.warp-match/1"
    series: s.Identity
    template: s.Identity
    parameters: Match
    tree: sta_files.Tree
    table: Name
    particles: selections.Population
    top_mean: float
    count: Size
    score_range: tuple[float, float]


class Threshold(Record):
    minimum: float
    reason: Name


class Choice(Record):
    tree: sta_files.Tree
    particles: selections.Population
    table: Name
    selected_search: s.Identity
    top_means: dict[s.Identity, float]
    minimum: float
    flip_x: bool
    reason: Name


def table_rows(path: Path) -> list[dict[str, str]]:
    data = relion_star.read(path)
    require(len(data) == 1, "expected a single Warp pick table")
    return next(iter(data.values()))


def observations(
    rows: list[dict[str, str]],
    frame: p.Frame,
    population: str,
    revision: str,
    template: str,
    sha256: str,
) -> tuple[p.Picks, list[float]]:
    require(rows, "no Warp peaks found, inspect template and volume")
    found = []
    scores = []
    for i, row in enumerate(rows):
        require(
            row.get("MicrographName") == frame.series + ".tomostar",
            f"pick {i} belongs to another tilt series",
        )
        xyz = p.point(np.asarray([float(row["Coordinate" + k]) for k in "XYZ"]))
        pose = p.Pose(
            angles_deg=p.point(
                np.asarray([float(row["Angle" + k]) for k in ("Rot", "Tilt", "Psi")])
            )
        )
        value = float(row["AutopickFigureOfMerit"])
        found.append(
            p.Observation(
                source=revision,
                row=i,
                native_id=f"{frame.series}.tomostar/{i}",
                frame=frame.series,
                coordinates=xyz,
                units="warp-fraction",
                pose=pose,
                template=template,
                score=p.Score(
                    value=value,
                    definition="Warp normalized template correlation, rlnAutopickFigureOfMerit",
                ),
                native={k: v for k, v in row.items()},
            )
        )
        scores.append(value)
    return p.Picks(
        population=population,
        frames={frame.series: frame},
        observations=tuple(found),
        source_sha256=sha256,
    ), scores


def match(root: Path, c: Recipe, state: w.State, spec: Match) -> sta_jobs.Step:
    require(
        c.pins.keys() == {"series", "template"},
        "pin one Warp reconstruction and one registered template",
    )
    if not state.frame or not state.pitch_A or not state.map:
        raise ValueError("Warp matching requires a calibrated reconstruction")
    frame = state.frame
    pitch = state.pitch_A
    asset = sta_assets.load(root, c.pins["template"], "template")
    grid = asset.grid(spec.symmetry)
    require(
        len(set(grid.shape_xyz)) == 1
        and grid.angpix <= pitch
        and 2 * pitch < spec.diameter_A <= grid.shape_xyz[0] * grid.angpix,
        "use a cubic template at suitable sampling and a diameter within the template",
    )
    shape = sta_warp_tilt.dimensions(
        state.grid_xyz, state.acquisition.calibration.pitch_A, pitch
    )
    require(
        spec.diameter_A <= min(shape) * pitch, "template diameter exceeds the tomogram"
    )
    files = [*sta_warp_tilt.source(state, first_average=True), state.map]
    # The native command derives its output suffix from the template filename.
    template = "templates/reference.mrc"
    suffix = "reference_flipx" if spec.flip_x else "reference"
    base = f"tilt/matching/{state.series}_{pitch:.2f}Apx_{suffix}"
    table = base + ".star"
    volume_bytes = math.prod(shape) * 4
    launch = w.call(
        (
            "ts_template_match",
            "--settings",
            w.TILT,
            "--tomo_angpix",
            str(pitch),
            "--template_path",
            template,
            "--template_angpix",
            str(grid.angpix),
            "--template_diameter",
            str(spec.diameter_A),
            "--symmetry",
            spec.symmetry,
            "--subdivisions",
            str(spec.subdivisions),
            "--batch_angles",
            "1",
            "--npeaks",
            str(spec.peaks),
            *(["--template_flip"] if spec.flip_x else []),
            *(["--whiten"] if spec.whiten else []),
            "--device_list",
            "0",
            "--perdevice",
            "1",
            "--external_provisioner",
            "--task_dir",
            "tasks",
        ),
        spec.devices,
    )

    def run(work: sta_files.Work) -> Search:
        w.bind(work, state, files)
        work.bind(asset.tree, [asset.name], aliases={asset.name: template})
        launch.run(work)
        w.finish(work)
        if spec.flip_x:
            work.collect("tilt/template/reference_flipx.mrc", "template")
        for ext in ("_corr.mrc", "_angleid.mrc"):
            name = base + ext
            with mrcfile.mmap(work.path / name, mode="r") as image:
                require(
                    image.data.shape == shape[::-1]
                    and all(np.isfinite(z).all() for z in image.data),
                    f"invalid Warp match volume {name}",
                )
            work.collect(name, "volume")
        for path in sorted((work.path / "tilt").rglob("*.png")):
            work.collect(path.relative_to(work.path).as_posix(), "diagnostic")
        rows = table_rows(work.path / table)
        ref = work.collect(table, "selection")
        picks, scores = observations(
            rows, frame, spec.population, work.revision, asset.revision, ref.sha256
        )
        return Search(
            series=c.pins["series"],
            template=asset.revision,
            parameters=spec,
            tree=work.tree,
            table=table,
            particles=selections.Population(picks=picks),
            count=len(scores),
            top_mean=float(np.mean(sorted(scores)[-20:])),
            score_range=(min(scores), max(scores)),
        )

    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, files)
            + asset.tree.preview(root, [asset.name]),
            template=asset.revision,
            spacing_A=grid.angpix,
            flip_x=spec.flip_x,
            table=table,
            applied=list(state.history),
            next=["warp-threshold", "warp-extract"],
        ),
        [launch],
        run,
        retained=2 * volume_bytes + asset.file.size * int(spec.flip_x) + 128 * MIB,
        scratch=1024 * MIB,
        memory=1024 * MIB + 10 * volume_bytes + 4 * asset.file.size,
    )


def threshold(root: Path, c: Recipe, state: w.State, spec: Threshold) -> sta_jobs.Step:
    require(
        c.pins.keys() == {"series", "original", "flipped"},
        "pin the reconstruction and both geometric hands",
    )

    def get(label: str) -> Search:
        value = sta_jobs.inspect(root, c.pins[label]).result
        return Search.model_validate_json(storage.encode(value))

    a, b = get("original"), get("flipped")
    require(
        not a.parameters.flip_x
        and b.parameters.flip_x
        and a.parameters.model_copy(update={"flip_x": True}) == b.parameters
        and a.series == b.series == c.pins["series"]
        and a.template == b.template,
        "hand comparison needs matched searches on one template and reconstruction",
    )
    flip = b.top_mean > a.top_mean
    chosen = b if flip else a
    key = c.pins["flipped" if flip else "original"]
    parents = {key: sta_particles.load(root, key)}
    data = parents[key]
    wanted = []
    expected = []
    for uid, row in data.rows.items():
        item = data.sources[row.centre_from].observation
        if item.score and float(np.float32(item.score.value)) >= spec.minimum:
            wanted.append(uid)
            expected.append(item.native)
    require(wanted, "threshold would reject all candidates")
    edit = selections.Edit(
        reason=f"Warp score >= {spec.minimum}. {spec.reason}", ids=tuple(wanted)
    )
    decision = selections.decide(parents, edit)
    particles = selections.Population(selection=decision.selection)
    means = {c.pins["original"]: a.top_mean, c.pins["flipped"]: b.top_mean}
    suffix = Path(chosen.table).stem.removeprefix(state.series + "_")
    out = chosen.table.removesuffix(".star") + "_clean.star"
    files = sta_warp_tilt.source(state)
    launch = w.call(
        (
            "threshold_picks",
            "--settings",
            w.TILT,
            "--in_suffix",
            suffix,
            "--out_suffix",
            "clean",
            "--minimum",
            str(spec.minimum),
        )
    )

    def run(work: sta_files.Work) -> Choice:
        w.bind(work, state, files)
        work.bind(chosen.tree, [chosen.table], copies=[chosen.table])
        launch.run(work)
        require(
            table_rows(work.path / out) == expected,
            "Warp threshold changed particle coordinates, scores, poses or membership",
        )
        work.collect(out, "selection")
        return Choice(
            tree=work.tree,
            particles=particles,
            table=out,
            selected_search=key,
            top_means=means,
            minimum=spec.minimum,
            flip_x=flip,
            reason=spec.reason,
        )

    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, files)
            + chosen.tree.preview(root, [chosen.table]),
            top_means=means,
            selected=key,
            flip_x=flip,
            count=len(wanted),
            excluded=len(data.rows) - len(wanted),
            next=["warp-extract"],
        ),
        [launch],
        run,
        retained=4 * MIB + chosen.tree.need(chosen.table).size,
        scratch=32 * MIB,
        memory=512 * MIB,
    )


def prepare(
    root: Path, c: Recipe, req: AnalysisRequest, state: w.State
) -> sta_jobs.Step:
    data = storage.encode(req.settings)
    if req.operation == "warp-match":
        return match(root, c, state, Match.model_validate_json(data))
    if req.operation == "warp-threshold":
        return threshold(root, c, state, Threshold.model_validate_json(data))
    if req.operation == "warp-extract":
        from . import sta_warp_export

        return sta_warp_export.prepare(
            root, c, state, sta_warp_export.Export.model_validate_json(data)
        )
    raise ValueError(f"unknown Warp particle operation {req.operation}")
