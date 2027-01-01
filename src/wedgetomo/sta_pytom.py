"""PyTom Match Pick. Use its native voxel STAR to avoid implicit RELION binning."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Literal

import mrcfile
import numpy as np
from pydantic import Field

from . import particles as p
from . import (
    relion_star,
    selections,
    sta_activity,
    sta_assets,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_native,
    sta_recovered,
    storage,
)
from . import science as s
from .capacity import MIB
from .geometry import Point, require
from .measured import Name, Positive, Record, Size
from .recipes import AnalysisRequest, Recipe


class Match(Record):
    devices: sta_devices.Request
    population: Name
    tilt_range_deg: tuple[float, float] | None = None
    reconstruction: sta_recovered.Source | None = None
    diameter_A: Positive
    count: Size
    cutoff: float = Field(ge=0, lt=1)
    angular_step_deg: float = Field(default=60, gt=0, le=180)
    angles_zxz_rad: tuple[Point, ...] = ()


class Result(Record):
    format: Literal["wedge.pytom/1"] = "wedge.pytom/1"
    tree: sta_files.Tree
    particles: selections.Population
    job: Name
    template: s.Identity
    mask: s.Identity
    next_operations: tuple[Name, ...] = ("select", "relion-extract", "warp-extract")


HASHES = {
    "pytom_match_template.py": "4fbb75eb63ba1a472f4ed3730e68aea9541032e06a84addea0a2760bb67ede69",
    "pytom_extract_candidates.py": "49c880c9de0cabfff9cdde32f52d8b86627f0079ce8e26a8e19231a951584e1d",
}
LIBRARY = "8f45f4a62b68b3787468d9b8f641fedbbf39ba8d48b4c1d37be1573445d09fe8"
INTERPRETER = "e79aab950bb39bbaf542a945a0d866ea3989ba36ecfff18466b20dbe4e4067eb"


def call(
    program: str, args: tuple[str, ...], devices: sta_devices.Request | None = None
) -> sta_native.Call:
    home = Path(sta_native.variable("WEDGE_STA_PYTOM"))
    binary = home / "bin/python3.12"
    entry = home / "bin" / program
    package = home / "lib/python3.12/site-packages/pytom_tm"
    site = binary.resolve().parent.parent / "lib/python3.12/site-packages"
    manifest = "".join(
        f"{storage.digest(module)}  {module.name}\n"
        for module in sorted(package.glob("*.py"))
    )
    require(
        home.is_absolute()
        and storage.digest(binary.resolve()) == INTERPRETER
        and storage.digest(entry) == HASHES[program]
        and hashlib.sha256(manifest.encode()).hexdigest() == LIBRARY,
        "configure the qualified PyTom Match Pick 0.14.1 environment",
    )
    env = sta_native.environment()
    env.update(
        PYTHONPATH=str(site),
        LD_LIBRARY_PATH=os.pathsep.join(
            str(d) for d in sorted((site / "nvidia").glob("*/lib"))
        ),
        MPLBACKEND="Agg",
        CUPY_CACHE_IN_MEMORY="1",
    )
    route = None
    if devices:
        boards = sta_devices.inventory()
        binding = sta_devices.resolve(devices, boards if devices.layout else boards[:1])
        require(binding.devices == [0], "use one selected GPU for PyTom matching")
        env["CUDA_VISIBLE_DEVICES"] = binding.visible
        route = sta_activity.Route(
            binding, (sta_activity.target("python3.12", binary),)
        )
    return sta_native.Call(
        s.Command(program=program, arguments=args),
        [str(binary), str(entry), *args],
        env,
        (
            s.Build(name=program, version="0.14.1", sha256=HASHES[program]),
            s.Build(name="pytom_tm", version="0.14.1", sha256=LIBRARY),
            s.Build(name="pytom-python", version="3.12", sha256=INTERPRETER),
        ),
        route,
    )


def candidates(
    work: sta_files.Work, spec: Match, frame: p.Frame, template: str, count: int
) -> p.Picks:
    base = work.path / "PyTom"
    table = base / "target_particles.star"
    rows = relion_star.read(table)["particles"]
    require(
        0 < len(rows) <= spec.count,
        "no PyTom picks above this threshold or too many returned",
    )
    result = []
    with (
        mrcfile.mmap(base / "target_scores.mrc", mode="r") as scores,
        mrcfile.mmap(base / "target_angles.mrc", mode="r") as indices,
    ):
        for volume in (scores, indices):
            require(
                volume.data.shape == frame.grid_crs[::-1]
                and int(volume.header.mode) == 2
                and all(
                    math.isclose(
                        float(volume.voxel_size[k]), frame.pitch_crs_A[i], rel_tol=1e-5
                    )
                    for i, k in enumerate("xyz")
                ),
                "unexpected PyTom result grid",
            )
            for section in volume.data:
                require(np.isfinite(section).all(), "nonfinite PyTom output")
        for k, row in enumerate(rows):
            x, y, z = (int(row["Coordinate" + a]) for a in "XYZ")
            score = float(row["LCCmax"])
            require(
                row["MicrographName"] == "target"
                and math.isclose(
                    float(row["DetectorPixelSize"]), frame.pitch_crs_A[0], rel_tol=1e-5
                )
                and all(
                    0 <= a < n for a, n in zip((x, y, z), frame.grid_crs, strict=True)
                ),
                "unexpected PyTom source or location",
            )
            index = float(indices.data[z, y, x])
            require(
                index.is_integer()
                and 0 <= index < count
                and math.isclose(float(scores.data[z, y, x]), score, abs_tol=1e-6)
                and score >= spec.cutoff
                and math.isclose(float(row["CutOff"]), spec.cutoff, abs_tol=1e-6),
                "PyTom candidate differs from its native search",
            )
            result.append(
                p.Observation(
                    source=work.revision,
                    row=k,
                    native_id=f"target-{k + 1}",
                    frame=frame.series,
                    coordinates=(x, y, z),
                    units="voxel",
                    template=template,
                    score=p.Score(
                        value=score, definition="PyTom LCCmax", unit="dimensionless"
                    ),
                    pose=p.Pose(
                        angles_deg=(
                            float(row["AngleRot"]),
                            float(row["AngleTilt"]),
                            float(row["AnglePsi"]),
                        )
                    ),
                    native={**row, "PyTomAngleIndex": int(index)},
                )
            )
    return p.Picks(
        population=spec.population,
        frames={frame.series: frame},
        observations=tuple(result),
        source_sha256=storage.digest(table),
    )


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    from . import maps

    spec = Match.model_validate_json(storage.encode(req.settings))
    inputs: dict[str, sta_assets.Asset] = {}
    recovered = None
    if spec.reconstruction:
        require(
            c.pins.keys() == {"reconstruction", "mask", "template"}
            and spec.tilt_range_deg is None,
            "use reconstruction metadata without competing ranges or native volumes",
        )
        recovered = sta_recovered.pytom(
            root, c.pins["reconstruction"], req.series, spec.reconstruction
        )
        frame = recovered.frame
        v = maps.Grid(shape_xyz=frame.grid_crs, angpix=frame.pitch_crs_A[0])
        tilt = recovered.native.arguments
    else:
        require(
            c.pins.keys() == {"volume", "mask", "template"},
            "pin a tomogram, template and mask",
        )
        if spec.tilt_range_deg is None:
            raise ValueError("specify the tilt interval for the supplied volume")
        lo, hi = spec.tilt_range_deg
        require(
            -90 <= lo < 0 < hi <= 90,
            "expected negative and positive tilt limits in degrees",
        )
        volume = sta_assets.load(root, c.pins["volume"], "volume")
        require(
            volume.registration.frame == req.series,
            "registered tomogram series mismatch",
        )
        inputs["target.mrc"] = volume
        v = volume.grid()
        frame = p.Frame.relion(
            req.series,
            volume.revision,
            req.series,
            v.shape_xyz,
            v.angpix,
            evidence="Registered native right-handed XYZ volume, zero-based PyTom voxels centered at N/2",
        )
        tilt = ("--tilt-angles", str(lo), str(hi))
    template = sta_assets.load(root, c.pins["template"], "template")
    mask = sta_assets.load(root, c.pins["mask"])
    require(mask.registration.role in ("mask", "soft-mask"), "register a template mask")
    sta_assets.compatible(template, mask)
    t = template.grid()
    require(
        math.isclose(t.angpix, v.angpix, rel_tol=1e-6)
        and len(set(t.shape_xyz)) == 1
        and t.shape_xyz[0] < min(v.shape_xyz)
        and 2 * v.angpix <= spec.diameter_A <= t.angpix * t.shape_xyz[0],
        "register the centered matching volume and a smaller cubic template at the same sampling",
    )
    require(
        all(0 <= a[0] < 2 * math.pi for a in spec.angles_zxz_rad),
        "PyTom first Euler angle must be in [0, 2 pi)",
    )
    step = "rotations.txt" if spec.angles_zxz_rad else str(spec.angular_step_deg)
    match = call(
        "pytom_match_template.py",
        (
            "--tomogram",
            "target.mrc",
            "--template",
            "probe.mrc",
            "--mask",
            "mask.mrc",
            "--destination",
            "PyTom",
            "--angular-search",
            step,
            *tilt,
            "--voxel-size-angstrom",
            str(v.angpix),
            "--gpu-ids",
            "0",
        ),
        spec.devices,
    )
    job = "PyTom/target_job.json"
    extract = call(
        "pytom_extract_candidates.py",
        (
            "--job-file",
            job,
            "--number-of-particles",
            str(spec.count),
            "--particle-diameter",
            str(spec.diameter_A),
            "--cut-off",
            str(spec.cutoff),
        ),
    )
    inputs.update({"probe.mrc": template, "mask.mrc": mask})

    def run(work: sta_files.Work) -> Result:
        if recovered:
            recovered.bind(work)
        for alias, source in inputs.items():
            work.bind(source.tree, [source.name], aliases={source.name: alias})
        (work.path / "PyTom").mkdir()
        if spec.angles_zxz_rad:
            (work.path / step).write_text(
                "".join(" ".join(map(str, a)) + "\n" for a in spec.angles_zxz_rad)
            )
        match.run(work)
        data = json.loads((work.path / job).read_bytes())
        require(
            tuple(data["tomo_shape"]) == v.shape_xyz
            and data["tomo_id"] == "target"
            and data["n_rotations"] >= 1
            and (
                not spec.angles_zxz_rad
                or data["n_rotations"] == len(spec.angles_zxz_rad)
            ),
            "unexpected PyTom search shape or angular grid",
        )
        extract.run(work)
        obs = candidates(work, spec, frame, template.id, int(data["n_rotations"]))
        if recovered:
            for name in recovered.native.files:
                work.collect(name, "metadata")
        if spec.angles_zxz_rad:
            work.collect(step, "metadata")
        work.collect(job, "metadata")
        work.collect("PyTom/target_particles.star", "selection")
        for name in ("scores", "angles"):
            work.collect(f"PyTom/target_{name}.mrc", "diagnostic")
        return Result(
            tree=work.tree,
            particles=selections.Population(picks=obs),
            job=job,
            template=template.id,
            mask=mask.id,
        )

    size = math.prod(v.shape_xyz)
    return sta_native.step(
        dict(
            blocked=[
                issue
                for source in inputs.values()
                for issue in source.tree.preview(root, [source.name])
            ]
            + (recovered.tree.preview(root) if recovered else []),
            frame=frame.model_dump(mode="json"),
            search=step,
            tilt_inputs=list(tilt),
            projection_ledger=recovered.native.model_dump(mode="json")
            if recovered
            else None,
            requested=spec.count,
            next=["select", "relion-extract", "warp-extract"],
        ),
        [match, extract],
        run,
        retained=16 * MIB + size * 8 + spec.count * 2048,
        scratch=256 * MIB + size * (12 if recovered else 8),
        memory=1024 * MIB + size * 48,
    )
