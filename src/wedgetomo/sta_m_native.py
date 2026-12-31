"""Qualified single-board MTools, MCore and EstimateWeights calls."""

from __future__ import annotations

import json
import math
import re
import sys
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import Field, JsonValue, model_validator

from . import maps, sta_activity, sta_devices, sta_files, sta_native, sta_warp, storage
from . import science as s
from .geometry import require
from .measured import XY, Positive, Record, Size

Label = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]


class Named(Record):
    name: Label


class Species(Named):
    diameter_A: Size
    symmetry: str = Field(pattern=r"^(?:[CD][1-9][0-9]*|O)$")
    pitch_A: Positive
    lowpass_A: Positive
    devices: sta_devices.Request

    def grid(self) -> maps.Grid:
        side = int(np.rint(np.float32(self.diameter_A) / np.float32(self.pitch_A))) * 2
        require(
            side >= 8 and 2 * self.pitch_A <= self.lowpass_A <= self.diameter_A,
            "check the M diameter, sampling and starting resolution",
        )
        return maps.Grid(shape_xyz=(side, side, side), angpix=self.pitch_A)


class Refine(Record):
    devices: sta_devices.Request
    iterations: int = Field(default=3, ge=0)
    first_iteration_fraction: float = Field(default=1.0, gt=0, le=1)
    min_particles: Size = 1
    cpu_memory: bool = False
    weight_threshold: float = Field(default=0.05, gt=0, lt=1)
    image_warp: XY | None = None
    particles: bool = False
    magnification: bool = False
    stage_angles: bool = False
    ctf_batch: Size = 32
    ctf_min_resolution_A: Positive = 8.0
    defocus: bool = False
    exhaustive: bool = False
    cs: bool = False
    zernike3: bool = False

    @model_validator(mode="after")
    def valid(self) -> Self:
        require(
            not self.exhaustive or self.defocus,
            "defocus grid search requires CTF defocus fitting",
        )
        require(
            self.iterations
            or not any(
                [
                    self.image_warp,
                    self.particles,
                    self.magnification,
                    self.stage_angles,
                    self.fit_ctf,
                ]
            ),
            "iteration zero is a reconstruction check only",
        )
        require(
            int(np.float32(self.first_iteration_fraction) * 100) > 0,
            "MCore truncates the first resolution fraction to an integer percent",
        )
        return self

    @property
    def fit_ctf(self) -> bool:
        return self.cs or self.zernike3 or self.defocus

    def arguments(self, population: str) -> tuple[str, ...]:
        args = [
            "--population",
            population,
            "--iter",
            str(self.iterations),
            "--port",
            "-1",
            "--devicelist",
            "0",
            "--perdevice",
            "1",
            "--task_dir",
            "tasks",
            "--external_provisioner",
            "--ctf_batch",
            str(self.ctf_batch),
            "--ctf_minresolution",
            str(self.ctf_min_resolution_A),
            "--first_iteration_fraction",
            str(self.first_iteration_fraction),
            "--min_particles",
            str(self.min_particles),
            "--weight_threshold",
            str(self.weight_threshold),
        ]
        if self.image_warp:
            args.extend(
                ["--refine_imagewarp", f"{self.image_warp[0]}x{self.image_warp[1]}"]
            )
        for flag, enabled in [
            ("cpu_memory", self.cpu_memory),
            ("refine_particles", self.particles),
            ("refine_mag", self.magnification),
            ("refine_stageangles", self.stage_angles),
            ("ctf_defocus", self.defocus),
            ("ctf_defocusexhaustive", self.exhaustive),
            ("ctf_cs", self.cs),
            ("ctf_zernike3", self.zernike3),
        ]:
            if enabled:
                args.append("--" + flag)
        return tuple(args)

    def check(self, actual: storage.Record) -> None:
        expected = dict(
            NIterations=self.iterations,
            BatchSize=self.ctf_batch,
            MinParticlesPerItem=self.min_particles,
            InitialResolutionPercent=int(
                np.float32(self.first_iteration_fraction) * 100
            ),
            UseHostMemory=self.cpu_memory,
            DoImageWarp=bool(self.image_warp),
            DoVolumeWarp=False,
            DoAxisAngles=self.stage_angles,
            DoParticlePoses=self.particles,
            DoMagnification=self.magnification,
            DoDefocus=self.defocus,
            DoAstigmatismAngle=self.defocus,
            DoAstigmatismDelta=self.defocus,
            DoDefocusGridSearch=self.exhaustive,
            DoCs=self.cs,
            DoZernike13=self.zernike3,
            DoZernike5=False,
            DoZernike2=False,
            DoZernike4=False,
            DoDoming=False,
            DoTiltMovies=False,
            DoPhaseShift=False,
        )
        if self.image_warp:
            expected.update(
                ImageWarpWidth=self.image_warp[0], ImageWarpHeight=self.image_warp[1]
            )
        require(
            all(actual.get(k) == v for k, v in expected.items())
            and math.isclose(
                actual["BFactorWeightingThreshold"], self.weight_threshold, rel_tol=1e-6
            )
            and math.isclose(
                actual["MinimumCTFRefinementResolution"],
                self.ctf_min_resolution_A,
                rel_tol=1e-6,
            ),
            "effective MCore worker settings differ from the request",
        )


class Weights(Record):
    resolve: Literal["items", "frames"]
    min_resolution_A: Positive = 20.0
    devices: sta_devices.Request


class Trajectories(Record):
    samples: Literal[2]


def call(
    program: str, args: tuple[str, ...], device: sta_devices.Request | None = None
) -> sta_native.Call:
    path, build = sta_native.executable(program)
    cmd = s.Command(program=program, arguments=args)
    env = sta_warp.environment(path)
    argv = [str(path), *args]
    binaries = [build]
    if program == "MCore" or (
        program == "MTools" and args[0] in ("create_species", "resample_trajectories")
    ):
        # The dev41 TorchSharp binding needs 2.13 even with neural denoising off.
        # Identify the small bridge and avoid loading GB of CUDA code for preview.
        for filename, signature in [
            (
                "libLibTorchSharp.so",
                "4f3b5be9cea031181a2aaa287a2fd9ba457b477953caf1b2a6447d29b6118ea0",
            ),
            (
                "libtorch.so",
                "ddf540516972c60ec4a0b92da682c073995e9458f21a12678ba8e7765903c6b8",
            ),
        ]:
            file = path.parent.parent / "lib" / filename
            require(
                file.is_file() and sta_native.dependency_digest(file) == signature,
                f"check {filename} in WEDGE_STA_WARP, M requires libtorch 2.13.0 cuda129_mkl_h546cc0b_302",
            )
            binaries.append(
                s.Build(
                    name=filename,
                    version="Warp dev41 with libtorch 2.13.0 cuda129_mkl_h546cc0b_302",
                    sha256=signature,
                )
            )
    if not device:
        return sta_native.Call(cmd, argv, env, tuple(binaries))
    boards = sta_devices.inventory()
    binding = sta_devices.resolve(device, boards if device.layout else boards[:1])
    require(binding.devices == [0], "M uses one worker on one selected GPU")
    env["CUDA_VISIBLE_DEVICES"] = binding.visible
    target = sta_activity.target(program, path)
    if program == "MCore":
        worker, wr = sta_native.executable("WarpWorker2")
        target = sta_activity.target(wr.name, worker)
        binaries.append(wr)
        argv = [
            sys.executable,
            "-I",
            "-m",
            "wedgetomo.sta_warp_worker",
            str(path),
            str(worker),
            "3",
            *args,
        ]
    return sta_native.Call(
        cmd, argv, env, tuple(binaries), sta_activity.Route(binding, (target,))
    )


def receipt(
    work: sta_files.Work, species: str, series: str, spec: Refine
) -> dict[str, JsonValue]:
    """Read the instructions dispatched by MCore. Population XML defaults can be stale."""
    root = work.path
    summary = json.loads((root / "worker-complete.json").read_bytes())
    ids = [
        f"0000-preprocess-{species}",
        f"000000-refine-{series}",
        f"0000-postprocess-{species}",
    ]
    require(
        [t["id"] for t in summary["tasks"]] == ids, "unexpected MCore task identity"
    )
    names = [
        "worker-complete.json",
        "manager.log",
        *(item["log"] for item in summary["workers"]),
    ]
    for key in ids:
        names.extend(f"worker-logs/{key}.{ext}" for ext in ("json", "log"))
    task = json.loads((root / "worker-logs" / (ids[1] + ".json")).read_bytes())
    main = task["Main"][0]
    require(main["Name"] == "MPARefineAndSave", "MCore refinement task missing")
    settings: storage.Record = main["Content"][3]
    spec.check(settings)
    source = main["Content"][5]
    text = (root / "worker-logs" / (ids[1] + ".log")).read_text(errors="replace")
    require(
        f"Finished refining {series}.tomostar; saved progress" in text
        and "after backprojection" in text
        and "no usable signal" not in text,
        "MCore did not complete the requested particle refinement",
    )
    score = None
    if spec.iterations:
        match = re.search(r"Final score:\s*(\S+)", text)
        if not match or not math.isfinite(score := float(match[1])):
            raise ValueError("missing or nonfinite MCore score")
        for enabled, token in [
            (spec.defocus or spec.cs, "CTF parameters"),
            (spec.stage_angles, "stage orientation"),
            (spec.magnification, "magnification"),
            (spec.zernike3, "antisymmetrical aberrations"),
            (spec.particles, "particle poses"),
            (spec.image_warp is not None, "image & volume warping"),
            (spec.exhaustive, "defocus grid search"),
        ]:
            require(
                not enabled or token in text,
                f"MCore skipped {token}, check reference resolution and support",
            )
    work.ctx.append((root / "manager.log").read_bytes()[-3000:])
    for name in names:
        work.collect(f"Reports/{work.revision}/{name}", "diagnostic", path=root / name)
    return dict(
        worker_options=settings,
        source_version=source["Version"],
        source_guid=source["GUID"],
        score=score,
    )
