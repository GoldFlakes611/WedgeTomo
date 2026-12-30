"""RELION 5.1.1 C++ global AreTomo2 delegation. No implicit dose or CTF corrections."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import mrcfile
import numpy as np
from pydantic import Field, model_validator

from . import pixelio, relion_options, science
from . import relion_align as common
from .backend_settings import Settings
from .geometry import Point, require
from .measured import Angle, Asset, Name, Pair, Positive, Record, Sha

BASE = "out/external/S4/S4"
ALIGNED = BASE + "_aligned.mrc"
TABLE = "out/out/original_views.star"
TOMOGRAMS = "out/tomograms.star"
VOLUME = "out/tomograms/rec_S4.mrc"
FILES = (
    common.OUT,
    TABLE,
    BASE + ".aln",
    BASE + ".rawtlt",
    BASE + ".com",
    BASE + ".log",
    ALIGNED,
    "out/logfile.pdf",
)


def _domain(ledger: common.Ledger, thickness_nm: float) -> None:
    src = ledger.active
    n = len(src)
    require(
        n == len(ledger.exposures)
        and all(
            abs(v.prior_e_A2 - (v.acquisition - 1) * v.dose_e_A2) <= 1e-7 for v in src
        ),
        "AreTomo2 needs consecutive uniform exposures without omissions or prior-dose gaps",
    )
    require(
        ledger.xy == (512, 512)
        and 21 <= n <= 31
        and n % 2 == 1
        and 2 <= ledger.pitch_A <= 4
        and math.isclose(
            10 * thickness_nm / ledger.pitch_A, 64, abs_tol=1e-8, rel_tol=0
        ),
        "AreTomo2 needs an odd count of 21–31 views at 512², 2–4 Å and thickness equal to 64 unbinned pixels",
    )
    angles = [v.nominal_deg for v in src]
    require(
        ledger.axis_deg != 0
        and all(
            abs(x - round(x, 2)) < 1e-7
            for x in angles + [ledger.axis_deg, src[0].dose_e_A2]
        )
        and angles[n // 2] == 0
        and 40 <= angles[-1] <= 60
        and all(
            abs(a + b) < 1e-7 for a, b in zip(angles, reversed(angles), strict=True)
        ),
        "use a nonzero axis, symmetric series from ±40° to ±60° including zero, and angles and dose representable to 0.01",
    )


class FitRow(Record):
    """Unbinned offsets printed in ALN. SEC is a stack index, rank is chronological."""

    id: Name
    sec: science.Index0
    rank: science.Index0
    tilt_deg: Angle
    rotation_deg: science.Rotation
    shift_px: Pair


class Adjustment(Record):
    angle_deg: Angle
    change_px: Pair


class Quality(Record):
    axis_scores: tuple[float, ...] = Field(min_length=1)
    axis_search_deg: tuple[science.Rotation, ...] = Field(min_length=1)
    reported_max_score: float
    final_updates: tuple[Adjustment, ...]
    rotation_center_z_log: tuple[float, float, float]
    precision_note: Literal[
        "ALN reports tilt to 0.01°, axis to 0.0001° and shifts to 0.001 px. Scores and iterative updates do not measure absolute alignment accuracy."
    ] = "ALN reports tilt to 0.01°, axis to 0.0001° and shifts to 0.001 px. Scores and iterative updates do not measure absolute alignment accuracy."

    @model_validator(mode="after")
    def check(self) -> Self:
        require(
            len(self.axis_scores) == len(self.axis_search_deg)
            and abs(max(self.axis_scores) - self.reported_max_score) <= 1e-6,
            "RELION must report the maximum native tilt-axis score",
        )
        return self


class Model(Record):
    ledger: common.Ledger
    thickness_nm: Positive
    views: tuple[common.StarRow, ...]
    aln: tuple[FitRow, ...]
    pitch_in_stack_A: Positive
    pitch_argument_A: Literal[0] = 0
    voltage_argument_kV: Literal[0] = 0
    ctf_applied: Literal[False] = False
    dose_weighted: Literal[False] = False
    tilt_offset_correction: Literal[False] = False
    quality: Quality

    @model_validator(mode="after")
    def agreement(self) -> Self:
        src = self.ledger
        _domain(src, self.thickness_nm)
        active = src.active
        require(
            abs(self.pitch_in_stack_A - src.pitch_A) <= 1e-6
            and len(active) == len(self.aln) == len(self.views)
            and sorted(row.angle_deg for row in self.quality.final_updates)
            == [v.nominal_deg for v in active if v.nominal_deg != 0],
            "incomplete AreTomo2 coverage, pitch or refinement history",
        )
        for i, (v, r, a) in enumerate(zip(active, self.views, self.aln, strict=True)):
            require(
                a.id == r.id == v.id
                and a.sec == i
                and a.rank == v.acquisition - 1
                and (r.section, r.acquisition) == (v.section, v.acquisition),
                "AreTomo2 tilt section or dose rank changed",
            )
            require(
                r.x_deg == 0
                and abs(r.y_deg - a.tilt_deg) <= 1e-6
                and abs(r.z_deg - a.rotation_deg) <= 1e-6
                and abs(v.nominal_deg - a.tilt_deg) <= 1e-6
                and all(
                    abs(x * src.pitch_A - y) <= 1e-6
                    for x, y in zip(a.shift_px, r.shift_A, strict=True)
                ),
                "signed AreTomo2 angles or unbinned detector shifts disagree with STAR",
            )
        return self

    def detector_px(self, index: int, xyz_A: Point) -> Pair:
        """Positive tilt sends +Z toward +X. Rotate in plane, then add ALN shifts."""
        x, y, z = (q / self.ledger.pitch_A for q in xyz_A)
        a = self.aln[index]
        t, r = math.radians(a.tilt_deg), math.radians(a.rotation_deg)
        u = x * math.cos(t) + z * math.sin(t)
        w, h = self.ledger.xy
        return (
            (w - 1) / 2 + u * math.cos(r) - y * math.sin(r) + a.shift_px[0],
            (h - 1) / 2 + u * math.sin(r) + y * math.cos(r) + a.shift_px[1],
        )

    def star_px(self, index: int, xyz_A: Point) -> Pair:
        """Original RELION center floor(N/2), before origin reconciliation."""
        x, y = self.views[index]._reported_displacement(xyz_A)
        w, h = self.ledger.xy
        return w // 2 + x / self.ledger.pitch_A, h // 2 + y / self.ledger.pitch_A


class Result(Record):
    format: Literal["wedge.relion-aretomo2/1"] = "wedge.relion-aretomo2/1"
    operation: Literal["relion.aretomo2"] = "relion.aretomo2"
    view_ids: tuple[Name, ...]
    model: Model
    assets: tuple[Asset, ...]

    @model_validator(mode="after")
    def coverage(self) -> Self:
        require(
            self.view_ids == tuple(r.id for r in self.model.views)
            and tuple(x.path for x in self.assets) == FILES,
            "incomplete AreTomo2 output or view order",
        )
        return self


def _wbp_domain(ledger: common.Ledger) -> None:
    require(
        ledger.pitch_A == 4
        and [v.nominal_deg for v in ledger.active] == list(range(-60, 61, 4)),
        "AreTomo2 WBP needs 31 views, 4 Å and −60° to +60° at 4° intervals",
    )


class Auxiliary(Record):
    """Preserve diagnostics and their placeholder headers without assigning calibration."""

    plane: Literal["XY", "XZ"]
    header_pitch_A: tuple[float, float, float]
    agrees_with_volume_sum: bool
    use_as_calibration: Literal[False] = False


class Density(Record):
    pixel_sha256: Sha
    minimum: float
    maximum: float
    mean: float
    standard_deviation: Positive
    shape_xyz: tuple[Literal[256], Literal[256], Literal[64]] = (256, 256, 64)
    pitch_A: Literal[8] = 8
    binning: Literal[2] = 2
    unbinned_depth_px: Literal[128] = 128
    header_origin_A: tuple[Literal[0], Literal[0], Literal[0]] = (0, 0, 0)
    centered_origin_A: tuple[Literal[-1020], Literal[-1020], Literal[-252]] = (
        -1020,
        -1020,
        -252,
    )
    diagnostics: tuple[Auxiliary, ...]

    @model_validator(mode="after")
    def valid(self) -> Self:
        planes = [p.plane for p in self.diagnostics]
        require(
            self.minimum < self.mean < self.maximum and planes == sorted(set(planes)),
            "invalid AreTomo2 volume range or projection list",
        )
        return self


def _wbp_paths(volume: Density) -> tuple[str, ...]:
    return (
        TOMOGRAMS,
        *FILES[1:6],
        VOLUME,
        FILES[-1],
        *(BASE + "_aligned_proj" + d.plane + ".mrc" for d in volume.diagnostics),
    )


class WbpResult(Record):
    format: Literal["wedge.relion-aretomo2-wbp/1"] = "wedge.relion-aretomo2-wbp/1"
    operation: Literal["relion.aretomo2-wbp"] = "relion.aretomo2-wbp"
    view_ids: tuple[Name, ...]
    model: Model
    volume: Density
    assets: tuple[Asset, ...]

    @model_validator(mode="after")
    def coverage(self) -> Self:
        _wbp_domain(self.model.ledger)
        require(
            self.view_ids == tuple(r.id for r in self.model.views)
            and tuple(a.path for a in self.assets) == _wbp_paths(self.volume),
            "incomplete AreTomo2 WBP results",
        )
        return self


def _volume(root: Path) -> Density:
    with mrcfile.mmap(root / VOLUME, mode="r") as f:
        h = f.header
        data = f.data
        require(
            int(h.mode) == 2
            and data.shape == (64, 256, 256)
            and (h.mapc, h.mapr, h.maps) == (1, 2, 3)
            and all(
                abs(float(f.voxel_size[k]) - 8) <= 1e-6 and float(h.origin[k]) == 0
                for k in "xyz"
            )
            and np.isfinite(data).all(),
            "wrong WBP dimensions, sampling, origin or density",
        )
        diagnostics = []
        # CProcessThread.cpp saves XZY projections *before* flipping to XYZ.
        # The sidecars have their own headers. Never adopt their pitch for the map.
        for axis in ("XY", "XZ"):
            path = root / (BASE + "_aligned_proj" + axis + ".mrc")
            if not path.is_file():
                continue
            planes = data[::-1] if axis == "XY" else data[::-1].transpose(1, 0, 2)
            projected = np.zeros(planes.shape[1:], dtype=np.float32)
            for plane in planes:
                projected += plane
            with mrcfile.mmap(path, mode="r") as note:
                diagnostics.append(
                    Auxiliary(
                        plane=axis,
                        header_pitch_A=(
                            float(note.voxel_size.x),
                            float(note.voxel_size.y),
                            float(note.voxel_size.z),
                        ),
                        agrees_with_volume_sum=bool(
                            np.array_equal(projected, note.data)
                        ),
                    )
                )
        return Density(
            pixel_sha256=hashlib.sha256(data).hexdigest(),
            minimum=float(data.min()),
            maximum=float(data.max()),
            mean=float(data.mean(dtype=np.float64)),
            standard_deviation=float(data.std(dtype=np.float64)),
            diagnostics=tuple(diagnostics),
        )


def _trace(root: Path, ledger: common.Ledger, wbp: bool) -> None:
    calls = json.loads((root / "trace.json").read_bytes())
    require(
        isinstance(calls, list)
        and len(calls) == 2
        and all(isinstance(x, dict) and x.get("exit") == 0 for x in calls)
        and [c.get("program") for c in calls] == ["AreTomo2", "gs"],
        "missing or failed AreTomo2 or report generator",
    )
    args = calls[0].get("arguments")
    extra = (
        ["-FlipVol", "1", "-volZ", "128", "-OutBin", "2", "-Wbp", "1"]
        if wbp
        else ["-volZ", "0"]
    )
    require(
        isinstance(args, list)
        and len(args) == 16 + len(extra)
        and all(isinstance(s, str) for s in args)
        and args[:6]
        == ["-InMrc", BASE + ".mrc", "-OutMrc", ALIGNED, "-AngFile", BASE + ".rawtlt"]
        and args[6:10:2] == ["-ImgDose", "-AlignZ"]
        and args[10:-6] == extra
        and args[-6::2] == ["-TiltAxis", "-TiltCor", "-Gpu"]
        and [float(x) for x in args[7:10:2] + args[-5::2]]
        == [ledger.active[0].dose_e_A2, 64, ledger.axis_deg, -1, 0],
        "unexpected effective AreTomo2 command",
    )
    require(
        (root / (BASE + ".com")).read_text().split()
        == ["AreTomo2", *args, ">", BASE + ".log", "2>&1"],
        "recorded AreTomo2 child command differs from the manager",
    )


def _stacks(root: Path, ledger: common.Ledger, wbp: bool) -> float:
    active = ledger.active
    for name in (BASE + ".mrc",) if wbp else (BASE + ".mrc", ALIGNED):
        with mrcfile.mmap(root / name, mode="r") as f:
            require(
                int(f.header.mode) == 2
                and f.data.shape == (len(active), *reversed(ledger.xy))
                and all(
                    abs(float(f.voxel_size[k]) - ledger.pitch_A) <= 1e-6 for k in "xyz"
                ),
                "wrong AreTomo2 stack size, mode or pitch",
            )
            for v, plane in zip(active, f.data, strict=True):
                if name == ALIGNED:
                    require(
                        np.isfinite(plane).all() and plane.min() < plane.max(),
                        "empty or non-finite aligned image",
                    )
                else:
                    require(
                        pixelio.plane_sha256(plane) == v.plane_sha256,
                        "AreTomo2 input identity or order changed",
                    )
            pitch = float(f.voxel_size.x)
    return pitch


def _alignment(root: Path, ledger: common.Ledger) -> tuple[FitRow, ...]:
    active = ledger.active
    original = (root / (BASE + ".rawtlt")).read_text().splitlines()
    lines = [
        line.split()
        for line in (root / (BASE + ".aln")).read_text().splitlines()
        if line.strip()
    ]
    w, h = ledger.xy
    require(
        len(lines) == 4 + len(active)
        and len(original) == len(active)
        and lines[0][:3] == ["#", "AreTomo", "Alignment"]
        and lines[1] == ["#", "RawSize", "=", str(w), str(h), str(len(active))]
        and lines[2] == ["#", "NumPatches", "=", "0"]
        and lines[3] == "# SEC ROT GMAG TX TY SMEAN SFIT SCALE BASE TILT".split(),
        "missing ALN section, local transform or dark-frame exclusion",
    )
    rows = []
    for i, (v, org, aln) in enumerate(zip(active, original, lines[4:], strict=True)):
        src = org.split()
        require(
            len(src) == 2
            and abs(float(src[0]) - v.nominal_deg) <= 1e-6
            and int(src[1]) == v.acquisition - 1,
            "AreTomo2 tilt input differs from original acquisition rank",
        )
        require(
            len(aln) == 10
            and int(aln[0]) == i
            and float(aln[2]) == 1
            and list(map(float, aln[5:9])) == [1, 1, 1, 0],
            "unsupported AreTomo2 scale, field or section",
        )
        rows.append(
            FitRow(
                id=v.id,
                sec=i,
                rank=int(src[1]),
                tilt_deg=float(aln[9]),
                rotation_deg=float(aln[1]),
                shift_px=(float(aln[3]), float(aln[4])),
            )
        )
    return tuple(rows)


def _quality(
    log: str, ledger: common.Ledger, maximum: float, wbp: bool = False
) -> Quality:
    settings = {
        "AlignZ": (64,),
        "VolZ": (128 if wbp else 0,),
        "OutBin": (2 if wbp else 1,),
        "TiltAxis": (ledger.axis_deg, 1),
        "Gpu": (0,),
        "TiltCor": (-1, 0),
        "PixSize": (0,),
        "ImgDose": (ledger.active[0].dose_e_A2,),
        "Kv": (0,),
        "Cs": (0,),
        "FlipVol": (int(wbp),),
        "FlipInt": (0,),
        "Wbp": (int(wbp),),
        "Patch": (0, 0),
        "Align": (1,),
        "OutImod": (0,),
        "DarkTol": (0.7,),
        "IntpCor": (1,),
    }
    for name, expected in settings.items():
        lines = re.findall(rf"(?m)^-{name}\s+(.+)$", log)
        require(
            len(lines) == 1 and tuple(map(float, lines[0].split())) == expected,
            f"AreTomo2 disagrees on {name}",
        )
    pitch = re.findall(r"(?m)^Pixel size:\s+(\S+)", log)
    require(
        len(pitch) == 1
        and abs(float(pitch[0]) - ledger.pitch_A) <= 1e-6
        and "Skip CTF estimation" in log
        and "Start Fourier cropping" in log
        and "Remove dark images: done." in log
        and (not wbp or ("WBP Recon:" in log and "flip volume completed." in log))
        and f"Saving {ALIGNED}" in log
        and "Process thread exits." in log,
        "incomplete AreTomo2 processing or calibration",
    )
    scores = re.findall(r"(?m)^Best tilt axis:\s+\d+, Score:\s+(\S+)", log)
    axes = re.findall(r"(?m)^New tilt axis:\s+(\S+)", log)
    z = re.findall(r"(?m)^Rot center Z:\s+(.*)$", log)
    _, marker, block = log.rpartition("# tilt angle   x shift   y shift\n")
    require(marker and z, "missing AreTomo2 projection updates")
    final = []
    for row in block.splitlines():
        if not row.strip():
            break
        t, x, y = map(float, row.split())
        final.append(Adjustment(angle_deg=t, change_px=(x, y)))
    za, zb, zc = map(float, z[-1].split())
    return Quality(
        axis_scores=tuple(map(float, scores)),
        axis_search_deg=tuple(map(float, axes)),
        reported_max_score=maximum,
        rotation_center_z_log=(za, zb, zc),
        final_updates=tuple(final),
    )


@dataclass(frozen=True)
class Plan:
    command: science.Command
    inputs: dict[str, str]
    sources: dict[str, science.Resource]
    controls: dict[str, bytes]
    ledger: common.Ledger
    thickness_nm: float
    wbp: bool

    def read(self, directory: Path, log: str) -> Result | WbpResult:
        # The manager prints aligned_tilt_series.star even for a WBP job.
        # Verify the actual table chosen by align_tiltseries_runner.cpp:1051.
        require(
            (self.wbp or f"Written out: {common.OUT}" in log)
            and "Written out: out/logfile.pdf" in log,
            "RELION did not report both alignment and summary outputs",
        )
        _trace(directory, self.ledger, self.wbp)
        rows = _alignment(directory, self.ledger)
        (header,) = common._table(
            directory / (TOMOGRAMS if self.wbp else common.OUT), "global", 1
        )
        expected = self.ledger.header(TABLE)
        expected["TomoZRot"] = rows[0].rotation_deg
        if self.wbp:
            expected.update(
                TomoTomogramBinning=2,
                TomoReconstructedTomogram=VOLUME,
                TomoSizeX=512,
                TomoSizeY=512,
                TomoSizeZ=128,
            )
        require(
            header.keys() == expected.keys() | {"AreTomoTiltAxisScore"},
            "unexpected AreTomo2 header labels",
        )
        common._verify(header, expected)
        quality = _quality(
            (directory / (BASE + ".log")).read_text(),
            self.ledger,
            float(header["AreTomoTiltAxisScore"]),
            self.wbp,
        )
        views = common.star_rows(directory, TABLE, self.ledger)
        model = Model(
            ledger=self.ledger,
            views=views,
            aln=rows,
            quality=quality,
            thickness_nm=self.thickness_nm,
            pitch_in_stack_A=_stacks(directory, self.ledger, self.wbp),
        )
        if self.wbp:
            volume = _volume(directory)
            return WbpResult(
                view_ids=tuple(v.id for v in views),
                model=model,
                volume=volume,
                assets=common._assets(directory, _wbp_paths(volume)),
            )
        return Result(
            view_ids=tuple(v.id for v in views),
            model=model,
            assets=common._assets(directory, FILES),
        )


def plan(
    ledger: common.Ledger,
    options: common.Options,
    sources: dict[str, science.Resource],
    controls: dict[str, bytes],
    *,
    wbp: bool,
) -> Plan:
    thickness = options.thickness_nm
    if thickness is None or any(
        v is not None
        for v in (
            options.patch_size_nm,
            options.patch_overlap_percent,
            options.fiducial_diameter_nm,
            options.fiducial_template,
        )
    ):
        raise ValueError("AreTomo2 requires thickness_nm and no IMOD settings")
    _domain(ledger, thickness)
    if wbp:
        _wbp_domain(ledger)
    cmd = relion_options.compile(
        Settings(
            format="wedge.native-settings/1",
            package="RELION",
            build="5.1.1 e7823d2",
            tool=relion_options.ALIGN,
            parameters={
                "i": "alignment.star",
                "o": "out/",
                "aretomo2": True,
                "tomogram_thickness": thickness,
                "gpu": "0",
                **(
                    {
                        "aretomo_reconstruct": True,
                        "aretomo_VolZ": 128,
                        "aretomo_OutBin": 2,
                    }
                    if wbp
                    else {}
                ),
            },
        )
    )
    return Plan(
        science.Command(program=cmd.program, arguments=cmd.argv),
        {f.role: f.sha256 for f in sources.values()},
        sources,
        controls,
        ledger,
        thickness,
        wbp,
    )
