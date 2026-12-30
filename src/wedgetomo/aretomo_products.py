"""Check one AreTomo3 result in its native coordinate system and preserve diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

import mrcfile
import numpy as np
from pydantic import model_validator

from . import (
    aretomo_fit,
    aretomo_optics,
    cuda_events,
    gpu_record,
    native_profiles,
    storage,
)
from .aretomo_jobs import CORRECTION_NOTE
from .geometry import require
from .measured import Name, Positive, Record, Sha, Size

if TYPE_CHECKING:
    from . import aretomo_jobs, science
    from .execution import Execution

AT = native_profiles
WBP = "_Z13mGBackProjWbpPfS_PbS_"
MATCH = "_Z9mGForProjPfiffS_"
BACK = "_Z10mGBackProjPfS_fiiS_"
SART = "_Z10mGDiffProjPfS_S_ii"
CTF = "_Z10mGEmbedCtfPfiffffS_"
FILTER = "_Z14mGWeinerFilterfffffP6float2i"
RAW = "_Z7mGDoRawItEvPT_PfS2_S2_ii"
SHIFT = "_Z12mGShiftFrameP6float2ffbS0_i"


class Volume(Record):
    path: Name
    branch: Literal["full", "ODD", "EVN"]
    algorithm: Literal["WBP", "SART"]
    shape_xyz: tuple[Size, Size, Size]
    pitch_A: Positive
    first_voxel_A: tuple[float, float, float]
    axes: Literal["XYZ, FlipVol 1"] = "XYZ, FlipVol 1"
    minimum: float
    maximum: float
    corrected: bool
    sha256: Sha

    @model_validator(mode="after")
    def nonempty(self) -> Self:
        require(self.minimum < self.maximum, "constant native volume")
        return self


class Report(Record):
    format: Literal["wedge.aretomo-result/1"] = "wedge.aretomo-result/1"
    cmd: Literal[0, 1, 2]
    staged: dict[Name, Sha]
    geometry: aretomo_fit.Report
    optics: aretomo_optics.Report
    volumes: tuple[Volume, ...]
    detector_rows_reversed_in_staging: bool
    log_paths_hex: dict[Name, Name]
    gpu: gpu_record.Summary
    session: Name
    timings_s: dict[Name, tuple[float, ...]]
    iterations: Size | None
    projections_per_update: Size | None
    correction_lowpass: Literal[15] | None
    correction_note: Name | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        g = self.geometry
        m = g.model
        o = self.optics.model
        require(
            self.cmd == g.cmd
            and (self.cmd == 0) == self.detector_rows_reversed_in_staging
            and self.optics.mode == ("reuse-input" if self.cmd == 2 else "estimated")
            and bool(self.optics.motion) == (self.cmd == 0)
            and o.retained == m.secs
            and o.angles == tuple(v.angle_deg for v in m.inputs.sections)
            and o.pitch_A == m.inputs.pitch_A
            and o.table is not None,
            "inconsistent native geometry, motion or CTF model",
        )
        require(
            tuple(v.branch for v in self.volumes)
            in (("full",), ("full", "ODD", "EVN")),
            "incomplete native volume partners",
        )
        main = self.volumes[0]
        require(
            main.corrected == bool(self.optics.correction)
            and main.corrected == (self.correction_lowpass is not None)
            and self.correction_note == (CORRECTION_NOTE if main.corrected else None)
            and (main.algorithm == "SART")
            == (self.iterations is not None)
            == (self.projections_per_update is not None)
            and g.selection_secs == m.secs
            and all(
                (x.pitch_A, x.shape_xyz, x.algorithm, x.corrected, x.first_voxel_A)
                == (
                    main.pitch_A,
                    main.shape_xyz,
                    main.algorithm,
                    main.corrected,
                    main.first_voxel_A,
                )
                for x in self.volumes
            ),
            "inconsistent native reconstruction or optical treatment",
        )
        return self

    @property
    def operation(self) -> str:
        return (AT.AT_MOVIES, AT.AT_FIT, AT.AT_RECONSTRUCT)[self.cmd]


def required(stem: str, cmd: int, split: bool, export: int) -> tuple[str, ...]:
    """Mandatory products known before launch. Log prefixes are dynamic."""
    items = [
        "AreTomo3_Session.json",
        "TiltSeries_TimeStamp.csv",
        f"{stem}_Vol.mrc",
    ]
    if split:
        items.extend([stem + "_ODD_Vol.mrc", stem + "_EVN_Vol.mrc"])
    if cmd == 0:
        items.extend(
            stem + suffix for suffix in (".mrc", "_ODD.mrc", "_EVN.mrc", "_TLT.txt")
        )
    if cmd in (0, 1):
        items.append("TiltSeries_Metrics.csv")
        items.extend(
            stem + suffix
            for suffix in (".aln", "_CTF.txt", "_CTF_Imod.txt", "_CTF.mrc")
        )
        if export:
            items.extend(
                f"{stem}_Imod/{stem}_st.{ext}" for ext in ("xf", "tlt", "xtilt")
            )
            prefix = stem if export == 1 else stem + "_st"
            items.extend(
                f"{stem}_Imod/{name}"
                for name in (prefix + "_order_list.csv", "tilt.com", "newst.com")
            )
            if export != 1:
                items.append(f"{stem}_Imod/{stem}_st.mrc")
    return tuple("out/" + p for p in items)


def inventory(stem: str) -> set[str]:
    all_files = set(required(stem, 0, True, 3)) | set(required(stem, 1, False, 1))
    all_files.update(
        {
            f"out/{stem}_Imod/{stem}_ctf.txt",
            f"tmp/{stem}_Thick.mrc",
            f"tmp/{stem}_Thick_CC.csv",
            "out/MdocDone.txt",
        }
    )
    return all_files


def device(activity: storage.Record, profile: str, count: int) -> None:
    """Check attributable kernels separately for fitting, motion and saved reuse."""
    s = activity["symbols"]
    require(
        11 <= count <= 61
        and activity["final_flush"] is True
        and (s.get(WBP, 0) >= 256 or s.get(SART, 0) >= 256),
        "missing native GPU reconstruction",
    )
    if profile == AT.AT_RECONSTRUCT:
        require(
            not s.get(CTF) and not s.get(MATCH) and not s.get(BACK) and not s.get(RAW),
            "unexpected native refitting during reuse",
        )
    else:
        require(
            s.get(CTF, 0) >= count and s.get(MATCH, 0) > 0 and s.get(BACK, 0) > 0,
            "missing native CTF estimation or alignment",
        )
    if profile == AT.AT_MOVIES:
        require(
            s.get(RAW, 0) >= 3 * count and s.get(SHIFT, 0) >= 3 * count,
            "missing native TIFF calibration or motion correction",
        )
    else:
        require(not s.get(RAW), "unexpected motion processing of supplied stacks")


def _times(folder: Path, cfg: aretomo_jobs.Plan) -> dict[str, tuple[float, ...]]:
    values: dict[str, list[float]] = {}
    lines = (folder / "out/TiltSeries_TimeStamp.csv").read_text("ascii").splitlines()
    require(
        lines and lines[0] == "Tilt_Series,GPU,Operation,Time(s)",
        "missing native process timing",
    )
    for line in lines[1:]:
        stem, gpu, key, raw = map(str.strip, line.split(","))
        value = float(raw)
        require(
            stem == cfg.stem and gpu == "0" and 0 <= value < math.inf,
            "wrong series, device or time in native log",
        )
        values.setdefault(key, []).append(value)
    require(
        "ProcessExit" in values and "ProcessStart" in values,
        "incomplete AreTomo3 process",
    )
    for stage, active in (
        ("ProcessMovies", cfg.cmd == 0),
        ("TomoAlignCoarse", cfg.cmd != 2),
        ("CTFestInit", cfg.cmd != 2),
        ("CTFestRefine", cfg.cmd != 2),
        ("CorrectCTF", cfg.options.correct_ctf),
        ("TomoRecon", True),
    ):
        start, end = (values.get(stage + k, []) for k in (":Start", ":End"))
        require(
            len(start) == len(end) == int(active)
            and (not active or start[0] <= end[0]),
            "unexpected AreTomo3 processing stage " + stage,
        )
    return {name: tuple(times) for name, times in values.items()}


def _session(d: Path, cfg: aretomo_jobs.Plan) -> Literal[15] | None:
    data = json.loads((d / "out/AreTomo3_Session.json").read_bytes())
    require(
        data["software"]["name"] == "AreTomo3"
        and data["software"]["version"].startswith("version 2.2.2,"),
        "unexpected native build",
    )
    p = cfg.options
    values = data["parameters"]
    require(
        values["Cmd"] == cfg.cmd
        and values["Gpu"] == [0]
        and values["Serial"] == 0
        and values["Resume"] == 0
        and values["kV"] == cfg.voltage
        and abs(values["Cs"] - cfg.cs_mm) < 1e-5
        and abs(values["AmpContrast"] - cfg.amplitude) < 1e-6
        and abs(values["PixSize"] - cfg.geometry.pitch_A) < 1e-5
        and values["SplitSum"] == int(p.split_volumes)
        and values["Wbp"] == int(p.algorithm == "WBP")
        and values["AtBin"] == [p.binning, 0, 0]
        and values["VolZ"] == p.thickness_px
        and values["FlipVol"] == 1
        and values["CorrCTF"] == [int(p.correct_ctf), 15]
        and values["TiltAxis"][1] == -1
        and abs(values["TiltAxis"][0] - cfg.geometry.axis_deg) < 1e-5
        and values["TiltCor"] == [0, 0],
        "AreTomo3 session does not match the requested calibration or reconstruction",
    )
    if cfg.cmd == 0:
        from .aretomo_jobs import Movies

        assert isinstance(p, Movies)
        require(
            Path(data["input"]["Gain"]).name == "gain.mrc"
            and values["McPatch"] == [0, 0]
            and values["McIter"] == p.motion_iterations
            and abs(values["McTol"] - p.motion_tolerance_px) <= 5.1e-7
            and values["McBin"] == 1
            and values["FmInt"] == 1
            and values["Group"] == [1, 3]
            and values["FmRef"] == p.frame_reference
            and values["RotGain"] == values["FlipGain"] == values["InvGain"] == 0,
            "unexpected native gain or movie processing settings",
        )
    if p.algorithm == "SART":
        require(
            values["Sart"] == (p.iterations or 20),
            "unexpected SART iteration count",
        )
    if cfg.cmd != 2:
        from .aretomo_jobs import Fit

        assert isinstance(p, Fit)
        require(
            values["AtPatch"] == p.patches
            and values["AlignZ"] == p.align_depth_px
            and values["OutImod"] == p.export_imod
            and abs(values["DarkTol"] - p.dark_tolerance) < 1e-6,
            "AreTomo3 session differs from requested fit",
        )
    return 15 if p.correct_ctf else None


def _volumes(
    ctx: Execution, cfg: aretomo_jobs.Plan, geometry: aretomo_fit.Report, text: str
) -> tuple[Volume, ...]:
    p = cfg.options
    width = 512 // p.binning
    depth = p.depth_px
    pitch = cfg.geometry.pitch_A * p.binning
    shape = (width, width, depth)
    origin = tuple(
        -(a * cfg.geometry.pitch_A + (n - 1) * pitch / 2)
        for n, a in zip(shape, geometry.model.gauge_px, strict=True)
    )
    branches: list[Literal["full", "ODD", "EVN"]] = ["full"]
    if p.algorithm == "SART":
        line = [r.split()[1:] for r in text.splitlines() if r.split()[:1] == ["-Sart"]]
        require(
            line == [[str(p.iterations or 20), str(p.projections_per_update or 5)]],
            "unexpected SART iterations or projections per update",
        )
    if p.split_volumes:
        branches.extend(["ODD", "EVN"])
    # The engine reconstructs every loaded partner even if SplitSum
    # suppresses writing both half volumes.
    require(
        text.count(f"start {p.algorithm} reconstruction...") == 3
        and text.count("Flip volume completed.") == 3,
        "incomplete native volume processing",
    )
    result = []
    for branch in branches:
        name = (
            "out/" + cfg.stem + ("_" + branch if branch != "full" else "") + "_Vol.mrc"
        )
        with mrcfile.mmap(ctx.directory / name) as mrc:
            require(
                mrc.header.mode == 2
                and mrc.data.shape == shape[::-1]
                and all(abs(float(v) - pitch) <= 1e-4 for v in mrc.voxel_size.tolist()),
                "wrong native volume axes, dimensions or voxel pitch",
            )
            lo, hi = math.inf, -math.inf
            for z, row in enumerate(mrc.data):
                if z % 16 == 0:
                    ctx.check()
                require(np.isfinite(row).all(), "nonfinite native volume")
                lo, hi = min(lo, float(row.min())), max(hi, float(row.max()))
        result.append(
            Volume(
                path=name,
                branch=branch,
                algorithm=p.algorithm,
                shape_xyz=shape,
                pitch_A=pitch,
                first_voxel_A=(origin[0], origin[1], origin[2]),
                minimum=lo,
                maximum=hi,
                corrected=p.correct_ctf,
                sha256=ctx.receipts[name][-1],
            )
        )
    return tuple(result)


def extras(ctx: Execution, cfg: aretomo_jobs.Plan, names: set[str]) -> dict[str, str]:
    """Give non-UTF-8 native filenames reversible names in the portable ZIP."""
    logs: dict[str, str] = {}
    known = inventory(cfg.stem)
    for kind in ("out", "tmp"):
        for path in sorted((ctx.directory / kind).rglob("*")):
            if path.is_dir():
                continue
            key = path.relative_to(ctx.directory).as_posix()
            if key in names:
                continue
            if path.parent.name.endswith("_Log"):
                portable = log_key(key)
                require(portable not in logs, "ambiguous native log")
                logs[portable] = os.fsencode(key).hex()
            else:
                require(key in known, "unexpected native product " + repr(key))
            ctx.receipts[key] = ctx.seal(key)
            names.add(key)
    return logs


def log_key(name: str) -> str:
    p = Path(name)
    if not p.parent.name.endswith("_Log"):
        return name
    prefix = p.parent.name.removesuffix("_Log")
    suffix = p.name.removeprefix(prefix)
    require(
        p.parent.parent == Path("out")
        and p.name.startswith(prefix)
        and suffix in ("_AT_GL.csv", "_AT_LT.csv", "_MC_GL.csv", "_MC_LO.csv"),
        "unrecognized native log",
    )
    return "logs/" + suffix[1:]


def read(
    ctx: Execution, cfg: aretomo_jobs.Plan, text: str, logs: dict[str, str]
) -> Report:
    from .aretomo_jobs import Fit, Movies

    d = ctx.directory
    p = cfg.options
    requested = p.recon_range_deg
    prior = cfg.prior
    staged = cfg.check_staged(ctx)
    lowpass = _session(d, cfg)
    times = _times(d, cfg)
    geometry = aretomo_fit.read(
        d,
        cfg.geometry,
        stem=cfg.stem,
        stdout=text,
        cmd=cfg.cmd,
        out_imod=p.export_imod if isinstance(p, Fit) else 0,
        prior=prior.geometry if prior else None,
        recon_range=(requested[0], requested[1]) if requested else None,
    )
    if isinstance(p, Fit):
        require(
            geometry.model.num_patches == math.prod(p.patches),
            "requested local grid missing from native ALN",
        )
    require(
        all(
            abs(v.axis_deg - cfg.geometry.axis_deg) <= 0.011
            for v in geometry.model.rows
        ),
        "AreTomo3 changed the fixed tilt axis",
    )
    n = len(cfg.series.views)
    optics = aretomo_optics.read(
        d,
        stem=cfg.stem,
        stdout=text,
        cmd=cfg.cmd,
        pitch_A=cfg.geometry.pitch_A,
        voltage_kv=cfg.voltage,
        cs_mm=cfg.cs_mm,
        amplitude=cfg.amplitude,
        angles=cfg.series.angles,
        sections=tuple(range(1, n + 1)),
        retained=geometry.model.secs,
        correction=int(p.correct_ctf),
        prior=prior.optics if prior else None,
        movies=cfg.movies,
        frame_ref=p.frame_reference if isinstance(p, Movies) else 6,
    )
    volumes = _volumes(ctx, cfg, geometry, text)
    assert ctx.gpu is not None
    report, trace = cuda_events.artifacts(cfg.profile, 1)
    activity = ctx.device_evidence[0]
    with (d / trace).open("rb") as raw:
        gpu_record.verify(
            activity,
            raw,
            n,
            ctx.attempt,
            timeout_s=ctx.plan["resources"]["timeout_s"],
            profile=cfg.profile,
        )
    symbols = activity["cuda"]["symbols"]
    # The worker loads all three 512-square partners, even with SplitSum 0.
    # Four 256-square tile cores per retained projection and per partner.
    require(
        symbols.get(FILTER, 0)
        == (12 * len(geometry.model.secs) if p.correct_ctf else 0),
        "missing or unexpected native local CTF filtering",
    )
    if p.algorithm == "WBP":
        require(
            symbols.get(WBP) == 3 * (512 // p.binning),
            "missing native WBP detector rows",
        )
    else:
        require(
            not symbols.get(WBP)
            and symbols.get(SART, 0) >= 3 * (512 // p.binning) * (p.iterations or 20),
            "missing native SART iterations",
        )
    if cfg.movies:
        require(
            symbols.get(RAW) == sum(m.frames for m in cfg.movies),
            "incomplete native movie calibration",
        )
    ctx.control(report, (storage.encode(activity) + "\n").encode())
    iterative = p.algorithm == "SART"
    return Report(
        cmd=cfg.cmd,
        staged=staged,
        geometry=geometry,
        optics=optics,
        volumes=volumes,
        detector_rows_reversed_in_staging=bool(cfg.movies),
        log_paths_hex=logs,
        gpu=gpu_record.Summary.model_validate(gpu_record.summary(activity)),
        session="out/AreTomo3_Session.json",
        timings_s=times,
        iterations=(p.iterations or 20) if iterative else None,
        projections_per_update=(p.projections_per_update or 5) if iterative else None,
        correction_lowpass=lowpass,
        correction_note=CORRECTION_NOTE if p.correct_ctf else None,
    )


def validate_archive_map(report: Report, contents: dict[str, str]) -> None:
    """Check compact companion references without opening the image archive."""
    geom = report.geometry.model
    stem = report.optics.model.stem
    table = report.optics.model.table
    assert table
    require(
        all(contents.get(v.path) == v.sha256 for v in report.volumes)
        and report.session in contents
        and report.log_paths_hex.keys() <= contents.keys()
        and "aretomo.log" in contents,
        "missing native volume, session or log",
    )
    if report.cmd != 2:
        require(
            contents.get("out/" + stem + ".aln") == geom.aln_sha256
            and contents.get(table.path) == table.sha256,
            "misassociated ALN or optical file",
        )
    tilt = ("out/" if report.cmd == 0 else "input/") + stem + "_TLT.txt"
    require(contents.get(tilt) == geom.tlt_sha256, "wrong native tilt partner")


def audit_device(root: Path, m: science.Member, report: Report) -> None:
    """Reconcile a saved activity trace on demand, including after relocation."""
    from . import snapshot

    operation = report.operation
    name, trace = cuda_events.artifacts(operation, 1)
    resources = m.resources()
    with snapshot.open_asset(root, resources[name]) as f:
        raw = f.read(snapshot.MAX_DOCS + 1)
    require(
        len(raw) <= snapshot.MAX_DOCS
        and hashlib.sha256(raw).hexdigest() == resources[name].sha256,
        "changed GPU report",
    )
    device_record = json.loads(raw)
    require(
        gpu_record.Summary.model_validate(gpu_record.summary(device_record))
        == report.gpu,
        "GPU summary disagrees with native activity record",
    )
    with snapshot.open_asset(root, resources[trace]) as f:
        gpu_record.verify(
            device_record,
            f,
            len(report.geometry.model.inputs.sections),
            None,
            profile=operation,
        )
