"""Read the actual IMOD 5.1.12 delegation of each RELION 5.1.1 manager."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Self

from pydantic import model_validator

from .geometry import require
from .measured import Positive, Record, Size, Transform
from .science import Nonnegative

FOLDER = "out/external/S4"
# The stock C++ fiducial template uses 8x, which puts 4 nm beads at
# 1.25 prealignment pixels on the calibrated 4 Å detector. Keep all other
# template settings. The manager appends rotation, unbinned pitch and diameter.
TEMPLATE = b"""setupset.copyarg.userawtlt = 1
setupset.copyarg.stackext = mrc
setupset.copyarg.dual = 0
runtime.Positioning.any.wholeTomogram = 1
runtime.Fiducials.any.trackingMethod = 0
runtime.Fiducials.any.seedingMethod = 3
runtime.Excludeviews.any.deleteOldFiles = 0
runtime.AlignedStack.any.binByFactor = 8
comparam.prenewst.newstack.BinByFactor = 2
comparam.prenewst.newstack.AntialiasFilter = -1
comparam.autofidseed.autofidseed.TargetNumberOfBeads = 50
comparam.track.beadtrack.SobelFilterCentering = 1
comparam.track.beadtrack.ScalableSigmaForSobel = 0.12
comparam.newst.newstack.TaperAtFill = 1,1
comparam.newst.newstack.AntialiasFilter = -1
comparam.golderaser.ccderaser.ExpandCircleIterations = 3
comparam.eraser.ccderaser.PeakCriterion = 8.0
comparam.eraser.ccderaser.DiffCriterion = 6.0
comparam.align.tiltalign.TiltOption = 0
comparam.align.tiltalign.SurfacesToAnalyze = 1
comparam.align.tiltalign.RotOption = -1
comparam.align.tiltalign.MagOption = 0
comparam.align.tiltalign.BeamTiltOption = 2
"""


class Settings(Record):
    python: bool
    pitch_A: Positive
    axis_deg: float
    binned_patch_px: Size | None
    overlap_percent: float | None
    diameter_nm: Positive | None
    thickness_nm: Positive | None

    @property
    def patches(self) -> bool:
        return self.binned_patch_px is not None

    @property
    def tracker(self) -> str:
        return "xcorr_pt" if self.patches else "track"


class Residuals(Record):
    observations: Size
    mean_nm: Nonnegative
    peak_nm: Nonnegative


class View(Record):
    xf: Transform
    tlt_deg: float
    x_tilt_deg: float
    residuals: Residuals


class Fit(Record):
    settings: Settings
    prealignment_bin: Size
    patches: Size | None
    points_3d: Size
    projection_points: Size
    mean_nm: Nonnegative
    sd_nm: Nonnegative
    leave_out_nm: Nonnegative | None
    leave_out_weighted_nm: Nonnegative | None
    leave_out_star_nm: Nonnegative | None
    angle_offset_deg: float
    beam_tilt_option: int
    used_centroid: bool
    views: tuple[View, ...]

    @model_validator(mode="after")
    def validate_fit(self) -> Self:
        require(
            self.views
            and self.prealignment_bin == 2
            and sum(v.residuals.observations for v in self.views)
            == self.projection_points
            and self.settings.patches == (self.patches is not None),
            "incomplete IMOD fit diagnostics",
        )
        require(
            all(v.x_tilt_deg == 0 for v in self.views),
            "RELION discards nonzero IMOD X-axis tilts",
        )
        return self

    @property
    def assets(self) -> tuple[str, ...]:
        names = (
            "log.txt",
            "S4.rawtlt",
            "S4.xf",
            "S4.tlt",
            "S4.xtilt",
            "S4.resid",
            "S4.fid",
            "S4.edf",
            "align.log",
            "prenewst.log",
            self.settings.tracker + ".log",
        )
        return ("etomo.adoc", *(FOLDER + "/" + n for n in names))


def _match(text: str, expr: str) -> re.Match[str]:
    result = re.search(expr, text)
    if result is None:
        raise ValueError(f"missing IMOD diagnostic {expr}")
    return result


def _pairs(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        k, eq, v = line.partition("=")
        if eq:
            key = k.strip()
            require(key not in parsed, "ambiguous IMOD setting")
            parsed[key] = v.strip()
    return parsed


def _assert(actual: dict[str, str], key: str, value: float | str) -> None:
    got = actual.get(key)
    if got is None or (
        got != value
        if isinstance(value, str)
        else abs(float(got) - value) > 1e-6 or not math.isfinite(float(got))
    ):
        raise ValueError(f"wrong IMOD {key}")


def _log(root: Path, name: str) -> str:
    text = (root / (name + ".log")).read_text(errors="replace")
    tail = text.rstrip().removesuffix("CHUNK DONE").rstrip()
    require(
        tail.endswith("SUCCESSFULLY COMPLETED") and "\nERROR:" not in text,
        f"incomplete IMOD {name}",
    )
    return text


def _entries(log: str) -> dict[str, str]:
    return _pairs(log.split("*** End of entries ***", 1)[0])


def _track(files: Path, cfg: Settings) -> tuple[int | None, bool]:
    root = files / FOLDER
    directive = _pairs((files / "etomo.adoc").read_text())
    _assert(directive, "setupset.copyarg.userawtlt", 1)
    _assert(directive, "setupset.copyarg.rotation", cfg.axis_deg)
    _assert(directive, "setupset.copyarg.pixel", cfg.pitch_A / 10)
    _assert(directive, "runtime.Fiducials.any.trackingMethod", int(cfg.patches))
    _assert(directive, "comparam.prenewst.newstack.BinByFactor", 2)
    _assert(_entries(_log(root, "prenewst")), "BinByFactor", 2)
    text = _log(root, cfg.tracker)
    actual = _entries(text)
    _assert(actual, "PixelSize", cfg.pitch_A / 10)
    _assert(actual, "ImagesAreBinned", 2)
    _assert(actual, "RotationAngle", cfg.axis_deg)
    _assert(actual, "TiltFile", "S4.rawtlt")
    if cfg.binned_patch_px is not None:
        if cfg.overlap_percent is None:
            raise ValueError("missing patch overlap")
        for key, value in (
            ("SizeOfPatchesXandY", float(cfg.binned_patch_px)),
            ("OverlapOfPatchesXandY", cfg.overlap_percent / 100),
        ):
            for table, prefix in (
                (directive, "comparam.xcorr_pt.tiltxcorr."),
                (actual, ""),
            ):
                values = table.get(prefix + key, "").split(",")
                require(
                    len(values) == 2
                    and all(abs(float(x) - value) < 1e-6 for x in values),
                    f"wrong patch {key}",
                )
        if cfg.thickness_nm is not None:
            _assert(directive, "comparam.tilt.tilt.THICKNESS", cfg.thickness_nm * 10)
        return int(_match(text, r"(\d+)\s+patches will be tracked")[1]), False
    if cfg.diameter_nm is None:
        raise ValueError("missing fiducial diameter")
    _assert(directive, "setupset.copyarg.gold", cfg.diameter_nm)
    _assert(actual, "BeadDiameter", cfg.diameter_nm * 10 / cfg.pitch_A)
    return None, "Using positions from centroid centering" in text


def _errors(
    path: Path, n: int, count: int, mean: float, step_nm: float
) -> tuple[Residuals, ...]:
    totals = [0.0] * n
    peaks = [0.0] * n
    counts = [0] * n
    with path.open(encoding="ascii") as stream:
        require(
            stream.readline().split() == [str(count), "residuals"],
            "IMOD residual count mismatch",
        )
        for line in stream:
            x, y, z, dx, dy = map(float, line.split())
            require(
                z.is_integer()
                and 0 <= z < n
                and all(map(math.isfinite, (x, y, dx, dy))),
                "malformed IMOD residual",
            )
            i = int(z)
            size = math.hypot(dx, dy) * step_nm
            totals[i] += size
            peaks[i] = max(peaks[i], size)
            counts[i] += 1
    require(sum(counts) == count and min(counts) > 0, "IMOD fit missing observations")
    # .resid is in prealigned pixels printed to two decimals, not in raw pixels.
    require(
        abs(sum(totals) / count - mean) <= math.sqrt(2) * 0.005 * step_nm + 0.00051,
        "IMOD residual scale mismatch",
    )
    return tuple(
        Residuals(observations=c, mean_nm=t / c, peak_nm=p)
        for c, t, p in zip(counts, totals, peaks, strict=True)
    )


def read(files: Path, cfg: Settings, n: int, global_row: dict[str, str]) -> Fit:
    root = files / FOLDER
    batch = (root / "log.txt").read_text(errors="replace")
    require(
        "Completed dataset S4 through step 6" in batch
        and batch.rstrip().endswith("Batch run finished; no failures occurred")
        and "ABORT SET:" not in batch,
        "IMOD batch failed or stopped before step 6",
    )
    patches, centroid = _track(files, cfg)
    log = _log(root, "align")
    params = _entries(log)
    _assert(params, "UnbinnedPixelSize", cfg.pitch_A / 10)
    _assert(params, "RotationAngle", cfg.axis_deg)
    _assert(params, "ImagesAreBinned", 2)
    for label in (
        "LocalAlignments",
        "MagOption",
        "XStretchOption",
        "SkewOption",
        "TiltOption",
    ):
        _assert(params, label, 0)
    size = _match(
        log,
        r"(\d+) views,\s+\d+ geometric variables,\s+(\d+) 3-D points,\s+(\d+) projection points",
    )
    require(int(size[1]) == n, "wrong number of fitted views")
    count = int(size[3])
    residual = _match(log, r"Residual error mean and sd:\s+(\S+)\s+(\S+) nm")
    mean, sd = float(residual[1]), float(residual[2])
    # The C++ global table scans the literal 'Global leave-out error' only.
    # Always keep the authoritative robust values even when that scan emits 0.
    leave = re.findall(
        r"Global\s+(?:(non-robust|robust)\s+)?leave-out error \(\d+ pts\):\s+(\S+) nm(?:\s+weighted\s+(\S+) nm)?",
        log,
    )
    exported = None
    if not cfg.python:
        _assert(global_row, "IMODResidualErrorMean", mean)
        _assert(global_row, "IMODResidualErrorStddev", sd)
        exported = next((float(x[1]) for x in reversed(leave) if not x[0]), 0.0)
        _assert(global_row, "IMODLeaveOutError", exported)
    obs = _errors(root / "S4.resid", n, count, mean, cfg.pitch_A * 2 / 10)

    def lines(ext: str) -> list[str]:
        data = (root / ("S4." + ext)).read_text().splitlines()
        require(len(data) == n, f"wrong IMOD {ext} length")
        return data

    views = []
    for row, t, x, e in zip(
        lines("xf"), lines("tlt"), lines("xtilt"), obs, strict=True
    ):
        a, b, c, d, dx, dy = map(float, row.split())
        views.append(
            View(
                xf=Transform(matrix=(a, b, c, d), shift_px=(dx, dy)),
                tlt_deg=float(t),
                x_tilt_deg=float(x),
                residuals=e,
            )
        )
    return Fit(
        settings=cfg,
        prealignment_bin=2,
        patches=patches,
        points_3d=int(size[2]),
        projection_points=count,
        mean_nm=mean,
        sd_nm=sd,
        leave_out_nm=float(leave[-1][1]) if leave else None,
        leave_out_weighted_nm=float(leave[-1][2]) if leave and leave[-1][2] else None,
        leave_out_star_nm=exported,
        angle_offset_deg=float(params.get("AngleOffset", "0")),
        beam_tilt_option=int(params.get("BeamTiltOption", "0")),
        used_centroid=centroid,
        views=tuple(views),
    )
