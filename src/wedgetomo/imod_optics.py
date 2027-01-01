"""CPU single-movie and image-stack operations for IMOD 5.1.12.

Input and output positions are one-based, X along columns, Y along rows.
Use the actual detector tilt axis (+Y to axis, CCW) of source.mrc. A motion
job has one angle per frame, all equal. Its XF translations are corrections
in original detector pixels, before any output rotation or binning.
"""

import math
import re
import struct
from pathlib import Path
from typing import Annotated, Literal, Self

import mrcfile
import numpy as np
from pydantic import Field, JsonValue, model_validator

from . import imod_options, pixelio, profiles
from .adapter_io import Step
from .backend_settings import Settings
from .geometry import require
from .measured import XY, Asset, Name, Positive, Record, Size, Transform
from .storage import digest

Tool = Literal["alignframes", "ctfplotter", "ctfphaseflip", "mtffilter"]
Angles = tuple[float, ...]
Nonnegative = Annotated[float, Field(ge=0)]
PositiveList = Annotated[list[Positive], Field(min_length=1)]
Values = dict[str, JsonValue]


class Options(Record):
    """Scientific settings, without native filenames or executable arguments."""

    operation: Tool
    voltage_kv: Size = 300
    cs_mm: Annotated[float, Field(ge=0.01)] = 2.7
    amplitude_contrast: Annotated[float, Field(ge=0, lt=1)] = 0.07

    movie_id: Name | None = None
    gain: bool = False
    gain_rotation_flip: Annotated[int, Field(ge=0, le=7)] = 0
    sum_rotation_flip: Annotated[int, Field(ge=0, le=7)] = 0
    align_binning: Annotated[int, Field(ge=1, le=16)] = 1
    sum_binning: Annotated[int, Field(ge=1, le=16)] = 1
    scaling_of_sum: Positive = 1.0
    frame_range: list[Size] | None = None
    pairwise_frames: Annotated[int, Field(ge=-4)] = 7
    filter_radius: Annotated[float, Field(gt=0, le=0.5)] = 0.06
    group_size: Size = 1
    shift_limit_px: Size = 20
    refine_iterations: Annotated[int, Field(ge=0)] = 0
    raw_shifts: bool = False
    halves: bool = False
    fixed_total_dose_e_A2: Positive | None = None
    frame_doses_e_A2: PositiveList | None = None
    normalize_dose: bool = False
    unweighted_sum: bool = False

    expected_defocus_nm: Positive | None = None
    scan_defocus_nm: PositiveList | None = None
    tune_fitting: bool = False
    tile_size: Size = 256
    ps_resolution: Annotated[int, Field(ge=101, le=501)] = 101
    fit_frequency_per_px: PositiveList | None = None
    use_expected: bool = False
    tilt_offset_deg: float = 0
    angle_range_deg: list[float] | None = None
    views_to_skip: list[Size] | None = None
    search_astigmatism: bool = False
    search_phase: bool = False

    invert_angles: bool = False
    defocus_tolerance_nm: Size = 50
    phase_shift_deg: Nonnegative = 0
    defocus_nm: PositiveList | None = None
    defocus2_nm: PositiveList | None = None
    astigmatism_deg: list[float] | None = None
    phase_deg: PositiveList | None = None
    interpolation_width_px: int = 15
    max_strip_width_px: Size | None = None
    unbinned_pitch_A: Positive | None = None
    view_range: list[Size] | None = None
    transforms: list[float] | None = None

    initial_dose_e_A2: Nonnegative = 0
    critical_dose_factors: list[float] | None = None
    optimal_dose_scaling: Positive = 1.0
    dose_e_A2: PositiveList | None = None
    prior_e_A2: list[Nonnegative] | None = None
    fixed_image_dose_e_A2: Positive | None = None
    bidirectional_views: Size | None = None
    low_pass: PositiveList | None = None
    high_pass_sigma: float | None = None
    frequency_units: Annotated[int, Field(ge=-4, le=4)] = 0

    @model_validator(mode="after")
    def applicable(self) -> Self:
        # Compare against defaults so a serialized model reloads identically.
        names = set(self.model_dump(exclude_defaults=True)) - {"operation"}
        allowed = {
            "alignframes": "movie_id gain gain_rotation_flip sum_rotation_flip align_binning sum_binning scaling_of_sum frame_range pairwise_frames filter_radius group_size shift_limit_px refine_iterations raw_shifts halves fixed_total_dose_e_A2 frame_doses_e_A2 normalize_dose unweighted_sum",
            "ctfplotter": "expected_defocus_nm scan_defocus_nm tune_fitting tile_size ps_resolution fit_frequency_per_px use_expected tilt_offset_deg angle_range_deg views_to_skip search_astigmatism search_phase",
            "ctfphaseflip": "defocus_nm defocus2_nm astigmatism_deg phase_deg interpolation_width_px max_strip_width_px unbinned_pitch_A view_range transforms",
            "mtffilter": "dose_e_A2 prior_e_A2 fixed_image_dose_e_A2 bidirectional_views low_pass high_pass_sigma frequency_units",
        }
        common = "voltage_kv "
        if self.operation in ("ctfplotter", "ctfphaseflip"):
            common += "cs_mm amplitude_contrast invert_angles defocus_tolerance_nm phase_shift_deg"
        elif self.weighted:
            common += "initial_dose_e_A2 critical_dose_factors optimal_dose_scaling"
            require(
                self.voltage_kv in (200, 300), "dose weighting requires 200 or 300 kV"
            )
        else:
            common = ""
            require(
                not (
                    self.normalize_dose
                    or self.unweighted_sum
                    or self.bidirectional_views
                ),
                "supply an exposure history for dose weighting",
            )
        unused = names - set(allowed[self.operation].split()) - set(common.split())
        require(not unused, f"inapplicable {self.operation} settings: {sorted(unused)}")
        if self.critical_dose_factors is not None:
            a, b, c = self.critical_dose_factors
            require(
                a > 0 and b < 0 and c > 0,
                "expected positive, negative, positive critical dose coefficients",
            )
        return self

    @property
    def weighted(self) -> bool:
        return any(
            v is not None
            for v in (
                self.fixed_total_dose_e_A2,
                self.frame_doses_e_A2,
                self.dose_e_A2,
                self.fixed_image_dose_e_A2,
            )
        )


class Shift(Record):
    frame: Size
    dx_px: float
    dy_px: float


class Focus(Record):
    view: Size
    angle_deg: float
    defocus_nm: Positive
    defocus2_nm: Positive | None = None
    astigmatism_deg: float | None = None
    phase_deg: float | None = None


class Dose(Record):
    """One frame for alignframes or one section for mtffilter."""

    view: Size
    prior_e_A2: Nonnegative
    dose_e_A2: Positive


class Metric(Record):
    name: Name
    value: float
    unit: Name
    definition: Name
    source: Name


class Report(Record):
    format: Literal["wedge.imod-optics/1"] = "wedge.imod-optics/1"
    operation: Tool
    parameters: Options
    native_settings: Values
    xy: XY
    pitch_A: Positive
    angles: Angles
    axis_deg: float
    motion: tuple[Shift, ...] = ()
    defocus: tuple[Focus, ...] = ()
    dose: tuple[Dose, ...] = ()
    qc: tuple[Metric, ...]
    sources: tuple[Asset, ...]


def _exposures(p: Options, n: int) -> tuple[Dose, ...]:
    if p.operation == "alignframes":
        require(
            not (p.frame_doses_e_A2 and p.fixed_total_dose_e_A2),
            "use one movie exposure description",
        )
        if p.frame_doses_e_A2:
            amounts = p.frame_doses_e_A2
        elif p.fixed_total_dose_e_A2:
            amounts = [p.fixed_total_dose_e_A2 / n] * n
        else:
            return ()
    else:
        require(
            not (p.dose_e_A2 and p.fixed_image_dose_e_A2),
            "use one section exposure description",
        )
        if p.dose_e_A2:
            amounts = p.dose_e_A2
        elif p.fixed_image_dose_e_A2:
            amounts = [p.fixed_image_dose_e_A2] * n
        else:
            require(p.prior_e_A2 is None, "prior doses require image doses")
            return ()
    require(len(amounts) == n, "one positive dose per source section required")
    prior = p.prior_e_A2
    if prior is not None:
        require(
            p.dose_e_A2
            and len(prior) == n
            and not p.bidirectional_views
            and not p.initial_dose_e_A2,
            "absolute prior doses require paired image doses without an order or offset",
        )
        chronological = sorted(zip(prior, amounts, strict=True))
        for (start, amount), (next_start, _) in zip(
            chronological, chronological[1:], strict=False
        ):
            require(
                start + amount <= next_start + 1e-6,
                "overlapping prior and section doses",
            )
    else:
        count = p.bidirectional_views
        require(
            not count or 1 < count < n, "bidirectional split must lie inside the series"
        )
        order = list(range(n))
        if count:
            order[:count] = reversed(order[:count])
        prior = [0.0] * n
        total = p.initial_dose_e_A2
        for j in order:
            prior[j] = total
            total += amounts[j]
    return tuple(
        Dose(view=i + 1, prior_e_A2=prior[i], dose_e_A2=amounts[i]) for i in range(n)
    )


def _dose_options(
    p: Options, doses: tuple[Dose, ...], values: Values, files: dict[str, str]
) -> None:
    if not doses:
        return
    values["Voltage"] = p.voltage_kv
    values["OptimalDoseScaling"] = p.optimal_dose_scaling
    if p.critical_dose_factors:
        values["CriticalDoseFactors"] = list(p.critical_dose_factors)
    if p.operation == "alignframes":
        values["InitialPriorDose"] = p.initial_dose_e_A2
        values["DoseAccumulates"] = 0
        # Records the applied prior, total and per-frame exposure history.
        values["DebugOutput"] = 1
        if p.frame_doses_e_A2:
            values["FixedFrameDoses"] = [
                x for amount in p.frame_doses_e_A2 for x in (amount, 1)
            ]
        else:
            values["FixedTotalDose"] = p.fixed_total_dose_e_A2
        if p.normalize_dose:
            values["NormalizeDoseWeighting"] = True
        if p.unweighted_sum:
            values["UnweightedOutputFile"] = "unweighted.mrc"
    else:
        if p.initial_dose_e_A2:
            values["InitialDose"] = p.initial_dose_e_A2
        if p.bidirectional_views:
            values["BidirectionalNumViews"] = p.bidirectional_views
        if p.fixed_image_dose_e_A2:
            values["FixedImageDose"] = p.fixed_image_dose_e_A2
        else:
            values["TypeOfDoseFile"] = 2 if p.prior_e_A2 else 1
            values["DoseWeightingFile"] = "exposure.txt"
            files["exposure.txt"] = "".join(
                (f"{d.prior_e_A2} " if p.prior_e_A2 else "") + f"{d.dose_e_A2}\n"
                for d in doses
            )


def _span(pair: list[int] | None, n: int) -> range:
    a, b = pair if pair is not None else [1, n]
    require(1 <= a <= b <= n, "invalid one-based inclusive section range")
    return range(a, b + 1)


def _motion(p: Options, xy: XY, angles: Angles, values: Values) -> list[str]:
    active = _span(p.frame_range, len(angles))
    require(
        len(set(angles)) == 1 and len(active) >= 2,
        "alignframes needs one tilt and multiple frames",
    )
    require(p.gain or not p.gain_rotation_flip, "rotation requires a gain reference")
    require(
        max(p.align_binning, p.sum_binning) <= min(xy)
        and all(n % p.sum_binning == 0 for n in xy),
        "incompatible alignment or output binning",
    )
    require(
        p.group_size * 2 <= len(active) and (p.pairwise_frames or p.group_size == 1),
        "insufficient independent frame groups",
    )
    require(
        not (p.frame_range and p.weighted),
        "weighted movie requires its full frame dose history",
    )
    values.update(
        InputFile=["source.mrc"],
        OutputImageFile="sum.mrc",
        AlignAndSumBinning=[p.align_binning, p.sum_binning],
        ModeToOutput=2,
        ScalingOfSum=p.scaling_of_sum,
        PairwiseFrames=p.pairwise_frames,
        FilterRadius2=p.filter_radius,
        GroupSize=p.group_size,
        RefineAlignment=p.refine_iterations,
        ShiftLimit=p.shift_limit_px,
        MinForSplineSmoothing=0,
        TransformExtension="xf",
    )
    if p.frame_range:
        values["StartingEndingFrames"] = list(p.frame_range)
    if p.gain:
        values.update(
            GainReferenceFile="gain.mrc", RotationAndFlip=p.gain_rotation_flip
        )
    if p.sum_rotation_flip:
        values["SumRotationAndFlip"] = p.sum_rotation_flip
    outputs = ["sum.mrc", "source.xf"]
    if p.raw_shifts:
        values["PlottableShiftFile"] = "raw.txt"
        outputs.append("raw.txt")
    if p.halves:
        values["EvenAndOddSumOutput"] = 1
        outputs.extend(["sum_even.mrc", "sum_odd.mrc"])
    if p.unweighted_sum:
        outputs.append("unweighted.mrc")
    return outputs


def _tilts(p: Options, angles: Angles) -> Angles:
    return tuple(-a if p.invert_angles else a for a in angles)


def _selected(p: Options, angles: Angles) -> list[int]:
    lo, hi = p.angle_range_deg if p.angle_range_deg is not None else [-90.0, 90.0]
    skip = p.views_to_skip or []
    require(
        -90 <= lo <= hi <= 90 and (p.angle_range_deg is None or any(angles)),
        "invalid angular fitting range",
    )
    require(
        p.views_to_skip is None
        or (skip and max(skip) <= len(angles) and len(set(skip)) == len(skip)),
        "unknown or repeated view to skip",
    )
    selected = [
        i for i, a in enumerate(_tilts(p, angles), 1) if lo <= a <= hi and i not in skip
    ]
    require(selected, "empty CTF fitting population")
    return selected


def _fit(p: Options, xy: XY, angles: Angles, values: Values) -> list[str]:
    _selected(p, angles)
    require(
        (p.expected_defocus_nm is None) != (p.scan_defocus_nm is None),
        "specify expected defocus or a scan range",
    )
    if p.scan_defocus_nm:
        start, end = p.scan_defocus_nm
        require(
            100 <= start < end, "increasing focus range from at least 100 nm required"
        )
        values["ScanDefocusRange"] = list(p.scan_defocus_nm)
    else:
        values["ExpectedDefocus"] = p.expected_defocus_nm
    if p.tune_fitting:
        require(
            p.scan_defocus_nm and not p.use_expected,
            "automatic tuning requires a scan without a fixed expected fit",
        )
        values["TuneFittingAndSampling"] = True
    require(
        64 <= p.tile_size <= min(xy) and p.tile_size % 2 == 0,
        "an even power spectrum tile must fit the detector",
    )
    require(
        all(abs(a + p.tilt_offset_deg) < 90 for a in _tilts(p, angles)),
        "invalid offset tilt",
    )
    values.update(
        AutoFitRangeAndStep=[0.0, 0.0],
        TileSize=p.tile_size,
        PSResolution=p.ps_resolution,
        SaveAndExit=True,
        IgnoreInfoFile=True,
        TiltAngleOffset=p.tilt_offset_deg,
    )
    if p.use_expected:
        values["UseExpectedDefForAuto"] = True
    if p.fit_frequency_per_px:
        lo, hi = p.fit_frequency_per_px
        require(
            0.01 <= lo < hi <= 0.48 and hi - lo >= 0.03,
            "invalid frequency range in reciprocal pixels",
        )
        values["FrequencyRangeToFit"] = list(p.fit_frequency_per_px)
    if p.search_phase or p.search_astigmatism:
        values["FindAstigPhaseCuton"] = [
            int(p.search_astigmatism),
            int(p.search_phase),
            0,
        ]
    if p.views_to_skip:
        values["ViewsToSkip"] = list(p.views_to_skip)
    if p.angle_range_deg:
        values["AngleRange"] = list(p.angle_range_deg)
    return ["fit.defocus", "ctfplotter.info"]


def _focus(p: Options, angles: Angles) -> tuple[Focus, ...]:
    n = len(angles)
    require(
        p.defocus_nm is not None and len(p.defocus_nm) == n,
        "one positive defocus per source view required",
    )
    assert p.defocus_nm
    require(
        (p.defocus2_nm is None) == (p.astigmatism_deg is None)
        and all(
            v is None or len(v) == n
            for v in (p.defocus2_nm, p.astigmatism_deg, p.phase_deg)
        ),
        "supply complete paired astigmatism and phase columns",
    )
    require(
        not (p.phase_deg and p.phase_shift_deg),
        "choose per-view or constant phase shift",
    )
    rows = []
    for i, theta in enumerate(_tilts(p, angles)):
        major = p.defocus_nm[i]
        minor = p.defocus2_nm[i] if p.defocus2_nm else None
        axis = p.astigmatism_deg[i] if p.astigmatism_deg else None
        require(
            minor is None
            or (axis is not None and -90 <= axis <= 90 and major >= minor),
            "expected larger focus first and signed astigmatism in [-90,90] degrees",
        )
        rows.append(
            Focus(
                view=i + 1,
                angle_deg=theta,
                defocus_nm=major,
                defocus2_nm=minor,
                astigmatism_deg=axis,
                phase_deg=p.phase_deg[i] if p.phase_deg else None,
            )
        )
    return tuple(rows)


def _defocus_file(rows: tuple[Focus, ...]) -> str:
    # Version 3 flags 1 (astigmatism) and 4 (phase), both angles in degrees.
    first = rows[0]
    flags = int(first.defocus2_nm is not None) + 4 * int(first.phase_deg is not None)
    lines = [f"{flags} 0 0.0 0.0 0.0 3"] if flags else []
    flat = all(row.angle_deg == 0 for row in rows)
    columns = []
    for row in rows:
        columns.append(
            " ".join(
                str(v)
                for v in (
                    row.defocus_nm,
                    row.defocus2_nm,
                    row.astigmatism_deg,
                    row.phase_deg,
                )
                if v is not None
            )
        )
    if flat:
        require(
            len(set(columns)) == 1, "ambiguous per-view defocus for repeated zero tilts"
        )
    for row, body in zip(rows, columns, strict=True):
        end = len(rows) if flat else row.view
        suffix = " 2" if not flags and row.view == 1 else ""
        lines.append(f"{row.view} {end} {row.angle_deg} {row.angle_deg} {body}{suffix}")
        if flat:
            break
    return "\n".join(lines) + "\n"


def _phase(
    p: Options,
    xy: XY,
    pitch: float,
    angles: Angles,
    axis: float,
    values: Values,
    files: dict[str, str],
) -> list[str]:
    files["optics.defocus"] = _defocus_file(_focus(p, angles))
    _span(p.view_range, len(angles))
    require(
        0 < abs(p.interpolation_width_px) < xy[0] / 2, "invalid interpolation width"
    )
    values.update(
        DefocusFile="optics.defocus",
        OutputFileName="flipped.mrc",
        InterpolationWidth=p.interpolation_width_px,
    )
    if p.max_strip_width_px:
        require(
            not (axis and any(angles)) or p.max_strip_width_px >= xy[0],
            "a nonvertical axis requires full-image correction",
        )
        values["MaximumStripWidth"] = p.max_strip_width_px
    if p.view_range:
        values["StartingEndingViews"] = list(p.view_range)
    if p.unbinned_pitch_A is not None:
        factor = pitch / p.unbinned_pitch_A
        require(
            math.isfinite(factor)
            and math.isclose(factor, round(factor), abs_tol=1e-6)
            and round(factor) >= 1,
            "expected integral unbinned sampling ratio",
        )
        values["UnbinnedPixelSize"] = p.unbinned_pitch_A / 10
    if p.transforms is not None:
        require(
            axis == 0 and len(p.transforms) == 6 * len(angles),
            "aligned stack requires one rigid XF per view and a vertical axis",
        )
        lines = []
        for k in range(0, len(p.transforms), 6):
            a, b, c, d, x, y = p.transforms[k : k + 6]
            Transform(matrix=(a, b, c, d), shift_px=(x, y))
            lines.append(f"{a} {b} {c} {d} {x} {y}\n")
        files["alignment.xf"] = "".join(lines)
        values["TransformFile"] = "alignment.xf"
    return ["flipped.mrc"]


def _nyquist(p: Options, pitch: float, doses: tuple[Dose, ...]) -> None:
    # IMOD 5.1.12 libcfshr/filtxcorr.c:231-235,274-281,302-321.
    # When the radial table ends before 0.5 cycles/pixel, XCorrFilterPart
    # can leave the X Nyquist column unfiltered. Require a live table
    # through Nyquist before allowing the project operation.
    message = "IMOD 5.1.12 may leave X Nyquist unfiltered with a truncated radial table"
    if doses:
        a, b, c = p.critical_dose_factors or [0.24499, -1.6649, 2.8141]
        scale = p.optimal_dose_scaling * (0.8 if p.voltage_kv == 200 else 1)
        critical = scale * (a * (0.5 / pitch) ** b + c)
        end = max(row.prior_e_A2 + row.dose_e_A2 for row in doses)
        # Dose weights have no 1e-6 cutoff. Avoid a float32 underflow.
        require(end < -2 * math.log(np.finfo(np.float32).tiny) * critical, message)
        return

    def frequency(value: float, *, sigma: bool) -> float:
        # mtffilter.f90:368-395,952-961. Units ±1/±2 affect radii only.
        units = p.frequency_units
        if not units or (sigma and abs(units) < 3):
            return value
        length = pitch / 10 if units % 2 else pitch
        return length / value if units > 0 and value > 0 else length * value

    response = 1.0
    if p.low_pass:
        cutoff, sigma = p.low_pass
        cutoff = frequency(cutoff, sigma=False)
        sigma = frequency(sigma, sigma=True)
        require(sigma > 1e-6, "low-pass sigma below IMOD's active range")
        response = math.exp(-0.5 * (max(0, 0.5 - cutoff) / sigma) ** 2)
    if p.high_pass_sigma is not None:
        sigma = frequency(p.high_pass_sigma, sigma=True)
        require(abs(sigma) > 1e-6, "high-pass sigma below IMOD's active range")
        q = 0.5 * (0.5 / sigma) ** 2
        # Negative sigma selects the normalized Gaussian second derivative.
        response *= -math.expm1(-q) if sigma > 0 else q * math.exp(1 - q)
    require(response > 1e-6, message)


def _filter(
    p: Options, pitch: float, doses: tuple[Dose, ...], values: Values
) -> list[str]:
    regular = p.low_pass is not None or p.high_pass_sigma is not None
    require(regular != p.weighted, "select frequency filtering or dose weighting")
    require(
        regular or not p.frequency_units, "frequency units require a frequency filter"
    )
    values.update(
        InputFile="source.mrc",
        OutputFile="weighted.mrc",
        ModeToOutput=2,
        VerboseOutput=1,
    )
    if regular:
        values["UnitsForFrequency"] = p.frequency_units
        if p.low_pass:
            cutoff, sigma = p.low_pass
            require(
                p.frequency_units or (cutoff <= 0.5 and sigma <= 0.5),
                "check low-pass frequency units",
            )
            values["LowPassRadiusSigma"] = list(p.low_pass)
        if p.high_pass_sigma is not None:
            require(p.high_pass_sigma != 0, "zero disables high-pass filtering")
            values["HighPassSigma"] = p.high_pass_sigma
    _nyquist(p, pitch, doses)
    return ["weighted.mrc"]


def _compile(
    xy: XY, pitch: float, angles: Angles, axis: float, p: Options
) -> tuple[Step, dict[str, str], Values]:
    p = Options.model_validate(p)
    pixelio.bounds(xy, len(angles))
    require(
        all(type(n) is int for n in xy)
        and min(xy) >= 64
        and math.isfinite(pitch)
        and pitch > 0
        and abs(axis) <= 180
        and all(abs(a) < 90 for a in angles),
        "invalid detector, optical pitch or tilt geometry",
    )
    op = p.operation
    values: Values = {"PixelSize": pitch / 10, "StandardInput": True}
    files: dict[str, str] = {}
    if op in ("alignframes", "mtffilter"):
        doses = _exposures(p, len(angles))
        _dose_options(p, doses, values, files)
        outputs = (
            _motion(p, xy, angles, values)
            if op == "alignframes"
            else _filter(p, pitch, doses, values)
        )
    else:
        values.update(
            InputStack="source.mrc",
            DefocusFile="fit.defocus",
            Voltage=p.voltage_kv,
            SphericalAberration=p.cs_mm,
            AmplitudeContrast=p.amplitude_contrast,
            DefocusTol=p.defocus_tolerance_nm,
        )
        if p.phase_shift_deg:
            values["PhaseShiftInDegrees"] = p.phase_shift_deg
        if any(angles):
            ordered = sorted(angles)
            require(
                all(b - a > 0.04 for a, b in zip(ordered, ordered[1:], strict=False)),
                "ambiguous CTF view angles",
            )
            files["angles.tlt"] = "".join(f"{a}\n" for a in angles)
            values.update(AngleFile="angles.tlt", AxisAngle=axis)
            if p.invert_angles:
                values["InvertTiltAngles"] = True
        else:
            require(not p.invert_angles, "no tilt angles to invert")
        outputs = (
            _fit(p, xy, angles, values)
            if op == "ctfplotter"
            else _phase(p, xy, pitch, angles, axis, values, files)
        )
    invocation = imod_options.compile(
        Settings(
            format="wedge.native-settings/1",
            package="IMOD",
            build=profiles.IMOD_RELEASE,
            tool=op,
            parameters=values,
        )
    )
    stdin = op + ".in"
    files[stdin] = invocation.stdin
    return (
        Step((op, *invocation.argv), tuple(outputs), op + ".log", stdin),
        files,
        invocation.canonical,
    )


def plan(
    xy: XY, pitch_A: float, angles: Angles, axis_deg: float, params: Options
) -> tuple[tuple[Step, ...], dict[str, str]]:
    """Create a single executable step and all application-owned control files."""
    step, files, _ = _compile(xy, pitch_A, angles, axis_deg, params)
    return (step,), files


def preflight(
    folder: Path,
    xy: XY,
    pitch_A: float,
    angles: Angles,
    axis_deg: float,
    params: Options,
) -> None:
    """Check original section counts, sampling and gain before launching IMOD."""
    plan(xy, pitch_A, angles, axis_deg, params)
    with (folder / "source.mrc").open("rb") as stream:
        for image in pixelio.mrc_planes(stream, xy, len(angles), pitch_A):
            require(np.min(image) < np.max(image), "constant source section")
    if params.gain:
        shape = xy[::-1] if params.gain_rotation_flip % 2 else xy
        with (folder / "gain.mrc").open("rb") as stream:
            gain = next(pixelio.mrc_planes(stream, shape, 1, pitch_A))
            require(np.min(gain) > 0, "expected positive multiplicative gain")


def _metric(name: str, value: float, unit: str, definition: str, role: str) -> Metric:
    return Metric(name=name, value=value, unit=unit, definition=definition, source=role)


def _image(path: Path, xy: XY, n: int, pitch: float) -> Metric:
    require(
        path.stat().st_size == 1024 + 4 * math.prod(xy) * n,
        f"wrong sample count in {path.name}",
    )
    with path.open("rb") as f:
        header = f.read(1024)
    require(
        struct.unpack_from("<4i", header) == (*xy, n, 2)
        and struct.unpack_from("<3i", header, 16) == (0, 0, 0)
        and struct.unpack_from("<3i", header, 64) == (1, 2, 3)
        and struct.unpack_from("<2i", header, 88) == (0, 0)
        and struct.unpack_from("<3f", header, 196) == (0.0, 0.0, 0.0),
        f"unexpected native layout, axes or origin in {path.name}",
    )
    if path.name == "flipped.mrc":
        require(
            header[152:156] == b"IMOD"
            and struct.unpack_from("<I", header, 156)[0] & 32,
            "missing native CTF correction flag",
        )
    total = 0.0
    with mrcfile.mmap(path, mode="r") as m:
        require(
            np.allclose(m.voxel_size.tolist()[:2], pitch, rtol=1e-6, atol=0),
            f"wrong output sampling in {path.name}",
        )
        for plane in m.data.reshape((n, xy[1], xy[0])):
            require(
                np.isfinite(plane).all() and plane.min() < plane.max(),
                f"degenerate output in {path.name}",
            )
            total += float(plane.mean(dtype=np.float64))
    return _metric(
        path.stem + "_mean",
        total / n,
        "native intensity",
        "Arithmetic mean of all output pixels including the edges",
        path.name,
    )


def _shifts(
    path: Path, log: str, p: Options, n: int, qc: list[Metric]
) -> tuple[Shift, ...]:
    active = _span(p.frame_range, n)
    name = "alignframes.log"
    require(
        re.search(r"File 1 \(source\.mrc\):\s+" + str(len(active)) + r" frames\b", log),
        "wrong native frame count",
    )
    matrix = np.loadtxt(path, ndmin=2)
    # IMOD emits placeholder repeats before the first used frame, and no
    # entries after the last used frame. Do not expose padding as estimates.
    require(
        matrix.shape == (active[-1], 6)
        and np.isfinite(matrix).all()
        and np.all(matrix[:, :4] == [1, 0, 0, 1]),
        "invalid motion transform table",
    )
    if p.raw_shifts:
        table = np.loadtxt(path.with_name("raw.txt"), ndmin=2)
        require(
            table.shape == (len(active), 3)
            and np.isfinite(table).all()
            and np.all(table[:, 0] == 10),
            "wrong raw motion table",
        )
    stats = re.search(r"Dist = ([\d.]+), smoothed = ([\d.]+)", log)
    if stats is None:
        raise ValueError("missing native motion distances")
    qc.extend(
        [
            _metric(
                "path_length",
                float(stats[1]),
                "px",
                "Native distance along the raw trajectory",
                name,
            ),
            _metric(
                "smoothed_length",
                float(stats[2]),
                "px",
                "Native distance along the smoothed trajectory",
                name,
            ),
        ]
    )
    residual = re.search(
        r"(?:Wgtd r|R)esid mean = ([\d.]+), mean max = [\d.]+, max max = ([\d.]+)\s+l-o err = ([\d.]+)",
        log,
    )
    if residual:
        qc.extend(
            [
                _metric(
                    "mean_residual",
                    float(residual[1]),
                    "px",
                    "Native mean pairwise fit residual, weighted for robust fits",
                    name,
                ),
                _metric(
                    "maximum_residual",
                    float(residual[2]),
                    "px",
                    "Largest of the native maximum fit residuals",
                    name,
                ),
                _metric(
                    "prediction_error",
                    float(residual[3]),
                    "px",
                    "Native leave-one-out alignment prediction error",
                    name,
                ),
            ]
        )
    return tuple(
        Shift(frame=i, dx_px=float(matrix[i - 1, 4]), dy_px=float(matrix[i - 1, 5]))
        for i in active
    )


def _motion_doses(log: str, doses: tuple[Dose, ...], qc: list[Metric]) -> None:
    lines = log.splitlines()
    matches = [
        (k, match[1], match[2])
        for k, line in enumerate(lines)
        if (
            match := re.search(
                r"Prior dose (\S+)\s+total dose (\S+)\s+frame doses:", line
            )
        )
    ]
    require(len(matches) == 1, "missing or ambiguous frame exposures")
    index, prior, total = matches[0]
    rows = (len(doses) + 11) // 12
    recorded = " ".join(lines[index + 1 : index + 1 + rows]).split()
    require(len(recorded) == len(doses), "wrong number of applied frame doses")
    expected = [d.dose_e_A2 for d in doses]
    for actual, value in zip(
        [prior, total, *recorded],
        [doses[0].prior_e_A2, sum(expected), *expected],
        strict=True,
    ):
        require(
            math.isclose(float(actual), value, abs_tol=0.000501, rel_tol=2e-6),
            "native frame exposures differ from supplied history",
        )
    qc.append(
        _metric(
            "total_movie_dose",
            float(total),
            "e/A^2",
            "Reported exposure of all frames, excluding prior exposure",
            "alignframes.log",
        )
    )


def _fitted(
    folder: Path, log: str, p: Options, angles: Angles, qc: list[Metric]
) -> tuple[Focus, ...]:
    # ctfplotter writes one version marker on the first v2 record, or a
    # separate v3 flags row. A negative search estimate stays signed.
    lines = [
        row.split()
        for row in (folder / "fit.defocus").read_text().splitlines()
        if row.strip()
    ]
    require(lines and len(lines[0]) == 6, "missing versioned CTF results")
    first = lines[0]
    flags = 0
    if first[5] == "3":
        flags = int(first[0])
        require(flags in (1, 4, 5), "unsupported CTF flags")
        lines.pop(0)
    else:
        require(first.pop() == "2", "unrecognized defocus file")
    expected = _selected(p, angles)
    by_view = {}
    tilted = _tilts(p, angles)
    for row in lines:
        require(
            len(row) == 5 + 2 * int(bool(flags & 1)) + int(bool(flags & 4)),
            "wrong CTF record width",
        )
        i = int(row[0])
        require(
            i in expected and i == int(row[1]) and i not in by_view,
            "unexpected CTF view or grouped fitting range",
        )
        # Without an AngleFile, ctfplotter offsets its labels by 0.01 degree
        # per section for display. All transforms still have zero tilt.
        label = tilted[i - 1] if any(angles) else (i - 1) * 0.01
        require(
            all(abs(float(a) - label) <= 0.00501 for a in row[2:4]),
            "wrong fitted tilt or sign",
        )
        by_view[i] = Focus(
            view=i,
            angle_deg=tilted[i - 1],
            defocus_nm=float(row[4]),
            defocus2_nm=float(row[5]) if flags & 1 else None,
            astigmatism_deg=float(row[6]) if flags & 1 else None,
            phase_deg=float(row[-1]) if flags & 4 else None,
        )
    require(sorted(by_view) == expected, "missing fitted views")
    require(not p.search_astigmatism or flags & 1, "missing fitted astigmatism")
    require(
        not (p.search_phase or p.phase_shift_deg) or flags & 4, "missing phase shift"
    )
    info = dict(
        line.split(" = ", 1)
        for line in (folder / "ctfplotter.info").read_text().splitlines()
        if " = " in line
    )
    require(info.get("TileSize") == str(p.tile_size), "CTF tile size was changed")
    if p.tune_fitting:
        # Tuning explicitly authorizes changes to fit limits and sampling.
        # Frequencies in the .info sidecar are fractions of Nyquist.
        tuned = re.findall(
            r"Final settings from tuning: fitting to (\S+)/pixel,\s+cropping to (\S+) nm, PS resolution (\d+)",
            log,
        )
        require(len(tuned) == 1, "missing final tuning diagnostics")
        upper, pixel, bins = tuned[0]
        low = float(info.get("FittingStart", "nan")) / 2
        high = float(info.get("FittingEnd", "nan")) / 2
        crop = float(info.get("PixelToCrop", "nan"))
        require(
            0 <= low < high <= 0.5
            and crop > 0
            and abs(high - float(upper)) <= 0.000501
            and abs(crop - float(pixel)) <= 0.000501
            and info.get("PsResolution") == bins
            and int(bins) >= 2,
            "inconsistent final CTF sampling",
        )
        for key, value, unit, description in (
            (
                "fit_low",
                low,
                "cycles/pixel",
                "Lower fitted frequency in effective spectrum pixels",
            ),
            (
                "fit_high",
                high,
                "cycles/pixel",
                "Upper fitted frequency in effective spectrum pixels",
            ),
            ("fit_pixel", crop, "nm", "Effective pixel size after spectrum cropping"),
            (
                "fit_points",
                float(bins),
                "points",
                "Radial spectrum points after tuning",
            ),
        ):
            qc.append(_metric(key, value, unit, description, "ctfplotter.info"))
    else:
        require(
            info.get("PsResolution") == str(p.ps_resolution),
            "CTF spectrum sampling was changed",
        )
    errors = [float(x) for x in re.findall(r"Fit error=(\S+)", log)]
    require(
        errors and all(math.isfinite(x) and x >= 0 for x in errors),
        "missing CTF fitting diagnostics",
    )
    qc.append(
        _metric(
            "maximum_fit_error",
            max(errors),
            "native objective",
            "Maximum printed spectral fit error across all iterations, including initialization",
            "ctfplotter.log",
        )
    )
    return tuple(by_view[i] for i in expected)


def _phase_model(
    log: str,
    p: Options,
    pitch: float,
    angles: Angles,
    axis_deg: float,
    qc: list[Metric],
) -> tuple[Focus, ...]:
    expected = _focus(p, angles)
    microscope = re.search(
        r"volt=(\d+) Kv, interpolationWidth=(\d+) pixels, defocusTol=(\d+) nm\s+"
        r"pixelSize=(\S+) nm, cs=(\S+) mm, ampContrast=(\S+)",
        log,
    )
    require(
        microscope is not None
        and int(microscope[1]) == p.voltage_kv
        and int(microscope[2]) == abs(p.interpolation_width_px)
        and int(microscope[3]) == p.defocus_tolerance_nm
        and math.isclose(float(microscope[4]), pitch / 10, abs_tol=5.1e-7, rel_tol=1e-7)
        and math.isclose(float(microscope[5]), p.cs_mm, abs_tol=5.1e-7, rel_tol=1e-7)
        and math.isclose(float(microscope[6]), p.amplitude_contrast, abs_tol=5.1e-7),
        "native CTF optics or interpolation differ",
    )
    measured = re.findall(
        r"^defocus\[(\d+)\] = (\S+) microns(?:\s+defocus2 = (\S+)\s+angle = (\S+))?(?:\s+phase shift = (\S+))?",
        log,
        re.M,
    )
    require(len(measured) == len(angles), "missing phase-flip model rows")
    applied = []
    for i, (fields, row) in enumerate(zip(measured, expected, strict=True)):
        number, major, minor, axis, phase = fields
        require(
            int(number) == i
            and math.isclose(
                1000 * float(major), row.defocus_nm, abs_tol=0.001, rel_tol=1e-6
            )
            and bool(minor) == (row.defocus2_nm is not None)
            and bool(phase) == (row.phase_deg is not None),
            "native phase-flip geometry differs",
        )
        angle = row.astigmatism_deg
        if angle is not None and row.defocus2_nm is not None:
            if p.transforms:
                a, _, c = p.transforms[6 * i : 6 * i + 3]
                angle += math.degrees(math.atan2(c, a))
                angle = (angle + 90) % 180 - 90
            require(
                abs(math.remainder(angle - float(axis), 180)) <= 0.0051
                and math.isclose(
                    1000 * float(minor), row.defocus2_nm, abs_tol=0.001, rel_tol=1e-6
                ),
                "native astigmatism differs",
            )
        if row.phase_deg is not None:
            require(
                abs(float(phase) - math.radians(row.phase_deg)) <= 1e-6,
                "wrong native phase shift",
            )
        applied.append(
            row.model_copy(
                update={
                    "astigmatism_deg": angle,
                    "phase_deg": row.phase_deg or p.phase_shift_deg or None,
                }
            )
        )
    selected = _span(p.view_range, len(angles))
    strips = re.findall(r"stripPixelNum=(\d+) interPixelNum=(\d+)", log)
    require(
        len(strips) == len(selected)
        and [int(x) for x in re.findall(r"^Slice (\d+),", log, re.M)] == list(selected),
        "unexpected corrected view coverage",
    )
    if any(angles):
        applied_tilts = re.findall(
            r"^Slice \d+, tilt angle is (\S+) degrees", log, re.M
        )
        require(
            len(applied_tilts) == len(selected)
            and all(
                abs(float(tilt) - applied[i - 1].angle_deg) <= 0.00501
                for tilt, i in zip(applied_tilts, selected, strict=True)
            ),
            "native corrected tilt or sign differs",
        )
        if abs(axis_deg) > 0.001:
            axes = re.findall(r"^Axis of constant Z: (\S+)", log, re.M)
            require(
                len(axes) == len(selected)
                and all(abs(float(a) - (90 + axis_deg)) <= 0.0051 for a in axes),
                "native axis of constant Z differs",
            )
    for j, field in enumerate(("strip_width", "interpolation_width")):
        qc.append(
            _metric(
                "minimum_" + field,
                min(int(pair[j]) for pair in strips),
                "px",
                "Smallest effective "
                + field.replace("_", " ")
                + " reported over corrected images",
                "ctfphaseflip.log",
            )
        )
    return tuple(applied[k - 1] for k in selected)


def _filter_qc(log: str, doses: tuple[Dose, ...], qc: list[Metric]) -> None:
    name = "mtffilter.log"
    lines = [" ".join(line.split()) for line in log.splitlines() if line.strip()]
    require(
        lines and lines[-1] == "PROGRAM EXECUTED TO END.", "incomplete mtffilter log"
    )
    if not doses:
        start = lines.index("radius multiplier") + 1
        radii = []
        for line in lines[start:-1]:
            if re.fullmatch(r"[\d.]+ [\d.]+", line):
                radii.append(tuple(map(float, line.split())))
        require(radii and radii[0][0] == 0, "missing frequency response")
        qc.append(
            _metric(
                "dc_gain",
                radii[0][1],
                "ratio",
                "Reported DC multiplier of the applied filter",
                name,
            )
        )
        return
    first = lines.index("View Prior dose image dose") + 1
    for i, view in enumerate(doses):
        no, prior, amount = lines[first + i].split()
        require(
            int(no) == view.view
            and math.isclose(
                float(prior), view.prior_e_A2, abs_tol=0.000501, rel_tol=2e-6
            )
            and math.isclose(
                float(amount), view.dose_e_A2, abs_tol=0.000501, rel_tol=2e-6
            ),
            "native dose history differs from input",
        )
    starts = [
        (i + 1, int(found[1]))
        for i, row in enumerate(lines)
        if (found := re.fullmatch(r"Dose weight filter for view (\d+)", row))
    ]
    require(
        [n for _, n in starts] == [d.view for d in doses],
        "missing or reordered dose curves",
    )
    for start, i in starts:
        last = 1.0
        for k in range(41):
            f, w = map(float, lines[start + k].split())
            require(
                abs(f - k / 80) <= 0.000501 and 0 <= w <= last and (k or w == 1.0),
                "invalid reported dose response",
            )
            last = w
        qc.append(
            _metric(
                f"nyquist_weight_{i}",
                last,
                "ratio",
                f"Reported Fourier amplitude weight at 0.5 cycles/pixel for view {i}",
                name,
            )
        )


def read(
    folder: Path,
    xy: XY,
    pitch_A: float,
    angles: Angles,
    axis_deg: float,
    params: Options,
) -> Report:
    """Read a completed, supervised CPU attempt. Never call an estimator."""
    step, files, native = _compile(xy, pitch_A, angles, axis_deg, params)
    for filename, text in files.items():
        require(
            (folder / filename).read_bytes() == text.encode("ascii"),
            f"changed native control {filename}",
        )
    log = (folder / step.log).read_text()
    require(bool(log.strip()), f"empty IMOD report {step.log}")
    issue = re.search(
        r"(?:(?:ERROR|FATAL|WARNING):|ABORTED|SEGMENTATION FAULT).*", log, re.I
    )
    if issue:
        raise ValueError(f"unsuccessful IMOD report {step.log}: {issue[0]}")
    n = len(angles)
    op = params.operation
    pitch = pitch_A
    out_xy = xy
    out_n = n
    motion: tuple[Shift, ...] = ()
    focus: tuple[Focus, ...] = ()
    dose: tuple[Dose, ...] = ()
    qc: list[Metric] = []
    if op == "alignframes":
        motion = _shifts(folder / "source.xf", log, params, n, qc)
        dose = _exposures(params, n)
        if dose:
            _motion_doses(log, dose, qc)
        w, h = xy[::-1] if params.sum_rotation_flip % 2 else xy
        out_xy = (w // params.sum_binning, h // params.sum_binning)
        out_n = 1
        pitch *= params.sum_binning
    elif op == "ctfplotter":
        focus = _fitted(folder, log, params, angles, qc)
    elif op == "ctfphaseflip":
        focus = _phase_model(log, params, pitch_A, angles, axis_deg, qc)
        out_n = len(focus)
    else:
        dose = _exposures(params, n)
        _filter_qc(log, dose, qc)
    for product in step.outputs:
        if product.endswith(".mrc"):
            qc.append(_image(folder / product, out_xy, out_n, pitch))
    inputs = ("source.mrc", "gain.mrc") if params.gain else ("source.mrc",)
    assets = tuple(
        Asset(path=role, sha256=digest(folder / role))
        for role in (*inputs, *files, step.log, *step.outputs)
    )
    return Report(
        operation=op,
        parameters=params,
        native_settings=native,
        xy=xy,
        pitch_A=pitch_A,
        angles=angles,
        axis_deg=axis_deg,
        motion=motion,
        defocus=focus,
        dose=dose,
        qc=tuple(qc),
        sources=assets,
    )
