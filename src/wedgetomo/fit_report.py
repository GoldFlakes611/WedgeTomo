"""Check IMOD 5.1.12 Tiltalign reports for the fixed global P1 model."""

import math
import re
from statistics import fmean

import numpy as np
from numpy.typing import NDArray

from .bundle import Bundle
from .geometry import Point, require

REPROJECTION_ROUNDOFF = 0.00015
Moment = tuple[float, float]  # (mean, sample SD * sqrt((N - 1) / N))


def _centered_lengths(
    b: Bundle, centered: NDArray[np.float64], tracks: list[Point]
) -> list[float]:
    """Eliminate only the common translation of all eight points on each view."""
    views = b.selected()
    # Only for Tiltalign's internal residuals. IMOD_5-1-12 input_vars.cpp:62,215.
    degrees = np.array([v.angle_deg for v in views], dtype=np.float32)
    theta = (degrees * np.float32(0.0174532)).astype(np.float64)
    raw = np.array(tracks).reshape(8, 31, 3)
    x, y, z = centered.T[:, :, None]
    dx = x * np.cos(theta) + z * np.sin(theta) - raw[:, :, 0]
    dy = y - raw[:, :, 1]
    norms = np.hypot(dx - dx.mean(axis=0), dy - dy.mean(axis=0))
    return [float(v) for v in norms.ravel()]


def _rms(values: list[float]) -> float:
    return math.sqrt(fmean(v * v for v in values))


def _group_residuals(
    reported: list[float],
    measured: list[float],
    predicted: list[float],
    centered: list[float],
    overall: float,
    rms: float,
    *,
    by_view: bool,
) -> None:
    # IMOD reports means of vector lengths. Groups all have equal sizes.
    step = 0.005 if by_view else 0.00005
    groups = (
        [slice(i, None, 31) for i in range(31)]
        if by_view
        else [slice(31 * i, 31 * (i + 1)) for i in range(8)]
    )
    for value, group in zip(reported, groups, strict=True):
        require(
            0 <= value <= 0.16
            and abs(value - fmean(measured[group])) <= 0.0072 + step
            and abs(value - fmean(predicted[group])) <= 0.0015 + step
            and abs(value - fmean(centered[group])) <= REPROJECTION_ROUNDOFF + step,
            "group residual disagrees with model or vectors",
        )
    require(
        fmean(max(0.0, v - step) for v in reported) <= overall + 0.000051
        and fmean(reported) + step >= overall - 0.000051,
        "group residuals contradict global mean",
    )
    # Each group has equal size. Jensen supplies the lower bound, while
    # nonnegative lengths give sum(x²) <= sum(x)² within every group.
    lower = [max(0.0, v - step - 1e-6) for v in reported]
    upper = [v + step + 1e-6 for v in reported]
    size = len(measured) // len(reported)
    require(
        _rms(lower) <= rms + 1e-6 and rms - 1e-6 <= math.sqrt(size) * _rms(upper),
        "group residuals contradict final RMS",
    )


def _outlier_scores(scores: list[float], count: int) -> None:
    # IMOD emits descending global scores for a positive reporting criterion.
    # Their sum must be balanced by the unreported scores. Cauchy bounds the
    # latter's squared norm. The full vector has squared norm count - 1.
    minimum = [score - 0.005 for score in scores]
    unseen = count - len(scores)
    require(
        unseen > 0
        and scores == sorted(scores, reverse=True)
        and sum(z * z for z in minimum) + sum(minimum) ** 2 / unseen
        <= count - 1 + 0.01,
        "outlier residual scores contradict global dispersion or order",
    )


def _clip(
    vertices: list[Moment], slope: float, limit: float, *, upper: bool
) -> list[Moment]:
    """Intersect the polygon with mean + slope * scaled_SD <= (or >=) limit."""
    sign = 1 if upper else -1

    def side(p: Moment) -> float:
        return sign * (p[0] + slope * p[1] - limit)

    out: list[Moment] = []
    a = vertices[-1]
    for b in vertices:
        left, right = side(a), side(b)
        if (left <= 0) != (right <= 0):
            t = left / (left - right)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        if right <= 0:
            out.append(b)
        a = b
    require(out, "outlier residuals disagree with corresponding observations")
    return out


def _nearest(a: Moment, b: Moment) -> float:
    """Distance from the origin to the segment, including a single point."""
    x, y = b[0] - a[0], b[1] - a[1]
    size = x * x + y * y
    t = min(1.0, max(0.0, -(a[0] * x + a[1] * y) / size)) if size else 0.0
    return math.hypot(a[0] + t * x, a[1] + t * y)


def _individual_scores(
    lengths: list[float],
    scores: dict[int, float],
    mean: float,
    sd: float,
    rms: float,
    view_means: list[float],
    bead_means: list[float],
) -> None:
    """Require a single feasible mean, SD and RMS for the reported associations."""
    n = len(lengths)
    scale = math.sqrt((n - 1) / n)
    lo = max(0.0, mean - 0.000051, (rms - 1e-6) / math.sqrt(n))
    hi = min(rms + 1e-6, mean + 0.000051)
    for groups, step in ((view_means, 0.005001), (bead_means, 0.000051)):
        lo = max(lo, fmean(max(0.0, v - step) for v in groups))
        hi = min(hi, fmean(groups) + step)
    bottom = max(0.0, sd - 0.000501) * scale
    top = min(rms + 1e-6, (sd + 0.000501) * scale)
    require(lo <= hi and bottom <= top, "incompatible global residual bounds")
    poly = [(lo, bottom), (lo, top), (hi, top), (hi, bottom)]
    # Positive criterion 3 means every unreported point is below the same cutoff.
    unseen = max(v for i, v in enumerate(lengths) if i not in scores)
    poly = _clip(poly, 3.001 / scale, unseen - REPROJECTION_ROUNDOFF, upper=False)
    for index, z in scores.items():
        length = lengths[index]
        poly = _clip(
            poly, (z + 0.006) / scale, length - REPROJECTION_ROUNDOFF, upper=False
        )
        poly = _clip(
            poly, (z - 0.006) / scale, length + REPROJECTION_ROUNDOFF, upper=True
        )
    # In these coordinates RMS is radius. Its full range on a convex polygon
    # in the first quadrant spans the nearest edge and the farthest vertex.
    minimum = min(_nearest(poly[i - 1], point) for i, point in enumerate(poly))
    maximum = max(math.hypot(*point) for point in poly)
    require(
        minimum <= rms + 1e-6 and maximum >= rms - 1e-6,
        "individual outlier residuals contradict final RMS",
    )


def check_fit_report(
    log: str,
    b: Bundle,
    centered: NDArray[np.float64],
    tracks: list[Point],
    residuals: list[str],
    measured: list[float],
    predicted: list[float],
    mean: float,
    sd: float,
) -> None:
    lines = [" ".join(s.split()) for s in log.splitlines() if s.strip()]
    require(
        not re.search(r"points left out|leave-out error|cross-validation", log, re.I),
        "unexpected Tiltalign cross-validation, require CrossValidate 0",
    )
    settings = "View Rotation Tilt (+ incr.) Mag Comp Dmag Skew"
    fit = "view rotation tilt deltilt mag dmag skew resid-nm"
    xyz = "# X Y Z obj cont resid-nm"
    summary = "31 views, 0 geometric variables, 8 3-D points, 248 projection points"
    coordinate_title = "3-D point coordinates (with centroid zero)"
    midpoint = "Midpoint of Z range relative to centroid in Z:"
    require(
        all(
            lines.count(key) == 1
            for key in (
                settings,
                fit,
                xyz,
                summary,
                coordinate_title,
                "Opened NEW file: fit.xyz",
            )
        )
        and sum(s.startswith(midpoint) for s in lines) == 1
        and sum("geometric variables" in s for s in lines) == 1
        and sum("Residual error mean and sd:" in s for s in lines) == 1
        and not re.search(
            r"Projection skew|Beam tilt angle|local area|robust fitting", log, re.I
        )
        and [s for s in lines if "At minimum tilt" in s]
        == ["At minimum tilt, rotation angle is 0.00"],
        "inconsistent Tiltalign report",
    )
    mapping = lines.index(settings)
    table = lines.index(fit)
    coords = lines.index(xyz)
    mid = next(i for i, s in enumerate(lines) if s.startswith(midpoint))
    outlier = "# # # X Y X Y S.D."
    require(
        lines[:mapping]
        == [
            "Opened NEW file: fit.tlt",
            "Opened NEW file: fit.xtilt",
            "Opened NEW file: fit.xf",
            "Opened OLD file: angles.tlt",
            "Variable mappings",
        ]
        and lines[mapping + 1 : mapping + 32]
        == [f"{k}" + " fixed" * 6 for k in range(1, 32)]
        and mapping + 34 == lines.index(summary) == table - 3
        and lines[table - 2]
        == "Ratio of total measured values to all unknowns = 496/ 81 = 6.12"
        and lines[table - 1] == "At minimum tilt, rotation angle is 0.00"
        and lines.index(coordinate_title) == coords - 1 == table + 32
        and mid == coords + 9
        and re.fullmatch(re.escape(midpoint) + r" -?\d+\.\d{2}", lines[mid])
        and abs(
            float(lines[mid].split()[-1])
            - (np.max(centered[:, 2]) + np.min(centered[:, 2])) / 2
        )
        <= 0.006
        and lines[mid + 1 : mid + 6]
        == [
            "Opened NEW file: fit.resid",
            f"Residual error mean and sd: {mean:.4f} {sd:.3f} nm",
            "Projection points with large residuals (in pixels)",
            "obj cont view index coordinates residuals # of",
            outlier,
        ]
        and lines.index("Opened NEW file: fit.xyz") >= mid + 6,
        "unexpected free geometry, file or table extent in Tiltalign",
    )
    initial = re.fullmatch(
        r"Variable Metric minimization Initial F: (\d+\.\d{6})", lines[table - 5]
    )
    final = re.fullmatch(
        r"Number of cycles : (\d+) Final F : (\d+\.\d{6})", lines[table - 4]
    )
    if initial is None or final is None or not 0 <= int(final[1]) <= 1000:
        raise ValueError("invalid Tiltalign minimization report")
    # Final F is the RMS residual. The SD is printed as a sample statistic.
    weight = math.sqrt(247 / 248)
    low = math.hypot(max(0, mean - 0.00005), weight * max(0, sd - 0.0005))
    high = math.hypot(mean + 0.00005, weight * (sd + 0.0005))
    rms = float(final[2])
    lengths = _centered_lengths(b, centered, tracks)
    require(
        low - 1e-6 <= rms <= high + 1e-6
        and rms <= float(initial[1]) + 1e-6
        and (rms - 1e-6) / math.sqrt(248) <= mean + 0.000051
        and abs(_rms(lengths) - rms) <= REPROJECTION_ROUNDOFF + 1e-6
        and abs(fmean(lengths) - mean) <= REPROJECTION_ROUNDOFF + 0.000051,
        "Tiltalign final RMS contradicts residual statistics",
    )
    view_errors = []
    for k, (line, v) in enumerate(
        zip(lines[table + 1 : coords - 1], b.selected(), strict=True), 1
    ):
        words = line.split()
        values = list(map(float, words))
        require(
            len(values) == 8
            and re.fullmatch(r"\d+\.\d{2}", words[-1])
            and values[:-1] == [k, 0, v.angle_deg, 0, 1, 0, 0],
            f"wrong Tiltalign settings at {v.id}",
        )
        view_errors.append(values[-1])
    bead_errors = []
    for k, (line, pt) in enumerate(
        zip(lines[coords + 1 : mid], centered, strict=True), 1
    ):
        fields = list(map(float, line.split()))
        require(
            len(fields) == 7
            and re.fullmatch(r"\d+\.\d{4}", line.split()[-1])
            and fields[0] == k
            and fields[4:6] == [1, k]
            and all(abs(x - y) <= 0.006 for x, y in zip(fields[1:4], pt, strict=True)),
            "inconsistent Tiltalign coordinates",
        )
        bead_errors.append(fields[6])
    _group_residuals(view_errors, measured, predicted, lengths, mean, rms, by_view=True)
    _group_residuals(
        bead_errors, measured, predicted, lengths, mean, rms, by_view=False
    )
    # The advisory surface fit after fit.xyz does not change the solution.
    advisory = lines.index("Opened NEW file: fit.xyz")
    require(
        lines[advisory + 1 : advisory + 5]
        == [
            "SURFACE ANALYSIS:",
            "The following parameters are appropriate if fiducials are NOT on two surfaces:",
            "Fit of one plane to all fiducials:",
            "# of points = 8",
        ],
        "inconsistent Tiltalign surface fit",
    )
    advice = [
        "Mean residual",
        "Adjusted slope",
        "X axis tilt needed",
        "Incremental tilt angle change",
        "Total tilt angle change",
        "Unbinned thickness needed to contain centers of all fiducials",
        "Incremental unbinned shift needed to center range of fiducials in Z",
        "Total unbinned shift needed to center range of fiducials in Z",
    ]
    require(
        len(lines) == advisory + 5 + len(advice),
        "unexpected Tiltalign report length after surface fit",
    )
    for title, line in zip(advice, lines[advisory + 5 :], strict=True):
        key, _, value = line.partition(" = ")
        require(
            key == title and math.isfinite(float(value)),
            "unexpected Tiltalign advice or extra setting",
        )
    scores: dict[int, float] = {}
    for line in lines[mid + 6 : advisory]:
        obj, bead, view, x, y, rx, ry, score = line.split()
        i, j = int(bead) - 1, int(view) - 1
        require(
            obj == "1"
            and 0 <= i < 8
            and 0 <= j < 31
            and i * 31 + j not in scores
            and re.fullmatch(r"\d+\.\d{2}", score)
            and 3 <= float(score) <= 16,
            "invalid outlier identity or residual",
        )
        scores[i * 31 + j] = float(score)
        ref = list(map(float, residuals[1 + i * 31 + j].split()))
        require(
            ref == [float(x), float(y), j, float(rx), float(ry)],
            "outlier residual disagreement",
        )
    _outlier_scores(list(scores.values()), len(measured))
    _individual_scores(lengths, scores, mean, sd, rms, view_errors, bead_errors)
