"""Cross-check the ordered IMOD 5.1.12 single-plane robust fit report."""

import math
import re

import numpy as np
from numpy.typing import NDArray

from .fit_report import _outlier_scores
from .geometry import require
from .patch_metrics import ACCUMULATION, DEVIATION, LENGTH, BinaryCheck, check_robust
from .storage import Record

Floats = NDArray[np.float64]
ROUNDING = math.sqrt(2) * 0.005  # components in the two-decimal residual file


class Lines:
    """Match complete nonblank lines and consume every declaration exactly once."""

    def __init__(self, text: str) -> None:
        self.lines = [" ".join(s.split()) for s in text.splitlines() if s.strip()]
        self.i = 0

    @property
    def current(self) -> str:
        return self.lines[self.i] if self.i < len(self.lines) else ""

    def read(self, pattern: str) -> tuple[str, ...]:
        m = re.fullmatch(pattern, self.current)
        if m is None:
            raise ValueError(
                f"unexpected fit report at line {self.i + 1}, expected {pattern}"
            )
        self.i += 1
        return m.groups()

    def expect(self, literal: str) -> None:
        self.read(re.escape(literal))

    def number(self, label: str, decimals: int = 2) -> float:
        value = float(self.read(re.escape(label) + rf" (-?\d+\.\d{{{decimals}}})")[0])
        require(math.isfinite(value), "nonfinite fit report")
        return value


def _solve(lines: Lines, model: BinaryCheck) -> tuple[tuple[int, ...], float]:
    for file in ("fit.tlt", "fit.xtilt", "fit.xf"):
        lines.expect(f"Opened NEW file: {file}")
    lines.expect("Opened OLD file: angles.tlt")
    lines.expect("Variable mappings")
    lines.expect("View Rotation Tilt (+ incr.) Mag Comp Dmag Skew")
    for i in range(1, 42):
        lines.expect(f"{i} rot 1 fixed fixed fixed fixed fixed")
    initial = lines.number("Variable Metric minimization Initial F:", 6)
    steps: list[float] = []
    while lines.current.startswith("Cycle"):
        steps.append(lines.number(f"Cycle {10 * (len(steps) + 1)}", 6))
    cycles, final = lines.read(r"Number of cycles : (\d+) Final F : (\d+\.\d{6})")
    require(
        0 < int(cycles) <= 1000
        and len(steps) == int(cycles) // 10
        and 0 <= float(final) <= initial
        and all(
            v >= w
            for v, w in zip([initial, *steps], [*steps, float(final)], strict=True)
        )
        and abs(initial - model.initial) <= 0.0005
        and abs(float(final) - model.minimum) <= 0.0005
        and (int(cycles) % 10 != 0 or float(final) == steps[-1]),
        "contradictory minimization report",
    )
    lines.expect(
        "Starting robust fitting with 8 weight groups: 4 view groups in 2 rings"
    )
    robust, cost = lines.read(
        r"Total cycles for robust fitting: (\d+) Final F : (\d+\.\d{6})"
    )
    mean, largest = map(
        float, lines.read(r"Final mean and max weight change (\d+\.\d{4}) (\d+\.\d{4})")
    )
    counts = lines.read(
        r"984 weights: (\d+) are 0, (\d+) are < \.1, (\d+) are < \.2, (\d+) \( ?(\d+\.\d)%\) are < \.5"
    )
    zero, small, low, half = map(int, counts[:4])
    require(
        0 < int(robust) <= 3000
        and 0 < float(cost) <= 2 * float(final) + 0.000002
        and (half > 0 or mean == 0.0)
        and math.isfinite(float(cost))
        and 0 <= mean <= largest <= 1
        and (mean <= 0.001 or largest <= 0.01)
        # 12 points in each ring, with at most three below 0.5 per view.
        and 0 <= zero <= small <= low <= half <= 2 * 3 * 41
        and zero < 984
        and abs(float(counts[4]) - 100 * half / 984) <= 0.050001,
        "contradictory robust fit report",
    )
    lines.expect(
        "41 views, 1 geometric variables, 24 3-D points, 984 projection points"
    )
    lines.expect("Ratio of total measured values to all unknowns = 1968/ 150 = 13.12")
    return (zero, small - zero, low - small, half - low, 984 - half), float(cost)


def _surface(lines: Lines, points: Floats) -> None:
    """Fit z = a*x + b*y + c to the binary coordinates, including stored Z shift."""
    x, y, z = points.T
    design = np.column_stack((x, y, np.ones_like(x)))
    coef, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
    require(rank == 3, "singular diagnostic surface")
    dev = z - design @ coef
    a, b, _ = coef
    alpha = math.atan(b)
    slope = a / (math.cos(alpha) - b * math.sin(alpha))
    change = -math.degrees(math.atan(slope))
    shift = float((dev.min() + dev.max()) / 2 + z.mean())
    lines.expect("SURFACE ANALYSIS:")
    lines.expect(
        "The following parameters are appropriate if fiducials are NOT on two surfaces:"
    )
    lines.expect("Fit of one plane to all fiducials:")
    lines.expect("# of points = 24")
    require(
        abs(lines.number("Mean residual =") - np.mean(np.abs(dev))) <= 0.0051
        and abs(lines.number("Adjusted slope =", 4) - slope) <= 0.000052
        and abs(lines.number("X axis tilt needed =") + math.degrees(alpha)) <= 0.0051,
        "surface report disagrees with patch coordinates",
    )
    increment = lines.number("Incremental tilt angle change =")
    require(
        increment == lines.number("Total tilt angle change =")
        and abs(increment - change) <= 0.0051,
        "contradictory tilt recommendation",
    )
    thickness = int(
        lines.read(
            r"Unbinned thickness needed to contain centers of all fiducials = (\d+)"
        )[0]
    )
    label = " unbinned shift needed to center range of fiducials in Z ="
    correction = lines.number("Incremental" + label, 1)
    require(
        abs(thickness - np.ptp(dev)) <= 0.5001
        and lines.number("Total" + label, 1) == correction
        and abs(correction - shift) <= 0.0501
        and not lines.current,
        "wrong surface thickness, shift or extra parameters",
    )


def _outliers(
    lines: Lines,
    residuals: Floats,
    mean: float,
    sd: float,
    binary: Floats,
) -> dict[tuple[int, int], float]:
    lines.expect("Projection points with large residuals (in pixels)")
    lines.expect("obj cont view index coordinates residuals # of")
    lines.expect("# # # X Y X Y S.D. Weights")
    norms = np.linalg.norm(residuals[:, :, 3:], axis=-1)
    seen = np.zeros(norms.shape, dtype=bool)
    expected_mean = float(binary.mean())
    expected_sd = float(binary.std(ddof=1))
    entries: dict[tuple[int, int], float] = {}
    scores = []
    while not lines.current.startswith("Opened NEW file:"):
        contour, view, *values = lines.read(
            r"1 (\d+) (\d+)" + r" (-?\d+\.\d{2})" * 5 + r" (\d+\.\d{4})"
        )
        i, j = int(contour) - 1, int(view) - 1
        x, y, dx, dy, score, w = map(float, values)
        require(
            0 <= i < 24
            and 0 <= j < 41
            and not seen[i, j]
            and 3 <= score
            and math.isfinite(score)
            and 0 <= w <= 1
            and np.array_equal(residuals[i, j], [x, y, j, dx, dy])
            and abs(binary[i, j] - expected_mean - expected_sd * score)
            <= 2 * LENGTH
            + DEVIATION * score
            + 0.00501 * (expected_sd + DEVIATION)
            + ACCUMULATION
            and abs(norms[i, j] - mean - sd * score)
            <= ROUNDING + 0.000501 * (1 + score) + 0.005001 * sd,
            "large residual disagrees with measured track or statistics",
        )
        seen[i, j] = True
        entries[i, j] = w
        scores.append(score)
    _outlier_scores(scores, norms.size)
    for view_index in range(41):
        require(
            sum(j == view_index and w < 0.4999499 for (_, j), w in entries.items())
            <= 6,
            "too many small robust weights in one view",
        )
    require(
        np.all(seen | (norms <= mean + 3 * sd + ROUNDING + 0.00201))
        and np.all(
            seen
            | (
                binary
                <= expected_mean
                + 3 * expected_sd
                + 2 * LENGTH
                + 3 * DEVIATION
                + ACCUMULATION
            )
        ),
        "missing large residual",
    )
    return entries


def _printed(text: str) -> tuple[float, float]:
    value = float(text)
    places = len(text.split(".")[1])
    require(
        places == (4 if value < 0.3 else 3) or value == 0.3,
        "unexpected residual precision",
    )
    return value, 0.5 * 10 ** (-places)


def validate(
    text: str,
    errors: Floats,
    axis: float,
    tilt: Floats,
    points: Floats,
    residuals: Floats,
    model: BinaryCheck,
) -> Record:
    lines = Lines(text)
    bins, cost = _solve(lines, model)
    by_view = []
    by_patch = []
    binary = model.lengths
    require(
        abs(lines.number("At minimum tilt, rotation angle is") - axis) <= 0.005001,
        "contradictory reported rotation",
    )
    lines.expect("view rotation tilt deltilt mag dmag skew resid-nm")
    for j in range(41):
        rot, ang, res = map(
            float,
            lines.read(
                rf"{j + 1} (-?\d+\.\d) (-?\d+\.\d) -?0\.00 1\.0000 -?0\.0000 -?0\.00 (\d+\.\d\d)"
            ),
        )
        require(
            abs(rot - axis) <= 0.05001
            and abs(ang - tilt[j]) <= 0.05001
            and abs(res - errors[:, j].mean()) <= 0.025
            and abs(res - binary[:, j].mean()) <= 0.005 + LENGTH + ACCUMULATION,
            "rotation table contradicts the global solution",
        )
        by_view.append(res)
    lines.expect("3-D point coordinates (with centroid zero)")
    lines.expect("# X Y Z obj cont resid-nm")
    centered = points - points.mean(axis=0)
    for i in range(24):
        x, y, z, err = map(
            float,
            lines.read(
                str(i + 1) + r" (-?\d+\.\d{2})" * 3 + rf" 1 {i + 1} (\d+\.\d{{4}})"
            ),
        )
        require(
            np.max(abs(centered[i] - [x, y, z])) <= 0.0051
            and abs(err - errors[i].mean()) <= 0.02005
            and abs(err - binary[i].mean()) <= 0.00005 + LENGTH + ACCUMULATION,
            "printed 3-D point report disagrees with the native solution",
        )
        by_patch.append(err)
    midpoint = (np.min(centered[:, 2]) + np.max(centered[:, 2])) / 2
    require(
        abs(lines.number("Midpoint of Z range relative to centroid in Z:") - midpoint)
        <= 0.0051,
        "wrong midpoint of reported Z range",
    )
    lines.expect("Opened NEW file: fit.resid")
    text_mean, text_sd = lines.read(
        r"Residual error mean and sd: (\d+\.\d{3,4}) (\d+\.\d{3}) nm"
    )
    mean, half = _printed(text_mean)
    sd = float(text_sd)
    weighted, w_half = _printed(
        lines.read(r"Residual error weighted mean: (\d+\.\d{3,4}) nm")[0]
    )
    require(
        abs(mean - binary.mean()) <= half + LENGTH + ACCUMULATION
        and abs(sd - binary.std(ddof=1)) <= 0.0005 + DEVIATION + ACCUMULATION
        and abs(np.mean(by_view) - mean) <= 0.005 + half + ACCUMULATION
        and abs(np.mean(by_patch) - mean) <= 0.00005 + half + ACCUMULATION
        and abs(np.mean(by_view) - np.mean(by_patch)) <= 0.00505 + ACCUMULATION,
        "binary model, patch means and view means disagree",
    )
    native = np.linalg.norm(residuals[:, :, 3:], axis=-1)
    require(
        all(math.isfinite(a) and a >= 0 for a in (mean, sd, weighted))
        and abs(mean - errors.mean()) <= 0.020
        and abs(sd - errors.std(ddof=1)) <= 0.020
        and abs(mean - native.mean()) <= ROUNDING + 0.000501
        and abs(sd - native.std(ddof=1)) <= ROUNDING * math.sqrt(984 / 983) + 0.000501,
        "fit statistics disagree with signed observations",
    )
    known = _outliers(lines, residuals, mean, sd, binary)
    check_robust(binary, bins, known, weighted, w_half, cost)
    lines.expect("Opened NEW file: fit.xyz")
    _surface(lines, points)
    return {"native_mean_nm": mean, "native_sd_nm": sd, "native_weighted_nm": weighted}
