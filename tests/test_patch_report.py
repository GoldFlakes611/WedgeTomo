"""Self-contained single-plane control with one known outlier."""

import math

import numpy as np
import pytest

from wedgetomo import patch_metrics, patch_report


def planar_report():
    lines = [
        "Opened NEW file: fit.tlt",
        "Opened NEW file: fit.xtilt",
        "Opened NEW file: fit.xf",
        "Opened OLD file: angles.tlt",
        "Variable mappings",
        "View Rotation Tilt (+ incr.) Mag Comp Dmag Skew",
        *(f"{v} rot 1 fixed fixed fixed fixed fixed" for v in range(1, 42)),
        "Variable Metric minimization Initial F: 1.100000",
        "Cycle 10 0.400000",
        "Number of cycles : 12 Final F : 0.390000",
        "Starting robust fitting with 8 weight groups: 4 view groups in 2 rings",
        "Total cycles for robust fitting: 52 Final F : 0.350000",
        "Final mean and max weight change 0.0000 0.0045",
        "984 weights: 0 are 0, 0 are < .1, 0 are < .2, 0 ( 0.0%) are < .5",
        "41 views, 1 geometric variables, 24 3-D points, 984 projection points",
        "Ratio of total measured values to all unknowns = 1968/ 150 = 13.12",
        "At minimum tilt, rotation angle is -90.00",
        "view rotation tilt deltilt mag dmag skew resid-nm",
    ]
    # 983 norms at 0.4 nm and one at 1.4 nm. Their sample variance is 1/984.
    tilt = np.arange(-40.0, 41.0, 2)
    residuals = np.zeros((24, 41, 5))
    residuals[:, :, 2] = np.arange(41)
    residuals[:, :, 3] = 0.4
    residuals[0, 0] = [70.0, 50.0, 0.0, 1.4, 0.0]
    errors = residuals[:, :, 3]
    for j, t in enumerate(tilt):
        lines.append(
            f"{j + 1} -90.0 {t:.1f} 0.00 1.0000 0.0000 0.00 {0.4 + (j == 0) / 24:.2f}"
        )
    lines.extend(
        ["3-D point coordinates (with centroid zero)", "# X Y Z obj cont resid-nm"]
    )
    points = np.array(
        [(100 + 10 * x, 80 + 20 * y, 1.0) for y in range(4) for x in range(6)]
    )
    for i, (x, y, _z) in enumerate(points):
        lines.append(
            f"{i + 1} {x - 125:.2f} {y - 110:.2f} 0.00 1 {i + 1} {0.4 + (i == 0) / 41:.4f}"
        )
    lines.extend(
        [
            "Midpoint of Z range relative to centroid in Z: 0.00",
            "Opened NEW file: fit.resid",
            "Residual error mean and sd: 0.401 0.032 nm",
            "Residual error weighted mean: 0.401 nm",
            "Projection points with large residuals (in pixels)",
            "obj cont view index coordinates residuals # of",
            "# # # X Y X Y S.D. Weights",
            f"1 1 1 70.00 50.00 1.40 0.00 {983 / math.sqrt(984):.2f} 1.0000",
            "Opened NEW file: fit.xyz",
            "SURFACE ANALYSIS:",
            "The following parameters are appropriate if fiducials are NOT on two surfaces:",
            "Fit of one plane to all fiducials:",
            "# of points = 24",
            "Mean residual = 0.00",
            "Adjusted slope = 0.0000",
            "X axis tilt needed = 0.00",
            "Incremental tilt angle change = 0.00",
            "Total tilt angle change = 0.00",
            "Unbinned thickness needed to contain centers of all fiducials = 0",
            "Incremental unbinned shift needed to center range of fiducials in Z = 1.0",
            "Total unbinned shift needed to center range of fiducials in Z = 1.0",
        ]
    )
    return "\n".join(lines), (
        errors,
        -90.0,
        tilt,
        points,
        residuals,
        patch_metrics.BinaryCheck(errors, 1.1, 0.39),
    )


def test_planar_fit():
    text, args = planar_report()
    assert patch_report.validate(text, *args)["native_weighted_nm"] == 0.401


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("0.401 nm", "98.7654 nm"),
        ("0.401 nm", "0.800 nm"),
        ("0 are 0", "1024 are 0"),
        ("0.0%", "1.0%"),
        ("0.0000 0.0045", "0.3000 0.4000"),
        ("Final mean and max weight change 0.0000 0.0045", ""),
        ("fitting: 52", "fitting: 0"),
        ("fitting: 52", "fitting: 9999"),
        ("Initial F: 1.100000", "Initial F: 1.200000"),
        ("0.350000", "0.100000"),
        ("0.350000", "9.350000"),
        ("0.4244", "0.4350"),
        ("0.44", "0.45"),
        ("31.34 1.0000", "31.40 1.0000"),
        ("31.34 1.0000", "31.34 0.0100"),
        ("Cycle 10", "Cycle 20"),
        (
            "41 views,",
            "41 views, 2 geometric variables, 16 3-D points, 656 projection points\n41 views,",
        ),
        ("centroid in Z: 0.00", "centroid in Z: 0.02"),
        ("70.00 50.00", "73.00 55.00"),
        ("1.40 0.00", "-1.40 0.00"),
        ("1 1 1 70.00", "1 2 1 70.00"),
        ("S.D. Weights", "S.D."),
        ("Adjusted slope = 0.0000", ""),
        ("Adjusted slope = 0.0000", "Adjusted slope = 0.0003"),
        ("# of points = 24", "# of points = 23"),
        ("centers of all fiducials = 0", "centers of all fiducials = 2"),
        ("in Z = 1.0", "in Z = -1.0"),
        ("0.0000 0.00 0.44", "0.0010 0.00 0.44"),
    ],
)
def test_contradictory_patch_reports(old, new):
    text, args = planar_report()
    assert old in text
    with pytest.raises(ValueError):
        patch_report.validate(text.replace(old, new), *args)


def test_binary_frame_and_least_squares_control():
    angles = np.arange(-40.0, 41.0, 2.0)
    phi = np.deg2rad(93.5)
    rotation = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    points = np.random.default_rng(95013).uniform(
        [-110, -120, -16], [110, 120, 16], size=(24, 3)
    )
    tracks = np.empty((24, 41, 2))
    for j, t in enumerate(angles):
        theta = np.deg2rad(t)
        x, y, z = points.T
        sample = np.stack([x * np.cos(theta) + z * np.sin(theta), y])
        tracks[:, j] = np.linalg.solve(rotation, sample).T + [
            227 + j / 10,
            162 - j / 20,
        ]
    angles_by_view = np.broadcast_to(rotation, (41, 2, 2))
    table = np.zeros((24, 41, 5))
    table[:, :, :2] = np.round(tracks, 2)
    table[:, :, 2] = np.arange(41)

    def evaluate():
        return patch_metrics.binary_check(points, tracks, angles_by_view, angles, table)

    result = evaluate()
    assert result.initial < 0.0004 and result.minimum < 0.0004
    assert result.lengths.max() < 0.0004
    for col in (0, 1, 3, 4):
        table[0, 0, col] += 0.02
        with pytest.raises(ValueError, match="binary tracks"):
            evaluate()
        table[0, 0, col] -= 0.02


def test_weight_exponents_and_histogram():
    lengths = np.array([[0.75, 0.25]])
    known = {(0, 0): 0.25, (0, 1): 1.0}
    bins = (0, 0, 0, 1, 1)
    # 1/2 and 1 are the square roots. F uses the original weights.
    cost = math.sqrt(((0.75 / 2) ** 2 + 0.25**2) / 2)
    mean = (0.75 / 2 + 0.25) / 1.5
    patch_metrics.check_robust(lengths, bins, known, mean, 0.00005, cost)
    with pytest.raises(ValueError, match="weighted residual"):
        patch_metrics.check_robust(
            lengths, bins, known, (0.75 / 4 + 0.25) / 1.25, 0.00005, cost
        )
    with pytest.raises(ValueError, match="objective"):
        patch_metrics.check_robust(lengths, bins, known, mean, 0.00005, cost / 2)
    with pytest.raises(ValueError, match="weight counts"):
        patch_metrics.check_robust(lengths, (0, 0, 0, 0, 2), known, mean, 0.00005, cost)


def test_absolute_reports_keep_original_location_for_text_only(tmp_path):
    from wedgetomo.measured_alignment import reported_directory

    attempt = "3" * 32
    original = tmp_path / "original  project" / "runs" / attempt
    logs = {
        "pre.log": "\n FORMATTED  ro  file opened: coarse.xg",
        "newstack.log": "\n FORMATTED  ro  file opened: total.xf",
    }
    assert reported_directory(logs, attempt, str(original)) is None
    logs["pre.log"] = logs["pre.log"].replace("coarse.xg", str(original / "coarse.xg"))
    assert reported_directory(logs, attempt, str(original)) == original
    assert not original.exists()
    for wrong in (
        None,
        "runs/" + attempt,
        str(original.parent / "other"),
        str(original / ".." / attempt),
    ):
        with pytest.raises(ValueError, match="Newstack working directory"):
            reported_directory(logs, attempt, wrong)


def test_both_statistics_require_common_weights():
    lengths = np.array([[0.25, 0.75]])
    bins = (0, 0, 0, 0, 2)
    # At mean 0.46 the ratio of square-root weights is 21/29.
    # The largest possible RMS is 0.423. Reversing the ratio gives a
    # minimum above 0.53. Each value below passes the separate bounds.
    for mean, cost in [(0.46, 0.50), (0.54, 0.45)]:
        with pytest.raises(ValueError, match="common weights"):
            patch_metrics.check_robust(lengths, bins, {}, mean, 0.00005, cost)


def test_attainable_robust_reports_with_rounded_boundary_weights():
    rng = np.random.default_rng(11187)
    for count in (12, 24, 984):
        lengths = rng.uniform(0.01, 1.25, count)
        w = np.ones(count)
        w[: count // 2] = rng.random(count // 2)
        w[:6] = [0.0, 0.00001, 0.09999, 0.10001, 0.19999, 0.50001]
        edges = np.array(
            [0, (w == 0).sum(), *(sum(w < x) for x in (0.1, 0.2, 0.5)), count]
        )
        bins = tuple(np.diff(edges).tolist())
        mean = np.average(lengths, weights=np.sqrt(w))
        cost = np.sqrt(np.mean(w * lengths**2))
        for k in (0, 5, count // 2, count):
            known = {(0, i): round(float(w[i]), 4) for i in range(k)}
            patch_metrics.check_robust(
                lengths[None, :], bins, known, round(mean, 4), 0.00005, round(cost, 6)
            )
