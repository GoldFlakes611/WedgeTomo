"""Analytic and randomized checks of the necessary residual-report bounds."""

import math
import statistics
import struct

import numpy as np
import pytest

from wedgetomo import alignment
from wedgetomo.bundle import Bundle
from wedgetomo.fit_report import (
    _centered_lengths,
    _group_residuals,
    _individual_scores,
    _nearest,
    _outlier_scores,
)


def single(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def test_translation_free_reprojection(bundle):
    b = Bundle.parse((bundle / "bundle.json").read_text())
    ideal = np.array(b.landmarks_A[:8]) / b.pixel_A
    radians = [single(v.angle_deg * single(0.0174532)) for v in b.selected()]
    observations = []
    for x, y, z in ideal:
        for j, view in enumerate(b.selected()):
            dx, dy = b.expected_shift(view)
            u = x * math.cos(radians[j]) + z * math.sin(radians[j])
            observations.append((u - dx + 80, y - dy + 80, j))
    assert max(_centered_lengths(b, ideal, observations)) < 1e-10
    # Perturb only bead 3 in Z. Centering subtracts 1/8 of its projected
    # shift on every row, leaving 7/8 on bead 3 and -1/8 elsewhere.
    moved = ideal.copy()
    moved[3, 2] += 0.12
    got = _centered_lengths(b, moved, observations)
    for i in range(8):
        for j, theta in enumerate(radians):
            z = abs(0.12 * math.sin(theta))
            assert abs(got[i * 31 + j] - z * (7 if i == 3 else 1) / 8) < 1e-10


def test_native_track_rounding_and_angle(bundle):
    b = Bundle.parse((bundle / "bundle.json").read_text())
    ideal = np.array(b.landmarks_A[:8]) / b.pixel_A
    tracks = [
        (single(u + 0.5), single(v + 0.5), j)
        for i in range(8)
        for j, view in enumerate(b.selected())
        for u, v in [view.tracks_px[i]]
    ]

    def first(theta):
        xs, ys = [], []
        for i, (x, y, z) in enumerate(ideal):
            u, v, _ = tracks[31 * i]
            xs.append(x * math.cos(theta) + z * math.sin(theta) - u)
            ys.append(y - v)
        return math.hypot(xs[0] - sum(xs) / 8, ys[0] - sum(ys) / 8)

    got = _centered_lengths(b, ideal, tracks)[0]
    assert abs(got - first(single(-60 * single(0.0174532)))) < 1e-10
    assert abs(got - first(-math.pi / 3)) > 0.00015


def test_feasible_radius():
    assert _nearest((3, 4), (3, 4)) == 5
    assert _nearest((1, 0), (0, 1)) == pytest.approx(1 / math.sqrt(2))
    assert _nearest((3, 4), (6, 7)) == 5
    assert _nearest((6, 7), (3, 4)) == 5


def test_rms_intervals_and_largest_possible_score():
    # Exactly one nonzero norm. It attains the sharp upper bound on
    # both the RMS at fixed group totals and the standardized residual.
    n = 248
    lengths = [0.031] + [0.0] * (n - 1)
    mean = round(sum(lengths) / n, 4)
    rms = round(0.031 / math.sqrt(n), 6)
    args = ([0.001] + [0] * 7, lengths, lengths, lengths, mean)
    _group_residuals(*args, rms, by_view=False)
    for impossible in (rms * 2, rms / 20):
        with pytest.raises(ValueError, match="RMS"):
            _group_residuals(*args, impossible, by_view=False)
    top = round((n - 1) / math.sqrt(n), 2)
    _outlier_scores([top], n)
    reported = (mean, round(statistics.stdev(lengths), 3), rms, [0] * 31, args[0])
    _individual_scores(lengths, {0: top}, *reported)
    for scores in ({0: 10.0}, {1: top}, {}):
        with pytest.raises(ValueError, match="outlier"):
            _individual_scores(lengths, scores, *reported)
    for wrong in ([top + 0.01], [top, 3.0], [3.0, 3.01], [3.0] * n):
        with pytest.raises(ValueError, match="dispersion"):
            _outlier_scores(wrong, n)


def test_consistent_rounded_statistics():
    rng = np.random.default_rng(23781)
    for scale in np.linspace(1e-5, 0.02, 32):
        # Shift the dispersion and sparsity of the large-residual tail.
        r = rng.uniform(0, scale, (8, 31))
        r[rng.uniform(0, 1, r.shape) < 0.03] *= 5
        values = r.flatten().tolist()
        mean = statistics.mean(values)
        sd = statistics.stdev(values)
        rms = round(float(np.linalg.norm(r)) / math.sqrt(r.size), 6)
        scores = [(v - mean) / sd for v in values if v - mean > 3 * sd]
        _outlier_scores(
            sorted([round(s, 2) for s in scores], reverse=True), len(values)
        )
        _individual_scores(
            values,
            {
                i: round((v - mean) / sd, 2)
                for i, v in enumerate(values)
                if v - mean > 3 * sd
            },
            round(mean, 4),
            round(sd, 3),
            rms,
            np.round(r.mean(axis=0), 2).tolist(),
            np.round(r.mean(axis=1), 4).tolist(),
        )
        for view, averages in [(False, r.mean(axis=1)), (True, r.mean(axis=0))]:
            printed = np.round(averages, 2 if view else 4).tolist()
            _group_residuals(
                printed, values, values, values, round(mean, 4), rms, by_view=view
            )


def test_alignment_control_replay(tmp_path):
    # Only the exact older controls may omit CrossValidate, only on replay.
    name = "fit.in"
    controls = {name: alignment.FIT}
    path = tmp_path / name
    old = alignment.FIT.removesuffix("CrossValidate 0\n")
    assert old != alignment.FIT
    path.write_text(old)
    alignment._check_controls(tmp_path, controls, replay=True)
    with pytest.raises(ValueError, match="changed alignment control"):
        alignment._check_controls(tmp_path, controls, replay=False)
    for wrong in (
        old + "CrossValidate 1\n",
        old + "CrossValidate 2\n",
        old[:-1],
        old + "\n",
    ):
        path.write_text(wrong)
        with pytest.raises(ValueError, match="changed alignment control"):
            alignment._check_controls(tmp_path, controls, replay=True)
