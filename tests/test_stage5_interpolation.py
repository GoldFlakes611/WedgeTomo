"""Analytical, independent checks on uneven knot locations and spline bases."""

import math

import numpy as np
import pytest

from wedgetomo.interpolation import Axis


def sample(axis, values, point):
    return math.fsum(values[i] * w for i, w in axis.weights(point))


def test_natural_boundary_conditions_and_unequal_time():
    # Natural cubic interpolant to x^3 truncated at two derivative jumps.
    # 6x - 9(x-2)+ + 3(x-6)+ vanishes at 0 and 6.
    x = (0.0, 0.25, 2.0, 4.5, 6.0)

    def truth(t):
        return 4 + 2 * t + t**3 - 1.5 * max(t - 2, 0) ** 3

    values = tuple(map(truth, x))
    a = Axis(knots=x, domain=(0.0, 6.0), basis="natural-cubic")
    for t in (*x, *np.linspace(0, 6, 97), 0.003, 4.125, 5.999):
        assert sample(a, values, t) == pytest.approx(truth(t), abs=1e-10, rel=0)
    for t in (-1e-12, math.nextafter(6, 7), float("nan")):
        with pytest.raises(ValueError, match="domain"):
            a.weights(t)
    assert (
        abs(sample(a.model_copy(update={"basis": "linear"}), values, 1) - truth(1))
        > 0.5
    )


def test_warp_three_samples_are_not_cardinal_coefficients():
    knots = (0.0, 0.5, 1.0)
    data = (3.0, -2.0, 7.0)
    axis = Axis(knots=knots, domain=(0.0, 1.0), basis="natural-cubic")
    coefficients = Axis(
        knots=knots, domain=(0.0, 1.0), basis="cubic-coefficients-repeated-ends"
    )
    for t in (0.0, 0.125, 0.25, 0.5, 0.675, 1.0):
        # Independent closed form for three temporal nodes with natural ends.
        r = 2 * min(t, 1 - t)
        expected = (3 if t < 0.5 else 7) * (1 - r) - 2 * r + 3.5 * (r**3 - r)
        assert sample(axis, data, t) == pytest.approx(expected, abs=1e-12, rel=0)
    assert sample(coefficients, data, 0) == pytest.approx(13 / 6, abs=1e-12, rel=0)
    assert sample(coefficients, data, 0.5) == pytest.approx(2 / 6, abs=1e-12, rel=0)
    assert sample(coefficients, data, 1) == pytest.approx(33 / 6, abs=1e-12, rel=0)
    # At 1/4 the four centered cubic basis integrals are 1:23:23:1.
    assert sample(coefficients, data, 0.25) == pytest.approx(
        (24 * 3 - 23 * 2 + 7) / 48, abs=1e-12, rel=0
    )


def test_validity_and_identity():
    a = Axis(knots=(2.0,), domain=(-10.0, 10.0), basis="constant")
    assert a.weights(-10.0) == a.weights(10.0) == ((0, 1.0),)
    d = Axis(knots=(0.0, 1.0, 4.0), domain=(0.5, 4.0), basis="discrete")
    assert d.weights(1.0) == ((1, 1.0),)
    with pytest.raises(ValueError, match="domain"):
        d.weights(0.0)
    with pytest.raises(ValueError, match="discrete"):
        d.weights(3.0)
    for basis, knots, domain in [
        ("linear", (2, 2, 3), (2, 3)),
        ("natural-cubic", (2, 1), (1, 2)),
        ("constant", (1,), (2, 3)),
        ("linear", (1, 2), (0, 2)),
        ("cubic-coefficients-repeated-ends", (1, 2, 4), (1, 4)),
    ]:
        with pytest.raises(ValueError):
            Axis(knots=knots, domain=domain, basis=basis)


@pytest.mark.parametrize("unit", [1.0e-170, 1.0e170])
def test_time_unit_scaling_does_not_change_curvature(unit):
    t = Axis(knots=(0.0, unit, 2 * unit), domain=(0.0, 2 * unit), basis="natural-cubic")
    # Zero second derivative at endpoints. At half step add 0.5(0.5³−0.5).
    assert sample(t, (1.0, 0.0, 1.0), 0.5 * unit) == pytest.approx(
        0.3125, abs=1e-12, rel=0
    )
