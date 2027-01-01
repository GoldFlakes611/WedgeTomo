"""Evaluate one coordinate in a bounded grid without fitting a replacement model."""

import math
from bisect import bisect_right
from itertools import pairwise
from typing import Literal, Self

from pydantic import Field, model_validator

from .geometry import require
from .measured import Pair, Record

Weights = tuple[tuple[int, float], ...]


class Axis(Record):
    """Exact grid coordinates and closed validity interval in declared units."""

    knots: tuple[float, ...] = Field(min_length=1, max_length=65536)
    domain: Pair
    basis: Literal[
        "constant",
        "discrete",
        "linear",
        "natural-cubic",
        "cubic-coefficients-repeated-ends",
    ]

    @model_validator(mode="after")
    def supported(self) -> Self:
        x = self.knots
        lo, hi = self.domain
        require(lo <= hi, "reversed model domain")
        if self.basis == "constant":
            require(len(x) == 1 and lo <= x[0] <= hi, "expected one constant knot")
            return self
        require(
            len(x) >= 2
            and x[0] <= lo <= hi <= x[-1]
            and all(a < b and math.isfinite(b - a) for a, b in pairwise(x)),
            "unordered knots or unsupported domain",
        )
        if self.basis == "cubic-coefficients-repeated-ends":
            require(
                all(
                    math.isclose(b - a, x[1] - x[0], rel_tol=1e-12)
                    for a, b in pairwise(x)
                ),
                "cardinal coefficients need uniform spacing",
            )
        return self

    def weights(self, point: float) -> Weights:
        """Pairs of zero-based knot index and basis weight. Never extrapolate."""
        require(
            math.isfinite(point) and self.domain[0] <= point <= self.domain[1],
            "outside model validity domain",
        )
        if self.basis == "constant":
            return ((0, 1.0),)
        x = self.knots
        j = bisect_right(x, point) - 1
        if self.basis == "discrete":
            require(x[j] == point, "no measurement between discrete samples")
            return ((j, 1.0),)
        if x[j] == point and self.basis != "cubic-coefficients-repeated-ends":
            return ((j, 1.0),)
        i = min(j, len(x) - 2)
        u = (point - x[i]) / (x[i + 1] - x[i])
        v = 1 - u
        if self.basis == "linear":
            return ((i, v), (i + 1, u))
        if self.basis == "natural-cubic":
            return _natural(x, i, u)
        # Raw B-spline coefficients differ from interpolating samples, even
        # on the knots. Repeat the endpoint coefficient outside each edge.
        return (
            (max(0, i - 1), v**3 / 6),
            (i, (4 - 6 * u**2 + 3 * u**3) / 6),
            (i + 1, (4 - 6 * v**2 + 3 * v**3) / 6),
            (min(len(x) - 1, i + 2), u**3 / 6),
        )


def _natural(x: tuple[float, ...], i: int, u: float) -> Weights:
    """Linear-time natural spline weights, including nonuniform time samples.

    The curvature system is symmetric tridiagonal. Solve once with the
    evaluation weights on its right, then apply the transposed divided
    differences to obtain weights on samples. End curvatures vanish.
    """
    # Uniform coordinate scaling leaves the weights invariant. Normalize
    # before squaring lengths to avoid overflow or loss of curvature.
    h = [b - a for a, b in pairwise(x)]
    spacing = max(h)
    h = [v / spacing for v in h]
    require(min(h) > 0 and min(h) ** 2 > 0, "unrepresentable spline spacing range")
    v = 1 - u
    w = [0.0] * len(x)
    w[i], w[i + 1] = v, u
    if len(x) > 2:
        d = [2 * (a + b) for a, b in pairwise(h)]
        r = [0.0] * len(d)
        if i:
            r[i - 1] = (v**3 - v) * h[i] ** 2
        if i < len(d):
            r[i] = (u**3 - u) * h[i] ** 2
        for k in range(1, len(d)):
            scale = h[k] / d[k - 1]
            d[k] -= scale * h[k]
            r[k] -= scale * r[k - 1]
        for k in reversed(range(len(d))):
            if k + 1 < len(d):
                r[k] -= h[k + 1] * r[k + 1]
            r[k] /= d[k]
            left, right = r[k] / h[k], r[k] / h[k + 1]
            w[k] += left
            w[k + 1] -= left + right
            w[k + 2] += right
    require(all(map(math.isfinite, w)), "unstable spline scale")
    return tuple(enumerate(w))
