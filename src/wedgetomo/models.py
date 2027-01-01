"""Versioned spatial, temporal and optical models in physical coordinates.

No native program, project database or device is needed to evaluate a model.
Field axes describe original nodes or coefficients. No resampling occurs on read.
"""

import math
from collections.abc import Mapping
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import Field, model_validator

from .fields import Block, Number
from .geometry import Point, require
from .interpolation import Axis
from .measured import XY, Angle, Name, Pair, Positive, Record, Sha

Blocks = Mapping[str, Block]
Time = Literal["frame", "group", "normalized", "s", "static"]
Rotation = Annotated[float, Field(ge=-360, le=360)]


def _rotation(deg: float) -> Pair:
    if deg % 90 == 0:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(deg / 90) % 4]
    angle = math.radians(deg)
    return math.cos(angle), math.sin(angle)


def _pair(x: float, y: float) -> Pair:
    require(math.isfinite(x) and math.isfinite(y), "nonfinite model coordinate")
    return float(x), float(y)


class Plane(Record):
    """Rotate the principal pitch tensor about the center of pixel samples."""

    frame: Name
    xy: XY
    principal_A: tuple[Positive, Positive]
    angle_deg: Rotation
    convention: Literal["column,row;R diag(pitch) R^T;center=(N-1)/2"] = (
        "column,row;R diag(pitch) R^T;center=(N-1)/2"
    )

    def _apply(self, x: float, y: float, *, inverse: bool) -> Pair:
        # Expand the symmetric tensor once. Two separate rotations can
        # move a true boundary point outside a measured field at 45°.
        c, s = _rotation(2 * self.angle_deg)
        a, b = self.principal_A
        if inverse:
            a, b = 1 / a, 1 / b
        mean, delta = a / 2 + b / 2, a / 2 - b / 2
        return _pair(
            (mean + delta * c) * x + delta * s * y,
            delta * s * x + (mean - delta * c) * y,
        )

    def physical(self, uv: Pair) -> Pair:
        w, h = self.xy
        return self._apply(uv[0] - (w - 1) / 2, uv[1] - (h - 1) / 2, inverse=False)

    def index(self, xy_A: Pair) -> Pair:
        w, h = self.xy
        u, v = self._apply(*xy_A, inverse=True)
        return _pair(u + (w - 1) / 2, v + (h - 1) / 2)


def _block(blocks: Blocks, key: str) -> Block:
    block = blocks.get(key)
    require(
        block is not None and block.spec.id == key, "missing or changed model block"
    )
    assert block is not None
    return block


def _reduce(values: Number, axis: Axis, point: float) -> Number:
    weights = axis.weights(point)
    if len(weights) == 1:
        return np.asarray(values[weights[0][0]], dtype=np.float64)
    if axis.basis == "natural-cubic":
        factors = np.fromiter((w for _, w in weights), dtype=np.float64)
        return np.asarray(
            np.tensordot(factors, values.astype(np.float64, copy=False), axes=1)
        )
    result = np.zeros(values.shape[1:], dtype=np.float64)
    for i, w in weights:
        result += w * values[i].astype(np.float64, copy=False)
    return result


class Grid(Record):
    """Two components over time, stored row, stored column. No axis guessing."""

    block: Sha
    time: Axis
    time_unit: Time
    y_A: Axis
    x_A: Axis
    components: Literal["xy", "UV"]
    unit: Literal["Å"] = "Å"

    @model_validator(mode="after")
    def support(self) -> Self:
        a, b = self.time.domain
        if self.time_unit == "static":
            require(
                self.time.basis == "constant" and a == b == 0,
                "static grid has time dependence",
            )
        if self.time_unit == "normalized":
            require(0 <= a <= b <= 1, "invalid normalized time range")
        if self.time_unit in ("frame", "group"):
            require(a >= 0, "negative frame or group index")
        return self

    def check(self, blocks: Blocks) -> Block:
        b = _block(blocks, self.block)
        require(
            b.spec.axes == ("time", "y", "x", self.components)
            and b.spec.shape
            == (len(self.time.knots), len(self.y_A.knots), len(self.x_A.knots), 2)
            and b.spec.unit == self.unit
            and b.spec.dtype in ("<f4", "<f8"),
            "incompatible grid shape, axes, precision or units",
        )
        return b

    def at(self, blocks: Blocks, xy_A: Pair, t: float = 0) -> Pair:
        value = self.check(blocks).decode()
        for a, q in ((self.time, t), (self.y_A, xy_A[1]), (self.x_A, xy_A[0])):
            value = _reduce(value, a, q)
        return _pair(value[0], value[1])


class Patch(Record):
    """Quadratic local displacement with a native pivot and normalization."""

    coefficients: Sha
    origin_A: Pair
    scale_A: tuple[Positive, Positive]
    x_domain_A: Pair
    y_domain_A: Pair
    basis: Literal["1,x,y,xx,xy,yy"] = "1,x,y,xx,xy,yy"

    @model_validator(mode="after")
    def domain(self) -> Self:
        require(
            all(a < b for a, b in (self.x_domain_A, self.y_domain_A)),
            "invalid patch domain",
        )
        return self

    def check(self, blocks: Blocks) -> Block:
        b = _block(blocks, self.coefficients)
        require(
            b.spec.shape == (6, 2)
            and b.spec.axes == ("term", "xy")
            and b.spec.unit == "Å"
            and b.spec.dtype in ("<f8", "<f4"),
            "incompatible patch coefficients",
        )
        return b

    def at(self, blocks: Blocks, xy_A: Pair) -> Pair:
        require(
            all(
                lo <= q <= hi
                for q, (lo, hi) in zip(
                    xy_A, (self.x_domain_A, self.y_domain_A), strict=True
                )
            ),
            "outside patch domain",
        )
        x, y = (
            (q - center) / pitch
            for q, center, pitch in zip(xy_A, self.origin_A, self.scale_A, strict=True)
        )
        terms = np.asarray((1.0, x, y, x * x, x * y, y * y))
        dx, dy = terms @ self.check(blocks).decode()
        return _pair(dx, dy)


class Alignment(Record):
    """Forward source metric to target metric with optional source-field residual."""

    source: Plane
    target: Plane
    matrix: tuple[float, float, float, float]
    pivot_A: Pair
    offset_A: Pair
    residual: Patch | Grid | None = None
    convention: Literal["M(p-pivot)+pivot+offset+residual(p)"] = (
        "M(p-pivot)+pivot+offset+residual(p)"
    )

    @model_validator(mode="after")
    def supported(self) -> Self:
        a, b, c, d = self.matrix
        scale = max(map(abs, self.matrix))
        det = a * d - b * c
        require(
            scale > 0 and math.isfinite(det) and abs(det) > 1e-12 * scale * scale,
            "singular or ill-conditioned affine",
        )
        require(self.source.frame != self.target.frame, "aliased detector frames")
        if isinstance(self.residual, Grid):
            require(
                self.residual.time_unit == "static"
                and self.residual.components == "xy",
                "expected static spatial displacement",
            )
        return self

    def forward(self, blocks: Blocks, uv: Pair) -> Pair:
        px, py = self.source.physical(uv)
        u, v = self.pivot_A
        x, y = px - u, py - v
        a, b, c, d = self.matrix
        dx, dy = self.offset_A
        if self.residual is not None:
            rx, ry = self.residual.at(blocks, (px, py))
            dx += rx
            dy += ry
        return self.target.index((a * x + b * y + u + dx, c * x + d * y + v + dy))

    def inverse(self, uv: Pair) -> Pair:
        require(self.residual is None, "no inverse for a local alignment")
        x, y = self.target.physical(uv)
        u, v = self.pivot_A
        x -= u + self.offset_A[0]
        y -= v + self.offset_A[1]
        a, b, c, d = self.matrix
        det = a * d - b * c
        return self.source.index(((d * x - b * y) / det + u, (a * y - c * x) / det + v))


class Motion(Record):
    global_grid: Grid
    local_grid: Grid | None = None
    direction: Literal["add-to-raw", "subtract-from-raw"]

    @model_validator(mode="after")
    def support(self) -> Self:
        require(self.global_grid.components == "xy", "expected XY trajectory")
        if self.local_grid:
            require(
                self.local_grid.components == "xy"
                and self.local_grid.time_unit in ("static", self.global_grid.time_unit),
                "incompatible local motion grid",
            )
            g, s = self.global_grid, self.local_grid
            axes = [(g.x_A, s.x_A), (g.y_A, s.y_A)]
            if s.time_unit != "static":
                axes.append((g.time, s.time))
            for a, b in axes:
                require(
                    max(a.domain[0], b.domain[0]) <= min(a.domain[1], b.domain[1]),
                    "disjoint motion domains",
                )
        return self

    def displacement(self, blocks: Blocks, xy_A: Pair, t: float) -> Pair:
        x, y = self.global_grid.at(blocks, xy_A, t)
        if self.local_grid:
            u, v = self.local_grid.at(
                blocks, xy_A, 0 if self.local_grid.time_unit == "static" else t
            )
            x, y = x + u, y + v
        return _pair(x, y) if self.direction == "add-to-raw" else _pair(-x, -y)


class Defocus(Record):
    surface: Grid
    azimuth_deg: Annotated[float, Field(ge=0, lt=180)]
    phase_rad: float | None = None
    convention: Literal["underfocus-positive,U-from-column-to-row"] = (
        "underfocus-positive,U-from-column-to-row"
    )

    @model_validator(mode="after")
    def components(self) -> Self:
        require(self.surface.components == "UV", "expected U and V defocus surfaces")
        return self

    def directional_A(
        self, blocks: Blocks, xy_A: Pair, t: float, azimuth_deg: float
    ) -> float:
        u, v = self.surface.at(blocks, xy_A, t)
        require(math.isfinite(azimuth_deg), "nonfinite azimuth")
        c, s = _rotation(azimuth_deg - self.azimuth_deg)
        return u * c * c + v * s * s


class Tilt(Record):
    """Rotate about a tilted Y axis, then rotate the projection in its plane."""

    nominal_deg: Angle
    refined_deg: Angle
    axis_deg: Rotation
    roll_deg: Rotation
    offset_A: Pair
    convention: Literal["xyz-right-handed,+z-to-x,axis-from-y"] = (
        "xyz-right-handed,+z-to-x,axis-from-y"
    )

    def project(self, xyz_A: Point) -> Pair:
        x, y, z = xyz_A
        c, s = _rotation(self.axis_deg)
        ct, st = _rotation(self.refined_deg)
        u, v = ct * (c * x + s * y) + st * z, c * y - s * x
        a, b = _rotation(self.axis_deg + self.roll_deg)
        return _pair(a * u - b * v + self.offset_A[0], b * u + a * v + self.offset_A[1])


class Weight(Record):
    """A dimensionless radial multiplier. No implied dose equation or application."""

    frequency_inv_A: Axis
    values: Sha
    state: Literal["estimated", "applied", "requested"]
    branch: Name

    @model_validator(mode="after")
    def support(self) -> Self:
        require(
            self.frequency_inv_A.knots[0] >= 0
            and self.frequency_inv_A.domain[0] >= 0
            and self.frequency_inv_A.basis in ("constant", "linear", "discrete"),
            "invalid spatial frequency table",
        )
        return self

    def check(self, blocks: Blocks) -> Number:
        b = _block(blocks, self.values)
        require(
            b.spec.shape == (len(self.frequency_inv_A.knots),)
            and b.spec.axes == ("frequency",)
            and b.spec.unit == "fraction"
            and b.spec.dtype in ("<f8", "<f4"),
            "incompatible weight table",
        )
        raw = b.decode().astype(np.float64, copy=False)
        require(np.all(raw >= 0), "negative view weight")
        return raw

    def at(self, blocks: Blocks, frequency_inv_A: float) -> float:
        values = self.check(blocks)
        return math.fsum(
            float(values[i]) * w
            for i, w in self.frequency_inv_A.weights(frequency_inv_A)
        )


class RejectionMask(Record):
    """One flag per original observation row. Retain every measurement."""

    observations: Sha
    flags: Sha
    reasons: tuple[tuple[Annotated[int, Field(ge=0)], Name], ...]
    convention: Literal["1=rejected,0=retained"] = "1=rejected,0=retained"

    def check(self, blocks: Blocks) -> None:
        n = _block(blocks, self.observations).spec.shape[0]
        b = _block(blocks, self.flags)
        require(
            b.spec.shape == (n,)
            and b.spec.axes == ("observation",)
            and b.spec.unit == "rejected"
            and b.spec.dtype == "|u1",
            "rejection mask does not match observations",
        )
        flags = b.decode().astype(np.uint8, copy=False)
        reasons = dict(self.reasons)
        require(
            np.all(flags <= 1)
            and len(reasons) == len(self.reasons)
            and set(reasons) == set(np.flatnonzero(flags)),
            "rejected observations need one reason each",
        )
