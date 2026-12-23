"""Physical mappings and bounded, lossless numerical records. No project dependency."""

import hashlib
import json
import math
import zlib
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Annotated, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from .geometry import Point, require
from .measured import Name, Pair, Positive, Record, Sha, Transform

MAX_BLOCK = 16 * 1024 * 1024
MAX_DECODED = 256 * 1024 * 1024
Number = NDArray[np.generic]
Dimension = Annotated[int, Field(ge=1, le=MAX_BLOCK)]
Precision = Literal["<f8", "<f4", "<i8", "<i4", "<u4", "<u2", "|u1"]


class ArraySpec(Record):
    """Checksum covers uncompressed C-order values, with explicit little endian dtype."""

    format: Literal["wedge.array/1"] = "wedge.array/1"
    dtype: Precision
    shape: tuple[Dimension, ...] = Field(min_length=1, max_length=8)
    axes: tuple[Name, ...]
    unit: Name
    encoding: Literal["raw", "zlib"]
    sha256: Sha

    @property
    def size(self) -> int:
        return int(math.prod(self.shape) * np.dtype(self.dtype).itemsize)

    @property
    def id(self) -> str:
        # Equal bytes can represent different units, layouts or quantities.
        text = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf8")).hexdigest()

    @model_validator(mode="after")
    def bounds(self) -> Self:
        require(
            len(self.axes) == len(self.shape) == len(set(self.axes)),
            "array needs one distinct label per axis",
        )
        require(self.size <= MAX_BLOCK, "numerical block exceeds size bound")
        return self


@dataclass(frozen=True)
class Block:
    spec: ArraySpec
    data: bytes

    @classmethod
    def pack(cls, values: Number, axes: tuple[str, ...], unit: str) -> Self:
        require(
            0 < values.nbytes <= MAX_BLOCK
            and 0 < values.ndim <= 8
            and values.dtype.kind in "iuf"
            and not values.dtype.metadata,
            "expected a bounded numeric array",
        )
        require(np.isfinite(values).all(), "nonfinite numerical block")
        dtype = values.dtype.newbyteorder("<")
        raw = values.astype(dtype, copy=False).tobytes(order="C")
        compressed = zlib.compress(raw, level=6)
        use_zlib = len(compressed) < len(raw)
        spec = ArraySpec.model_validate(
            dict(
                dtype=dtype.str,
                shape=values.shape,
                axes=axes,
                unit=unit,
                encoding="zlib" if use_zlib else "raw",
                sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
        return cls(spec, compressed if use_zlib else raw)

    def decode(self) -> Number:
        spec = ArraySpec.model_validate(self.spec)
        require(
            type(self.data) is bytes and 0 < len(self.data) <= spec.size,
            "invalid block length",
        )
        raw = self.data
        if spec.encoding == "zlib":
            decoder = zlib.decompressobj()
            try:
                raw = decoder.decompress(raw, spec.size + 1)
            except zlib.error as exc:
                raise ValueError("corrupt compressed block") from exc
            require(
                decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,
                "incomplete, trailing or oversized compressed block",
            )
        require(
            len(raw) == spec.size and hashlib.sha256(raw).hexdigest() == spec.sha256,
            "block size or checksum mismatch",
        )
        values = np.frombuffer(raw, dtype=spec.dtype).reshape(spec.shape)
        require(np.isfinite(values).all(), "nonfinite numerical block")
        return values


class Detector(Record):
    """The center of the zero-indexed pixel grid is the physical frame origin."""

    name: Name
    xy: tuple[Dimension, Dimension]
    angpix: Positive
    axes: Literal["+column,+row"] = "+column,+row"
    hand: Literal["right"] = "right"
    centers: Literal["(N-1)/2"] = "(N-1)/2"

    def centered(self, u: float, v: float) -> Pair:
        x, y = self.xy
        return (u - (x - 1) / 2) * self.angpix, (v - (y - 1) / 2) * self.angpix

    def index(self, x_A: float, y_A: float) -> Pair:
        x, y = self.xy
        return x_A / self.angpix + (x - 1) / 2, y_A / self.angpix + (y - 1) / 2


@lru_cache(maxsize=2048)
def _limits(
    first: float, step: float, count: int, pitch: float = 1.0, size: int = 1
) -> Pair:
    # Compute in exact binary rationals, then round once to the caller's
    # coordinate representation. Subtracting two rounded physical values can
    # otherwise exclude an exact corner or admit a point just past it.
    origin = Fraction(first)
    end = origin + (count - 1) * Fraction(step)
    center = Fraction(size - 1, 2)
    try:
        lower = float(origin / Fraction(pitch) + center)
        upper = float(end / Fraction(pitch) + center)
    except OverflowError as exc:
        raise ValueError("displacement knots are not representable") from exc
    require(lower < upper, "displacement knots are not representable")
    return lower, upper


class Displacement(Record):
    """Forward displacement in Å at regularly spaced, inclusive XY knots."""

    block: Sha
    start_A: Pair
    step_A: tuple[Positive, Positive]
    shape_yx: tuple[Dimension, Dimension]
    basis: Literal["bilinear"] = "bilinear"
    axes: Literal["y,x,xy"] = "y,x,xy"
    domain: Literal["source-centered-A"] = "source-centered-A"
    boundary: Literal["closed-error-outside"] = "closed-error-outside"
    direction: Literal["forward"] = "forward"

    @model_validator(mode="after")
    def domain_size(self) -> Self:
        require(min(self.shape_yx) >= 2, "field needs two or more knots per axis")
        for first, delta, n in zip(
            self.start_A, self.step_A, reversed(self.shape_yx), strict=True
        ):
            _, end = _limits(first, delta, n)
            require(
                math.isfinite(end) and first + delta > first and end - delta < end,
                "displacement knots are not representable",
            )
        return self

    def point(self, detector: Detector, u: float, v: float) -> Pair:
        """Compare in the caller's index frame before converting back to Å."""
        centered = detector.centered(u, v)
        result = []
        for index, value, n, first, step, count in zip(
            (u, v),
            centered,
            detector.xy,
            self.start_A,
            self.step_A,
            reversed(self.shape_yx),
            strict=True,
        ):
            _, last = _limits(first, step, count)
            low, high = _limits(first, step, count, detector.angpix, n)
            require(low <= index <= high, "outside displacement domain")
            if index == low:
                value = first
            elif index == high:
                value = last
            result.append(min(last, max(first, value)))
        return result[0], result[1]

    def check(self, spec: ArraySpec) -> None:
        require(
            spec.id == self.block
            and spec.shape == (*self.shape_yx, 2)
            and spec.axes == ("y", "x", "xy")
            and spec.unit == "Å"
            and spec.dtype in ("<f8", "<f4"),
            "incompatible displacement block",
        )

    def at(self, p: Pair, values: Block) -> Pair:
        self.check(values.spec)
        grid = values.decode()
        indices = []
        for coordinate, origin, spacing, count in zip(
            p, self.start_A, self.step_A, reversed(self.shape_yx), strict=True
        ):
            _, end = _limits(origin, spacing, count)
            require(origin <= coordinate <= end, "outside displacement domain")
            t = (coordinate - origin) / spacing if coordinate != end else count - 1
            t = min(t, count - 1)
            left = min(math.floor(t), count - 2)
            indices.append((left, t - left))
        (i, u), (j, v) = indices
        corners = grid[j : j + 2, i : i + 2].astype(np.float64)
        row = (1 - u) * corners[:, 0] + u * corners[:, 1]
        dx, dy = (1 - v) * row[0] + v * row[1]
        return float(dx), float(dy)


class Mapping(Record):
    """Independent of whether the mapping has already been applied to pixels."""

    source: Detector
    target: Detector
    rigid: Transform
    local: Displacement | None = None
    convention: Literal["rotate-then-shift-plus-source-field"] = (
        "rotate-then-shift-plus-source-field"
    )

    @model_validator(mode="after")
    def distinct(self) -> Self:
        require(
            self.source.name != self.target.name,
            "source and target frames must be distinct",
        )
        return self

    def forward(self, u: float, v: float, block: Block | None = None) -> Pair:
        """Input index to output index. Rigid translations are in target pixels."""
        p = self.source.centered(u, v)
        q = self.target.angpix
        x, y = self.rigid.forward(p[0] / q, p[1] / q)
        if self.local:
            if block is None:
                raise ValueError("missing local model")
            dx, dy = self.local.at(self.local.point(self.source, u, v), block)
            x += dx / q
            y += dy / q
        else:
            require(block is None, "unexpected local block")
        return self.target.index(x * q, y * q)

    def inverse(self, u: float, v: float) -> Pair:
        require(self.local is None, "no inverse defined for a local model")
        q = self.target.angpix
        x, y = self.target.centered(u, v)
        a, b = self.rigid.inverse(x / q, y / q)
        return self.source.index(a * q, b * q)


def projection(angle_deg: float) -> tuple[float, ...]:
    """Row-major 2×4 matrix for centered specimen Å to aligned detector Å."""
    require(math.isfinite(angle_deg) and abs(angle_deg) <= 90, "invalid tilt angle")
    r = math.radians(angle_deg)
    return (math.cos(r), 0.0, math.sin(r), 0.0, 0.0, 1.0, 0.0, 0.0)


def project_A(matrix: tuple[float, ...], xyz: Point) -> Pair:
    require(
        len(matrix) == 8 and all(map(math.isfinite, (*matrix, *xyz))),
        "invalid projection",
    )
    x, y, z = xyz
    a, b, c, d, e, f, g, h = matrix
    return a * x + b * y + c * z + d, e * x + f * y + g * z + h
