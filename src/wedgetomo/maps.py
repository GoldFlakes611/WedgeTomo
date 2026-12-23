"""Read-only MRC2014 volume inspection on a single supported physical grid."""

import math
import os
import struct
from pathlib import Path
from typing import BinaryIO, Literal, Self

import numpy as np
from pydantic import model_validator

from .geometry import require
from .measured import Positive, Record, Size


class Grid(Record):
    shape_xyz: tuple[Size, Size, Size]
    angpix: Positive
    axes: Literal["XYZ"] = "XYZ"
    origin_A: tuple[float, float, float] = (0.0, 0.0, 0.0)
    coordinates: Literal["right-handed-xyz-centered"] = "right-handed-xyz-centered"


class Density(Record):
    mrc_version: int
    grid: Grid
    values: Literal["density", "binary", "soft"]
    minimum: float
    maximum: float
    sampling_source: Literal["header", "supplied"]

    @model_validator(mode="after")
    def bounds(self) -> Self:
        require(
            self.mrc_version in (20140, 20141) and min(self.grid.shape_xyz) > 1,
            "expected MRC2014 density grid",
        )
        require(self.minimum < self.maximum, "density range must be increasing")
        if self.values != "density":
            require(
                0 <= self.minimum and self.maximum <= 1, "mask values must be in [0,1]"
            )
        if self.values == "binary":
            require(
                self.minimum == 0 and self.maximum == 1, "binary mask must span 0 and 1"
            )
        return self


def inspect(path: Path, *, mask: bool, angpix: float | None = None) -> Density:
    """No implicit axis changes, re-centering, thresholding or resampling."""
    with path.open("rb") as f:
        return inspect_stream(f, mask=mask, angpix=angpix)


def inspect_stream(
    source: BinaryIO,
    *,
    mask: bool,
    angpix: float | None = None,
    origin_A: tuple[float, float, float] = (0.0, 0.0, 0.0),
    preserve_pitch: bool = False,
) -> Density:
    """Verify the header and all density samples on the same open file."""
    source.seek(0)
    header = source.read(1024)
    require(len(header) == 1024 and header[208:212] == b"MAP ", "expected MRC2014 map")
    x, y, z, mode = struct.unpack_from("<4i", header)
    require(
        min(x, y, z) > 1
        and mode == 2
        and header[212:214] in (b"DA", b"DD")
        and struct.unpack_from("<i", header, 108)[0] in (20140, 20141)
        and struct.unpack_from("<ii", header, 88) == (1, 0)
        and os.fstat(source.fileno()).st_size == 1024 + 4 * x * y * z,
        "expected unextended little-endian float32 MRC2014 volume",
    )
    require(
        struct.unpack_from("<3i", header, 16) == (0, 0, 0)
        and all(
            math.isfinite(x) and math.isclose(x, y, rel_tol=1e-7)
            for x, y in zip(
                struct.unpack_from("<3f", header, 196), origin_A, strict=True
            )
        ),
        "unsupported map origin or start",
    )
    require(
        struct.unpack_from("<3i", header, 64) == (1, 2, 3)
        and struct.unpack_from("<3i", header, 28) == (x, y, z)
        and struct.unpack_from("<3f", header, 52) == (90, 90, 90)
        and not any(header[96:108] + header[112:196]),
        "unsupported axes, grid or extra metadata",
    )
    lengths = struct.unpack_from("<3f", header, 40)
    sampling = [v / n for v, n in zip(lengths, (x, y, z), strict=True)]
    supplied = not any(lengths)
    if supplied:
        require(angpix is not None, "missing sampling, supply angpix in Å/voxel")
    else:
        if angpix is None:
            angpix = sampling[0]
        require(
            math.isclose(min(sampling), max(sampling), rel_tol=1e-6)
            and all(math.isclose(a, angpix, rel_tol=1e-6) for a in sampling),
            "conflicting or anisotropic sampling",
        )
        # A float32 cell length divided by a grid size rarely recovers
        # the exact decimal calibration declared in an intake ledger.
        if not preserve_pitch:
            angpix = sampling[0]
    if angpix is None or not math.isfinite(angpix) or angpix <= 0:
        raise ValueError("invalid map sampling")
    grid = Grid(shape_xyz=(x, y, z), angpix=angpix, origin_A=origin_A)
    lo, hi, binary = math.inf, -math.inf, True
    remaining = x * y * z * 4
    while remaining:
        chunk = source.read(min(remaining, 8 * 1024 * 1024))
        require(chunk and len(chunk) % 4 == 0, "truncated map")
        remaining -= len(chunk)
        samples = np.frombuffer(chunk, dtype="<f4")
        require(np.isfinite(samples).all(), "nonfinite map")
        lo, hi = min(lo, float(samples.min())), max(hi, float(samples.max()))
        if mask:
            binary &= bool(np.all((samples == 0) | (samples == 1)))
    require(not source.read(1), "trailing map data")
    require(lo < hi, "empty or constant map")
    if mask:
        require(0 <= lo and hi <= 1, "mask values must be in [0,1]")
    return Density(
        mrc_version=struct.unpack_from("<i", header, 108)[0],
        grid=grid,
        values=("binary" if binary else "soft") if mask else "density",
        minimum=lo,
        maximum=hi,
        sampling_source="supplied" if supplied else "header",
    )


def compatible(a: Grid, b: Grid, *, same_shape: bool = True) -> None:
    require(math.isclose(a.angpix, b.angpix, rel_tol=1e-6), "map sampling mismatch")
    require(not same_shape or a.shape_xyz == b.shape_xyz, "map dimensions mismatch")
    require(
        a.axes == b.axes
        and a.origin_A == b.origin_A
        and a.coordinates == b.coordinates,
        "map frame mismatch",
    )
