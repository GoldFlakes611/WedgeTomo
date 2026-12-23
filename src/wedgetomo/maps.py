"""Read-only MRC2014 volume inspection on a single supported physical grid."""

import math
import struct
from pathlib import Path
from typing import Literal, Self

import mrcfile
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
        header = f.read(1024)
    require(len(header) == 1024 and header[208:212] == b"MAP ", "expected MRC2014 map")
    x, y, z, mode = struct.unpack_from("<4i", header)
    require(
        min(x, y, z) > 1
        and mode == 2
        and header[212:214] in (b"DA", b"DD")
        and struct.unpack_from("<i", header, 108)[0] in (20140, 20141)
        and struct.unpack_from("<ii", header, 88) == (1, 0)
        and path.stat().st_size == 1024 + 4 * x * y * z,
        "expected unextended little-endian float32 MRC2014 volume",
    )
    require(
        struct.unpack_from("<3i", header, 16) == (0, 0, 0)
        and struct.unpack_from("<3f", header, 196) == (0, 0, 0),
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
        angpix = sampling[0]
    if angpix is None or not math.isfinite(angpix) or angpix <= 0:
        raise ValueError("invalid map sampling")
    grid = Grid(shape_xyz=(x, y, z), angpix=angpix)
    lo, hi, binary = math.inf, -math.inf, True
    with mrcfile.mmap(path, mode="r") as mrc:
        for plane in mrc.data:
            require(np.isfinite(plane).all(), "nonfinite map")
            lo, hi = min(lo, float(plane.min())), max(hi, float(plane.max()))
            if mask:
                binary &= bool(np.all((plane == 0) | (plane == 1)))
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
