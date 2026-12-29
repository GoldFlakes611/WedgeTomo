"""Stream MRC2014 samples without guessing detector, projection or volume semantics."""

import hashlib
import math
import os
import struct
from collections.abc import Iterator
from typing import BinaryIO, Literal

import numpy as np

from .geometry import Point, require
from .measured import Positive, Record, Sha
from .pixelio import MAX_PLANES, Samples, read_at

Role = Literal["movie", "views", "counts", "gain", "volume"]
Order = Literal["<", ">"]
Triple = tuple[int, int, int]
Pitch = tuple[Positive, Positive, Positive]
SCALARS = {0: "i1", 1: "i2", 2: "f4", 6: "u2", 12: "f2"}
# Width of each SerialEM compact section field in bytes, in flag order.
SERI = (2, 6, 4, 2, 2, 4, 2, 4, 2, 4, 2)
BAND = 4 * 1024**2


def _xyz(values: Triple, axes: Triple) -> Triple:
    return values[axes.index(1)], values[axes.index(2)], values[axes.index(3)]


class Extended(Record):
    kind: Literal["SERI"] = "SERI"
    size: int
    sha256: Sha
    bytes_per_section: int
    flags: int
    section_tilts_deg: tuple[float, ...] | None


class Header(Record):
    """Grid intervals and physical origins are XYZ. Integer starts follow storage axes."""

    format: Literal["wedge.mrc2014/1"] = "wedge.mrc2014/1"
    header_sha256: Sha
    role: Role
    version: int
    mode: int
    byte_order: Order
    dimensions_crs: Triple
    axes_crs: Triple
    shape_xyz: Triple
    starts_crs: Triple
    grid_xyz: Triple
    pitch_xyz_A: Pitch
    origin_xyz_A: Point
    first_xyz_A: Point
    origin_basis: Literal["origin", "starts", "zero"]
    space_group: int
    imod_flags: int | None
    extended: Extended | None

    @property
    def offset(self) -> int:
        return 1024 + (self.extended.size if self.extended else 0)

    def physical(self, crs: Point) -> Point:
        """XYZ position of a point in a volume. Sections of a movie are times."""
        require(self.role == "volume", "only a volume has a physical depth coordinate")
        require(
            all(0 <= q <= n - 1 for q, n in zip(crs, self.dimensions_crs, strict=True)),
            "point outside MRC lattice",
        )

        def position(i: int) -> float:
            return (
                self.first_xyz_A[i]
                + self.pitch_xyz_A[i] * crs[self.axes_crs.index(i + 1)]
            )

        return position(0), position(1), position(2)

    def bands(self, stream: BinaryIO, section: int) -> Iterator[tuple[int, Samples]]:
        """Starting stored row and an unscaled little-endian band, in file order."""
        w, h, n = self.dimensions_crs
        require(0 <= section < n, "missing MRC section")
        dtype = np.dtype(self.byte_order + SCALARS[self.mode])
        stride = w * dtype.itemsize
        step = max(1, BAND // stride)
        for row in range(0, h, step):
            raw = read_at(
                stream,
                self.offset + (section * h + row) * stride,
                min(step, h - row) * stride,
            )
            data = np.frombuffer(raw, dtype=dtype).reshape(-1, w)
            require(np.isfinite(data).all(), "nonfinite MRC sample")
            yield row, data.astype(dtype.newbyteorder("<"), copy=False)


def _extension(
    source: BinaryIO, header: bytes, order: Order, n: int, size: int
) -> Extended | None:
    tag = header[104:108]
    if size == 0:
        require(tag in (b"    ", b"\0" * 4), "extension declared without bytes")
        return None
    require(
        tag == b"SERI" and 0 < size <= 16 * 1024**2 and size % 4 == 0,
        "unsupported MRC extended header or byte length",
    )
    stride, flags = struct.unpack_from(order + "2h", header, 128)
    expected = sum(b for i, b in enumerate(SERI) if flags & (1 << i))
    require(
        0 < flags < (1 << len(SERI)) and stride == expected and stride * n <= size,
        "incorrect SerialEM section metadata layout",
    )
    raw = read_at(source, 1024, size)
    tilts = None
    if flags & 1:
        tilts = tuple(
            struct.unpack_from(order + "h", raw, i * stride)[0] / 100 for i in range(n)
        )
    return Extended(
        size=size,
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes_per_section=stride,
        flags=flags,
        section_tilts_deg=tilts,
    )


def read_header(source: BinaryIO, role: Role) -> Header:
    """Validate a supported layout before seeking any pixels."""
    h = read_at(source, 0, 1024)
    stamp = h[212:216]
    require(
        h[208:212] == b"MAP " and stamp in (b"DD\0\0", b"DA\0\0", b"\x11\x11\0\0"),
        "expected MRC MAP identifier and known machine stamp",
    )
    order: Order = ">" if stamp[0] == 17 else "<"
    version = struct.unpack_from(order + "i", h, 108)[0]
    require(version in (20140, 20141), "expected MRC2014 version")
    w, r, n, mode = struct.unpack_from(order + "4i", h)
    require(mode in SCALARS, "unsupported MRC mode")
    require(
        0 < min(w, r) <= max(w, r) <= 16384 and 0 < n <= MAX_PLANES,
        "unsupported MRC dimensions",
    )
    starts = struct.unpack_from(order + "3i", h, 16)
    grid = struct.unpack_from(order + "3i", h, 28)
    cell = struct.unpack_from(order + "3f", h, 40)
    angles = struct.unpack_from(order + "3f", h, 52)
    axes = struct.unpack_from(order + "3i", h, 64)
    require(
        sorted(axes) == [1, 2, 3] and angles == (90.0, 90.0, 90.0),
        "invalid MRC axes or nonorthogonal grid",
    )
    require(
        all(math.isfinite(v) and v > 0 for v in cell) and min(grid) > 0,
        "invalid MRC sampling",
    )
    pitch = (cell[0] / grid[0], cell[1] / grid[1], cell[2] / grid[2])
    ispg, extra = struct.unpack_from(order + "2i", h, 88)
    if role == "volume":
        require(
            ispg in (0, 1) and n > 1 and grid[2] > 1, "expected a single MRC volume"
        )
    else:
        require(ispg == 0 and axes[2] == 3, "expected MRC image sections with XY axes")
        if role == "gain":
            require(n == 1 and mode in (2, 12), "expected one floating point gain")
        if role == "counts":
            require(mode == 6, "expected unscaled mode 6 event counts")
    sig, flags = struct.unpack_from(order + "2I", h, 152)
    imod = flags if sig == 1146047817 else None
    if mode == 0 and imod is not None:
        require(imod & 1 and not imod & 16, "unsupported unsigned or packed IMOD bytes")
    origin = struct.unpack_from(order + "3f", h, 196)
    require(all(map(math.isfinite, origin)), "nonfinite MRC origin")
    require(
        not (any(starts) and any(origin)), "ambiguous MRC origin and nonzero starts"
    )
    start_xyz = _xyz(starts, axes)
    first = (
        (start_xyz[0] * pitch[0], start_xyz[1] * pitch[1], start_xyz[2] * pitch[2])
        if any(starts)
        else origin
    )
    require(
        0 <= struct.unpack_from(order + "i", h, 220)[0] <= 10, "invalid MRC label count"
    )
    size = os.fstat(source.fileno()).st_size
    require(
        size == 1024 + extra + w * r * n * np.dtype(SCALARS[mode]).itemsize,
        "truncated or excess MRC bytes",
    )
    extended = _extension(source, h, order, n, extra)
    return Header(
        header_sha256=hashlib.sha256(h).hexdigest(),
        role=role,
        version=version,
        mode=mode,
        byte_order=order,
        dimensions_crs=(w, r, n),
        axes_crs=axes,
        shape_xyz=_xyz((w, r, n), axes),
        starts_crs=starts,
        grid_xyz=grid,
        pitch_xyz_A=pitch,
        origin_xyz_A=origin,
        first_xyz_A=first,
        origin_basis="starts" if any(starts) else ("origin" if any(origin) else "zero"),
        space_group=ispg,
        imod_flags=imod,
        extended=extended,
    )
