"""Bounded detector and projection I/O. All planes are stored as [row, column]."""

import hashlib
import math
import os
import struct
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, BinaryIO, Literal

import numpy as np
from numpy.typing import NDArray

from .geometry import require

if TYPE_CHECKING:
    from .science import Gain

Samples = NDArray[
    np.int8 | np.uint8 | np.int16 | np.uint16 | np.float16 | np.float32 | np.float64
]
Plane = NDArray[np.float32] | NDArray[np.uint16]
Float = NDArray[np.float32]
Scale = NDArray[np.float64]
XY = tuple[int, int]
MAX_PIXELS = 8192 * 8192
MAX_PLANES = 4096
TIFF = "2026.12.12"
CODECS = "2026.11.11"


def library(name: Literal["imagecodecs", "tifffile"]) -> ModuleType:
    version = CODECS if name == "imagecodecs" else TIFF
    try:
        module = import_module(name)
    except (ImportError, OSError) as exc:
        raise ValueError(
            f"Install the detectors extra with {name} {version} on Python 3.12+"
        ) from exc
    require(
        module.__version__ == version, f"unsupported {name} version, require {version}"
    )
    return module


def bounds(xy: XY, planes: int) -> None:
    require(
        1 < min(xy) <= max(xy) <= 16384
        and math.prod(xy) <= MAX_PIXELS
        and 0 < planes <= MAX_PLANES,
        "unsupported detector dimensions or frame count",
    )


def plane_sha256(pixels: NDArray[np.generic]) -> str:
    """Digest over unmodified stored samples in contiguous little-endian row order."""
    return hashlib.sha256(np.ascontiguousarray(pixels).view(np.uint8)).hexdigest()


def read_at(source: BinaryIO, start: int, size: int) -> bytes:
    source.seek(start)
    block = source.read(size)
    require(len(block) == size, "truncated pixel file")
    return block


def _pitch(xy: XY, angpix: float, header: bytes) -> None:
    mx, my, mz = struct.unpack_from("<3i", header, 28)
    cell = struct.unpack_from("<3f", header, 40)
    require(
        (mx, my, mz) == (*xy, 1)
        and all(
            math.isclose(c / n, angpix, rel_tol=1e-6)
            for c, n in zip(cell, (mx, my, mz), strict=True)
        ),
        "unexpected MRC sampling or grid",
    )


def mrc_header(
    source: BinaryIO, xy: XY, count: int, angpix: float, *, mode: int = 2
) -> None:
    """Image stack profile, no volume, in-file normalization or extended header."""
    bounds(xy, count)
    require(mode in (2, 6), "unsupported MRC mode")
    header = read_at(source, 0, 1024)
    require(
        struct.unpack_from("<4i", header) == (*xy, count, mode)
        and header[208:212] == b"MAP "
        and header[212:216] in (b"DD\0\0", b"DA\0\0")
        and struct.unpack_from("<i", header, 108)[0] in (20140, 20141)
        and struct.unpack_from("<ii", header, 88) == (0, 0)
        and not any(header[96:108] + header[112:196])
        and os.fstat(source.fileno()).st_size
        == 1024 + math.prod(xy) * count * (4 if mode == 2 else 2),
        "expected exact little-endian unextended MRC2014 image stack, check frame count, mode and length",
    )
    require(
        struct.unpack_from("<3i", header, 64) == (1, 2, 3)
        and struct.unpack_from("<3f", header, 52) == (90, 90, 90)
        and struct.unpack_from("<3i", header, 16) == (0, 0, 0)
        and struct.unpack_from("<3f", header, 196) == (0, 0, 0),
        "unsupported MRC axes or origin",
    )
    _pitch(xy, angpix, header)


def mrc_planes(
    source: BinaryIO, xy: XY, count: int, angpix: float, *, mode: int = 2
) -> Iterator[Plane]:
    mrc_header(source, xy, count, angpix, mode=mode)
    dtype = np.dtype("<f4" if mode == 2 else "<u2")
    size = math.prod(xy) * dtype.itemsize
    for i in range(count):
        plane = np.frombuffer(
            read_at(source, 1024 + i * size, size), dtype=dtype
        ).reshape(xy[::-1])
        require(np.isfinite(plane).all(), "nonfinite MRC plane")
        yield plane


def _layout(
    xy: XY,
    count: int,
    angpix: float,
    mode: int,
    volume: bool,
    origin_A: tuple[float, float, float] | None,
    *,
    streamed_counts: bool = False,
) -> bytearray:
    if streamed_counts:
        require(
            mode == 6
            and xy in ((4096, 4096), (8192, 8192), (16384, 16384))
            and 0 < count <= MAX_PLANES,
            "invalid streamed count grid",
        )
    else:
        bounds(xy, count)
    require(
        mode in (2, 6) and math.isfinite(angpix) and angpix > 0, "invalid output grid"
    )
    require(not volume or (mode == 2 and count > 1), "invalid volume type")
    grid = (*xy, count if volume else 1)
    h = bytearray(1024)
    struct.pack_into("<4i", h, 0, *xy, count, mode)
    struct.pack_into("<3i", h, 28, *grid)
    struct.pack_into("<3f", h, 40, *(n * angpix for n in grid))
    struct.pack_into("<3f", h, 52, 90, 90, 90)
    struct.pack_into("<3i", h, 64, 1, 2, 3)
    struct.pack_into("<i", h, 88, int(volume))
    if origin_A is not None:
        require(
            volume and all(math.isfinite(v) for v in origin_A),
            "expected a finite volume origin",
        )
        struct.pack_into("<3f", h, 196, *origin_A)
    struct.pack_into("<i", h, 108, 20141)
    h[208:216] = b"MAP DD\0\0"
    return h


def generated_layout(
    header: bytes,
    xy: XY,
    count: int,
    angpix: float,
    *,
    mode: int = 2,
    origin_A: tuple[float, float, float] | None = None,
) -> None:
    """Validate all deterministic fields except independently verified statistics."""
    expected = _layout(xy, count, angpix, mode, origin_A is not None, origin_A)
    expected[76:88] = header[76:88]
    expected[216:220] = header[216:220]
    require(
        len(header) == 1024 and expected == header, "unexpected generated MRC header"
    )


@dataclass
class _Statistics:
    low: float = math.inf
    high: float = -math.inf
    total: float = 0.0
    squares: float = 0.0

    def add(self, plane: Plane) -> None:
        require(np.isfinite(plane).all(), "nonfinite output detector data")
        self.low = min(self.low, float(np.min(plane)))
        self.high = max(self.high, float(np.max(plane)))
        self.total += float(plane.sum(dtype=np.float64))
        self.squares += float(np.einsum("ij,ij->", plane, plane, dtype=np.float64))

    def apply(self, header: bytearray, n: int) -> None:
        mean = self.total / n
        struct.pack_into("<3f", header, 76, self.low, self.high, mean)
        struct.pack_into(
            "<f", header, 216, math.sqrt(max(0.0, self.squares / n - mean**2))
        )


def replay_stack(
    xy: XY,
    count: int,
    angpix: float,
    planes: Callable[[], Iterable[Plane]],
    *,
    mode: int = 2,
    origin_A: tuple[float, float, float] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Reproduce a missing stack's digests using bounded detector memory.

    The file checksum starts with statistics of every plane. Make two passes
    over a repeatable source so even a missing large stack needs no disk copy.
    """
    header = _layout(xy, count, angpix, mode, origin_A is not None, origin_A)
    dtype = np.dtype("<f4" if mode == 2 else "<u2")
    stats = _Statistics()
    hashes = []
    for i, plane in enumerate(planes()):
        require(
            i < count and plane.shape == xy[::-1] and plane.dtype == dtype,
            "unexpected predicted image",
        )
        stats.add(plane)
        hashes.append(plane_sha256(np.ascontiguousarray(plane)))
    require(len(hashes) == count, "incomplete predicted image")
    stats.apply(header, math.prod(xy) * count)
    checksum = hashlib.sha256(header)
    for plane, expected in zip(planes(), hashes, strict=True):
        ordered = np.ascontiguousarray(plane)
        require(plane_sha256(ordered) == expected, "changed projection during replay")
        checksum.update(memoryview(ordered).cast("B"))
    return checksum.hexdigest(), tuple(hashes)


@dataclass(frozen=True)
class GeneratedStack:
    """Expected bytes from a generator, before a native reader sees the file."""

    header: bytes
    plane_bytes: int
    planes: tuple[str, ...]

    def digest(self, path: Path) -> str:
        """Verify generated sections in the same pass as the worker's receipt."""
        with path.open("rb") as src:
            require(
                src.read(len(self.header)) == self.header,
                f"staged MRC header changed: {path.name}",
            )
            whole = hashlib.sha256(self.header)
            for index, expected in enumerate(self.planes):
                remaining = self.plane_bytes
                section = hashlib.sha256()
                while remaining:
                    part = src.read(min(remaining, 1 << 20))
                    require(part, f"truncated staged MRC: {path.name}")
                    section.update(part)
                    whole.update(part)
                    remaining -= len(part)
                require(
                    section.hexdigest() == expected,
                    f"staged plane {index} changed: {path.name}",
                )
            require(not src.read(1), f"trailing staged MRC data: {path.name}")
        return whole.hexdigest()


def write_stack(
    target: Path,
    xy: XY,
    count: int,
    angpix: float,
    planes: Iterable[Plane],
    *,
    mode: int = 2,
    volume: bool = False,
    origin_A: tuple[float, float, float] | None = None,
    verify: bool = False,
    bind: Callable[[Path, GeneratedStack], None] | None = None,
) -> tuple[str, ...]:
    """Write a deterministic stack in one pass, including streaming statistics."""
    h = _layout(xy, count, angpix, mode, volume, origin_A)
    dtype = np.dtype("<f4" if mode == 2 else "<u2")
    hashes = []
    stats = _Statistics()
    with target.open("rb" if verify else "xb") as out:
        if verify:
            out.seek(len(h))
        else:
            out.write(h)
        for i, plane in enumerate(planes):
            require(
                i < count and plane.shape == xy[::-1] and plane.dtype == dtype,
                "unexpected output plane",
            )
            stats.add(plane)
            ordered = np.ascontiguousarray(plane)
            hashes.append(plane_sha256(ordered))
            view = memoryview(ordered).cast("B")
            if verify:
                for offset in range(0, len(view), 1048576):
                    part = view[offset : offset + 1048576]
                    require(
                        out.read(len(part)) == part,
                        "staged pixel data disagree with replay",
                    )
            else:
                out.write(view)
        require(len(hashes) == count, "incomplete stack")
        stats.apply(h, math.prod(xy) * count)
        if verify:
            require(not out.read(1), "trailing image samples")
            out.seek(0)
            require(out.read(len(h)) == h, "staged MRC header disagrees with replay")
        else:
            out.seek(0)
            out.write(h)
    result = tuple(hashes)
    if bind is not None:
        bind(target, GeneratedStack(bytes(h), math.prod(xy) * dtype.itemsize, result))
    return result


def _end_code(encoded: bytes) -> bytes:
    """Handle a TIFF writer ending at the 11 to 12 bit LZW transition.

    After the initial clear and 254 symbols, the next 512 symbols are
    10-bit and 1024 are 11-bit. An 11-bit EOI at that exact transition
    can be interpreted as a data code by a reader switching to 12 bits.
    Verify the original framing and widen just that EOI for the decoder.
    """
    runs = ((255, 9), (512, 10), (1024, 11))
    symbols = sum(n * width for n, width in runs)
    padding = (-(symbols + 11)) % 8
    if len(encoded) * 8 != symbols + 11 + padding:
        return encoded
    word = int.from_bytes(encoded, "big")
    if word & ((1 << (11 + padding)) - 1) != 257 << padding:
        return encoded
    pos = len(encoded) * 8
    for n, width in runs:
        for _ in range(n):
            first = pos == len(encoded) * 8
            pos -= width
            code = (word >> pos) & ((1 << width) - 1)
            if (first and code != 256) or (not first and code in (256, 257)):
                return encoded
    revised = (((word >> pos) << 12) | 257) << (padding - 1)
    return revised.to_bytes(len(encoded), "big")


@lru_cache(maxsize=32)
def _positions(
    width: int, start: int
) -> tuple[NDArray[np.intp], NDArray[np.uint32], NDArray[np.uint32]]:
    """MSB-first windows within one run of constant code width."""
    count = {9: 254, 10: 512, 11: 1024, 12: 2049}[width]
    offset = np.arange(count, dtype=np.intp) * width + start
    shifts = (32 - width - offset % 8).astype(np.uint32)
    # TIFF uses early change. After the first literal, each symbol adds
    # one dictionary entry. A symbol may reference that entry immediately.
    limit = np.arange(count, dtype=np.uint32) + (
        257 if width == 9 else (1 << (width - 1)) - 1
    )
    return offset // 8, shifts, limit


def _strip(encoded: bytes) -> bytes:
    """Walk to the first LZW EOI even when the codec ignores trailing symbols."""
    require(
        len(encoded) >= 3 and int.from_bytes(encoded[:2], "big") >> 7 == 256,
        "malformed LZW strip boundary",
    )
    data = _end_code(encoded)
    words = np.ndarray((len(data),), dtype=">u4", buffer=data + b"\0" * 3, strides=(1,))
    pos, width = 9, 9
    while True:
        indices, shifts, limit = _positions(width, pos % 8)
        count = min(len(indices), (len(data) * 8 - pos) // width)
        require(count > 0, "missing LZW end code")
        locations = indices[:count] + pos // 8
        codes = (words[locations] >> shifts[:count]) & ((1 << width) - 1)
        stops = np.flatnonzero((codes & ~np.uint32(1)) == 256)
        size = int(stops[0]) if stops.size else count
        require(not np.any(codes[:size] > limit[:size]), "invalid LZW dictionary index")
        pos += size * width
        if stops.size:
            pos += width
            if codes[size] == 257:
                # The pinned imagecodecs encoder writes one all-zero byte
                # when the last bit of EOI lies on a byte boundary.
                pad = len(data) * 8 - pos
                require(
                    0 <= pad <= 8 and data[-1] & ((1 << pad) - 1) == 0,
                    "trailing LZW symbols or padding",
                )
                return data
            require(size or width > 9, "empty LZW code sequence")
            width = 9
        else:
            require(
                count == len(indices) and width < 12, "missing LZW reset or end code"
            )
            width += 1


def tiff_planes(source: BinaryIO, xy: XY, count: int) -> Iterator[Plane]:
    """Little-endian TIFF or BigTIFF, unsigned 16-bit grayscale, LZW strips."""
    bounds(xy, count)
    tf = library("tifffile")
    ic = library("imagecodecs")
    require(ic.LZW.available, "unavailable LZW codec")
    size = os.fstat(source.fileno()).st_size
    header = read_at(source, 0, 8)
    big = header == b"II+\0\x08\0\0\0"
    require(big or header[:4] == b"II*\0", "expected little-endian TIFF or BigTIFF")
    source.seek(0)
    previous = 16 if big else 8
    try:
        with tf.TiffFile(source, name="movie.tif") as t:
            require(
                len(t.pages) == count and t.is_bigtiff == big,
                "TIFF frame count disagrees with exposure",
            )
            offsets = [page.offset for page in t.pages]
            expected = int.from_bytes(
                read_at(source, 8 if big else 4, 8 if big else 4), "little"
            )
            require(
                offsets[0] == expected and len(set(offsets)) == count,
                "invalid TIFF directory chain",
            )
            for i, page in enumerate(t.pages):
                require(
                    page.index == i
                    and page.shape == xy[::-1]
                    and page.dtype == np.dtype("<u2")
                    and page.compression == 5
                    and page.photometric == 1
                    and page.samplesperpixel == 1
                    and not page.is_tiled
                    and not page.subifds
                    and page.predictor in (1, 2)
                    and page.tags.valueof(274, 1) == 1
                    and page.tags.valueof(266, 1) == 1
                    and page.tags.valueof(254, 0) == 0
                    and not page.extrasamples,
                    "unsupported TIFF frame layout, orientation or compression",
                )
                # Verify the end of the IFD chain even if a general reader
                # would tolerate a missing directory or duplicate tag.
                nbytes, width, word = (8, 20, 8) if big else (2, 12, 4)
                tags = int.from_bytes(read_at(source, page.offset, nbytes), "little")
                require(
                    tags == len(set(page.tags.keys())) and 0 < tags <= 256,
                    "invalid TIFF tag table",
                )
                link = int.from_bytes(
                    read_at(source, page.offset + nbytes + width * tags, word), "little"
                )
                require(
                    link == (offsets[i + 1] if i + 1 < count else 0),
                    "invalid next TIFF frame",
                )
                rows = int(page.rowsperstrip)
                require(
                    rows >= 1
                    and len(page.dataoffsets)
                    == len(page.databytecounts)
                    == (xy[1] + rows - 1) // rows,
                    "incomplete TIFF strips",
                )
                plane = np.empty(xy[::-1], dtype="<u2")
                for j, (start, n) in enumerate(
                    zip(page.dataoffsets, page.databytecounts, strict=True)
                ):
                    first = j * rows
                    end = min(first + rows, xy[1])
                    expected_bytes = 2 * xy[0] * (end - first)
                    require(
                        start >= previous
                        and 0 < n <= 2 * expected_bytes + 4096
                        and start + n <= size,
                        "overlapping or truncated TIFF strip",
                    )
                    previous = start + n
                    encoded = read_at(source, start, n)
                    # A decoder may pad a short strip or stop after filling its
                    # destination. Check the clear and end codes as well as the
                    # exact returned length, with space for an excess sample.
                    decoded = ic.lzw_decode(_strip(encoded), out=expected_bytes + 2)
                    require(
                        len(decoded) == expected_bytes,
                        "short or excess decoded TIFF strip",
                    )
                    plane[first:end] = np.frombuffer(decoded, dtype="<u2").reshape(
                        -1, xy[0]
                    )
                if page.predictor == 2:
                    np.cumsum(plane, axis=1, dtype=np.uint16, out=plane)
                yield plane
    except (
        TypeError,
        IndexError,
        RuntimeError,
        KeyError,
        OSError,
        struct.error,
        OverflowError,
    ) as exc:
        raise ValueError("invalid TIFF stream") from exc


def gain_map(pixels: Plane, xy: XY, gain: "Gain") -> NDArray[np.float64]:
    adjusted = pixels.T if gain.transpose else pixels
    require(adjusted.shape == xy[::-1], "gain orientation does not match detector")
    require(
        np.isfinite(adjusted).all() and float(np.min(adjusted)) > 0,
        "gain requires positive finite samples",
    )
    if gain.flip_x:
        adjusted = adjusted[:, ::-1]
    if gain.flip_y:
        adjusted = adjusted[::-1, :]
    scale = adjusted.astype(np.float64)
    return scale if gain.operation == "multiply" else np.reciprocal(scale)


def integrate(
    planes: Iterable[Plane], scale: NDArray[np.float64], count: int, binning: int
) -> Float:
    """Static, gain-calibrated integration. No motion, dose weighting or implicit crop."""
    h, w = scale.shape
    require(
        1 <= binning <= 8 and w % binning == h % binning == 0,
        "binning must exactly tile the detector",
    )
    total = np.zeros_like(scale)
    used = 0
    for image in planes:
        require(
            image.shape == scale.shape and used < count,
            "movie dimensions or count disagree with gain",
        )
        total += image * scale
        used += 1
    require(used == count and used > 0, "missing movie frames")
    if binning > 1:
        total = total.reshape(h // binning, binning, w // binning, binning).sum(
            axis=(1, 3), dtype=np.float64
        )
    require(
        np.isfinite(total).all() and np.abs(total).max() <= np.finfo(np.float32).max,
        "overflow in calibrated sum",
    )
    return total.astype("<f4")
