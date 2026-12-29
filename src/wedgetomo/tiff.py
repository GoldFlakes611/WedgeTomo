"""Bound classic TIFF and BigTIFF directories before decoding detector frames.

Pillow can legitimately turn several different encodings into mode L. The raw
profile needs the on-disk type, exact strip boundaries and frame identities.
"""

import struct
from pathlib import Path
from typing import BinaryIO, Literal

from .geometry import require

# TIFF primitive widths, including the BigTIFF 64-bit extensions.
_WIDTH = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 1,
    7: 1,
    8: 2,
    9: 4,
    10: 8,
    11: 4,
    12: 8,
    16: 8,
    17: 8,
}
_SHORT = {258, 259, 262, 266, 274, 277, 284, 296, 317, 339}
_SINGLE = _SHORT | {254, 255, 256, 257, 278, 282, 283}
_MANDATORY = {256, 257, 258, 259, 262, 273, 279}
Range = tuple[int, int]


def _read(f: BinaryIO, start: int, n: int, size: int) -> bytes:
    require(
        0 <= start < start + n <= size, "invalid TIFF pointer or truncated directory"
    )
    f.seek(start)
    data = f.read(n)
    require(len(data) == n, "truncated TIFF directory")
    return data


def directories(file: Path, frames: int) -> list[Range]:
    """Return reserved byte ranges. A cycle cannot masquerade as a last page."""
    size = file.stat().st_size
    with file.open("rb") as stream:
        return regions(stream, size, frames, "byte")


def regions(
    stream: BinaryIO,
    size: int,
    frames: int,
    profile: Literal["byte", "detector", "gain"],
) -> list[Range]:
    """Bound the metadata and IFD chain before a library allocates strip arrays."""
    values: dict[int, tuple[int, ...]] = {258: (8,), 259: (1, 5), 296: (1, 2, 3)}
    if profile == "detector":
        values.update({258: (8, 16), 317: (1, 2)})
    elif profile == "gain":
        values.update({258: (32,), 274: (1, 2), 339: (3,)})
    strip_count = 0
    shared: set[tuple[int, int, int, int]] = set()
    h = _read(stream, 0, 8, size)
    require(h[:2] in (b"II", b"MM"), "missing TIFF byte order")
    endian = "<" if h[:2] == b"II" else ">"
    magic = struct.unpack_from(endian + "H", h, 2)[0]
    require(magic in (42, 43), "unsupported TIFF header")
    big = magic == 43
    if big:
        require(
            struct.unpack_from(endian + "HH", h, 4) == (8, 0),
            "unsupported BigTIFF header",
        )
    count_fmt = struct.Struct(endian + ("Q" if big else "H"))
    offset_fmt = struct.Struct(endian + ("Q" if big else "I"))
    entry = struct.Struct(endian + ("HHQQ" if big else "HHII"))
    word = offset_fmt.size
    ranges = [(0, 2 * word)]
    pos = offset_fmt.unpack(_read(stream, word, word, size))[0]
    seen: set[int] = set()
    for _ in range(frames):
        require(
            pos >= 2 * word and pos not in seen,
            "frame count mismatch or cyclic TIFF directory",
        )
        seen.add(pos)
        count = count_fmt.unpack(_read(stream, pos, count_fmt.size, size))[0]
        require(0 < count <= 4096, "invalid TIFF directory length")
        entries = pos + count_fmt.size
        length = count * entry.size
        table = _read(stream, entries, length + word, size)
        ranges.append((pos, entries + length + word))
        tags: set[int] = set()
        for k in range(count):
            tag, kind, n, value = entry.unpack_from(table, k * entry.size)
            require(
                tag not in tags and kind in _WIDTH and n > 0 and (big or kind < 16),
                "duplicate or unsupported TIFF field",
            )
            tags.add(tag)
            if profile != "byte":
                if tag == 273:
                    strip_count += n
                require(
                    strip_count <= 131072
                    and (tag != 279 or n <= 16384)
                    and len(ranges) <= 65536,
                    "too many detector strips or metadata fields",
                )
            require(tag not in _SINGLE or n == 1, "ambiguous TIFF field count")
            require(tag not in _SHORT or kind == 3, "unexpected TIFF sample field type")
            if tag in _SHORT:
                first = struct.unpack_from(
                    endian + "H", table, (k + 1) * entry.size - word
                )[0]
                allowed = values.get(tag, (1,))
                require(
                    first in allowed, f"unexpected TIFF value {first} for tag {tag}"
                )
            require(
                tag not in (256, 257, 278) or kind in (3, 4, 16),
                "unexpected TIFF dimension type",
            )
            require(
                tag not in (273, 279) or kind in (3, 4, 16),
                "unexpected TIFF strip type",
            )
            require(
                tag not in (282, 283) or kind == 5,
                "unexpected TIFF resolution type",
            )
            require(
                tag not in (288, 289, 322, 323, 324, 325, 330, 338, 34665, 34853),
                "unexpected TIFF tile, subdirectory or extra samples",
            )
            byte_count = n * _WIDTH[kind]
            if byte_count > word:
                require(
                    0 < value < value + byte_count <= size and byte_count <= 16_000_000,
                    "unsafe TIFF field offset or size",
                )
                # Several IFDs from one contiguous movie may reference a
                # single immutable tag value (e.g. identical strip lengths).
                # Pixel ranges and directory tables must still be disjoint.
                key = (tag, kind, n, value)
                if profile != "byte":
                    if key in shared:
                        continue
                    shared.add(key)
                ranges.append((value, value + byte_count))
        require(_MANDATORY <= tags, "missing TIFF image or strip fields")
        pos = offset_fmt.unpack_from(table, length)[0]
    require(pos == 0, "frame count mismatch or cyclic TIFF directory")
    return ranges


def strips(
    ranges: list[Range],
    size: int,
    xy: tuple[int, int],
    rows: int,
    uncompressed: bool,
    offsets: tuple[int, ...],
    lengths: tuple[int, ...],
    *,
    bytes_per_sample: int = 1,
) -> None:
    width, height = xy
    require(
        rows > 0 and len(offsets) == len(lengths) == (height + rows - 1) // rows,
        "inconsistent TIFF strip count or rows",
    )
    for i, (start, length) in enumerate(zip(offsets, lengths, strict=True)):
        expected = min(height - i * rows, rows) * width * bytes_per_sample
        require(
            0 < start < start + length <= size
            and (not uncompressed or length == expected),
            "wrong TIFF strip location or byte count",
        )
        ranges.append((start, start + length))


def disjoint(ranges: list[Range]) -> None:
    ranges.sort()
    require(
        all(
            stop <= start
            for (_, stop), (start, _) in zip(ranges, ranges[1:], strict=False)
        ),
        "overlapping TIFF strips or metadata",
    )
