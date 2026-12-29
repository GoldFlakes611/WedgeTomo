"""Falcon 4 profile for native EER v1 detector counts. No projection semantics."""

import math
import os
import struct
import xml.etree.ElementTree as xml
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Annotated, BinaryIO, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from . import pixelio
from .geometry import require
from .measured import Name, Positive, Record, Sha
from .pixelio import bounds, read_at

XY = (4096, 4096)
PIXELS = math.prod(XY)
MAX_EVENTS = PIXELS // 8
Count = Annotated[int, Field(ge=0, le=MAX_EVENTS)]
Dose = Annotated[float, Field(ge=0)]
Index = Annotated[int, Field(ge=0, le=pixelio.MAX_PLANES)]
Length = Annotated[int, Field(gt=0, le=pixelio.MAX_PLANES)]


class Acquisition(Record):
    identifier: Name
    gain_basename: Name
    sensor_pitch_m: Positive
    timestamp: Name
    exposure_s: Positive
    total_e_pixel: Positive
    mean_rate_e_pixel_s: Positive
    frame_count: Length

    @model_validator(mode="after")
    def evidence(self) -> Self:
        require(
            self.gain_basename.endswith(".gain")
            and not set("/\\:").intersection(self.gain_basename),
            "invalid declared EER gain basename",
        )
        require(
            datetime.fromisoformat(self.timestamp).tzinfo is not None,
            "missing EER timezone",
        )
        return self


class Frame(Record):
    id: Index
    timestamp: Name
    dose_e_pixel: Dose
    events: Count


class Group(Record):
    start: Index
    stop: Length
    events: Annotated[int, Field(ge=0)]
    sha256: Sha
    allocated_e_A2: Dose | None


class Readout(Record):
    format: Literal["wedge.falcon4-eer/1"] = "wedge.falcon4-eer/1"
    codec: Literal["imagecodecs/2026.11.11"] = "imagecodecs/2026.11.11"
    orientation: Literal["tag-2-stored-column-row"] = "tag-2-stored-column-row"
    rendering: Literal["native-1x-no-gain"] = "native-1x-no-gain"
    header: Acquisition
    pitch_A: Positive
    nominal_e_A2: Positive | None
    allocation: Literal["uniform-header", "none"]
    group_size: Length
    frames: tuple[Frame, ...] = Field(min_length=1, max_length=pixelio.MAX_PLANES)
    groups: tuple[Group, ...] = Field(min_length=1, max_length=pixelio.MAX_PLANES)
    movie: Name
    histogram: Name

    @model_validator(mode="after")
    def verify(self) -> Self:
        n = self.header.frame_count
        require(
            len(self.frames) == n
            and len(self.groups) == (n + self.group_size - 1) // self.group_size,
            "incomplete EER frame ledger or missing tail",
        )
        for i, frame in enumerate(self.frames):
            require(
                frame.id == i
                and abs(frame.dose_e_pixel - frame.events / PIXELS) <= 5.00001e-7,
                "EER dose or frame identity disagrees with detector counts",
            )
        _chronology(self.header, tuple(f.timestamp for f in self.frames))
        for i, group in enumerate(self.groups):
            a = i * self.group_size
            b = min(a + self.group_size, n)
            dose = _allocated(self.header, b - a, self.pitch_A, self.allocation)
            require(
                (group.start, group.stop) == (a, b)
                and group.events == sum(f.events for f in self.frames[a:b])
                and group.allocated_e_A2 == dose,
                "incorrect EER group extent, exposure or event count",
            )
        return self


def _allocated(
    header: Acquisition, count: int, pitch: float, policy: str
) -> float | None:
    return (
        header.total_e_pixel / (pitch * pitch) * count / header.frame_count
        if policy == "uniform-header"
        else None
    )


def _chronology(header: Acquisition, stamps: tuple[str, ...]) -> None:
    first = datetime.fromisoformat(header.timestamp)
    previous = None
    for stamp in stamps:
        current = datetime.fromisoformat(stamp)
        require(
            current.tzinfo is not None
            and current >= first
            and (previous is None or current > previous),
            "invalid EER frame chronology",
        )
        previous = current


@dataclass(frozen=True)
class Strip:
    offset: int
    size: int
    dose: float
    stamp: str


@dataclass(frozen=True)
class Layout:
    header: Acquisition
    strips: tuple[Strip, ...]


def _items(
    source: BinaryIO, offset: int, size: int, units: dict[str, str]
) -> dict[str, str]:
    require(0 < size <= 4096, "oversized EER XML")
    data = read_at(source, offset, size)
    require(
        data.isascii() and b"<!" not in data and b"<?" not in data and b"&" not in data,
        "unsupported EER XML",
    )
    try:
        root = xml.fromstring(data)
    except xml.ParseError as exc:
        raise ValueError("invalid EER XML") from exc
    require(
        root.tag == "metadata" and not root.attrib and not root.text,
        "expected EER metadata",
    )
    result = {}
    for item in root:
        key = item.get("name", "")
        require(
            item.tag == "item"
            and key
            and key not in result
            and not len(item)
            and set(item.attrib) <= {"name", "unit"}
            and item.get("unit") == units.get(key)
            and not item.tail
            and item.text,
            "invalid, duplicate or wrongly dimensioned EER metadata",
        )
        assert item.text is not None
        result[key] = item.text
    require(units.keys() <= result.keys(), "missing dimensional EER metadata")
    return result


def _header(source: BinaryIO, start: int, length: int, n: int) -> Acquisition:
    h = _items(
        source,
        start,
        length,
        {
            "exposureTime": "s",
            "meanDoseRate": "e/pixel/s",
            "sensorImageHeight": "pixel",
            "sensorImageWidth": "pixel",
            "sensorPixelSize.height": "m",
            "sensorPixelSize.width": "m",
            "totalDose": "e/pixel",
        },
    )
    require(
        h.get("cameraName") == "EF-Falcon"
        and h.get("commercialName") == "Falcon 4"
        and h.get("numberOfFrames") == str(n)
        and h["sensorImageHeight"] == h["sensorImageWidth"] == "4096"
        and h["sensorPixelSize.height"] == h["sensorPixelSize.width"]
        and h.keys() >= {"acquisitionID", "eerGainReference", "timestamp"},
        "unsupported EER detector, frame count or sampling",
    )
    return Acquisition(
        identifier=h["acquisitionID"],
        gain_basename=PurePosixPath(h["eerGainReference"]).name,
        timestamp=h["timestamp"],
        exposure_s=float(h["exposureTime"]),
        mean_rate_e_pixel_s=float(h["meanDoseRate"]),
        sensor_pitch_m=float(h["sensorPixelSize.width"]),
        total_e_pixel=float(h["totalDose"]),
        frame_count=n,
    )


def layout(source: BinaryIO, n: int) -> Layout:
    """Bound the IFD chain and all offsets before handing bytes to the codec."""
    bounds(XY, n)
    total = os.fstat(source.fileno()).st_size
    magic, offset = struct.unpack("<8sQ", read_at(source, 0, 16))
    require(magic == b"II+\0\x08\0\0\0", "expected little-endian BigTIFF EER")
    ranges = [(0, 16)]
    strips = []
    header = None
    fixed = {
        256: (4, 1, 4096),
        257: (4, 1, 4096),
        259: (3, 1, 65001),
        262: (3, 1, 1),
        274: (3, 1, 2),
        278: (4, 1, 4096),
    }
    for i in range(n):
        require(16 <= offset <= total - 196, "missing EER page")
        count = int.from_bytes(read_at(source, offset, 8), "little")
        require(
            count == (10 if i == 0 else 9),
            "unexpected EER directory, strips or metadata",
        )
        entries = read_at(source, offset + 8, 20 * count)
        tags = {
            key: (typ, cnt, val)
            for key, typ, cnt, val in struct.iter_unpack("<HHQQ", entries)
        }
        required = {*fixed, 273, 279, 65002}
        if i == 0:
            required.add(65001)
        require(
            tags.keys() == required
            and fixed.items() <= tags.items()
            and tags[273][:2] == tags[279][:2] == (16, 1)
            and tags[65002][0] == 7,
            "unsupported EER compression, orientation or page layout",
        )
        end = offset + 16 + 20 * count
        ranges.append((offset, end))
        offset = int.from_bytes(read_at(source, end - 8, 8), "little")
        if i == 0:
            kind, length, a = tags[65001]
            require(kind == 7 and a <= total - length, "invalid EER header")
            ranges.append((a, a + length))
            header = _header(source, a, length, n)
        _, length, a = tags[65002]
        require(a <= total - length, "missing EER frame metadata")
        frame = _items(source, a, length, {"dose": "e/pixel"})
        ranges.append((a, a + length))
        require(
            frame.get("frameID") == str(i)
            and frame.get("decompressionAlgorithmVersion") == "V1"
            and frame.get("nrOfSubPixelPerDirection") == "2"
            and frame.get("orientation") == "2"
            and frame.get("pixelFormat") == "EerEncoding"
            and frame.get("rleCodeLength") == "7"
            and frame.get("timestamp"),
            "wrong EER frame order or encoding",
        )
        start, size = tags[273][2], tags[279][2]
        require(
            0 < size <= 4 * 1024 * 1024 and not size % 16 and start <= total - size,
            "truncated or oversized EER strip",
        )
        ranges.append((start, start + size))
        dose = float(frame["dose"])
        require(0 <= dose <= MAX_EVENTS / PIXELS, "unsupported EER event density")
        strips.append(Strip(start, size, dose, frame["timestamp"]))
    require(not offset, "unreported EER frames")
    assert header is not None
    _chronology(header, tuple(s.stamp for s in strips))
    last = 0
    for start, stop in sorted(ranges):
        require(
            start == last
            or (
                start == last + 1
                and start % 2 == 0
                and read_at(source, last, 1) == b"\0"
            ),
            "overlapping or unaccounted EER file regions",
        )
        last = stop
    require(last == total, "extra EER data")
    return Layout(header, tuple(strips))


def check_coverage(
    raw: bytes, raster: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]
) -> int:
    return len(positions(raw, raster, subpixels=False))


def positions(
    raw: bytes, raster: NDArray[np.bool_], *, subpixels: bool
) -> NDArray[np.int32]:
    """Validate frame coverage and return occupied addresses in detector order.

    At subpixel resolution the low four bits are the offset-corrected
    quadrant Y,Y,X,X. The upper bits always hold the native address.
    Detect decoder short reads, including ones with a plausible dose tag.

    Each detection consumes a 7-bit gap and a 4-bit subpixel value. Each
    complete run of 127 empty pixels consumes an additional 7 bits, no symbol.
    The final run must close the detector exactly before 16-byte zero padding.
    """
    count = int(np.count_nonzero(raster))
    require(
        count <= MAX_EVENTS and raster.shape == XY[::-1] and raster.dtype == np.bool_,
        "unexpected EER raster or occupancy",
    )
    # All native addresses and packed 4x coordinates fit in 28 bits.
    hits = np.flatnonzero(raster).astype(np.int32)
    gaps = np.diff(hits, prepend=np.int32(-1)) - 1
    used = 11 * count + 7 * int(np.sum(gaps // 127))
    remaining = PIXELS - 1 - (int(hits[-1]) if count else -1)
    required = used + 7 * ((remaining + 126) // 127)
    require(
        len(raw) == 16 * ((required + 127) // 128), "incomplete or excess EER pixels"
    )
    # Check every encoded gap. Counts, bit length and tail alone cannot
    # distinguish a displaced interior event from the true detector address.
    if count:
        offsets = np.arange(count, dtype=np.int32) + np.cumsum(
            gaps // 127, dtype=np.int32
        )
        sizes = np.full(int(offsets[-1]) + 1, 7, dtype=np.int32)
        sizes[offsets] = 11
        starts = np.cumsum(sizes, dtype=np.int32) - sizes
        del sizes
        source = np.frombuffer(raw + b"\0", dtype=np.uint8)

        def unpack(address: NDArray[np.int32], mask: int) -> NDArray[np.int32]:
            # No field spans more than two bytes. Bound address temporaries
            # even near the maximum supported occupancy of a single page.
            idx = address >> 3
            word = source[idx].astype(np.int32) | (
                source[idx + 1].astype(np.int32) << 8
            )
            values: NDArray[np.int32] = (word >> (address & 7)) & mask
            return values

        expected = np.full(len(starts), 127, dtype=np.uint8)
        expected[offsets] = gaps % 127
        del gaps
        chunk = 262144
        for i in range(0, len(starts), chunk):
            fields = unpack(starts[i : i + chunk], 127)
            require(
                np.array_equal(fields, expected[i : i + chunk]),
                "EER raster disagrees with encoded detector addresses",
            )
        if subpixels:
            # The signed two-bit offsets center on the native pixel. Change
            # each sign bit to map -2..+1 to 0..3 (RELION e7823d2).
            hits <<= 4
            for i in range(0, count, chunk):
                start = starts[offsets[i : i + chunk]] + 7
                hits[i : i + chunk] |= unpack(start, 15) ^ 0x0A
    trailer = int.from_bytes(raw[used // 8 :], "little") >> (used % 8)
    # Long terminal runs are possible even on a valid sparse frame.
    overflow, remainder = divmod(remaining, 127)
    bits = 7 * overflow
    require(
        trailer == ((1 << bits) - 1) | (remainder << bits),
        "invalid EER end-of-frame or nonzero padding",
    )
    return hits


def decoder() -> ModuleType:
    codec = pixelio.library("imagecodecs")
    require(codec.EER.available, "EER decoder unavailable")
    return codec


def read_frame(
    source: BinaryIO, strip: Strip, index: int, codec: ModuleType, *, subpixels: bool
) -> tuple[Frame, NDArray[np.int32]]:
    """Decode once and reconcile every event with the stored frame metadata."""
    encoded = read_at(source, strip.offset, strip.size)
    try:
        raster = codec.eer_decode(encoded, XY[::-1], 7, 2, 2, superres=0)
    except (RuntimeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid EER coding at frame {index}") from exc
    hits = positions(encoded, raster, subpixels=subpixels)
    require(
        abs(len(hits) / PIXELS - strip.dose) <= 5.00001e-7,
        f"EER occupancy disagrees with dose on frame {index}",
    )
    return Frame(
        id=index, timestamp=strip.stamp, dose_e_pixel=strip.dose, events=len(hits)
    ), hits


def _histograms(
    source: BinaryIO,
    data: Layout,
    group_size: int,
    pitch_A: float,
    allocation: Literal["uniform-header", "none"],
    check: Callable[[], None],
) -> Iterator[tuple[tuple[Frame, ...], Group, pixelio.Plane]]:
    """Read one group at a time, including every event in the partial tail."""
    codec = decoder()
    header = data.header
    for start in range(0, header.frame_count, group_size):
        frames: list[Frame] = []
        total = np.zeros(XY[::-1], dtype="<u2")
        stop = min(start + group_size, header.frame_count)
        for i in range(start, stop):
            check()
            frame, hits = read_frame(source, data.strips[i], i, codec, subpixels=False)
            frames.append(frame)
            total.reshape(-1)[hits] += 1
        group = Group(
            start=start,
            stop=stop,
            events=int(total.sum(dtype=np.uint64)),
            sha256=pixelio.plane_sha256(total),
            allocated_e_A2=_allocated(header, stop - start, pitch_A, allocation),
        )
        yield tuple(frames), group, total


def replay(
    source: BinaryIO, info: Readout, *, missing_digest: str | None = None
) -> None:
    """Bind both frame occupancies and group coordinates to the supplied strips."""
    data = layout(source, info.header.frame_count)
    require(data.header == info.header, "EER header or frames changed")

    def histograms() -> Iterator[pixelio.Plane]:
        decoded = _histograms(
            source, data, info.group_size, info.pitch_A, info.allocation, lambda: None
        )
        for (frames, group, counts), recorded in zip(decoded, info.groups, strict=True):
            require(
                frames == info.frames[group.start : group.stop],
                "EER header or frames changed",
            )
            require(
                group == recorded, "EER group differs from original detector events"
            )
            yield counts

    if missing_digest is not None:
        expected, _ = pixelio.replay_stack(
            XY, len(info.groups), info.pitch_A, histograms, mode=6
        )
        require(
            expected == missing_digest,
            "EER histogram digest disagrees with detector events",
        )
    else:
        for _ in histograms():
            pass


def render(
    source: BinaryIO,
    target: Path,
    expected_frames: int,
    group_size: int,
    pitch_A: float,
    nominal_e_A2: float | None,
    allocation: Literal["uniform-header", "none"],
    *,
    movie: str = "movie.eer",
    histogram: str = "counts.mrc",
    check: Callable[[], None] = lambda: None,
) -> Readout:
    """Store all event counts without interpolation, frame loss or dose conflation."""
    require(
        1 <= group_size <= pixelio.MAX_PLANES
        and math.isfinite(pitch_A)
        and pitch_A > 0,
        "invalid EER grouping or pitch",
    )
    data = layout(source, expected_frames)
    frames: list[Frame] = []
    groups: list[Group] = []

    def histograms() -> Iterator[pixelio.Plane]:
        for batch, group, counts in _histograms(
            source, data, group_size, pitch_A, allocation, check
        ):
            frames.extend(batch)
            groups.append(group)
            yield counts

    count = (expected_frames + group_size - 1) // group_size
    hashes = pixelio.write_stack(target, XY, count, pitch_A, histograms(), mode=6)
    require(hashes == tuple(g.sha256 for g in groups), "stored EER histogram changed")
    return Readout(
        header=data.header,
        pitch_A=pitch_A,
        nominal_e_A2=nominal_e_A2,
        allocation=allocation,
        group_size=group_size,
        frames=tuple(frames),
        groups=tuple(groups),
        movie=movie,
        histogram=histogram,
    )
