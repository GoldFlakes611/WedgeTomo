"""Streaming Falcon histograms in increasing stored detector coordinates."""

import hashlib
import math
import struct
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from typing import BinaryIO, Literal

import numpy as np
from numpy.typing import NDArray

from . import falcon, pixelio
from .fractionation import Interval, Selection, Timeline
from .geometry import require
from .measured import Positive, Record, Sha
from .streaming import MIB, Monitor

# Keep a bounded group of sparse addresses or spill one group at a time.
# A 4x dense image is 512 MiB. Render at most 16 MiB of such an image at once.
ADDRESS_BUDGET = 40 * MIB
ROWS = 128
NATIVE = falcon.XY[0]
Counts = NDArray[np.uint16]
Positions = NDArray[np.int32]
Observe = Callable[[int, int, Counts], None]


class Plan(Record):
    header: falcon.Acquisition
    selection: Selection
    timeline: Timeline
    detector_pitch_A: Positive
    rendered_pitch_A: Positive
    first_center_A: float
    side: int
    group_address_bytes: tuple[int, ...]
    orientation: Literal["tag-2-stored-column-row"] = "tag-2-stored-column-row"

    @property
    def scratch(self) -> int:
        largest = max(self.group_address_bytes)
        return largest if largest > ADDRESS_BUDGET else 0

    @property
    def output_size(self) -> int:
        return 1024 + len(self.timeline.groups) * self.side**2 * 2

    def mrc(self) -> bytearray:
        xy = self.side, self.side
        pitch = self.rendered_pitch_A
        try:
            header = pixelio._layout(
                xy,
                len(self.timeline.groups),
                pitch,
                6,
                False,
                None,
                streamed_counts=True,
            )
            if self.selection.factor > 1:
                # The first rendered sample is offset from the center of
                # native detector pixel (0, 0) in both physical axes.
                struct.pack_into(
                    "<2f", header, 196, self.first_center_A, self.first_center_A
                )
        except OverflowError as exc:
            raise ValueError("rendered pitch exceeds MRC representation") from exc
        pixelio._pitch(xy, pitch, bytes(header))
        return header


class Render(Record):
    format: Literal["wedge.eer-render/1"] = "wedge.eer-render/1"
    codec: Literal["imagecodecs/2026.11.11"] = "imagecodecs/2026.11.11"
    scalar: Literal["<u2"] = "<u2"
    gain_applied: Literal[False] = False
    frames: tuple[falcon.Frame, ...]
    groups: tuple[falcon.Group, ...]
    events: int
    selected_events: int
    payload_sha256: Sha
    mrc_header_sha256: Sha | None


def plan(data: falcon.Layout, selection: Selection, pitch_A: float) -> Plan:
    """Plan without accessing a strip. Dose is rounded to six decimal places."""
    selection = Selection.model_validate(selection)
    timeline = selection.plan(data.header, pitch_A)
    factor = selection.factor

    def upper(group: Interval) -> int:
        if factor == 1:
            return 0
        return 4 * sum(
            min(falcon.MAX_EVENTS, math.ceil((s.dose + 5.00001e-7) * falcon.PIXELS))
            for s in data.strips[group.start : group.stop]
        )

    return Plan(
        header=data.header,
        selection=selection,
        timeline=timeline,
        detector_pitch_A=pitch_A,
        rendered_pitch_A=pitch_A / factor,
        first_center_A=-((factor - 1) / (2 * factor)) * pitch_A,
        side=NATIVE * factor,
        group_address_bytes=tuple(upper(g) for g in timeline.groups),
    )


@dataclass(frozen=True)
class _RowIndex:
    """A monotone native address stream needs only one cut per band."""

    start: int
    cuts: NDArray[np.intp]
    memory: Positions | None

    def read(self, file: BinaryIO | None, band: int) -> Positions:
        lo, hi = int(self.cuts[band]), int(self.cuts[band + 1])
        if self.memory is not None:
            return self.memory[lo:hi]
        assert file is not None
        raw = pixelio.read_at(file, self.start + lo * 4, (hi - lo) * 4)
        return np.frombuffer(raw, dtype=np.int32)


def _add(counts: Counts, row: int, codes: Positions, factor: int) -> None:
    """Distinct addresses within a frame. A repeated hit in another frame adds one."""
    chunk = 131072
    for start in range(0, len(codes), chunk):
        value = codes[start : start + chunk]
        native = value >> 4
        x = (native % NATIVE) * factor + (value & 3) * factor // 4
        y = (native // NATIVE - row) * factor + ((value >> 2) & 3) * factor // 4
        counts[y, x] += 1


def _bands(
    frames: Iterator[Positions], factor: int, limit: int, monitor: Monitor
) -> Iterator[tuple[int, Counts]]:
    if factor == 1:
        counts = np.zeros((NATIVE, NATIVE), dtype="<u2")
        for codes in frames:
            counts.reshape(-1)[codes] += 1
        for row in range(0, NATIVE, ROWS):
            yield row, counts[row : row + ROWS]
        return

    cuts = np.arange(0, NATIVE + 1, ROWS, dtype=np.int32) * (NATIVE << 4)
    index = []
    with monitor.scratch() if limit > ADDRESS_BUDGET else nullcontext() as file:
        used = 0
        for codes in frames:
            require(used + codes.nbytes <= limit, "unexpected EER address growth")
            offsets = np.searchsorted(codes, cuts)
            index.append(_RowIndex(used, offsets, codes if file is None else None))
            if file is not None:
                monitor.write(file, memoryview(codes), scratch=True)
            used += codes.nbytes
        for band, first in enumerate(range(0, NATIVE, ROWS)):
            monitor.poll()
            counts = np.zeros((ROWS * factor, NATIVE * factor), dtype="<u2")
            for i, entry in enumerate(index):
                if i % 32 == 0:
                    monitor.poll()
                _add(counts, first, entry.read(file, band), factor)
            yield first * factor, counts


def render(
    source: BinaryIO,
    data: falcon.Layout,
    request: Plan,
    monitor: Monitor,
    *,
    output: BinaryIO | None = None,
    observe: Observe | None = None,
    frame_read: Callable[[int], None] | None = None,
) -> Render:
    """Validate every frame, even outside the requested selection. Never truncate."""
    codec = falcon.decoder()
    timeline = request.timeline
    factor = request.selection.factor
    ledger: list[falcon.Frame] = []
    groups = []
    stack = hashlib.sha256()
    header = request.mrc() if output is not None else None
    stats = pixelio._Statistics()
    if output is not None and header is not None:
        monitor.write(output, memoryview(header))

    def decode(stop: int, subpixels: bool) -> Iterator[Positions]:
        for i in range(len(ledger), stop):
            monitor.poll()
            frame, hits = falcon.read_frame(
                source, data.strips[i], i, codec, subpixels=subpixels
            )
            ledger.append(frame)
            if frame_read is not None:
                frame_read(i + 1)
            yield hits

    for _ in decode(timeline.start, False):
        pass
    for number, group in enumerate(timeline.groups):
        sha = hashlib.sha256()
        events = 0
        frames = decode(group.stop, factor != 1)
        limit = request.group_address_bytes[number]
        for row, band in _bands(frames, factor, limit, monitor):
            monitor.poll()
            pixels = memoryview(band)
            events += int(band.sum(dtype=np.uint64))
            stack.update(pixels)
            sha.update(pixels)
            if output is not None:
                stats.add(band)
                monitor.write(output, pixels)
            if observe is not None:
                band.flags.writeable = False
                observe(number, row, band)
            del pixels, band
        expected = sum(f.events for f in ledger[group.start : group.stop])
        require(events == expected, "rendered EER group lost detector counts")
        groups.append(
            falcon.Group(
                start=group.start,
                stop=group.stop,
                events=events,
                sha256=sha.hexdigest(),
                allocated_e_A2=group.exposure_e_A2,
            )
        )
    for _ in decode(timeline.frame_count, False):
        pass
    if output is not None and header is not None:
        stats.apply(header, request.side**2 * len(groups))
        output.seek(0)
        monitor.write(output, memoryview(header))
    return Render(
        frames=tuple(ledger),
        groups=tuple(groups),
        events=sum(f.events for f in ledger),
        selected_events=sum(g.events for g in groups),
        payload_sha256=stack.hexdigest(),
        mrc_header_sha256=hashlib.sha256(header).hexdigest()
        if header is not None
        else None,
    )
