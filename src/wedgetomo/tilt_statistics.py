"""Verify generated projection statistics, IMOD fill values and volume readback."""

import math
import os
import struct
from collections.abc import Callable, Iterable
from typing import BinaryIO

import numpy as np

from . import pixelio
from .geometry import require

Stats = tuple[float, float, float]


def _section_sum(plane: pixelio.Plane) -> float:
    # tilt.cpp:2610–2617 adds one float at a time to a double, starting
    # afresh on each section. Keep that order with at most 8 MiB of scratch.
    samples = plane.reshape(-1)
    chunk = 1 << 20
    buf = np.empty(min(chunk, samples.size) + 1, dtype=np.float64)
    previous = 0.0
    for start in range(0, samples.size, chunk):
        block = samples[start : start + chunk]
        scratch = buf[: block.size + 1]
        scratch[0] = previous
        scratch[1:] = block
        np.add.accumulate(scratch, out=scratch)
        previous = float(scratch[-1])
    return previous


def summarize(
    planes: Iterable[pixelio.Plane],
    xyz: tuple[int, int, int],
    *,
    native: bool = False,
    check: Callable[[], None] | None = None,
) -> tuple[Stats, float]:
    """Reproduce the two writers' reductions in their original section order."""
    w, h, count = xyz
    pixelio.bounds((w, h), count)
    lo, hi, total, squares = math.inf, -math.inf, 0.0, 0.0
    seen = 0
    for plane in planes:
        if check:
            check()
        seen += 1
        require(seen <= count and plane.shape == (h, w), "invalid section shape")
        low, high = float(np.min(plane)), float(np.max(plane))
        require(math.isfinite(low) and math.isfinite(high), "nonfinite generated image")
        lo, hi = min(lo, low), max(hi, high)
        if native:
            total += _section_sum(plane)
        else:
            total += float(plane.sum(dtype=np.float64))
            squares += float(np.einsum("ij,ij->", plane, plane, dtype=np.float64))
    require(seen == count, "missing image sections")
    if native:
        # tilt.cpp:792–795 forms pixelTot using single-precision products.
        n = float(np.float32(count) * np.float32(w) * np.float32(h))
        rms = -1.0
    else:
        n = float(math.prod(xyz))
        rms = math.sqrt(max(0.0, squares / n - (total / n) ** 2))
    return (lo, hi, float(np.float32(total / n))), float(np.float32(rms))


def from_canonical(source: BinaryIO, xyz: tuple[int, int, int]) -> Stats:
    """Recover the missing native statistics from the equivalent XYZ samples."""
    w, h, depth = xyz
    pixelio.bounds((w, h), depth)
    require(
        os.fstat(source.fileno()).st_size == 1024 + 4 * math.prod(xyz),
        "unexpected canonical volume layout",
    )
    data = np.memmap(source, dtype="<f4", mode="r", offset=1024, shape=(depth, h, w))
    sections = (data[::-1, j, :] for j in range(h))
    return summarize(sections, (w, depth, h), native=True)[0]


def verify(
    source: BinaryIO,
    xyz: tuple[int, int, int],
    *,
    native: bool = False,
    pitch: float | None = None,
    origin_A: tuple[float, float, float] | None = None,
    mode: int = 2,
    check: Callable[[], None] | None = None,
) -> float:
    """Validate generated data, returning the independently rounded mean."""
    w, h, count = xyz
    pixelio.bounds((w, h), count)
    header = pixelio.read_at(source, 0, 1024)
    if pitch is not None:
        pixelio.generated_layout(
            header, (w, h), count, pitch, mode=mode, origin_A=origin_A
        )
    dtype = np.dtype("<f4" if mode == 2 else "<u2")
    require(
        mode in (2, 6)
        and (not native or mode == 2)
        and struct.unpack_from("<4i", header) == (*xyz, mode)
        and os.fstat(source.fileno()).st_size == 1024 + math.prod(xyz) * dtype.itemsize,
        "invalid generated MRC sample count",
    )
    data = np.memmap(source, dtype=dtype, mode="r", offset=1024, shape=(count, h, w))
    stats, rms = summarize(data, xyz, native=native, check=check)
    require(
        struct.unpack_from("<3f", header, 76) == stats
        and struct.unpack_from("<f", header, 216)[0] == rms,
        "IMOD linear backprojection disagrees with native image statistics"
        if native
        else "generated MRC statistics disagree with pixel samples",
    )
    return stats[2]
