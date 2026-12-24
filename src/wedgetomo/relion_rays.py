"""Independent analytical prediction for RELION 5.1.1 unweighted real-space rays."""

import math
import os
import re
import struct
from collections.abc import Callable, Iterator
from typing import BinaryIO

import numpy as np

from . import measured_density, pixelio, tilt_statistics
from .geometry import require
from .storage import Record
from .tilt_job import Parameters


def planes(
    stream: BinaryIO, cfg: Parameters, check: Callable[[], None]
) -> Iterator[pixelio.Float]:
    for z in range(cfg.depth):
        check()
        width, height = cfg.frame.xy
        size = width * height * 4
        values = pixelio.read_at(stream, 1024 + size * z, size)
        yield np.frombuffer(values, dtype="<f4").reshape(height, width)


def native(stream: BinaryIO, cfg: Parameters, check: Callable[[], None]) -> None:
    xyz = (*cfg.frame.xy, cfg.depth)
    h = pixelio.read_at(stream, 0, 1024)
    require(
        os.fstat(stream.fileno()).st_size == 1024 + 4 * math.prod(xyz)
        and struct.unpack_from("<10i", h) == (*xyz, 2, 0, 0, 0, *xyz)
        and all(
            abs(length / n - cfg.frame.angpix) <= 0.0001
            for length, n in zip(struct.unpack_from("<3f", h, 40), xyz, strict=True)
        )
        and struct.unpack_from("<3f3i", h, 52) == (90, 90, 90, 1, 2, 3)
        and struct.unpack_from("<ii", h, 88) == (1, 0)
        and not any(h[96:208])
        and h[208:216] in (b"MAP DA\0\0", b"MAP DD\0\0")
        and struct.unpack_from("<i", h, 220)[0] == 1
        and re.fullmatch(
            rb"Relion    \d{2}-[A-Z][a-z]{2}-\d{2}  \d{2}:\d{2}:\d{2}",
            h[224:304].rstrip(b"\0"),
        ),
        "incorrect native RELION layout, pitch, origin or label",
    )
    stats, rms = tilt_statistics.summarize(planes(stream, cfg, check), xyz)
    low, high, mean = struct.unpack_from("<3f", h, 76)
    require(
        (low, high) == stats[:2]
        and low < high
        and abs(mean - stats[2]) <= 1e-5
        and abs(struct.unpack_from("<f", h, 216)[0] - rms) <= 1e-5,
        "RELION header statistics disagree with volume",
    )


def predict(
    stack: BinaryIO, result: BinaryIO, cfg: Parameters, check: Callable[[], None]
) -> Record:
    """Verify every voxel in bounded Z slabs using physical, centered coordinates.

    On this even grid with the specified half-pixel offsets, the projected row
    is exactly the original row. Clip to the last column for x in [w−1,w).
    """
    width, height = cfg.frame.xy
    n = len(cfg.angles)
    tilt_statistics.verify(
        stack, (width, height, n), pitch=cfg.frame.angpix, check=check
    )
    corrected = []
    bound = 0.0
    for raw in pixelio.mrc_planes(stack, cfg.frame.xy, n, cfg.frame.angpix):
        check()
        row = raw.astype(np.float64)
        row -= row.mean()
        bound = max(bound, float(np.max(abs(row))))
        corrected.append(np.ascontiguousarray(row.T))
    require(bound > 0, "constant RELION input")
    volume = np.memmap(
        result, dtype="<f4", mode="r", offset=1024, shape=(cfg.depth, height, width)
    )
    low = float(np.min(volume))
    high = float(np.max(volume))
    require(
        math.isfinite(low) and math.isfinite(high) and low < high,
        "nonfinite or flat RELION density",
    )
    minimum = n
    peak = 0.0
    squares = 0.0
    x0 = (width - 1) / 2
    z0 = (cfg.depth - 1) / 2
    x = np.arange(width, dtype=np.float64) - x0
    for first in range(0, cfg.depth, 4):
        check()
        last = min(first + 4, cfg.depth)
        z = np.arange(first, last, dtype=np.float64)[:, None] - z0
        prediction = np.zeros(((last - first) * width, height), dtype=np.float64)
        counts = np.zeros(len(prediction))
        for angle, columns in zip(cfg.angles, corrected, strict=True):
            a = math.radians(angle)
            positions = (x0 + x * math.cos(a) + z * math.sin(a)).reshape(-1)
            valid = (positions >= 0) & (positions < width)
            rays = measured_density._sample(columns, positions)
            rays[~valid] = 0.0
            counts += valid
            prediction += rays
        minimum = min(minimum, int(np.min(counts)))
        require(minimum > 0, "unobserved voxel in RELION grid")
        prediction /= counts[:, None]
        delta = (
            prediction.reshape(last - first, width, height).transpose(0, 2, 1)
            - volume[first:last]
        )
        squares += float(np.sum(delta * delta))
        peak = max(peak, float(np.max(abs(delta))))
    rms = math.sqrt(squares / volume.size)
    limit = max(2e-5, 5e-7 * bound)
    require(
        peak <= limit and rms <= limit / 2,
        f"RELION linear ray prediction failed, peak {peak}, RMS {rms}, limit {limit}",
    )
    return dict(
        samples=int(volume.size),
        min_views_per_ray=minimum,
        signal_bound=bound,
        minimum=low,
        maximum=high,
        peak_error=peak,
        rms_error=rms,
    )
