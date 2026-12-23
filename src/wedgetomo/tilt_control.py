"""Independent physical readback of IMOD's linear, perpendicular reconstruction."""

import math
import struct
from collections.abc import Iterator
from pathlib import Path

import mrcfile
import numpy as np
from numpy.typing import NDArray

from .fields import Detector
from .geometry import require
from .storage import Record


def cutoff(width: int) -> float:
    return int(np.float32(0.35) * width) / width


def check_log(text: str, width: int, height: int, depth: int) -> None:
    displayed = float(np.float32(cutoff(width)))
    require(
        all(
            text.count(line) == 1
            for line in (
                "Output map is sectioned perpendicular to the tilt axis",
                "Cosine stretching is disabled",
                f"Thickness of reconstructed slice is {depth} pixels.",
                f"Radial weighting function Gaussian starts at cutoff = {displayed:.4f}  sigma = 0.0350",
                "Final reconstruction file: tilt-raw.mrc",
                f"Reconstruction of {height} slices complete.",
            )
        )
        and not any(
            x in text.lower() for x in ("error:", "warning:", "using gpu", "fallback")
        ),
        "unexpected IMOD mode or incomplete reconstruction",
    )


def header(raw: Path, frame: Detector, depth: int) -> None:
    """Native layout on disk is X, negative Z, Y with a depth offset."""
    width, height = frame.xy
    grid = (width, depth, height)
    with raw.open("rb") as f:
        b = f.read(1024)
    require(
        len(b) == 1024
        and b[208:216] in (b"MAP DD\0\0", b"MAP DA\0\0")
        and struct.unpack_from("<4i", b) == (*grid, 2)
        and struct.unpack_from("<3i", b, 16) == (0, 0, 0)
        and struct.unpack_from("<3i", b, 28) == grid
        and struct.unpack_from("<3f", b, 52) == (90, 90, 90)
        and struct.unpack_from("<3i", b, 64) == (1, 2, 3)
        and struct.unpack_from("<2i", b, 88) == (1, 0)
        and struct.unpack_from("<i", b, 108)[0] == 20140
        and b[104:108] == b"    "
        and b[152:156] == b"IMOD"
        and struct.unpack_from("<I", b, 156)[0] == 13
        and struct.unpack_from("<3f", b, 184) == (90.0, 0.0, 0.0)
        and raw.stat().st_size == 1024 + 4 * math.prod(grid),
        "unexpected native IMOD volume layout",
    )
    require(
        all(
            math.isclose(actual / n, frame.angpix, rel_tol=1.0e-6)
            for actual, n in zip(struct.unpack_from("<3f", b, 40), grid, strict=True)
        )
        and all(
            math.isclose(x, y, rel_tol=1.0e-6, abs_tol=1.0e-5)
            for x, y in zip(
                struct.unpack_from("<3f", b, 196),
                (0.0, -depth * frame.angpix / 2, 0.0),
                strict=True,
            )
        ),
        "native reconstruction pitch or origin differs",
    )


def planes(raw: Path) -> Iterator[NDArray[np.float32]]:
    with mrcfile.mmap(raw, mode="r") as f:
        for z in range(f.data.shape[1] - 1, -1, -1):
            yield np.ascontiguousarray(f.data[:, z, :])


def _ramp(width: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Padded real FFT with the 5.1.12 index convention for Gaussian falloff."""
    n = width + min(50, 2 * max(8, width // 20))
    while True:
        q = n
        for factor in (2, 3, 5, 7, 11, 13):
            while q % factor == 0:
                q //= factor
        if q == 1:
            break
        n += 2
    k = np.arange(n // 2 + 1, dtype=np.float64)
    # tilt.cpp:1305–1307 casts the stretch to float before multiplying
    # by the truncated cutoff bin. Keep that rounding for half-bin ties.
    stretch = np.float32(n / width)
    index = np.float32(int(np.float32(0.35) * width)) * stretch
    stop = math.floor(float(index) + 0.5) - 1
    ramp = np.minimum(k, stop) * np.exp(
        -0.5 * (np.maximum(0, k - stop) / (0.035 * n)) ** 2
    )
    ramp[0] = 0.2
    pad = np.arange(1, n - width + 1, dtype=np.float64) / (n - width + 1)
    return ramp, pad


def _weights(angles: tuple[float, ...]) -> NDArray[np.float64]:
    # tilt.cpp:4327 stores the input and radians as floats. Nearby
    # high tilts lose significant precision when forming increments.
    radians = np.asarray(angles, dtype=np.float32) * np.float32(math.pi / 180)
    steps = np.diff(radians.astype(np.float64))
    # The nearest left and right increments each have three times the
    # coefficient of their immediate neighbours. Renormalize at both ends.
    kernel = np.array([1.0, 3.0, 3.0, 1.0])
    totals = np.convolve(steps, kernel)
    counts = np.convolve(np.ones_like(steps), kernel)
    values: NDArray[np.float64] = totals[1:-1] / counts[1:-1] / steps.mean()
    return values


def sample(
    projections: Path,
    raw: Path,
    frame: Detector,
    depth: int,
    angles: tuple[float, ...],
) -> Record:
    """Predict widely separated voxels without fitting a transform to the output."""
    w, h = frame.xy
    header(raw, frame, depth)
    ix = np.linspace(w * 0.23, w * 0.73, 7).astype(int)
    anchor = np.linspace(0, h - 1, 7).astype(int)
    dz = min(w / 6, (depth - 1) / 2)
    iz = np.unique(np.rint(np.linspace(-dz, dz, 7) + (depth - 1) / 2).astype(int))
    x, z = ix - (w - 1) / 2, iz - (depth - 1) / 2
    expected = np.zeros((h, len(iz), len(ix)), np.float64)
    ramp, pad = _ramp(w)
    with mrcfile.mmap(projections, mode="r") as orig:
        require(
            orig.data.shape == (len(angles), h, w), "incorrect backprojection input"
        )
        for index, (theta, weight) in enumerate(
            zip(np.deg2rad(angles), _weights(angles), strict=True)
        ):
            u = (
                x[None, :] * math.cos(theta)
                + z[:, None] * math.sin(theta)
                + (w - 1) / 2
            )
            start = np.floor(u).astype(int)
            t = u - start
            # Use bounded strips, covering every row even when all seven
            # original Y positions happen to miss the specimen.
            for first in range(0, h, 128):
                slab = slice(first, first + 128)
                rows = orig.data[index, slab, :].astype(np.float64)
                edge = rows[:, 0:1] * pad + rows[:, -1:] * (1.0 - pad)
                spectrum = np.fft.rfft(np.concatenate((rows, edge), axis=1))
                filtered = np.fft.irfft(spectrum * ramp)[:, :w]
                expected[slab] += weight * (
                    (1 - t) * filtered[:, start] + t * filtered[:, start + 1]
                )
    expected /= len(angles)
    with mrcfile.mmap(raw, mode="r") as rec:
        observed = rec.data[np.ix_(np.arange(h), depth - 1 - iz, ix)].astype(np.float64)
        low, high = float(rec.data.min()), float(rec.data.max())
        require(
            math.isfinite(low)
            and math.isfinite(high)
            and low < high
            and math.isclose(
                low, float(rec.header.dmin), rel_tol=1.0e-5, abs_tol=1.0e-6
            )
            and math.isclose(
                high, float(rec.header.dmax), rel_tol=1.0e-5, abs_tol=1.0e-6
            ),
            "constant, nonfinite or incorrectly scaled volume",
        )
    scale = max(abs(low), abs(high))
    err = (observed - expected) / scale
    worst = float(np.abs(err).max())
    rms = float(np.sqrt(np.mean(err * err)))
    anchor_rms = float(np.sqrt(np.mean(err[anchor] ** 2)))
    require(
        worst <= 0.001
        and max(rms, anchor_rms) <= 0.0002
        and np.abs(expected).max() > 0.001 * scale,
        f"IMOD linear backprojection disagrees with projection ledger (peak {worst:.6g}, RMS {rms:.6g}, anchor RMS {anchor_rms:.6g})",
    )
    return dict(
        samples=expected.size,
        peak_error=worst,
        rms_error=rms,
        anchor_rms_error=anchor_rms,
        minimum=low,
        maximum=high,
    )
