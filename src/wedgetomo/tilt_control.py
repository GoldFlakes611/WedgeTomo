"""Independent physical readback of IMOD's linear, perpendicular reconstruction."""

import math
import re
import struct
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import mrcfile
import numpy as np
from numpy.typing import NDArray

from .fields import Detector
from .geometry import require
from .storage import Record


def cutoff(width: int) -> float:
    return int(np.float32(0.35) * width) / width


def check_log(
    text: str,
    width: int,
    height: int,
    depth: int,
    *,
    gpu: bool = False,
    angles: tuple[float, ...] = (),
    pitch: float | None = None,
) -> None:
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
        and text.splitlines().count("Using GPU for backprojection") == int(gpu)
        and text.lower().count("using gpu") == int(gpu)
        and not any(
            x in text.lower()
            for x in (
                "error:",
                "warning:",
                "fallback",
                "fall back",
                "failed",
                "using cpu",
                "reverting to cpu",
                "out of memory",
            )
        ),
        "unexpected IMOD mode or incomplete reconstruction",
    )
    if gpu:
        # tilt.cpp prints the single-precision angle array in view order,
        # eight values per line. unit_header.c reports four significant
        # figures for pitch. Keep the exact values in the controls and MRCs.
        lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
        require(
            pitch
            and angles
            and not re.search(r"\bcpu\b", text, re.IGNORECASE)
            and lines[0] == "Input projection file:: tilt-input.mrc"
            and lines[-1] == f"Reconstruction of {height} slices complete."
            and lines.count("Projection angles:") == 1
            and lines.count("Global alpha tilt of 0.0 will be applied") == 1
            and lines.count(
                f"Full aligned stack will be assumed to be {width} by {height} pixels"
            )
            == 1
            and lines.count(
                "Aligned stack will be assumed to be a subset starting at 0 0"
            )
            == 1,
            "unexpected IMOD GPU log or projection frame",
        )
        assert pitch is not None
        start = lines.index("Projection angles:") + 1
        table = " ".join(lines[start : start + (len(angles) + 7) // 8])
        expected = " ".join(f"{float(np.float32(f'{a:.12f}')):.2f}" for a in angles)
        require(table == expected, "GPU log disagrees with projection angles")
        sizes = [line.split() for line in lines if line.startswith("Dimensions:")]
        require(len(sizes) == 2, "incomplete GPU dimension report")
        for fields, shape in zip(
            sizes, ((width, height, len(angles)), (width, depth, height)), strict=True
        ):
            require(
                len(fields) == 9
                and fields[4:6] == ["Pixel", "size:"]
                and tuple(map(int, fields[1:4])) == shape
                and all(
                    math.isclose(float(v), pitch, rel_tol=5.01e-4) for v in fields[6:]
                ),
                "GPU log disagrees with dimensions or sampling",
            )


def header(raw: Path, frame: Detector, depth: int) -> None:
    """Native layout on disk is X, negative Z, Y with a depth offset."""
    with raw.open("rb") as f:
        layout(f.read(1024), raw.stat().st_size, frame, depth)


def layout(b: bytes, size: int, frame: Detector, depth: int) -> None:
    width, height = frame.xy
    grid = (width, depth, height)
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
        and size == 1024 + 4 * math.prod(grid),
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


def _positions(width: int, depth: int, angle: float) -> NDArray[np.float64]:
    """Project every X,Z pair. Apply the native half-open detector boundary.

    IMOD 5.1.12 quantizes the angle, the bounds, and the first sample
    before accumulating increments in double precision. At the right edge
    the interpolation needs one more pixel, even for zero fractional weight.
    """
    mid = (width - 1) / 2
    x = np.arange(width, dtype=np.float64)
    z = np.arange(depth, dtype=np.float32)[:, None] - np.float32((depth - 1) / 2)
    theta = np.float32(angle) * np.float32(math.pi / 180)
    cosine = np.float32(math.cos(float(theta)))
    sine = np.float32(math.sin(float(theta)))
    center = np.float32(mid + 1)
    zero = z * sine + center
    left = np.maximum(0, np.ceil((np.float32(1) - zero) / cosine + center) - 1)
    stop = np.minimum(width, np.ceil((np.float32(width) - zero) / cosine + center) - 1)
    first = ((left - np.float32(mid)) * cosine + zero).astype(np.float64) - 1
    locations: NDArray[np.float64] = (
        np.clip(first, 0, width - 1.001) + (x - left) * cosine
    )
    np.clip(locations, 0, width - 1, out=locations)
    locations[(x < left) | (x >= stop)] = -1
    return locations


def sample(
    projections: Path,
    raw: Path,
    frame: Detector,
    depth: int,
    angles: tuple[float, ...],
    *,
    check: Callable[[], None] | None = None,
) -> Record:
    """Predict the entire native volume, including areas outside detector coverage."""
    w, h = frame.xy
    header(raw, frame, depth)
    # Retain both historical RMS checks in addition to the complete domain.
    ix = np.linspace(w * 0.23, w * 0.73, 7).astype(int)
    anchor = np.linspace(0, h - 1, 7).astype(int)
    dz = min(w / 6, (depth - 1) / 2)
    iz = np.unique(np.rint(np.linspace(-dz, dz, 7) + (depth - 1) / 2).astype(int))
    ramp, pad = _ramp(w)
    weights = _weights(angles)
    x = np.arange(w, dtype=np.float64)
    # At most 32 MiB for one float64 accumulator. No second volume or
    # analytical result is published. Only the measured native map survives.
    strip = min(256, (1 << 22) // (depth * w))
    require(strip > 0, "excessive reconstruction size")
    worst = squares = interior = anchors = signal = 0.0
    next_check = 0.0
    with (
        mrcfile.mmap(projections, mode="r") as orig,
        mrcfile.mmap(raw, mode="r") as rec,
    ):
        require(
            orig.data.shape == (len(angles), h, w), "incorrect backprojection input"
        )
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
        fill = float(orig.header.dmean) * float(ramp[0]) * float(weights.mean())
        for first in range(0, h, strip):
            stop = min(first + strip, h)
            expected = np.zeros((stop - first, depth, w), dtype=np.float64)
            for i, (angle, weight) in enumerate(zip(angles, weights, strict=True)):
                if check is not None and time.monotonic() >= next_check:
                    check()
                    next_check = time.monotonic() + 0.25
                coords = _positions(w, depth, angle)
                rows = orig.data[i, first:stop].astype(np.float64)
                edge = rows[:, 0:1] * pad + rows[:, -1:] * (1.0 - pad)
                spectrum = np.fft.rfft(np.concatenate((rows, edge), axis=1))
                filtered = np.fft.irfft(spectrum * ramp)[:, :w] * weight
                for j, values in enumerate(filtered):
                    expected[j] += np.interp(coords, x, values, left=fill, right=fill)
            expected /= len(angles)
            signal = max(signal, float(np.abs(expected).max()))
            expected -= rec.data[first:stop, ::-1, :]
            expected /= scale
            np.square(expected, out=expected)
            require(np.isfinite(expected).all(), "nonfinite independent reconstruction")
            worst = max(worst, float(np.max(expected)))
            squares += float(expected.sum())
            points = expected[:, iz[:, None], ix]
            interior += float(points.sum())
            anchors += float(
                points[anchor[(first <= anchor) & (anchor < stop)] - first].sum()
            )
    worst = math.sqrt(worst)
    count = w * h * depth
    rms = math.sqrt(squares / count)
    interior_rms = math.sqrt(interior / (h * len(iz) * len(ix)))
    anchor_rms = math.sqrt(anchors / (len(anchor) * len(iz) * len(ix)))
    require(
        worst <= 0.001
        and max(rms, interior_rms, anchor_rms) <= 0.0002
        and signal > 0.001 * scale,
        f"IMOD linear backprojection disagrees with projection ledger (peak {worst:.6g}, RMS {rms:.6g}, interior RMS {interior_rms:.6g}, anchor RMS {anchor_rms:.6g})",
    )
    return dict(
        samples=count,
        peak_error=worst,
        rms_error=rms,
        interior_rms_error=interior_rms,
        anchor_rms_error=anchor_rms,
        minimum=low,
        maximum=high,
    )
