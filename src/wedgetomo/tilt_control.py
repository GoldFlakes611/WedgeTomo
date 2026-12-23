"""Independent physical readback of IMOD's linear, perpendicular reconstruction."""

import math
import os
import re
import struct
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

import mrcfile
import numpy as np
from numpy.typing import NDArray

from . import pixelio, tilt_statistics
from .fields import Detector
from .geometry import require
from .storage import Record
from .tilt_layout import Layout, fft_width


def cutoff(width: int) -> float:
    return int(np.float32(0.35) * width) / width


def _sampling(
    width: int, height: int, depth: int, pitch: float
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Reproduce the grid conversions in the stack writer and tilt.cpp:4026–4031."""
    input_grid = (width, height, 1)
    spacing = tuple(
        float(np.float32(float(np.float32(n * pitch)) / n)) for n in input_grid
    )
    x, y, _ = spacing
    output_grid = (width, depth, height)
    cell = tuple(
        float(np.float32(n * delta))
        for n, delta in zip(output_grid, (x, x, y), strict=True)
    )
    output = tuple(
        float(np.float32(c / n)) for c, n in zip(cell, output_grid, strict=True)
    )
    return spacing, output, cell


_TITLE = "TILT: Tomographic reconstruction"
_MONTH = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def check_title(label: str, interval: tuple[int, int] | None = None) -> bytes:
    """Validate IMOD's one-second UTC title, independent of the receiver locale."""
    match = re.fullmatch(
        re.escape(_TITLE)
        + r" ([0-9]{2})-([A-Z][a-z]{2})-([0-9]{2}) ([0-9]{2}):([0-9]{2}):([0-9]{2})",
        label,
    )
    if match is None:
        raise ValueError("invalid IMOD reconstruction label")
    day, mon, year, hour, minute, second = match.groups()
    try:
        instant = datetime(
            2000 + int(year),
            _MONTH.index(mon) + 1,
            int(day),
            int(hour),
            int(minute),
            int(second),
            tzinfo=UTC,
        )
    except ValueError as exc:
        raise ValueError("invalid IMOD reconstruction date") from exc
    if interval is not None:
        start, stop = interval
        require(
            0 < start <= stop
            and start // 10**9 <= int(instant.timestamp()) <= stop // 10**9,
            "IMOD reconstruction label outside the supervised run",
        )
    # mrcFillLabelString writes 55 columns, a space, date and two spaces,
    # time, and padding. The MRC string has no terminating NUL in this slot.
    return f"{_TITLE:<56}{day}-{mon}-{year}  {hour}:{minute}:{second}     ".encode(
        "ascii"
    )


def check_log(
    text: str,
    width: int,
    height: int,
    depth: int,
    *,
    gpu: bool = False,
    angles: tuple[float, ...],
    pitch: float,
    headers: tuple[bytes | None, bytes | None] = (None, None),
    recovered: tuple[tilt_statistics.Stats | None, tilt_statistics.Stats | None] = (
        None,
        None,
    ),
    extrema: tuple[float, float] | None = None,
    interval: tuple[int, int] | None = None,
) -> None:
    """Match the complete IMOD 5.1.12 log for this fixed mode, in order."""
    lines = iter(" ".join(line.split()) for line in text.splitlines() if line.strip())
    sampling = _sampling(width, height, depth, pitch)

    def exact(expected: str) -> None:
        require(
            next(lines, None) == expected,
            "unexpected IMOD mode or incomplete reconstruction",
        )

    def report(shape: tuple[int, int, int], index: int) -> None:
        # libiimod/unit_header.c:357-361 prints four and five significant
        # figures, respectively. Read the actual floats, not rounded JSON.
        fields = next(lines, "").split()
        require(
            len(fields) == 9
            and fields[0] == "Dimensions:"
            and fields[4:6] == ["Pixel", "size:"]
            and fields[1:4] == list(map(str, shape))
            and fields[6:] == [f"{value:.4g}" for value in sampling[index]],
            "IMOD log disagrees with dimensions or sampling",
        )
        header = headers[index]
        prefix = "Mode: 2 Min, max, mean: "
        if header is None:
            line = next(lines, "")
            terms = line.removeprefix(prefix).split()
            require(
                line.startswith(prefix) and len(terms) == 3, "missing IMOD statistics"
            )
            low, high, mean = map(float, terms)
            known = recovered[index]
            require(
                all(
                    math.isfinite(v) and text == f"{v:.5g}"
                    for v, text in zip((low, high, mean), terms, strict=True)
                )
                and low <= mean <= high
                and (known is None or terms == [f"{v:.5g}" for v in known])
                and (
                    index == 0
                    or extrema is None
                    or terms[:2] == [f"{v:.5g}" for v in extrema]
                ),
                "inconsistent IMOD image statistics",
            )
            return
        require(
            len(header) == 1024 and struct.unpack_from("<4i", header) == (*shape, 2),
            "missing or inconsistent IMOD header",
        )
        grid = struct.unpack_from("<3i", header, 28)
        cell = struct.unpack_from("<3f", header, 40)
        require(
            min(grid) > 0
            and [
                f"{float(np.float32(c / n)):.4g}"
                for c, n in zip(cell, grid, strict=True)
            ]
            == fields[6:],
            "IMOD report differs from actual MRC sampling",
        )
        stats = struct.unpack_from("<3f", header, 76)
        require(
            all(map(math.isfinite, stats))
            and stats[0] <= stats[2] <= stats[1]
            and (index == 0 or extrema is None or stats[:2] == extrema),
            "inconsistent IMOD image statistics",
        )
        exact(prefix + " ".join(f"{value:.5g}" for value in stats))

    exact("Input projection file:: tilt-input.mrc")
    report((width, height, len(angles)), 0)
    exact("Output map is sectioned perpendicular to the tilt axis")
    exact("Data mode of output file is 2")
    exact("Global alpha tilt of 0.0 will be applied")
    exact("Cosine stretching is disabled")
    exact(f"Thickness of reconstructed slice is {depth} pixels.")
    exact(f"Full aligned stack will be assumed to be {width} by {height} pixels")
    exact("Aligned stack will be assumed to be a subset starting at 0 0")
    exact("Tilt angles were entered from a tilt file")
    exact("NEW image file on unit 2 : tilt-raw.mrc")
    exact("Projection angles:")
    # tilt.cpp:3968–3976 sorts the view map by angle before printing
    # eight single-precision values per line at :4287. The input file
    # and projection ledger must still agree in source order.
    displayed = [f"{float(np.float32(f'{a:.12f}')):.2f}" for a in sorted(angles)]
    for i in range(0, len(displayed), 8):
        exact(" ".join(displayed[i : i + 8]))
    exact(
        f"Radial weighting function Gaussian starts at cutoff = {float(np.float32(cutoff(width))):.4f} sigma = 0.0350"
    )
    for message in Layout(width, height, depth, angles).messages(gpu):
        exact(message)
    exact("Final reconstruction file: tilt-raw.mrc")
    report((width, depth, height), 1)
    label = next(lines, "")
    native = headers[1]
    expected_label = check_title(label, interval)
    require(
        native is None or native[224:304] == expected_label,
        "IMOD report differs from reconstruction label",
    )
    if native is not None:
        extrema = struct.unpack_from("<2f", native, 76)
    elif recovered[1] is not None:
        extrema = recovered[1][:2]
    if extrema is None:
        raise ValueError("IMOD scaling requires reconstruction extrema")
    low, high = extrema
    for limits, start, span in (
        ("bytes (10-245)", 10, 235),
        ("-15000 to 15000", -15000, 30000),
    ):
        prefix = f"To scale output to {limits}, use SCALE to add "
        # tilt.cpp:799,849–857 computes these recommendations from the
        # extrema before dividing by view count. Both stores are floats.
        n = len(angles)
        scale = np.float32(1 / n)
        lo = np.float32(low) / scale
        difference = float(np.float32(high) / scale - lo)
        require(
            difference > 0 and math.isfinite(difference), "invalid IMOD scale range"
        )
        add = float(np.float32((start * difference / span - float(lo)) / n))
        factor = float(np.float32(n * span / difference))
        exact(f"{prefix}{add:.3f}, and scale by {factor:.5g}")
    exact(f"Reconstruction of {height} slices complete.")
    require(next(lines, None) is None, "unexpected IMOD message after reconstruction")


def header(raw: Path, frame: Detector, depth: int) -> None:
    """Native layout on disk is X, negative Z, Y with a depth offset."""
    with raw.open("rb") as f:
        layout(f.read(1024), raw.stat().st_size, frame, depth)


def layout(b: bytes, size: int, frame: Detector, depth: int) -> None:
    width, height = frame.xy
    grid = (width, depth, height)
    require(
        len(b) == 1024
        and b[208:216] == b"MAP DD\0\0"
        and struct.unpack_from("<4i", b) == (*grid, 2)
        and struct.unpack_from("<3i", b, 16) == (0, 0, 0)
        and struct.unpack_from("<3i", b, 28) == grid
        and struct.unpack_from("<3f", b, 52) == (90, 90, 90)
        and struct.unpack_from("<3i", b, 64) == (1, 2, 3)
        and struct.unpack_from("<2i", b, 88) == (1, 0)
        and struct.unpack_from("<i", b, 108)[0] == 20140
        and b[104:108] == b"    "
        and b[96:104] == bytes(8)
        and b[112:152] == bytes(40)
        and b[152:156] == b"IMOD"
        and struct.unpack_from("<I", b, 156)[0] == 13
        and b[160:184] == bytes(24)
        and struct.unpack_from("<3f", b, 184) == (90.0, 0.0, 0.0)
        and struct.unpack_from("<fi", b, 216) == (-1.0, 1)
        and b[304:] == bytes(720)
        and size == 1024 + 4 * math.prod(grid),
        "unexpected native IMOD volume layout",
    )
    require(
        b[224:304] == check_title(" ".join(b[224:304].decode("ascii").split())),
        "unexpected native IMOD label layout",
    )
    spacing, _, cell = _sampling(width, height, depth, frame.angpix)
    require(
        struct.unpack_from("<3f", b, 40) == cell
        and struct.unpack_from("<3f", b, 196)
        == (0.0, float(np.float32(-depth * spacing[0] / 2)), 0.0),
        "native reconstruction pitch or origin differs",
    )


def planes(raw: Path) -> Iterator[NDArray[np.float32]]:
    with mrcfile.mmap(raw, mode="r") as f:
        for z in range(f.data.shape[1] - 1, -1, -1):
            yield np.ascontiguousarray(f.data[:, z, :])


def _ramp(width: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Padded real FFT with the 5.1.12 index convention for Gaussian falloff."""
    n = fft_width(width)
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
    with projections.open("rb") as inputs, raw.open("rb") as volume:
        return sample_stream(inputs, volume, frame, depth, angles, check=check)


def _interior(
    w: int, h: int, depth: int
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    ix = np.linspace(w * 0.23, w * 0.73, 7).astype(np.int64)
    anchor = np.linspace(0, h - 1, 7).astype(np.int64)
    dz = min(w / 6, (depth - 1) / 2)
    iz = np.unique(np.rint(np.linspace(-dz, dz, 7) + (depth - 1) / 2).astype(np.int64))
    return ix, anchor, iz


def check_residuals(shape: tuple[int, int, int], values: Record) -> None:
    """Check the nested sample sets even without both reconstruction inputs."""
    w, h, d = shape
    ix, anchor, iz = _interior(w, h, d)
    column = len(ix) * len(iz)
    counts = (column * len(anchor), column * h, w * h * d)
    peak = values["peak_error"]
    # Measure squared error in peak units to keep subnormal inputs well defined.
    keys = ("anchor_rms_error", "interior_rms_error", "rms_error")
    errors = [values[name] for name in keys]
    require(
        all(value <= peak for value in errors),
        "reconstruction measurements have RMS above peak error",
    )
    if not peak:
        return
    prior = 0.0
    previous = 0
    for count, value in zip(counts, errors, strict=True):
        total = count * (value / peak) ** 2
        tolerance = max(total, prior) * 1e-12
        require(
            -tolerance <= total - prior <= count - previous + tolerance,
            "inconsistent nested reconstruction measurements",
        )
        previous, prior = count, total
    require(
        prior >= 1.0 - 1e-12, "reconstruction measurements have peak above total error"
    )


def sample_stream(
    projections: BinaryIO,
    raw: BinaryIO,
    frame: Detector,
    depth: int,
    angles: tuple[float, ...],
    *,
    check: Callable[[], None] | None = None,
    canonical: bool = False,
) -> Record:
    """Reuse verified file descriptors. Never reopen a path supplied by a snapshot."""
    w, h = frame.xy
    pixelio.mrc_header(projections, frame.xy, len(angles), frame.angpix)
    mean = tilt_statistics.verify(projections, (w, h, len(angles)), check=check)
    header = pixelio.read_at(raw, 0, 1024)
    if not canonical:
        layout(header, os.fstat(raw.fileno()).st_size, frame, depth)
    shape = (w, h, depth) if canonical else (w, depth, h)
    tilt_statistics.verify(raw, shape, native=not canonical, check=check)
    orig = np.memmap(
        projections, dtype="<f4", mode="r", offset=1024, shape=(len(angles), h, w)
    )
    stored = np.memmap(raw, dtype="<f4", mode="r", offset=1024, shape=shape[::-1])
    rec = stored.transpose(1, 0, 2) if canonical else stored[:, ::-1, :]
    # Retain both historical RMS checks in addition to the complete domain.
    ix, anchor, iz = _interior(w, h, depth)
    ramp, pad = _ramp(w)
    weights = _weights(angles)
    x = np.arange(w, dtype=np.float64)
    # At most 32 MiB for one float64 accumulator. No second volume or
    # analytical result is published. Only the measured native map survives.
    strip = min(256, (1 << 22) // (depth * w))
    require(strip > 0, "excessive reconstruction size")
    worst = squares = interior = anchors = signal = 0.0
    next_check = 0.0
    low, high = struct.unpack_from("<2f", header, 76)
    require(
        math.isfinite(low) and math.isfinite(high) and low < high,
        "constant, nonfinite or incorrectly scaled volume",
    )
    scale = max(abs(low), abs(high))
    fill = mean * float(ramp[0]) * float(weights.mean())
    for first in range(0, h, strip):
        stop = min(first + strip, h)
        expected = np.zeros((stop - first, depth, w), dtype=np.float64)
        for i, (angle, weight) in enumerate(zip(angles, weights, strict=True)):
            if check is not None and time.monotonic() >= next_check:
                check()
                next_check = time.monotonic() + 0.25
            coords = _positions(w, depth, angle)
            rows = orig[i, first:stop].astype(np.float64)
            edge = rows[:, 0:1] * pad + rows[:, -1:] * (1.0 - pad)
            spectrum = np.fft.rfft(np.concatenate((rows, edge), axis=1))
            filtered = np.fft.irfft(spectrum * ramp)[:, :w] * weight
            for j, values in enumerate(filtered):
                expected[j] += np.interp(coords, x, values, left=fill, right=fill)
        expected /= len(angles)
        signal = max(signal, float(np.abs(expected).max()))
        expected -= rec[first:stop]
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
