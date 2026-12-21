"""Independent P1 density checks. Never used to generate published volumes."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from .geometry import CENTER, D, N, Pixels, require


def weighted_check(
    stack: Pixels, volume: Pixels, angles: Sequence[float]
) -> dict[str, Any]:
    """Check Tilt's radial filter and default two-stage linear interpolation."""
    # 160 + 16 on both pinned FFTW builds. Bridge right edge to left
    # before filtering. Tilt locates the cutoff in a one-based table.
    frames = stack.astype(np.float64)
    alpha = np.arange(1, 17) / 17
    bridge = frames[:, :, -1:] * (1 - alpha) + frames[:, :, :1] * alpha
    rows = np.concatenate([frames, bridge], axis=-1)
    k = np.arange(89, dtype=float)
    cutoff = round(0.35 * 176) - 1
    gaussian = np.exp(-0.5 * (np.maximum(0, k - cutoff) / (0.035 * 176)) ** 2)
    ramp = np.minimum(k, cutoff) * gaussian
    ramp[0] = 0.2
    filtered = np.fft.irfft(np.fft.rfft(rows) * ramp)[:, :, :N]
    # A ray outside a line uses DC-weighted mean input. For in-frame
    # rays, sample at twice the output resolution along X and then
    # interpolate onto the origin of each backprojected line.
    fill = frames.mean() * ramp[0]
    xx = np.arange(N) - CENTER[0]
    zz = np.arange(D) - CENTER[2]
    expected = np.zeros((D, N, N))
    for frame, theta in zip(filtered, np.radians(angles), strict=True):
        c, s = np.cos(theta), np.sin(theta)
        u = CENTER[0] + xx * c + zz[:, None] * s
        start = max(0.0, float(u.min()))
        pitch = c / 2
        length = int(np.ceil((N - 1 - start) / pitch)) + 2
        sample = np.minimum(N - 1, start + np.arange(length) * pitch)
        left = np.floor(sample).astype(int)
        fraction = sample - left
        line = (
            frame[:, left] * (1 - fraction)
            + frame[:, np.minimum(left + 1, N - 1)] * fraction
        )
        for z, coord in enumerate(u):
            valid = (coord >= 0) & (coord < N - 1)
            index = np.clip((coord - start) / pitch, 0, length - 2)
            i = np.floor(index).astype(int)
            f = index - i
            expected[z] += np.where(
                valid, line[:, i] * (1 - f) + line[:, i + 1] * f, fill
            )
    delta = np.abs(volume - expected / len(angles))
    worst = float(delta.max())
    where = [int(i) for i in np.unravel_index(np.argmax(delta), delta.shape)]
    require(worst <= 0.004, f"IMOD signal discrepancy {worst:g} at {where}")
    return {
        "max_abs_error": worst,
        "limit": 0.004,
        "zyx": where,
        "samples": int(delta.size),
    }


def linear_check(
    stack: Pixels, volume: Pixels, angles_deg: Sequence[float]
) -> dict[str, Any]:
    """Independent, full-grid real-space signal check for the unweighted profile."""
    # Each y remains an integer row. Process a z plane at a time to bound memory.
    xx = np.arange(160) - CENTER[0]
    samples = stack.astype(np.float64)
    samples -= samples.mean(axis=(1, 2), keepdims=True)
    angles = np.radians(angles_deg)
    cos = np.cos(angles)
    sin = np.sin(angles)
    worst = 0.0
    where = (0, 0, 0)
    for z in range(64):
        expected = np.zeros((160, 160))
        hits = np.zeros(160)
        for frame, c, s in zip(samples, cos, sin, strict=True):
            u = CENTER[0] + xx * c + (z - CENTER[2]) * s
            valid = (u >= 0) & (u < 160)
            hits += valid
            left = np.floor(u[valid]).astype(int)
            f = u[valid] - left
            right = np.minimum(left + 1, 159)
            expected[:, valid] += frame[:, left] * (1 - f) + frame[:, right] * f
        require((hits > 0).all(), "unobserved RELION rays")
        delta = np.abs(volume[z] - expected / hits)
        e = float(delta.max())
        if e > worst:
            y, x = np.unravel_index(np.argmax(delta), delta.shape)
            worst = e
            where = (z, int(y), int(x))
    require(worst <= 0.00002, f"RELION signal discrepancy {worst:g} at {where}")
    return {
        "max_abs_error": worst,
        "limit": 0.00002,
        "zyx": list(where),
        "samples": 64 * 160 * 160,
    }
