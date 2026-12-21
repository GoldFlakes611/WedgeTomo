"""Independent double-precision ray predictions for the qualified TS_1 signal.

The detector is indexed by columns (+X) and rows (+Y). Processing contiguous
Y vectors in narrow XZ batches bounds temporary memory for full-grid checks.
"""

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from .geometry import Pixels, require
from .storage import Record

Floats = NDArray[np.float64]
LIMIT = {"imod": 0.004, "relion": 0.00002}
WIDTH, HEIGHT, DEPTH = 348, 474, 78


def _intervals(angles: Floats) -> Floats:
    """Weight near angular intervals 3:1, correcting the two truncated ends."""
    step = np.diff(angles)
    require(
        len(step) == 40 and np.all(step > 0), "expected increasing fixed tilt angles"
    )
    result = np.empty(41)
    for view in range(41):
        neighbors = [
            (view + delta, scale)
            for delta, scale in ((-2, 1), (-1, 3), (0, 3), (1, 1))
            if 0 <= view + delta < len(step)
        ]
        result[view] = sum(step[i] * factor for i, factor in neighbors) / sum(
            factor for _, factor in neighbors
        )
    weights: Floats = result / step.mean()
    return weights


def _ramp(lines: Floats) -> Floats:
    """Predict the radial ramp on the padded IMOD 5.1.12 FFT grid."""
    padded = 384
    width = lines.shape[1]
    extend = np.arange(1, padded - width + 1, dtype=np.float64) / (padded - width + 1)
    bridge = lines[:, [-1]] + (lines[:, [0]] - lines[:, [-1]]) * extend
    spectrum = np.fft.rfft(np.concatenate([lines, bridge], axis=1), axis=1)
    cutoff = round(math.floor(width * 0.35) * padded / width) - 1
    freq = np.arange(padded // 2 + 1, dtype=np.float64)
    slope = np.minimum(freq, cutoff)
    slope[0] = 0.2
    slope *= np.exp(-0.5 * ((freq - np.minimum(freq, cutoff)) / (0.035 * padded)) ** 2)
    filtered: Floats = np.fft.irfft(spectrum * slope, n=padded, axis=1)[:, :width]
    return filtered


def _sample(lines: Floats, locations: Floats) -> Floats:
    p = np.clip(locations, 0.0, len(lines) - 1)
    left = np.minimum(p.astype(np.intp), len(lines) - 2)
    a = lines[left]
    b = lines[left + 1]
    b -= a
    b *= (p - left)[:, None]
    a += b
    return a


def validate(
    engine: str,
    stack: Pixels,
    angles: Floats,
    volume: Pixels,
    check: Callable[[], None] | None = None,
) -> Record:
    """Compare all canonical samples, including partially observed rays and fill."""
    require(
        engine in LIMIT
        and stack.shape == (41, HEIGHT, WIDTH)
        and volume.shape == (DEPTH, HEIGHT, WIDTH)
        and angles.shape == (41,)
        and np.isfinite(angles).all(),
        "wrong measured projection or output geometry",
    )
    require(
        np.isfinite(stack).all()
        and np.isfinite(volume).all()
        and np.min(volume) < np.max(volume),
        "nonfinite or constant reconstruction",
    )
    weights = _intervals(angles)
    # The canonical stack writer computes the header mean across the same float32 pixels.
    fill = float(stack.mean()) * 0.2 * float(weights.mean())
    x0, z0 = (WIDTH - 1) * 0.5, (DEPTH - 1) * 0.5
    z, x = np.indices((DEPTH, WIDTH), dtype=np.float64).reshape(2, -1)
    x -= x0
    z -= z0
    prediction = np.zeros((len(x), HEIGHT), dtype=np.float64)
    counts = np.zeros(len(x))
    for k, angle in enumerate(angles):
        if check is not None:
            check()
        theta = math.radians(angle)
        c, s = math.cos(theta), math.sin(theta)
        projected = x0 + x * c + z * s
        detector = stack[k].astype(np.float64)
        if engine == "imod":
            filtered = np.ascontiguousarray((_ramp(detector) * weights[k]).T)
            first = max(0.0, x0 * (1 - c) - z0 * abs(s))
            step = c / 2
            samples = _sample(filtered, np.arange(first, WIDTH + c, step))
            positions = (projected - first) / step
            valid = (projected >= 0) & (projected < WIDTH - 1)
        else:
            samples = np.ascontiguousarray((detector - detector.mean()).T)
            positions = projected
            valid = (projected >= 0) & (projected < WIDTH)
            counts += valid
        for start in range(0, len(x), 2048):
            chunk = slice(start, start + 2048)
            rays = _sample(samples, positions[chunk])
            rays[~valid[chunk]] = fill if engine == "imod" else 0.0
            prediction[chunk] += rays
    if engine == "imod":
        prediction /= 41.0
    else:
        require(np.min(counts) > 0, "unobserved sample")
        prediction /= counts[:, None]
    error = prediction.reshape(DEPTH, WIDTH, HEIGHT).transpose(0, 2, 1)
    error -= volume
    np.abs(error, out=error)
    require(np.isfinite(error).all(), "nonfinite density prediction")
    worst = [int(i) for i in np.unravel_index(np.argmax(error), error.shape)]
    maximum = float(np.max(error))
    limit = LIMIT[engine]
    failures = int(np.count_nonzero(error > limit))
    result = {
        "engine": engine,
        "samples": int(error.size),
        "screen": limit,
        "exceedances": failures,
        "max_abs": maximum,
        "worst_zyx": worst,
        "rms": float(math.sqrt(np.einsum("ijk,ijk->", error, error) / error.size)),
        **(
            {
                "padded_width": 384,
                "min_weight": float(np.min(weights)),
                "max_weight": float(np.max(weights)),
            }
            if engine == "imod"
            else {"min_views_per_ray": int(np.min(counts))}
        ),
    }
    require(
        failures == 0,
        f"{engine} density check failed at ZYX {worst}, max abs {maximum} above {limit} in {failures} voxels",
    )
    return result
