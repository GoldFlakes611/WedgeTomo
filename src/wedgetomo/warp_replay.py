"""Predict global Warp sums from calibrated samples without a CUDA dependency."""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .geometry import require
from .pixelio import Float, Plane


def _axis(values: Float, displacement: float) -> Float:
    """Solve for the cubic coefficients along axis zero, then evaluate x−d."""
    # Interpolating cubic splines have samples (c[i-1] + 4 c[i] + c[i+1])/6.
    # Repeat the end coefficients to close the two boundary equations. Eliminate
    # one row at a time across all independent lines in the detector plane.
    n = len(values)
    coeff = np.array(values, dtype=np.float32, order="C", copy=True)
    coeff *= 6
    inv = np.empty(n, dtype=np.float32)
    inv[0] = 0.2
    coeff[0] *= inv[0]
    for i in range(1, n):
        inv[i] = 1 / ((5 if i == n - 1 else 4) - inv[i - 1])
        coeff[i] -= coeff[i - 1]
        coeff[i] *= inv[i]
    for i in range(n - 2, -1, -1):
        coeff[i] -= coeff[i + 1] * inv[i]

    # Two adjacent linear texture lookups approximate the four basis weights.
    # Their fractional coordinates have eight bits of precision on this GPU.
    shift = -displacement
    start = math.floor(shift)
    t = shift - start
    left = (1 - t) ** 3 / 6
    right = t**3 / 6
    first = left + (4 - 6 * t**2 + 3 * t**3) / 6
    second = 1 - first
    lo = first * (round(256 * left / first) / 256)
    hi = second * (round(256 * right / second) / 256)
    result = np.zeros_like(coeff)
    for k, weight in enumerate((lo, first - lo, second - hi, hi)):
        offset = min(n, max(-n, start + k - 1))
        if offset < 0:
            result[:-offset] += coeff[0] * weight
            result[-offset:] += coeff[: n + offset] * weight
        elif offset > 0:
            result[: n - offset] += coeff[offset:] * weight
            result[n - offset :] += coeff[-1] * weight
        else:
            result += coeff * weight
    return result


@dataclass(frozen=True)
class Sums:
    odd: Float
    even: Float
    unweighted: Float | None

    def check_dose(self, actual: Float, control: Float) -> float | None:
        """Project the paired exports onto the independently predicted difference."""
        raw = self.unweighted
        if raw is None:
            return None
        delta = self.odd + self.even - raw
        power = float(np.mean(delta * delta, dtype=np.float64))
        peak = max(abs(float(np.min(raw))), abs(float(np.max(raw))))
        if math.sqrt(power) <= max(
            0.0001 * peak, 0.005 * float(np.std(raw, dtype=np.float64))
        ):
            return None
        # Use the same native interpolator on each side. A small common shift
        # error can dominate the effect at low doses even after rounding.
        strength = float(np.mean((actual - control) * delta, dtype=np.float64)) / power
        require(
            0.8 <= strength <= 1.2,
            f"Warp dose effect disagrees with calibrated frames ({strength:.6g})",
        )
        return strength


def predict(
    frames: Iterable[Plane],
    shifts_A: NDArray[np.float64],
    pitch: float,
    dose: float,
    check: Callable[[], None] | None = None,
) -> Sums:
    """Sum zero-based odd and even indices, filtering in the stored grid."""
    count = len(shifts_A)
    require(
        count >= 3
        and shifts_A.shape == (count, 2)
        and np.isfinite(shifts_A).all()
        and pitch > 0
        and dose >= 0,
        "invalid Warp replay geometry",
    )
    totals: list[Float] = []
    raw = None
    for j, (plane, (x, y)) in enumerate(zip(frames, shifts_A / pitch, strict=True)):
        if check:
            check()
        h, w = plane.shape
        if not totals:
            totals = [np.zeros((h, w), dtype=np.float32) for _ in range(2)]
            if dose:
                raw = np.zeros_like(totals[0])
        require(plane.shape == totals[0].shape, "inconsistent Warp detector grid")
        sample = _axis(_axis(np.asarray(plane, dtype=np.float32).T, x).T, y)
        if raw is not None:
            raw += sample
            # Filtering follows interpolation and precedes summation. A time
            # average of the transfer functions would lose per-frame weights.
            b = -0.75 * dose * (j + 0.5) / count
            ft = np.fft.rfft2(sample)
            ft *= np.exp(b * np.fft.rfftfreq(w, pitch) ** 2).astype(np.float32)
            ft *= np.exp(b * np.fft.fftfreq(h, pitch) ** 2).astype(np.float32)[:, None]
            sample = np.fft.irfft2(ft, s=(h, w), axes=(0, 1))
            del ft
        totals[j % 2] += sample
    return Sums(totals[1], totals[0], raw)


def compare(actual: Float, expected: Float) -> tuple[float, float]:
    """Bound the errors from binary16 storage, interpolation and FFT arithmetic."""
    require(
        actual.shape == expected.shape and np.isfinite(expected).all(),
        "invalid calibrated Warp sum",
    )
    delta = actual - expected
    lo = float(np.min(expected))
    hi = float(np.max(expected))
    scale = max(abs(lo), abs(hi))
    sd = float(np.std(expected, dtype=np.float64))
    peak = max(abs(float(np.min(delta))), abs(float(np.max(delta))))
    rms = math.sqrt(float(np.mean(np.square(delta), dtype=np.float64)))
    require(
        peak <= 0.015 * (hi - lo) + 0.001 * scale + 6e-8
        and rms <= 0.012 * sd + 0.00045 * scale + 6e-8,
        f"Warp sum disagrees with calibrated frames (peak {peak:.6g}, RMS {rms:.6g})",
    )
    return peak, rms
