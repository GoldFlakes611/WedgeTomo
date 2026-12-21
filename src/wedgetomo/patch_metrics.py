"""Independent feasibility bounds for IMOD's complete 24-track, 41-view solve."""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .geometry import require

Floats = NDArray[np.float64]
COMPONENT = 0.0003
LENGTH = math.sqrt(2) * COMPONENT
DEVIATION = LENGTH * math.sqrt(984 / 983)
ACCUMULATION = 0.00005


@dataclass(frozen=True)
class BinaryCheck:
    lengths: Floats
    initial: float
    minimum: float


def binary_check(
    points: Floats, tracks: Floats, rotation: Floats, tilt: Floats, residuals: Floats
) -> BinaryCheck:
    """Validate the internal solver in addition to the physical-frame projection.

    IMOD 5.1.12 input_vars.cpp stores the tilt table in single-precision
    radians. Centering works here because every view contains every patch.
    """
    t = (tilt.astype("f4") * np.float32(0.0174532)).astype(float)
    basis = np.column_stack((np.cos(t), np.sin(t)))
    xyz = points - points.mean(axis=0)
    xy = tracks - tracks.mean(axis=0)
    px = xyz[:, [0, 2]] @ basis.T
    projected = np.stack((px, np.broadcast_to(xyz[:, 1:2], px.shape)), axis=-1)
    delta = np.einsum("pvi,vij->pvj", projected, rotation) - xy
    require(
        np.max(abs(tracks - residuals[:, :, :2])) <= 0.005 + COMPONENT
        and np.max(abs(delta - residuals[:, :, 3:])) <= 0.005 + COMPONENT,
        "binary tracks disagree with signed fit coordinates",
    )
    # Under an arbitrary forward rotation, detector X is a linear combination
    # of the cosine and sine trajectories, and Y is constant. Project those
    # subspaces out before forming the two-column residual matrix.
    q, _ = np.linalg.qr(basis)
    cross = xy - np.einsum("ij,pjk->pik", q @ q.T, xy)
    along = xy - xy.mean(axis=1, keepdims=True)
    cos_residual = np.concatenate((cross[:, :, 0], along[:, :, 1]), axis=1)
    sin_residual = np.concatenate((-cross[:, :, 1], along[:, :, 0]), axis=1)
    design = np.column_stack((cos_residual.ravel(), sin_residual.ravel()))
    rms2 = design.T @ design / px.size
    theta = math.radians(93.5)
    start = np.array([math.cos(theta), math.sin(theta)])
    return BinaryCheck(
        np.linalg.norm(delta, axis=-1),
        math.sqrt(start @ rms2 @ start),
        math.sqrt(max(float(np.linalg.eigvalsh(rms2)[0]), 0.0)),
    )


def _weight_limits(
    lengths: Floats, bins: tuple[int, ...], known: dict[tuple[int, int], float]
) -> tuple[Floats, Floats, Floats, Floats]:
    """Bound the unreported weights with the printed histogram and outliers.

    A printed 0.1000 can lie on either side of 0.1. Match all rounded
    intervals in order to available bins. Tighten the bound only for weights
    whose bin is unambiguous, retaining both possibilities at boundaries.
    """
    remaining = list(bins)
    counts = list(bins)
    free = np.ones(lengths.shape, dtype=bool)
    fixed = []
    edges = [0.0, 0.0, 0.1, 0.2, 0.5, 1.0]
    for ij, weight in sorted(known.items(), key=lambda item: item[1]):
        low = max(0.0, weight - 0.0000501)
        high = min(1.0, weight + 0.0000501)
        matches = [
            b for b in range(5) if bins[b] and high >= edges[b] and low <= edges[b + 1]
        ]
        slot = next((b for b in matches if counts[b]), None)
        if slot is None:
            raise ValueError("outlier weights contradict the reported weight counts")
        counts[slot] -= 1
        if len(matches) == 1:
            remaining[slot] -= 1
            free[ij] = False
            fixed.append(
                (lengths[ij], max(edges[slot], low), min(edges[slot + 1], high))
            )
    lower = np.repeat(edges[:-1], remaining)
    upper = np.repeat(edges[1:], remaining)
    x = np.sort(lengths[free])
    if not fixed:
        return lower, upper, x[::-1], x
    values, lo, hi = np.array(fixed).T
    return np.r_[lower, lo], np.r_[upper, hi], np.r_[x[::-1], values], np.r_[x, values]


def _coupled_bound(
    lengths: Floats,
    bins: tuple[int, ...],
    known: dict[tuple[int, int], float],
    weighted: float,
    err: float,
    sign: int,
) -> float:
    """Upper bound on sign * mean(weight * length**2) at a given weighted mean.

    With p = sqrt(weight), sum(p * (length - mean)) vanishes. Add any
    multiple of that equation before bounding each quadratic independently.
    Each multiplier gives a necessary inequality, even with sparse sampling.
    """
    fixed = np.zeros(lengths.shape, dtype=bool)
    for index in known:
        fixed[index] = True
    values = np.array(list(known.values()))
    low = np.maximum(0.0, values - 0.0000501)
    high = np.minimum(1.0, values + 0.0000501)
    grid = np.exp2(np.arange(-4.0, 4.01, 0.25))
    factor: Floats = np.r_[-grid, 0.0, grid][:, None]

    def maximum(d: Floats, lower: float | Floats, upper: float | Floats) -> Floats:
        lo, hi = np.sqrt(lower), np.sqrt(upper)
        q = sign * np.maximum(0.0, d + sign * LENGTH) ** 2
        linear = factor * (d - weighted) + np.abs(factor) * err
        if sign > 0:
            points: Floats = np.maximum((q * lo + linear) * lo, (q * hi + linear) * hi)
            return points
        # Concave quadratic. When q is zero the extreme is at an endpoint.
        peak = np.divide(-linear, 2 * q, out=np.where(linear > 0, hi, lo), where=q != 0)
        p = np.clip(peak, lo, hi)
        stationary: Floats = (q * p + linear) * p
        return stationary

    total = maximum(np.array([lengths[i] for i in known]), low, high).sum(axis=1)
    free = lengths[~fixed]
    if free.size:
        # IMOD gives weight 1 to at least the lower half of each even-sized
        # group. Median adjustment and per-track rescue can only raise weights.
        edges = (0.0, 0.0, 0.1, 0.2, 0.5, 1.0, 1.0)
        counts = [*np.cumsum(bins[:-1]), lengths.size // 2]
        scores = np.stack(
            [
                maximum(free, left, right)
                for left, right in zip(edges[:-1], edges[1:], strict=True)
            ]
        )
        # Subtract a price for assigning a free observation below a bin
        # boundary. Adding price * count to the sum compensates exactly.
        # For rounded boundary weights use whichever count relaxes the bound.
        # Start each low bin at the marginal gain relative to [0.5, 1].
        # Sweep both directions through the boundaries, then price the
        # minimum count of unit weights. Every price is conservative.
        rank = min(
            free.size - 1, max(0, int(counts[3]) - int(np.count_nonzero(high < 0.5)))
        )
        relative = np.sort(scores[:4] - scores[4], axis=-1)[:, :, ::-1][:, :, rank]
        prices = np.zeros((len(counts), len(factor)))
        prices[:3] = relative[:3] - relative[1:]
        prices[3] = relative[3]
        scores[:4] -= relative[:, :, None]
        adjust = np.zeros_like(prices)
        for j in (3, 2, 1, 0, 1, 2, 3, 4):
            edge = edges[j + 1]
            count = int(counts[j])
            least = max(0, count - int(np.count_nonzero(low <= edge)))
            most = min(free.size, count - int(np.count_nonzero(high < edge)))
            require(least <= most, "inconsistent robust weight counts")
            subset = scores[: j + 1]
            subset += prices[j, :, None]
            gain = np.max(subset, axis=0) - np.max(scores[j + 1 :], axis=0)
            # Choose the marginal advantage at each allowed rank.
            ranked = np.sort(gain, axis=1)[:, ::-1]
            price = prices[j]
            price.fill(0)
            if most < free.size:
                price += np.maximum(ranked[:, most], 0.0)
            if least:
                price += np.minimum(ranked[:, least - 1], 0.0)
            subset -= price[:, None]
            adjust[j] = np.maximum(price * least, price * most)
        total += np.max(scores, axis=0).sum(axis=1) + adjust.sum(axis=0)
    return float(np.min(total)) / lengths.size


def check_robust(
    lengths: Floats,
    bins: tuple[int, ...],
    known: dict[tuple[int, int], float],
    weighted: float,
    rounding: float,
    cost: float,
) -> None:
    """IMOD funct.cpp and tiltalign.cpp use two different weight exponents."""
    lo, hi, down, up = _weight_limits(lengths, bins, known)
    # Rearrangement inequality, with individual intervals on the known terms.
    smallest = math.sqrt(np.mean(lo * np.maximum(0.0, down - LENGTH) ** 2))
    largest = math.sqrt(np.mean(hi * (up + LENGTH) ** 2))
    require(
        smallest - ACCUMULATION - 0.0000005
        <= cost
        <= largest + ACCUMULATION + 0.0000005,
        "robust objective incompatible with residuals and weight counts",
    )
    # A weighted mean m requires sum(sqrt(weight)*(length-m)) == 0.
    # Within each bin choose the endpoints that relax the bounds.
    err = LENGTH + rounding + ACCUMULATION
    high = up - weighted + err
    low = down - weighted - err
    lroot, hroot = np.sqrt(lo), np.sqrt(hi)
    require(
        np.maximum(high * lroot, high * hroot).sum() >= 0
        and np.minimum(low * lroot, low * hroot).sum() <= 0,
        "weighted residual incompatible with robust weight counts",
    )

    # Check joint feasibility with a common weight vector. The marginal
    # extrema above can be attained by entirely different assignments.
    guard = ACCUMULATION + 0.0000005
    require(
        max(0.0, cost - guard) ** 2
        <= _coupled_bound(lengths, bins, known, weighted, err, 1) + 1e-12
        and -((cost + guard) ** 2)
        <= _coupled_bound(lengths, bins, known, weighted, err, -1) + 1e-12,
        "robust objective and weighted residual cannot share common weights",
    )
