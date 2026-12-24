"""Fixed-angle global fits in a common centered physical frame.

These calculations need only the view ledger and the numerical fit tables.
In particular the choice of origin cannot depend on any reconstructed samples.
"""

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from . import science as s
from .fields import Detector, Mapping, projection
from .geometry import Point, require
from .measured import Pair, Transform

PATCH = "imod.patch"
ARETOMO = "aretomo3.global"
KEYS = frozenset((PATCH, ARETOMO))
ORIGIN = "minimum squared translation on the fitted views"
Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Centered:
    shifts: tuple[Pair, ...]
    # Position of the native volume center in the centered frame, in pixels.
    native_center_px: Point

    def first(self, shape_xyz: tuple[int, int, int], pitch: float) -> Point:
        x, y, z = (
            (origin - (n - 1) / 2) * pitch
            for origin, n in zip(self.native_center_px, shape_xyz, strict=True)
        )
        return x, y, z


def center(angles_deg: tuple[float, ...], shifts: tuple[Pair, ...]) -> Centered:
    """Remove the three unobservable translations by projecting out P(θ).

    A new origin g shifts the alignment's translation by −P(θ)g and the
    coordinates on the native volume lattice by −g. The two changes cancel
    exactly when evaluating a detector position. The separate Y column is
    constant, so only a 2×2 system remains for X and Z.
    """
    count = len(angles_deg)
    require(
        3 <= count == len(shifts)
        and all(math.isfinite(x) and abs(x) <= 90 for x in angles_deg),
        "incomplete fixed-angle geometry",
    )
    require(
        all(math.isfinite(x) and abs(x) < 1e6 for row in shifts for x in row),
        "invalid native shift",
    )
    basis = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in angles_deg]
    aa = math.fsum(a * a for a, _ in basis)
    bb = math.fsum(b * b for _, b in basis)
    ab = math.fsum(a * b for a, b in basis)
    # PᵀP has largest eigenvalue N, with the smaller two from the XZ plane.
    minimum = 0.5 * (count - math.hypot(aa - bb, 2 * ab))
    require(
        minimum >= count / 100.0, "angular span cannot establish a stable 3D origin"
    )
    ax = math.fsum(a * u for (a, _), (u, _) in zip(basis, shifts, strict=True))
    bx = math.fsum(b * u for (_, b), (u, _) in zip(basis, shifts, strict=True))
    det = aa * bb - ab * ab
    x = (ax * bb - bx * ab) / det
    z = (bx * aa - ax * ab) / det
    y = math.fsum(v for _, v in shifts) / count
    result = tuple(
        (u - a * x - b * z, v - y) for (a, b), (u, v) in zip(basis, shifts, strict=True)
    )
    require(
        max(
            abs(math.fsum(uv[0] * cs[k] for uv, cs in zip(result, basis, strict=True)))
            for k in range(2)
        )
        <= 1e-9 * count
        and abs(math.fsum(v for _, v in result)) <= 1e-9 * count,
        "unstable centered alignment",
    )
    return Centered(result, (-x, -y, -z))


def rotation(axis_deg: float) -> tuple[float, float, float, float]:
    a = math.radians(axis_deg)
    c, d = math.cos(a), math.sin(a)
    return c, d, -d, c


@dataclass(frozen=True)
class Series:
    frame: Detector
    axis: float
    views: tuple[s.Exposure, ...]
    low_dose: bool = False

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(v.id for v in self.views)

    @property
    def angles(self) -> tuple[float, ...]:
        return tuple(v.effective_deg for v in self.views)

    @property
    def ranks(self) -> dict[str, int]:
        """Native mode 1 requires dense ranks even when entire tilts were rejected."""
        order = sorted(self.views, key=lambda v: v.acquisition or 0)
        require(
            all(v.acquisition for v in order)
            and len(set(v.acquisition for v in order)) == len(order),
            "incomplete acquisition order",
        )
        return {v.id: k for k, v in enumerate(order, 1)}

    def check(self, engine: str) -> None:
        n = len(self.views)
        require(
            engine in KEYS and 11 <= n <= 61 and len(set(self.ids)) == n,
            "expected 11 to 61 distinct global fit views",
        )
        require(
            self.frame.xy == (512, 512) and 1 <= self.frame.angpix <= 4.5,
            "global fits require 512-square unbinned input at 1–4.5 Å/px",
        )
        angles = self.angles
        require(
            all(
                abs(t) <= 70 and t == v.nominal_deg
                for t, v in zip(angles, self.views, strict=True)
            )
            and all(b - a >= 0.1 for a, b in zip(angles, angles[1:], strict=False))
            and angles[0] < 0 < angles[-1],
            "expected increasing fixed signed tilts on both sides of zero",
        )
        require(
            0 < abs(self.axis) <= 40 and abs(self.axis - round(self.axis, 4)) < 1e-10,
            "expected a fixed nonzero axis within ±40 degrees at 0.0001 degree precision",
        )
        center(angles, ((0.0, 0.0),) * n)
        if engine == ARETOMO:
            _ = self.ranks
            require(
                all(v.dose_e_A2 is not None and v.dose_e_A2 > 0 for v in self.views),
                "AreTomo3 needs the per-view exposure dose",
            )

    def mappings(self, fit: Centered) -> dict[str, Mapping]:
        dest = Detector(name="aligned", xy=self.frame.xy, angpix=self.frame.angpix)
        matrix = rotation(self.axis)
        return {
            uid: Mapping(
                source=self.frame,
                target=dest,
                rigid=Transform(matrix=matrix, shift_px=t),
            )
            for uid, t in zip(self.ids, fit.shifts, strict=True)
        }

    def exposures(
        self, rows: tuple[s.Exposure, ...], fit: Centered
    ) -> tuple[s.Exposure, ...]:
        by_id = self.mappings(fit)
        return tuple(
            v.model_copy(
                update=dict(
                    transform=by_id[v.id],
                    transform_state="known",
                    projection_A=projection(v.effective_deg),
                )
            )
            if v.id in by_id
            else v
            for v in rows
        )


@dataclass(frozen=True)
class Solution:
    engine: Literal["imod.patch", "aretomo3.global"]
    fit: Centered
    metrics: tuple[s.Metric, ...]
    diagnostics: dict[str, object]
    # Raw, zero-based pixel centers and the track and view indices.
    observations: Vector | None = None


def translations(rows: Vector) -> tuple[Pair, ...]:
    return tuple((float(x), float(y)) for x, y in rows)
