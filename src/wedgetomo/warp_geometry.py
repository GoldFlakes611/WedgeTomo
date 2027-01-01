"""Tilt geometry in the centered coordinate system used by WarpTools.

All distances in this module are in Å. Points in an evaluation STAR table
are relative to half the physical box size. This differs from the midpoint
of the first and last samples. The native angle is used as serialized.
"""

from __future__ import annotations

import math
from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from . import ts_xml, warp_native
from .geometry import Point, require
from .measured import Angle, Name, Pair, Positive, Record, Sha

Matrix = NDArray[np.float64]


def camera(tilt_deg: float, axis_deg: float, level_deg: Pair) -> Matrix:
    """Rz(axis) Ry(−tilt − levelY) Rx(levelX), acting on a column vector."""
    x, y, z = map(math.radians, (level_deg[0], -tilt_deg - level_deg[1], axis_deg))
    cx, cy, cz = map(math.cos, (x, y, z))
    sx, sy, sz = map(math.sin, (x, y, z))
    return np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )


class Binding(Record):
    """A source exposure mapped to one physical row of the private TOMOSTAR."""

    id: Name
    name: Name
    source_section: int = Field(ge=0)
    acquisition: int = Field(ge=0)
    nominal_deg: Angle
    axis_deg: float = Field(ge=-360, le=360)
    prior_e_A2: float = Field(ge=0)
    dose_e_A2: float = Field(ge=0)
    plane_sha256: Sha


class Row(Record):
    source: Binding
    tilt_deg: Angle
    axis_deg: float = Field(ge=-360, le=360)
    offset_A: Pair
    enabled: bool
    fov: float | None = Field(default=None, ge=0, le=1)
    mean_um: float | None = None
    split_um: float | None = None
    azimuth_deg: float | None = None
    phase_pi: float | None = None

    @model_validator(mode="after")
    def _complete(self) -> Self:
        count = sum(
            v is not None
            for v in (self.mean_um, self.split_um, self.azimuth_deg, self.phase_pi)
        )
        require(count in (0, 4), "incomplete per-tilt optical model")
        return self


class Position(Record):
    detector_A: Pair
    depth_A: float
    defocus_uv_A: Pair | None


class Geometry(Record):
    """Unwarped, rigid tilt series. The level angles do not change the viewing axis."""

    format: Literal["wedge.warp-geometry/1"] = "wedge.warp-geometry/1"
    pitch_A: Positive
    level_deg: Pair
    inverted: bool
    rows: tuple[Row, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _identities(self) -> Self:
        for key in ("id", "name", "acquisition", "source_section"):
            require(
                len({getattr(r.source, key) for r in self.rows}) == len(self.rows),
                f"ambiguous Warp {key}",
            )
        require(
            len({r.mean_um is None for r in self.rows}) == 1,
            "inconsistent optical coverage",
        )
        return self

    @property
    def active(self) -> tuple[Row, ...]:
        return tuple(r for r in self.rows if r.enabled)

    def project(
        self, view_id: str, point_A: Point, *, sample_centers: bool = False
    ) -> Position:
        """Project in Warp coordinates, optionally changing both origins to (N−1)/2.

        Optical inversion negates only depth. No specimen handedness or
        cross-engine orientation is inferred from the optical direction.
        """
        row = next((r for r in self.active if r.source.id == view_id), None)
        if not row:
            raise ValueError("unknown or disabled Warp tilt")
        half = self.pitch_A / 2 if sample_centers else 0.0
        p = np.asarray(point_A, dtype=np.float64)
        require(
            p.shape == (3,) and np.isfinite(p).all(), "expected a finite position in Å"
        )
        u, v, z = camera(row.tilt_deg, row.axis_deg, self.level_deg) @ (p - half)
        depth = float(-z if self.inverted else z)
        uv = None
        if row.mean_um is not None and row.split_um is not None:
            mean = depth + row.mean_um * 1e4
            uv = (mean + 5000 * row.split_um, mean - 5000 * row.split_um)
        return Position(
            detector_A=(
                float(u + half + row.offset_A[0]),
                float(v + half + row.offset_A[1]),
            ),
            depth_A=depth,
            defocus_uv_A=uv,
        )


def read(
    raw: bytes, sources: tuple[Binding, ...], pitch_A: float, *, optics: bool = False
) -> Geometry:
    """Load the actual XML in input order. Refuse displacements the model cannot store."""
    doc = warp_native.xml(raw, "TiltSeries")
    num = warp_native.number
    n = len(sources)
    require(
        n > 0 and tuple(r.name for r in sources) == ts_xml.lines(doc, "MoviePath"),
        "Warp movie assignment differs from source order",
    )
    hand = doc.get("AreAnglesInverted")
    require(hand in ("True", "False"), "unknown Warp defocus hand")
    level = (num(doc.get("LevelAngleX")), num(doc.get("LevelAngleY")))
    mag = doc.get("MagnificationCorrection", "")
    require(
        tuple(map(num, mag.split(","))) == (1.0, 0.0, 0.0, 1.0),
        "unsupported Warp magnification correction",
    )
    for name in ("MovementX", "MovementY", "AngleX", "AngleY", "AngleZ"):
        require(
            warp_native.grid(doc, name) == (0.0,),
            "unexpected local movement or rotation",
        )
    for axis in "XYZ":
        field = warp_native.child(doc, "GridVolumeWarp" + axis)
        require(
            field.attrib == dict(Width="1", Height="1", Depth="1", Duration="1")
            and len(field) == 1
            and field[0].tag == "Node"
            and field[0].attrib == dict(X="0", Y="0", Z="0", W="0", Value="0"),
            "non-rigid volume displacements cannot be discarded",
        )
    columns = [
        ts_xml.lines(doc, k)
        for k in (
            "Angles",
            "AxisAngle",
            "AxisOffsetX",
            "AxisOffsetY",
            "Dose",
            "UseTilt",
        )
    ]
    require(all(len(c) == n for c in columns), "incomplete tilt geometry")
    fov = tuple(map(num, ts_xml.lines(doc, "FOVFraction")))
    require(len(fov) == n or (n > 1 and fov == (1.0,)), "ambiguous tilt coverage")
    grids = [
        warp_native.grid(doc, k, n if optics else 1)
        for k in ("CTF", "CTFDefocusDelta", "CTFDefocusAngle", "CTFPhase")
    ]
    if not optics:
        require(
            all(g == (0.0,) for g in grids),
            "unexpected optical model on a geometric fit",
        )
    rows = []
    for i, source in enumerate(sources):
        angle, axis_deg, x, y, dose, use = (c[i] for c in columns)
        require(
            use in ("True", "False") and abs(num(dose) - source.prior_e_A2) <= 0.00005,
            "unknown tilt inclusion or altered prior dose",
        )
        rows.append(
            Row(
                source=source,
                tilt_deg=num(angle),
                axis_deg=num(axis_deg),
                offset_A=(num(x), num(y)),
                enabled=use == "True",
                fov=fov[i] if len(fov) == n else None,
                mean_um=grids[0][i] if optics else None,
                split_um=grids[1][i] if optics else None,
                azimuth_deg=grids[2][i] if optics else None,
                phase_pi=grids[3][i] if optics else None,
            )
        )
    return Geometry(
        pitch_A=pitch_A, level_deg=level, inverted=hand == "True", rows=tuple(rows)
    )


def check_import(
    model: Geometry,
    xf: bytes,
    tlt: bytes,
    *,
    alignment_pitch_A: float,
    min_fov: float = 0.0,
) -> None:
    """Check every rigid transform and the XML selection against an uncut, ordered pair."""
    if not (
        0 <= min_fov <= 1
        and math.isfinite(alignment_pitch_A)
        and alignment_pitch_A >= model.pitch_A
    ):
        raise ValueError("invalid Warp alignment sampling or field-of-view fraction")

    def data(raw: bytes, width: int) -> Matrix:
        lines = [s.split() for s in raw.decode("ascii").splitlines() if s.strip()]
        require(
            len(lines) == len(model.rows) and all(len(v) == width for v in lines),
            "missing or extra native alignment rows",
        )
        return np.array([[warp_native.number(c) for c in v] for v in lines])

    transforms = data(xf, 6)
    tilts = data(tlt, 1).ravel()
    require(any(tilts), "all-zero tilt table would be ignored by Warp")
    for row, (a, b, c, d, u, v), tilt in zip(
        model.rows, transforms, tilts, strict=True
    ):
        require(
            abs(a - d) <= 1e-5
            and abs(b + c) <= 1e-5
            and abs(math.hypot(a, b) - 1.0) <= 0.00072,
            "XF contains scaling, reflection or shear outside rigid print precision",
        )
        angle = math.degrees(math.atan2(-c, a))
        offset = -np.array([a * u + c * v, b * u + d * v]) * alignment_pitch_A
        require(
            abs(row.tilt_deg - tilt) <= 0.00005
            and abs(math.remainder(row.axis_deg - angle, 360)) <= 0.00005
            and max(abs(offset - row.offset_A)) <= 0.0005,
            f"Warp did not import the expected transform for {row.source.id}",
        )
        require(
            row.fov is not None
            and row.enabled == (np.float32(row.fov) >= np.float32(min_fov)),
            "unexpected view rejection after alignment import",
        )
