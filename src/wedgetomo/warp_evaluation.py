"""Check native WarpTools ts_eval_model tables against an independent rigid geometry.

Coordinates use the half-box origin in Å. Native point and tilt IDs start at one.
Tilt IDs enumerate only enabled rows. A geometric model without fitted CTF grids
predicts signed depth in both defocus columns, with zero azimuth and phase.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from typing import Any, Literal, Self

import numpy as np
from pydantic import Field, model_validator

from . import warp_geometry, warp_options
from .backend_settings import Settings
from .geometry import Point, require
from .measured import Name, Pair, Positive, Record, Sha, Size
from .warp_native import number

_INPUT = tuple(f"tomoCenteredCoordinate{a}Angst" for a in "XYZ")
_POINTS = tuple(f"centeredCoordinate{a}Angst" for a in "XYZ")
_TILTS = ("tiltID", "imageName", "voltage", "cs", "phaseShift")
_MAPPINGS = (
    "pointID",
    "tiltID",
    *_POINTS[:2],
    "angleRot",
    "angleTilt",
    "anglePsi",
    "defocusU",
    "defocusV",
    "defocusAngle",
)


def _coordinates(point: Iterable[float | str]) -> Point:
    x, y, z = (number(v) for v in point)
    # Warp parses Single and writes its shortest round-tripping decimal.
    for v in (x, y, z):
        require(
            abs(v) <= float(np.finfo(np.float32).max)
            and float(str(np.float32(v))) == v,
            "centered position would change at native precision",
        )
    return x, y, z


def centered_star(points_A: Iterable[Point]) -> bytes:
    """One Warp input loop for explicit centered positions, in the supplied order."""
    header = ["data_", "", "loop_", *(f"_{k} #{j}" for j, k in enumerate(_INPUT, 1))]
    rows = [" ".join(map(str, _coordinates(p))) for p in points_A]
    require(rows, "expected at least one centered position")
    return ("\n".join(header + rows) + "\n").encode("ascii")


def _loops(raw: bytes, *, positions: bool = False) -> dict[str, list[list[str]]]:
    """Unquoted Warp STAR loops, with optional ordinal annotations and one row per line."""
    blocks: dict[str, list[list[str]]] = {}
    block: str | None = None
    for line in raw.decode("utf-8-sig").splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        first = fields[0]
        if first.startswith("data_"):
            block = first[5:]
            require(len(fields) == 1 and block not in blocks, "invalid STAR data block")
            blocks[block] = []
        else:
            if block is None:
                raise ValueError("missing STAR data block")
            blocks[block].append(fields)
    if positions:
        require(len(blocks) == 1, "expected one centered input loop")
    else:
        require(
            set(blocks) == {"points", "tilts", "mappings"}, "incomplete evaluation STAR"
        )
    for name, lines in blocks.items():
        require(lines[:1] == [["loop_"]], "missing Warp STAR loop")
        columns: list[str] = []
        for fields in lines[1:]:
            if not fields[0].startswith("_"):
                break
            key = fields[0][1:]
            require(
                key
                and key not in columns
                and fields[1:] in ([], [f"#{len(columns) + 1}"]),
                "ambiguous STAR column or ordinal",
            )
            columns.append(key)
        expected = (
            _INPUT
            if positions
            else {"points": _POINTS, "tilts": _TILTS, "mappings": _MAPPINGS}[name]
        )
        require(
            set(expected) <= set(columns)
            and (positions or len(columns) == len(expected)),
            "unexpected Warp evaluation columns",
        )
        order = [columns.index(k) for k in expected]
        rows = lines[1 + len(columns) :]
        require(
            rows and all(len(r) == len(columns) for r in rows), "incomplete STAR rows"
        )
        blocks[name] = [[r[i] for i in order] for r in rows]
    return blocks


class Plan(Record):
    command: warp_options.Invocation
    input_star_sha256: Sha | None
    explicit_A: tuple[Point, ...] | None

    @model_validator(mode="after")
    def _request(self) -> Self:
        request = Settings(
            format="wedge.native-settings/1",
            package="WarpTools",
            build=self.command.build,
            tool="ts_eval_model",
            parameters=self.command.canonical,
        )
        require(
            self.command == warp_options.compile(request),
            "inconsistent evaluation command",
        )
        if "input_star" in self.command.canonical:
            require(
                self.explicit_A and self.input_star_sha256,
                "missing input STAR positions",
            )
            for point in self.explicit_A or ():
                _coordinates(point)
        else:
            require(
                self.explicit_A is None and self.input_star_sha256 is None,
                "unexpected input STAR",
            )
            values: dict[str, Any] = self.command.canonical
            # All integer grid products up through 2**24 are exact in Single.
            require(
                max(values["grid_extent"]) <= 2**24,
                "grid exceeds native coordinate precision",
            )
        return self

    @property
    def count(self) -> int:
        if self.explicit_A is not None:
            return len(self.explicit_A)
        values: dict[str, Any] = self.command.canonical
        return math.prod(values["grid_dims"])

    def point(self, point_id: int) -> Point:
        """Compute an ideal grid position without allocating an entire native array."""
        require(
            type(point_id) is int and 1 <= point_id <= self.count, "unknown point ID"
        )
        i = point_id - 1
        if self.explicit_A is not None:
            return self.explicit_A[i]
        values: dict[str, Any] = self.command.canonical
        nx, ny, nz = values["grid_dims"]
        a, b, c = values["grid_extent"]
        yz, x = divmod(i, nx)
        z, y = divmod(yz, ny)
        return (
            x * a / max(1, nx - 1) - a / 2,
            y * b / max(1, ny - 1) - b / 2,
            z * c / max(1, nz - 1) - c / 2,
        )


def plan(settings: Settings, *, input_star: bytes | None = None) -> Plan:
    """Resolve exact requests only. Nonzero singleton spans require explicit coordinates."""
    require(settings.tool == "ts_eval_model", "expected ts_eval_model")
    command = warp_options.compile(settings)
    points = None
    digest = None
    if input_star is not None:
        rows = next(iter(_loops(input_star, positions=True).values()))
        points = tuple(_coordinates(r) for r in rows)
        digest = hashlib.sha256(input_star).hexdigest()
    return Plan(command=command, input_star_sha256=digest, explicit_A=points)


class Tilt(Record):
    """Source identity and the signed model slopes in Å per Å.

    The mean describes serialized values only. Neither an observed phase
    nor a nonzero depth gradient establishes a successful CTF fit.
    """

    tilt_id: Size
    row_index: int = Field(ge=0)
    source_id: Name
    image_name: Name
    voltage_kV: Positive
    cs_mm: Positive
    phase_deg: float
    mean_reference: Literal["absent", "zero", "nonzero"]
    expected_phase_deg: float
    expected_axis_deg: float
    detector_gradient: tuple[Point, Point]
    depth_gradient: Point


class Errors(Record):
    """Maximum absolute component errors over one or more mappings."""

    detector_px: float
    matrix: float
    focus_A: float
    axis_deg: float
    phase_deg: float


LIMITS = Errors(
    detector_px=0.001, matrix=1e-5, focus_A=0.02, axis_deg=0.0002, phase_deg=0.0051
)


class Mapping(Record):
    point_id: Size
    tilt_id: Size
    detector_A: Pair
    euler_deg: Point
    defocus_uv_A: Pair
    defocus_angle_deg: float
    expected_detector_A: Pair
    expected_depth_A: float
    expected_defocus_uv_A: Pair
    errors: Errors


class Report(Record):
    format: Literal["wedge.warp-evaluation/1"] = "wedge.warp-evaluation/1"
    plan: Plan
    geometry: warp_geometry.Geometry
    output_sha256: Sha
    reference_voltage_kV: Positive | None
    reference_cs_mm: Positive | None
    focus_reference: Literal["depth_only", "per_tilt_model"]
    requested_A: tuple[Point, ...]
    observed_A: tuple[Point, ...]
    tilts: tuple[Tilt, ...]
    mappings: tuple[Mapping, ...]
    peak: Errors


def euler_matrix(euler_deg: Point) -> warp_geometry.Matrix:
    """Passive ZYZ Euler angles in the native rot, tilt, psi order."""
    u, v, w = map(math.radians, euler_deg)

    def z(a: float) -> warp_geometry.Matrix:
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    c, s = math.cos(v), math.sin(v)
    tilt = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    return np.asarray(z(w) @ tilt @ z(u), dtype=np.float64)


def _tilts(
    geometry: warp_geometry.Geometry,
    rows: list[list[str]],
    voltage_kV: float | None,
    cs_mm: float | None,
) -> tuple[Tilt, ...]:
    active = [(i, r) for i, r in enumerate(geometry.rows) if r.enabled]
    require(active and len(active) == len(rows), "unexpected number of active tilts")
    result: list[Tilt] = []
    for j, ((index, r), fields) in enumerate(zip(active, rows, strict=True), 1):
        require(
            fields[:2] == [str(j), r.source.name], "wrong compact tilt ID or image name"
        )
        voltage, cs, phase = map(number, fields[2:])
        # The native table prints voltage and Cs to two and four decimal places.
        if voltage_kV is not None:
            require(
                abs(voltage - number(voltage_kV)) <= 0.005000001, "voltage mismatch"
            )
        if cs_mm is not None:
            require(abs(cs - number(cs_mm)) <= 0.000050001, "Cs mismatch")
        if result:
            require(
                (voltage, cs) == (result[0].voltage_kV, result[0].cs_mm),
                "inconsistent optical calibration",
            )
        matrix = warp_geometry.camera(r.tilt_deg, r.axis_deg, geometry.level_deg)
        result.append(
            Tilt(
                tilt_id=j,
                row_index=index,
                source_id=r.source.id,
                image_name=fields[1],
                voltage_kV=voltage,
                cs_mm=cs,
                phase_deg=phase,
                mean_reference="absent"
                if r.mean_um is None
                else "zero"
                if r.mean_um == 0
                else "nonzero",
                expected_phase_deg=180 * (r.phase_pi or 0),
                expected_axis_deg=r.azimuth_deg or 0,
                detector_gradient=(tuple(matrix[0]), tuple(matrix[1])),
                depth_gradient=tuple(-matrix[2] if geometry.inverted else matrix[2]),
            )
        )
    return tuple(result)


def _mapping(
    geometry: warp_geometry.Geometry,
    point_id: int,
    point: Point,
    tilt: Tilt,
    fields: list[str],
) -> Mapping:
    require(
        fields[:2] == [str(point_id), str(tilt.tilt_id)], "wrong mapping order or ID"
    )
    x, y, rot, angle, psi, u, v, axis = map(number, fields[2:])
    position = geometry.project(tilt.source_id, point)
    xy = position.detector_A
    focus = position.defocus_uv_A or (position.depth_A, position.depth_A)
    # Inverted optics affects focus only. Euler angles describe the proper rotation.
    predicted = np.array((*tilt.detector_gradient, tilt.depth_gradient))
    if geometry.inverted:
        predicted[2] *= -1
    errors = Errors(
        detector_px=max(abs(x - xy[0]), abs(y - xy[1])) / geometry.pitch_A,
        matrix=float(np.max(np.abs(predicted - euler_matrix((rot, angle, psi))))),
        focus_A=max(abs(u - focus[0]), abs(v - focus[1])),
        axis_deg=abs(axis - tilt.expected_axis_deg),
        phase_deg=abs(tilt.phase_deg - tilt.expected_phase_deg),
    )
    for key in Errors.model_fields:
        err = getattr(errors, key)
        require(
            err <= getattr(LIMITS, key),
            f"point {point_id}, tilt {tilt.tilt_id}: {key} error {err} exceeds tolerance",
        )
    return Mapping(
        point_id=point_id,
        tilt_id=tilt.tilt_id,
        detector_A=(x, y),
        euler_deg=(rot, angle, psi),
        defocus_uv_A=(u, v),
        defocus_angle_deg=axis,
        expected_detector_A=xy,
        expected_depth_A=position.depth_A,
        expected_defocus_uv_A=focus,
        errors=errors,
    )


def read(
    plan: Plan,
    geometry: warp_geometry.Geometry,
    raw: bytes,
    *,
    voltage_kV: float | None = None,
    cs_mm: float | None = None,
) -> Report:
    """Validate one unmodified evaluation table against the supplied rigid XML model.

    The optional calibration anchors are external to Geometry. With neither supplied,
    the voltage and spherical aberration entries are checked only for consistency.
    """
    plan = Plan.model_validate(plan)
    geometry = warp_geometry.Geometry.model_validate(geometry)
    blocks = _loops(raw)
    require(len(blocks["points"]) == plan.count, "unexpected evaluation point count")
    requested = tuple(plan.point(i + 1) for i in range(plan.count))
    observed = tuple((number(x), number(y), number(z)) for x, y, z in blocks["points"])
    require(requested == observed, "emitted centered positions differ from request")
    tilts = _tilts(geometry, blocks["tilts"], voltage_kV, cs_mm)
    rows = blocks["mappings"]
    require(
        len(rows) == len(requested) * len(tilts), "missing or extra evaluation mappings"
    )
    mappings = tuple(
        _mapping(geometry, i + 1, point, t, rows[i * len(tilts) + j])
        for i, point in enumerate(requested)
        for j, t in enumerate(tilts)
    )
    peak = Errors(
        **{
            key: max(getattr(m.errors, key) for m in mappings)
            for key in Errors.model_fields
        }
    )
    return Report(
        plan=plan,
        geometry=geometry,
        output_sha256=hashlib.sha256(raw).hexdigest(),
        reference_voltage_kV=voltage_kV,
        reference_cs_mm=cs_mm,
        focus_reference="depth_only"
        if geometry.rows[0].mean_um is None
        else "per_tilt_model",
        requested_A=requested,
        observed_A=observed,
        tilts=tilts,
        mappings=mappings,
        peak=peak,
    )
