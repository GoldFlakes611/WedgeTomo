"""Particle coordinates, observation identity and immutable selection revisions.

A physical point is relative to a named specimen frame, in Å. Native coordinates
and scores are evidence. A selection refers to observations by identity, never
by the current row number. These contracts need neither a database nor a GPU.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, JsonValue, model_validator

from . import science as s
from .geometry import Point, require
from .measured import Name, Positive, Record, Sha, Size
from .storage import encode

Vector = NDArray[np.float64]
Triple = tuple[Size, Size, Size]
Half = Literal[1, 2]
Units = Literal["centered-A", "voxel", "fraction", "warp-fraction"]
Representation = Literal[
    "relion-stack2d", "relion-pseudo3d", "warp-stack2d", "warp-volume3d"
]


def identity(scope: str, *keys: str) -> str:
    """Namespace native identifiers by source. Exclude mutable poses and row indices."""
    return hashlib.sha256(encode([scope, *keys]).encode()).hexdigest()[:32]


def point(values: Vector) -> Point:
    require(
        values.shape == (3,) and np.isfinite(values).all(),
        "expected a finite XYZ point",
    )
    return float(values[0]), float(values[1]), float(values[2])


class Frame(Record):
    """A named registration to a common specimen frame for this series."""

    series: Name
    reconstruction: s.Identity
    specimen: Name
    grid_crs: Triple
    pitch_crs_A: tuple[Positive, Positive, Positive]
    origin_A: Point
    axes_crs: tuple[int, int, int] = (1, 2, 3)
    evidence: Name
    specimen_hand: s.Hand = "unknown"

    @model_validator(mode="after")
    def permuted(self) -> Self:
        require(
            {abs(k) for k in self.axes_crs} == {1, 2, 3},
            "expected three distinct spatial axes",
        )
        return self

    @classmethod
    def relion(
        cls,
        series: str,
        revision: str,
        specimen: str,
        grid: Triple,
        pitch: float,
        *,
        evidence: str,
    ) -> Self:
        return cls(
            series=series,
            reconstruction=revision,
            specimen=specimen,
            grid_crs=grid,
            pitch_crs_A=(pitch,) * 3,
            origin_A=point(-np.asarray(grid, dtype=float) * pitch / 2),
            evidence=evidence,
        )

    def linear(self) -> Vector:
        out = np.zeros((3, 3), dtype=np.float64)
        for i, k in enumerate(self.axes_crs):
            out[abs(k) - 1, i] = math.copysign(self.pitch_crs_A[i], k)
        return out

    def centered(self, coordinates: Point, units: Units) -> Point:
        if units == "centered-A":
            return point(np.asarray(coordinates, dtype=float))
        require(
            units in ("voxel", "fraction", "warp-fraction"),
            "expected a physical, voxel or fractional coordinate",
        )
        vec = np.asarray(coordinates, dtype=float)
        if units in ("fraction", "warp-fraction"):
            require(
                ((vec >= 0) & (vec <= 1)).all(),
                "fractional coordinates must lie in [0,1]",
            )
            # Warp's particle exporter interprets the endpoints as the
            # first and last *sample*, not the edges of the field.
            vec = vec * (np.asarray(self.grid_crs) - int(units == "warp-fraction"))
        return point(self.linear() @ vec + np.asarray(self.origin_A))

    def voxel(self, xyz_A: Point) -> Point:
        return point(
            np.linalg.solve(
                self.linear(), np.asarray(xyz_A) - np.asarray(self.origin_A)
            )
        )


def rotation(angles_deg: Point) -> Vector:
    """RELION Rot, Tilt, Psi as used by ParticleSet::getSubtomogramMatrix."""
    a, b, g = map(math.radians, angles_deg)
    ca, cb, cg = math.cos(a), math.cos(b), math.cos(g)
    sa, sb, sg = math.sin(a), math.sin(b), math.sin(g)
    return np.array(
        (
            (cg * cb * ca - sg * sa, cg * cb * sa + sg * ca, -cg * sb),
            (-sg * cb * ca - cg * sa, -sg * cb * sa + cg * ca, sg * sb),
            (sb * ca, sb * sa, cb),
        ),
        dtype=np.float64,
    )


def eulers(matrix: Vector) -> Point:
    b = math.acos(max(-1.0, min(1.0, float(matrix[2, 2]))))
    if abs(math.sin(b)) < 1e-9:
        sign = 1.0 if matrix[2, 2] > 0 else -1.0
        a, g = math.atan2(sign * matrix[0, 1], sign * matrix[0, 0]), 0.0
    else:
        a = math.atan2(matrix[2, 1], matrix[2, 0])
        g = math.atan2(matrix[1, 2], -matrix[0, 2])
    result = math.degrees(a), math.degrees(b), math.degrees(g)
    require(
        np.allclose(rotation(result), matrix, atol=1e-7, rtol=0),
        "ambiguous composed particle rotation",
    )
    return result


class Pose(Record):
    convention: Literal["RELION-ZYZ-deg"] = "RELION-ZYZ-deg"
    subtomogram_deg: Point | None = None
    angles_deg: Point | None = None
    origin_A: Point | None = None

    def local(self) -> Vector:
        return rotation(self.subtomogram_deg) if self.subtomogram_deg else np.eye(3)

    def matrix(self) -> Vector:
        require(self.angles_deg or self.subtomogram_deg, "no recorded orientation")
        return self.local() @ (
            rotation(self.angles_deg) if self.angles_deg else np.eye(3)
        )

    def position(self, xyz_A: Point) -> Point:
        if self.origin_A is None:
            return xyz_A
        return point(np.asarray(xyz_A) - self.local() @ np.asarray(self.origin_A))


class Score(Record):
    value: float
    definition: Name
    unit: Name | None = None


class Observation(Record):
    """One immutable source row. 'source' is a stable run or import identifier."""

    source: Name
    row: s.Index0
    native_id: Name
    frame: Name
    coordinates: Point
    units: Units
    template: s.Identity | None = None
    score: Score | None = None
    pose: Pose | None = None
    half: Half | None = None
    class_id: Size | None = None
    native: dict[str, JsonValue] = {}

    def key(self, series: str) -> str:
        return identity("observation", self.source, series, self.native_id)


class Picks(Record):
    format: Literal["wedge.observations/1"] = "wedge.observations/1"
    population: Name
    frames: dict[Name, Frame]
    observations: tuple[Observation, ...] = Field(min_length=1)
    source_sha256: Sha | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        seen = set()
        for obs in self.observations:
            require(
                obs.frame in self.frames,
                f"{obs.native_id}: unknown observation frame {obs.frame}",
            )
            frame = self.frames[obs.frame]
            frame.centered(obs.coordinates, obs.units)
            key = obs.key(frame.series)
            require(
                key not in seen,
                f"duplicate observation {obs.native_id} in {obs.source}",
            )
            seen.add(key)
        require(
            {o.frame for o in self.observations} == self.frames.keys(),
            "unreferenced particle frame",
        )
        return self


class Image(Record):
    revision: s.Identity
    role: Name
    index: Size | None = None
    representation: Representation
    identity: Sha
    weights: Name | None = None
    visibility: tuple[bool, ...] | None = None


class Particle(Record):
    """Resolved state. Symmetry copies share the physical particle ID in root."""

    id: s.Identity
    root: s.Identity
    series: Name
    specimen: Name
    population: Name
    xyz_A: Point
    observations: tuple[s.Identity, ...] = Field(min_length=1)
    centre_from: s.Identity
    pose_from: s.Identity | None
    pose: Pose | None = None
    half: Half | None = None
    class_id: Size | None = None
    image: Image | None = None
    operator: Name | None = None

    @model_validator(mode="after")
    def traceable(self) -> Self:
        require(
            len(set(self.observations)) == len(self.observations)
            and self.centre_from in self.observations
            and (self.pose_from is None or self.pose_from in self.observations),
            "invalid particle observation lineage",
        )
        require(
            (self.root != self.id) == (self.operator is not None),
            "symmetry copy needs a parent and operator",
        )
        return self

    def position(self) -> Point:
        return self.pose.position(self.xyz_A) if self.pose else self.xyz_A


def from_picks(data: Picks) -> tuple[Particle, ...]:
    out = []
    for obs in data.observations:
        frame = data.frames[obs.frame]
        oid = obs.key(frame.series)
        uid = identity("particle", data.population, oid)
        out.append(
            Particle(
                id=uid,
                root=uid,
                observations=(oid,),
                centre_from=oid,
                pose_from=oid if obs.pose else None,
                series=frame.series,
                specimen=frame.specimen,
                population=data.population,
                xyz_A=frame.centered(obs.coordinates, obs.units),
                pose=obs.pose,
                half=obs.half,
                class_id=obs.class_id,
            )
        )
    return tuple(out)


def halves(
    rows: Iterable[Particle],
    baseline: Mapping[str, int | None] | None = None,
    *,
    required: bool = False,
) -> dict[str, int]:
    """Audit physical identities and all merged observations, including operator copies."""
    assigned: dict[str, int] = {}
    result: dict[str, int] = {}
    ids = set()
    for row in rows:
        require(row.id not in ids, f"duplicate particle {row.id}")
        ids.add(row.id)
        old = baseline.get(row.id) if baseline else None
        require(old is None or old == row.half, f"particle {row.id} changed half-set")
        if row.half is None:
            require(not required, f"missing half-set for particle {row.id}")
            continue
        for key in (row.root, *row.observations):
            require(
                assigned.setdefault(key, row.half) == row.half,
                f"conflicting half-sets for {key}",
            )
        result[row.id] = row.half
    return result


class Exclusion(Record):
    id: s.Identity
    reason: Name
    retained: s.Identity | None = None
    distance_A: s.Nonnegative | None = None


class Delta(Record):
    """Changed fields only. All other fields resolve by UID in the pinned parent."""

    xyz_A: Point | None = None
    pose: Pose | None = None
    # None inherits the previous label. An unsampled mini-batch row has
    # no class in the new model, even if it had one in an earlier run.
    class_id: Size | Literal["unassigned"] | None = None
    half: Half | None = None
    # Tomographic updates can invalidate the observation without producing
    # a new extraction. The parent keeps the exact original payload.
    image: Image | Literal["invalidated"] | None = None
    observations: tuple[s.Identity, ...] | None = None
    pose_from: s.Identity | None = None


class Copy(Record):
    parent: s.Identity
    operator: Name


class Selection(Record):
    format: Literal["wedge.particle-selection/1"] = "wedge.particle-selection/1"
    population: Name
    parents: tuple[s.Identity, ...] = Field(min_length=1)
    ids: tuple[s.Identity, ...]
    inherited: dict[s.Identity, s.Identity]
    changes: dict[s.Identity, Delta] = {}
    copies: dict[s.Identity, Copy] = {}
    excluded: tuple[Exclusion, ...] = ()
    reason: Name

    @model_validator(mode="after")
    def partition(self) -> Self:
        keep = set(self.ids)
        lost = {entry.id for entry in self.excluded}
        require(
            len(keep) == len(self.ids)
            and len(lost) == len(self.excluded)
            and not keep & lost,
            "duplicate or contradictory particle membership",
        )
        require(
            keep == self.inherited.keys()
            and set(self.inherited.values()) <= set(self.parents)
            and self.changes.keys() <= keep
            and self.copies.keys() <= keep,
            "unknown particle inheritance",
        )
        require(
            all(e.retained is None or e.retained in keep for e in self.excluded),
            "unknown retained duplicate",
        )
        return self
