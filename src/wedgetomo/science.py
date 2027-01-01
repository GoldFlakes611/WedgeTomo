"""Versioned scientific records. Values and field references have no storage dependencies."""

import math
import re
from collections.abc import Mapping as Index
from datetime import datetime
from typing import Annotated, Any, Literal, Self

from pydantic import (
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from . import bundle, calibration, falcon, intake_contract, mdoc
from .fields import ArraySpec, Block, Detector, Dimension, Mapping, projection
from .geometry import Point, require
from .maps import Density
from .measured import Angle, Asset, Name, Pair, Positive, Record, Sha, Size, Transform
from .model_record import ModelSet

Identity = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Index0 = Annotated[int, Field(ge=0, lt=2**31)]
Nonnegative = Annotated[float, Field(ge=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Rotation = Annotated[float, Field(ge=-180, le=180)]
Scalar = str | float | int | bool | None
Verdict = Literal["fully-supported", "partially-supported", "unsupported", "unverified"]
Status = Literal["absent", "unknown", "known"]
Hand = Literal["positive", "negative", "unknown"]


def _portable(value: str) -> bool:
    return not re.search(
        r"(?:^|[=\s])(?:/|~[/\\]|[a-zA-Z]:[/\\]|\\\\|[a-zA-Z][\w+.-]*://|\.\.[/\\])",
        value,
    )


def _secret(name: str) -> bool:
    key = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).casefold()
    return bool(
        re.search(
            r"(?:^|[^a-z0-9])(?:password|passwd|secret|credentials?|token|authorization|"
            r"(?:access|refresh|auth|bearer)[-_]?token|api[-_]?key|private[-_]?key)(?:$|[^a-z0-9])",
            key,
        )
    )


class Setting(Record):
    name: Name
    value: Scalar | tuple[Scalar, ...]
    unit: Name | None = None

    @model_validator(mode="after")
    def portable(self) -> Self:
        require(not _secret(self.name), "private setting")
        values = self.value if isinstance(self.value, tuple) else (self.value,)
        require(
            all(
                not isinstance(v, str)
                or _portable(
                    v.replace(" / ", " ")
                    if self.name in ("name", "reason", "reasons", "series", "ids")
                    else v
                )
                for v in values
            ),
            "machine path in portable setting",
        )
        return self


def _unique(names: tuple[str, ...], label: str) -> None:
    require(len(names) == len(set(names)), f"duplicate {label}")


class Resource(Asset):
    """Portable locator. Paths are relative to an explicitly supplied asset root."""

    role: Name
    kind: Literal[
        "movie",
        "gain",
        "view",
        "stack",
        "aligned",
        "volume",
        "tracks",
        "native",
        "metadata",
        "half",
        "reference",
        "mask",
    ]
    size: Annotated[int, Field(ge=0, lt=2**63)] | None = None
    locator: Literal["portable", "unresolved"] = "portable"
    origin: Asset | None = None
    branch: Literal["original", "unweighted", "weighted", "unknown"] = "unknown"

    @property
    def source_path(self) -> str:
        """Different unavailable files may legitimately have identical digests."""
        return (
            self.origin.path
            if self.origin and self.locator == "unresolved"
            else self.path
        )

    @model_validator(mode="after")
    def portable(self) -> Self:
        require(
            not self.path.startswith("~") and len(self.path.encode("utf8")) <= 1024,
            "invalid asset locator",
        )
        require(
            (self.locator == "portable" and not self.path.startswith("unresolved/"))
            or (
                self.locator == "unresolved"
                and self.path == f"unresolved/{self.sha256}"
                and self.origin is not None
            ),
            "invalid unresolved locator",
        )
        require(
            self.origin is None or self.origin.sha256 == self.sha256,
            "changed source digest",
        )
        return self


class Sampling(Record):
    angpix: Positive
    origin: Literal["measured", "derived", "assumed", "override", "MDOC", "supplied"]
    evidence: Name | None
    prior_angpix: Positive | None = None
    reason: Name | None = None

    @model_validator(mode="after")
    def justified(self) -> Self:
        require(
            (self.origin == "override") == (self.prior_angpix is not None),
            "sampling override mismatch",
        )
        if self.origin in ("assumed", "derived", "override"):
            require(self.reason, "sampling needs reason")
        return self


class Acquisition(Record):
    profile: Literal["wedge.serialem-mdoc/1", "wedge.measured/1"] | None = None
    serialem: bool = False
    detector_xy: tuple[Dimension, Dimension]
    sampling: Sampling
    binning: Positive
    prepared: Sampling
    metadata: Name
    nominal_axis_deg: Rotation | None


class MovieAcquisition(Acquisition):
    encoding: Literal["mrc2014-f32", "tiff-lzw-u16"]
    sampling_note: Name
    oriented_gain_sha256: Sha | None


class FalconAcquisition(Acquisition):
    readout: falcon.Readout
    sampling_note: Name


class Fit(Record):
    model: Name
    axis_deg: Rotation
    method: Name
    producer: Name
    tracks: Name | None = None
    transforms: Name | None = None
    diagnostics: Name | None = None


class HandEvidence(Record):
    hand: Literal["defocus", "specimen"]
    result: Literal["positive", "negative"]
    method: Name
    evidence: Name
    correction: Name


class Window(Record):
    detector: Detector
    start_xy: tuple[Index0, Index0]
    extent_xy: tuple[Dimension, Dimension]
    flip_x: bool
    flip_y: bool
    binning: Positive
    order: Literal["crop-flip-bin"] = "crop-flip-bin"

    def check(self, target: Detector) -> None:
        require(
            all(
                s + n <= bound and abs(n / self.binning - out) <= 0.500001
                for s, n, bound, out in zip(
                    self.start_xy,
                    self.extent_xy,
                    self.detector.xy,
                    target.xy,
                    strict=True,
                )
            )
            and math.isclose(
                self.detector.angpix * self.binning, target.angpix, rel_tol=1e-6
            ),
            "inconsistent detector window or sampling",
        )

    def original(self, u: float, v: float) -> Pair:
        x, y = ((u + 0.5) * self.binning, (v + 0.5) * self.binning)
        return (
            self.start_xy[0] + (self.extent_xy[0] - x if self.flip_x else x) - 0.5,
            self.start_xy[1] + (self.extent_xy[1] - y if self.flip_y else y) - 0.5,
        )


class Frames(Record):
    """Stable, zero-based frame identities. A group is a half-open frame interval."""

    movie: Name
    count: Dimension
    group_size: Dimension = 1
    dose_e_A2: tuple[Nonnegative, ...] | None = None
    uniform_e_A2: Nonnegative | None = None
    grouping: Literal["keep-tail"] = "keep-tail"

    @property
    def groups(self) -> int:
        return (self.count + self.group_size - 1) // self.group_size

    def group(self, index: int) -> tuple[int, int]:
        require(type(index) is int and 0 <= index < self.groups, "unknown frame group")
        first = index * self.group_size
        return first, min(self.count, first + self.group_size)

    def identity(self, index: int) -> tuple[str, int]:
        require(type(index) is int and 0 <= index < self.count, "unknown frame")
        return self.movie, index

    @model_validator(mode="after")
    def complete(self) -> Self:
        require(
            self.dose_e_A2 is None or len(self.dose_e_A2) == self.groups,
            "incomplete frame dose history",
        )
        require(
            self.dose_e_A2 is None or self.uniform_e_A2 is None, "ambiguous frame dose"
        )
        return self

    def group_dose(self, index: int) -> float | None:
        start, end = self.group(index)
        if self.dose_e_A2 is not None:
            return self.dose_e_A2[index]
        if self.uniform_e_A2 is not None:
            return self.uniform_e_A2 * (end - start)
        return None


class Gain(Record):
    asset: Name
    operation: Literal["multiply", "divide"]
    transpose: bool
    flip_x: bool
    flip_y: bool
    order: Literal["transpose-flip"] = "transpose-flip"


class Trajectory(Record):
    """Corrective forward displacements per rendered frame or temporal knot."""

    block: Sha
    basis: Literal["samples", "cubic-bspline"]
    boundary: Literal["discrete", "clamped"]
    knots_tyx: tuple[Dimension, Dimension, Dimension]
    origin_txy: Point
    step_txy: tuple[Positive, Positive, Positive]
    coordinates: Literal["group,detector-A"] = "group,detector-A"
    direction: Literal["add-to-raw"] = "add-to-raw"

    def check(self, spec: ArraySpec, frames: Frames) -> None:
        require(
            spec.id == self.block
            and spec.shape == (*self.knots_tyx, 2)
            and spec.axes == ("time", "y", "x", "xy")
            and spec.unit == "Å"
            and spec.dtype in ("<f8", "<f4"),
            "incompatible motion block",
        )
        if self.basis == "samples":
            require(
                self.knots_tyx[0] == frames.groups
                and self.boundary == "discrete"
                and self.origin_txy[0] == 0
                and self.step_txy[0] == 1,
                "incomplete frame trajectory",
            )
        else:
            require(self.boundary == "clamped", "unknown spline boundary")


class Optics(Record):
    voltage_kV: Positive | None = None
    cs_mm: Nonnegative | None = None
    amplitude_contrast: Fraction | None = None
    defocus_hand: Hand = "unknown"
    specimen_hand: Hand = "unknown"


class Focus(Record):
    """Positive underfocus in Å. Astigmatism is measured from +column toward +row."""

    u_A: float
    v_A: float
    azimuth_deg: Annotated[float, Field(ge=0, lt=180)]
    phase_rad: float | None
    gradient_A_per_A: Pair | None
    evidence: Name
    convention: Literal["underfocus-positive,U-from-column-to-row"] = (
        "underfocus-positive,U-from-column-to-row"
    )


class Treatment(Record):
    operation: Literal[
        "gain",
        "integrate",
        "motion",
        "dose",
        "ctf",
        "filter",
        "bin",
        "resample",
        "alignment",
        "crop",
        "flip",
        "normalization",
    ]
    state: Literal["estimated", "requested", "applied", "unknown"]
    model: Name
    branch: Literal["all", "unweighted", "weighted", "volume"] = "all"
    settings: tuple[Setting, ...] = ()
    evidence: Name | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        _unique(tuple(item.name for item in self.settings), "correction setting")
        require(
            self.operation != "dose"
            or self.state != "applied"
            or self.branch in ("weighted", "volume"),
            "unweighted branch cannot be dose weighted",
        )
        return self


class Metric(Record):
    name: Name
    value: float
    unit: Name
    population: Name
    count: Size
    method: Name
    uncertainty: Nonnegative | None = None
    limit: float | None = None
    worst: tuple[str | int, ...] = ()

    @model_validator(mode="after")
    def magnitude(self) -> Self:
        if self.name in (
            "mean residual",
            "max_distance_A",
            "max_translation_error_px",
            "max_spot_error_px",
            "max_density_error",
            "max_abs_error",
            "max_abs",
            "max_x_A",
            "max_y_A",
            "max_z_A",
            "rms",
            "exceedances",
        ):
            require(self.value >= 0, "negative norm, count or error magnitude")
        if self.name == "exceedances":
            require(
                self.value.is_integer() and self.value <= self.count,
                "invalid exceedance count",
            )
        return self


class Tracks(Record):
    """Sparse tracks are rows of (track index, view index, u, v[, confidence])."""

    block: Sha
    kind: Literal["bead", "patch"]
    track_ids: tuple[Name, ...] = Field(min_length=1)
    view_ids: tuple[Name, ...] = Field(min_length=1)
    frame: Name
    confidence: bool = False
    residual: Name | None = None

    def check(self, block: Block) -> None:
        import numpy as np

        _unique(self.track_ids, "track ID")
        _unique(self.view_ids, "track view")
        spec = block.spec
        require(
            spec.id == self.block
            and spec.axes == ("observation", "column")
            and spec.dtype == "<f8"
            and spec.unit
            == "index,index,px,px" + (",fraction" if self.confidence else "")
            and spec.shape[1] == (5 if self.confidence else 4),
            "incompatible track block",
        )
        points = block.decode().astype(np.float64, copy=False)
        ids = points[:, :2]
        require(
            np.all(
                (ids >= 0)
                & (ids == np.floor(ids))
                & (ids < [len(self.track_ids), len(self.view_ids)])
            )
            and len(np.unique(ids, axis=0)) == len(ids),
            "invalid track or view indices",
        )
        if self.confidence:
            require(
                np.all((points[:, 4] >= 0) & (points[:, 4] <= 1)), "invalid confidence"
            )


class Exposure(Record):
    id: Name
    exposure: Name
    acquisition: Index0 | None
    section: Index0
    tilt_order: Index0
    nominal_deg: Angle
    effective_deg: Angle
    exclusion: bundle.Text | None
    plane_sha256: Sha | None = None
    image: Name | None = None
    source_label: Name | None = None
    acquired_local: Name | None = None
    dose_evidence: Name | None = None
    frames: Frames | None = None
    prior_e_A2: Nonnegative | None = None
    dose_e_A2: Nonnegative | None = None
    motion: Trajectory | None = None
    motion_state: Status = "unknown"
    transform: Mapping | None = None
    transform_state: Status = "unknown"
    projection_A: tuple[float, ...] | None = None
    reported_defocus_A: float | None = None
    focus: Focus | None = None
    confidence: Fraction | None = None

    @model_validator(mode="after")
    def models(self) -> Self:
        require(
            (self.motion is not None) == (self.motion_state == "known")
            and (self.transform is not None) == (self.transform_state == "known"),
            "model and known state disagree",
        )
        require(
            self.motion is None or self.frames is not None,
            "motion lacks frame identities",
        )
        if self.acquired_local is not None:
            stamp = datetime.fromisoformat(self.acquired_local)
            require(
                stamp.tzinfo is None and stamp.isoformat() == self.acquired_local,
                "expected local ISO acquisition timestamp",
            )
        if self.projection_A is not None:
            require(
                len(self.projection_A) == 8
                and all(
                    abs(a - b) <= 1e-10
                    for a, b in zip(
                        self.projection_A, projection(self.effective_deg), strict=True
                    )
                ),
                "projection disagrees with single-axis tilt",
            )
        if self.frames and self.frames.uniform_e_A2 is not None:
            require(
                self.dose_e_A2 is not None
                and math.isclose(
                    self.frames.uniform_e_A2 * self.frames.count,
                    self.dose_e_A2,
                    rel_tol=1e-5,
                ),
                "uniform frame dose disagrees with exposure",
            )
        if self.frames and self.frames.dose_e_A2 is not None:
            require(
                self.dose_e_A2 is not None
                and math.isclose(
                    math.fsum(self.frames.dose_e_A2),
                    self.dose_e_A2,
                    rel_tol=1e-6,
                    abs_tol=1e-9,
                ),
                "frame doses disagree with view dose",
            )
        return self


class Volume(Record):
    asset: Name
    shape_xyz: tuple[Dimension, Dimension, Dimension]
    voxel_A: tuple[Positive, Positive, Positive]
    origin_A: Point | None
    axes_crs: tuple[int, int, int] = (1, 2, 3)
    algorithm: Name | None
    filter: Name | None
    producer: Name | None = None
    weighting: Name | None = None
    landmarks_A: tuple[Point, ...] = ()
    included: tuple[Name, ...]
    parents: tuple[Sha, ...]
    halves: tuple[Name, Name] | None = None
    convention: Literal["first-voxel-center"] = "first-voxel-center"

    @model_validator(mode="after")
    def unique(self) -> Self:
        require(
            sorted(abs(i) for i in self.axes_crs) == [1, 2, 3],
            "invalid signed volume axes",
        )
        _unique(self.included, "included view")
        _unique(self.parents, "volume parent")
        if self.halves:
            _unique((self.asset, *self.halves), "half-set asset")
        return self

    def physical(self, c: float, r: float, s: float) -> Point:
        if self.origin_A is None:
            raise ValueError("unknown volume origin")
        result = list(self.origin_A)
        for axis, value in zip(self.axes_crs, (c, r, s), strict=True):
            k = abs(axis) - 1
            result[k] += value * self.voxel_A[k] * (1 if axis > 0 else -1)
        return result[0], result[1], result[2]


class Unlocated(Record):
    """Reported coefficients whose original pixel grid is unavailable."""

    view: Name
    rigid: Transform
    reason: Literal["unknown-source-grid"] = "unknown-source-grid"


class ReconstructionEvidence(Record):
    """Checked WedgeTomo reader output, stored independently of the native archive."""

    operation: Name
    report_role: Name
    archive_role: Name
    input_revision: Identity
    build: Name
    details: dict[str, JsonValue]
    sources: dict[Name, Sha]
    bead_model: dict[str, JsonValue] | None = None


class Analysis(Record):
    """One typed result of an STA job, with portable bindings to its inputs."""

    format: Literal["wedge.analysis/1"] = "wedge.analysis/1"
    operation: Name
    parameters: dict[str, JsonValue]
    result: dict[str, JsonValue]


class Member(Record):
    """One isolated series, or one explicitly unlinked map or legacy record."""

    schema_id: Literal["wedge.series/1", "wedge.series/2", "wedge.series/3"] = (
        "wedge.series/1"
    )
    reconstructions: tuple[ReconstructionEvidence, ...] = ()
    analysis: Analysis | None = None
    models: ModelSet | None = None
    series: Name
    stage: Literal[
        "acquisition",
        "movies",
        "views",
        "unaligned",
        "fitted",
        "resampled",
        "volume",
        "context",
        "analysis",
    ]
    assets: tuple[Resource, ...]
    views: tuple[Exposure, ...] = Field(default=(), max_length=100000)
    frame: Detector | None = None
    acquisition: FalconAcquisition | MovieAcquisition | Acquisition | None = None
    fit: Fit | None = None
    p1_reference_A: tuple[Point, ...] = ()
    unlocated: tuple[Unlocated, ...] = ()
    hand_evidence: tuple[HandEvidence, ...] = ()
    density: Density | None = None
    window: Window | None = None
    gain: Gain | None = None
    optics: Optics = Optics()
    stack: Name | None = None
    stack_ids: tuple[Name, ...] = ()
    projection_ids: tuple[Name, ...] = ()
    axis_deg: Rotation | None = None
    aligned: Name | None = None
    aligned_ids: tuple[Name, ...] = ()
    tracks: tuple[Tracks, ...] = ()
    history: tuple[Treatment, ...] = ()
    metrics: tuple[Metric, ...] = ()
    volume: Volume | None = None
    associated: tuple[Volume, ...] = ()
    gaps: tuple[Name, ...] = ()
    coordinates: Literal["xyz-right-handed,tilt-y-positive-z-to-x"] = (
        "xyz-right-handed,tilt-y-positive-z-to-x"
    )

    @model_serializer(mode="wrap")
    def _portable_record(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        # /1 has no models key, including in canonical bytes or JSON exports.
        encoded: dict[str, Any] = handler(self)
        if self.models is None:
            encoded.pop("models", None)
        if not self.reconstructions:
            encoded.pop("reconstructions", None)
        if self.analysis is None:
            encoded.pop("analysis", None)
        return encoded

    @property
    def included(self) -> tuple[str, ...]:
        return self.projection_ids or tuple(
            v.id for v in self.views if v.exclusion is None
        )

    def resources(self) -> dict[str, Resource]:
        return {a.role: a for a in self.assets}

    def applied(self, branch: str) -> tuple[str, ...]:
        return tuple(
            t.operation
            for t in self.history
            if t.state == "applied" and t.branch in ("all", branch)
        )

    def mask_tracks(self, block: str, frame: str) -> Tracks:
        """Bind row indices to one interpretation, even if two fits share numbers."""
        tables = [t for t in self.tracks if t.block == block and t.frame == frame]
        require(tables, "rejection mask needs the original tracks and frame")
        table = tables[0]
        require(
            all(
                t.kind == table.kind
                and t.track_ids == table.track_ids
                and t.view_ids == table.view_ids
                for t in tables[1:]
            ),
            "ambiguous rejection mask track or view dictionary",
        )
        return table

    def block_ids(self) -> tuple[str, ...]:
        ids = {t.block for t in self.tracks}
        if self.models:
            ids.update(key for model in self.models.items for key in model.arrays)
        for view in self.views:
            if view.transform and view.transform.local:
                ids.add(view.transform.local.block)
            if view.motion:
                ids.add(view.motion.block)
        return tuple(sorted(ids))

    def check_blocks(self, blocks: Index[str, Block]) -> bundle.Bundle | None:
        require(all(k in blocks for k in self.block_ids()), "missing scientific block")
        if self.models:
            for model in self.models.items:
                model.check(blocks)
        for t in self.tracks:
            t.check(blocks[t.block])
        for view in self.views:
            if view.transform and view.transform.local:
                field = view.transform.local
                field.check(blocks[field.block].spec)
            if view.motion and view.frames:
                view.motion.check(blocks[view.motion.block].spec, view.frames)
        if self.p1_reference_A:
            return calibration.check_tracks(self, blocks)
        return None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        require(
            self.schema_id
            == (
                "wedge.series/3"
                if self.reconstructions or self.analysis
                else "wedge.series/2"
                if self.models
                else "wedge.series/1"
            ),
            "advanced model and series versions disagree",
        )
        if self.models:
            self.models.check(self)
        require(
            (self.stage == "analysis") == (self.analysis is not None),
            "missing or unexpected analysis",
        )
        _unique(self.projection_ids, "projection identity")
        require(
            set(self.included) == {v.id for v in self.views if v.exclusion is None},
            "projection selection disagrees with exclusions",
        )
        files = self.resources()
        require(len(files) == len(self.assets), "duplicate asset role")
        _unique(
            tuple(r.operation for r in self.reconstructions), "reconstruction operation"
        )
        for result in self.reconstructions:
            require(
                result.archive_role in files
                and result.report_role in files
                and files[result.archive_role].kind == "native"
                and files[result.report_role].kind == "metadata",
                "missing reconstruction evidence roles",
            )
        paths: dict[str, str] = {}
        _unique(
            tuple(a.source_path for a in self.assets),
            "asset locator",
        )
        for file in self.assets:
            require(
                paths.setdefault(file.path, file.sha256) == file.sha256,
                "conflicting asset identity",
            )
        unlocated = {t.view: t.rigid for t in self.unlocated}
        if self.unlocated:
            require(
                self.aligned
                and not self.stack
                and not self.window
                and self.frame
                and self.stage in ("resampled", "volume")
                and self.fit
                and self.gaps
                and len(unlocated) == len(self.unlocated) == len(self.views)
                and all(
                    v.id in unlocated and v.transform_state == "unknown"
                    for v in self.views
                ),
                "unknown source grid requires complete reported coefficients and aligned pixels",
            )
        if self.acquisition:
            acq = self.acquisition
            require(
                acq.metadata in files
                and self.frame is not None
                and math.isclose(acq.prepared.angpix, self.frame.angpix, rel_tol=1e-6),
                "acquisition sampling or metadata mismatch",
            )
            for sampling in (acq.sampling, acq.prepared):
                require(
                    sampling.evidence is None or sampling.evidence in files,
                    "missing sampling evidence",
                )
            for step in self.history:
                if step.state == "applied" and step.operation == "bin":
                    factor = next(
                        (item.value for item in step.settings if item.name == "factor"),
                        None,
                    )
                    require(
                        type(factor) in (float, int) and factor == acq.binning,
                        "applied bin factor differs from acquisition",
                    )
            if self.window:
                require(
                    self.window.detector.xy == acq.detector_xy
                    and self.window.detector.angpix == acq.sampling.angpix
                    and self.window.binning == acq.binning,
                    "window differs from acquisition",
                )
            elif (
                self.frame
                and not unlocated
                and "resample" not in self.applied("unweighted")
            ):
                require(
                    all(
                        math.isclose(n, out * acq.binning, rel_tol=1e-6)
                        for n, out in zip(acq.detector_xy, self.frame.xy, strict=True)
                    ),
                    "detector size differs without an explicit window",
                )
            elif self.frame and not unlocated:
                require(
                    acq.prepared.origin in ("derived", "override")
                    and all(
                        abs(n * acq.sampling.angpix / self.frame.angpix - out)
                        <= 1.000001
                        for n, out in zip(acq.detector_xy, self.frame.xy, strict=True)
                    ),
                    "unexplained crop or resampling",
                )
            if "resample" not in self.applied("unweighted"):
                require(
                    math.isclose(
                        acq.sampling.angpix * acq.binning,
                        acq.prepared.angpix,
                        rel_tol=1e-6,
                    ),
                    "inconsistent acquisition binning",
                )
        if isinstance(self.acquisition, FalconAcquisition):
            run = self.acquisition
            data = run.readout
            require(
                self.stage == "context"
                and not self.views
                and not self.stack
                and not self.aligned
                and not self.volume
                and not self.history
                and not self.fit
                and not self.gain
                and not self.window
                and self.axis_deg is None
                and run.nominal_axis_deg is None
                and run.binning == 1
                and run.profile is None
                and not run.serialem
                and run.prepared == run.sampling
                and run.sampling.angpix == data.pitch_A
                and run.detector_xy == falcon.XY
                and self.frame
                and self.frame.xy == falcon.XY
                and data.movie in files
                and files[data.movie].kind == "movie"
                and files[data.movie].branch == "original"
                and data.histogram in files
                and files[data.histogram].kind == "stack"
                and files[data.histogram].branch == "original"
                and files[data.histogram].size
                == 1024 + len(data.groups) * falcon.PIXELS * 2
                and files[data.movie].sha256 != files[data.histogram].sha256,
                "EER is a detector histogram without tilt geometry or gain correction",
            )
        if isinstance(self.acquisition, MovieAcquisition):
            run_movie = self.acquisition
            require(
                run_movie.profile is None
                and not run_movie.serialem
                and self.views
                and self.axis_deg == run_movie.nominal_axis_deg
                and (run_movie.oriented_gain_sha256 is not None)
                == (self.gain is not None)
                and all(
                    v.frames
                    and v.frames.movie in files
                    and files[v.frames.movie].kind == "movie"
                    for v in self.views
                ),
                "movie calibration or pixel links are incomplete",
            )
            if self.stage == "movies":
                require(
                    not self.history
                    and run_movie.binning == 1
                    and not self.window
                    and run_movie.prepared == run_movie.sampling,
                    "unexpected preprocessing on stored raw movies",
                )
        if self.fit:
            require(
                unlocated or any(v.transform for v in self.views),
                "fit lacks transforms",
            )
            if self.fit.model in ("translation", "global-rigid-fixed-tilts"):
                theta = (
                    0.0
                    if self.fit.model == "translation"
                    else math.radians(-self.fit.axis_deg)
                )
                c, sn = math.cos(theta), math.sin(theta)
                for v in self.views:
                    require(
                        v.nominal_deg == v.effective_deg, "fixed tilt angle changed"
                    )
                    rigid = v.transform.rigid if v.transform else unlocated.get(v.id)
                    require(v.exclusion or rigid, "missing transform for fitted view")
                    if rigid:
                        require(
                            (
                                v.transform is None
                                or (
                                    v.transform.local is None
                                    and v.transform.source.angpix
                                    == v.transform.target.angpix
                                )
                            )
                            and all(
                                abs(x - y) <= 2e-6
                                for x, y in zip(
                                    rigid.matrix,
                                    (c, -sn, sn, c),
                                    strict=True,
                                )
                            ),
                            "fit axis or model disagrees with transform",
                        )
            for evidence in (
                self.fit.tracks,
                self.fit.transforms,
                self.fit.diagnostics,
            ):
                require(evidence is None or evidence in files, "missing fit evidence")
        _unique(tuple(x.hand for x in self.hand_evidence), "hand evidence")
        for h in self.hand_evidence:
            hand = (
                self.optics.defocus_hand
                if h.hand == "defocus"
                else self.optics.specimen_hand
            )
            require(h.evidence in files and h.result == hand, "invalid hand evidence")
        if self.window:
            require(self.frame is not None, "window lacks output frame")
            if self.frame is not None:
                self.window.check(self.frame)
        if self.gain:
            require(
                self.gain.asset in files and files[self.gain.asset].kind == "gain",
                "missing gain",
            )
        for branch in ("unweighted", "weighted", "volume"):
            applied = self.applied(branch)
            _unique(applied, "applied correction")
            if "motion" in applied and "gain" in applied:
                require(
                    applied.index("gain") < applied.index("motion"), "gain after motion"
                )
        if self.views:
            require(
                ("alignment" in self.applied("unweighted")) == bool(self.aligned),
                "applied alignment requires a linked aligned stack",
            )
        for treatment in self.history:
            if treatment.state == "applied":
                if treatment.branch == "weighted":
                    require(
                        any(
                            a.branch == "weighted"
                            and a.kind in ("view", "aligned", "stack", "half")
                            for a in self.assets
                        ),
                        "separate weighted product required",
                    )
                if treatment.branch == "volume":
                    require(self.volume is not None, "volume correction lacks volume")
                if treatment.operation == "alignment":
                    require(
                        self.aligned is not None and treatment.branch != "volume",
                        "missing aligned pixels",
                    )
                    if treatment.branch == "weighted":
                        require(
                            any(
                                a.branch == "weighted" and a.kind == "aligned"
                                for a in self.assets
                            ),
                            "missing weighted aligned stack",
                        )
            if treatment.operation == "dose" and treatment.state == "applied":
                if treatment.branch == "volume":
                    require(self.volume is not None, "volume weighting lacks volume")
                else:
                    weighted = {
                        x.source_path
                        for x in self.assets
                        if x.kind in ("view", "stack", "aligned", "half")
                        and x.branch == "weighted"
                    }
                    plain = {
                        x.source_path
                        for x in self.assets
                        if x.kind in ("view", "stack", "aligned", "half")
                        and x.branch == "unweighted"
                    }
                    require(
                        weighted and plain and weighted.isdisjoint(plain),
                        "dose weighting requires separate weighted and unweighted assets",
                    )
            require(
                treatment.evidence is None or treatment.evidence in files,
                "missing correction evidence",
            )
        if self.stage not in ("context", "volume", "analysis"):
            require(
                self.views and self.frame and self.included,
                "empty view ledger or frame",
            )
        if self.views:
            require(
                self.frame and self.included, "views require a detector and selection"
            )
            self._ledger(files)
        if self.stack is not None:
            require(
                self.stack in files
                and files[self.stack].kind == "stack"
                and set(self.included)
                <= set(self.stack_ids)
                <= {v.id for v in self.views},
                "incomplete stack identity mapping",
            )
            _unique(self.stack_ids, "stack view")
        else:
            require(not self.stack_ids, "unexpected stack identities")
        if self.aligned is not None:
            require(
                self.aligned in files
                and files[self.aligned].kind == "aligned"
                and set(self.included)
                <= set(self.aligned_ids)
                <= {v.id for v in self.views},
                "missing aligned stack or section identities",
            )
            _unique(self.aligned_ids, "aligned view")
        else:
            require(not self.aligned_ids, "unexpected aligned identities")
        if self.stage in ("acquisition", "movies", "views", "unaligned"):
            require(
                not self.aligned
                and not any(v.transform for v in self.views)
                and "alignment" not in self.applied("unweighted"),
                "alignment history requires a fitted or resampled stage",
            )
        if self.stage in ("acquisition", "movies", "views"):
            require(self.stack is None, "unexpected stack in per-file stage")
        if self.stage == "unaligned":
            require(
                self.stack
                and not self.aligned
                and not any(v.transform for v in self.views),
                "expected unaligned stack",
            )
        if self.stage == "fitted":
            require(
                ("alignment" in self.applied("unweighted"))
                == (self.aligned is not None),
                "alignment resampling and output disagree",
            )
            require(
                self.stack and all(v.transform for v in self.views if not v.exclusion),
                "fitted series requires source pixels and transforms",
            )
        if self.stage == "resampled":
            require(
                self.aligned
                and not self.stack
                and "alignment" in self.applied("unweighted"),
                "resampled series requires applied alignment",
            )
        require(
            (self.volume is not None) == (self.stage == "volume"),
            "volume stage mismatch",
        )
        _unique(tuple(v.asset for v in self.associated), "associated volume")
        # A command 1 AreTomo3 fit owns a WBP on its original input, even
        # after a separately selected consumer makes an aligned stack.
        native_wbp = set()
        for volume in self.associated:
            if self.fit and self.fit.model == "global-rigid-fixed-tilts":
                target = next(
                    (v.transform.target for v in self.views if v.transform), self.frame
                )
                require(
                    target
                    and volume.shape_xyz[:2] == target.xy
                    and volume.voxel_A == (target.angpix,) * 3,
                    "measured associated volume grid mismatch",
                )
            if volume.asset == "aretomo-wbp.mrc" and volume.producer == "AreTomo3":
                require(
                    self.fit
                    and self.fit.model == "global-rigid-fixed-tilts"
                    and self.fit.producer == volume.producer
                    and self.fit.transforms == "global.aln"
                    and self.fit.diagnostics == "global-fit.json"
                    and self.stack
                    and "global-native.zip" in files
                    and volume.parents
                    == tuple(
                        files[name].sha256
                        for name in (
                            self.stack,
                            self.fit.transforms,
                            "global-native.zip",
                        )
                    ),
                    "unlinked command 1 volume",
                )
                native_wbp.add(volume.asset)
            else:
                require(
                    self.aligned is not None
                    and files[self.aligned].sha256 in volume.parents,
                    "unlinked associated volume",
                )
        for volume in (*self.associated, *((self.volume,) if self.volume else ())):
            require(
                volume.asset in files and files[volume.asset].kind == "volume",
                "missing volume asset",
            )
            require(volume.included == self.included, "volume and view order disagree")
            require(
                files[volume.asset].sha256 not in volume.parents,
                "volume cannot be its own parent",
            )
            if self.views:
                primary = (
                    self.stack
                    if volume.asset in native_wbp
                    else (self.aligned or self.stack)
                )
                require(
                    primary or all(v.image for v in self.views if not v.exclusion),
                    "missing projection pixels for linked volume",
                )
                expected = (
                    {files[primary].sha256}
                    if primary
                    else {
                        files[v.image].sha256
                        for v in self.views
                        if not v.exclusion and v.image
                    }
                )
                require(
                    expected and expected <= set(volume.parents),
                    "volume must reference the input projection pixels",
                )
            if volume.halves:
                require(
                    all(a in files and files[a].kind == "half" for a in volume.halves),
                    "missing half-set",
                )
            if not self.views:
                require(
                    not self.stack and not self.aligned and not self.tracks,
                    "cannot infer projections from volume",
                )
        if self.density:
            kinds = {item.kind for item in self.assets}
            require(
                (
                    "mask" in kinds
                    if self.density.values != "density"
                    else ("reference" in kinds or "volume" in kinds)
                ),
                "density and asset kind disagree",
            )
        if self.density and self.volume:
            grid = self.density.grid
            require(
                self.volume.shape_xyz == grid.shape_xyz
                and self.volume.voxel_A == (grid.angpix,) * 3
                and self.volume.origin_A == grid.origin_A
                and self.volume.axes_crs == (1, 2, 3),
                "density and volume grid disagree",
            )
        intake_contract.check(self)
        if self.volume:
            if self.volume.weighting == "unweighted":
                require(
                    "dose" not in self.applied("volume"),
                    "dose treatment conflicts with unweighted volume",
                )
            verify_filter(self)
        if self.p1_reference_A or any(
            m.population in ("P1 dark landmarks", "projected P1 landmarks")
            for m in self.metrics
        ):
            calibration.check(self)
        if self.stage == "context":
            require(self.gaps, "context record requires declared limitations")
        return self

    def _ledger(self, files: dict[str, Resource]) -> None:
        n = len(self.views)
        _unique(tuple(v.id for v in self.views), "view identity")
        _unique(tuple(v.exposure for v in self.views), "exposure identity")
        _unique(tuple(v.image for v in self.views if v.image), "view asset assignment")
        _unique(tuple(v.frames.movie for v in self.views if v.frames), "movie identity")
        require(
            [v.section for v in self.views] == list(range(n)),
            "inconsistent section order",
        )
        tilts = sorted(self.views, key=lambda v: v.tilt_order)
        require(
            [v.tilt_order for v in tilts] == list(range(n))
            and [v.effective_deg for v in tilts]
            == sorted(v.effective_deg for v in self.views),
            "inconsistent tilt order",
        )
        if any(v.acquisition is not None for v in self.views):
            require(
                all(v.acquisition is not None for v in self.views),
                "incomplete acquisition identity",
            )
            acquired = sorted(self.views, key=lambda v: v.acquisition or 0)
            _unique(tuple(str(v.acquisition) for v in acquired), "acquisition order")
            known = [v.acquired_local for v in acquired if v.acquired_local]
            require(
                all(a < b for a, b in zip(known, known[1:], strict=False)),
                "ambiguous acquisition timestamps or chronology",
            )
            mdoc.check_dose(
                (v.acquisition or 0, v.prior_e_A2, v.dose_e_A2) for v in acquired
            )
        for view in self.views:
            if view.image is not None:
                require(
                    view.image in files and files[view.image].kind == "view",
                    "missing view",
                )
            if self.stage == "views":
                require(view.image, "corrected views require image identities")
            if view.dose_evidence:
                require(view.dose_evidence in files, "missing dose evidence")
            if view.frames and view.frames.movie in files:
                require(
                    files[view.frames.movie].kind == "movie", "wrong movie asset kind"
                )
            if self.stage in ("movies", "acquisition"):
                require(
                    view.frames
                    and view.frames.movie in files
                    and files[view.frames.movie].kind == "movie",
                    "movie ledger incomplete",
                )
            if view.focus:
                require(view.focus.evidence in files, "missing defocus evidence")
            if view.transform:
                require(
                    view.transform.source == self.frame,
                    "transform source frame disagreement",
                )
        targets = {v.transform.target for v in self.views if v.transform}
        require(len(targets) <= 1, "conflicting fit target frames")
        for t in self.tracks:
            require(
                set(t.view_ids) <= {v.id for v in self.views}
                and self.frame
                and t.frame == self.frame.name,
                "track frame or identity mismatch",
            )


class Source(Record):
    project: Identity
    job: Annotated[int, Field(gt=0, lt=2**63)]
    revision: Identity
    attempt: Identity

    @model_validator(mode="after")
    def independent(self) -> Self:
        _unique((self.project, self.revision, self.attempt), "source identity")
        return self


class Pin(Record):
    role: Name
    revision: Identity
    sha256: Sha


class Build(Record):
    name: Name
    version: Name
    sha256: Sha | None
    launcher_sha256: Sha | None = None


class Command(Record):
    program: Name
    arguments: tuple[Name, ...]
    stdin: Name | None = None

    @model_validator(mode="after")
    def portable(self) -> Self:
        require(
            "/" not in self.program and "\\" not in self.program, "machine program path"
        )
        require(
            all(
                _portable(value) and not _secret(value.split("=", 1)[0])
                for value in self.arguments
            )
            and (self.stdin is None or _portable(self.stdin)),
            "private or machine-specific command",
        )
        return self


LEGACY_PRODUCERS = {
    "align": "tiltalign",
    "measured-align": "tiltalign",
    "measured-imod": "tilt",
    "imod": "tilt",
    "relion": "relion_tomo_reconstruct_tomogram",
    "measured-relion": "relion_tomo_reconstruct_tomogram",
}


class Execution(Record):
    operation: Name
    adapter: Name
    producer: Name
    wrappers: tuple[Name, ...] = ()
    builds: tuple[Build, ...] = Field(min_length=1)
    environment_sha256: Sha
    requested: tuple[Setting, ...] = ()
    effective: tuple[Setting, ...]
    resources: tuple[Setting, ...]
    commands: tuple[Command, ...]
    verdict: Verdict
    losses: tuple[Name, ...] = ()

    @model_validator(mode="after")
    def traceable(self) -> Self:
        _unique(tuple(b.name for b in self.builds), "build")
        if self.adapter.startswith("wedgetomo/") and self.operation in LEGACY_PRODUCERS:
            expected = LEGACY_PRODUCERS[self.operation]
            software = {b.name: b for b in self.builds}
            programs = tuple(c.program for c in self.commands)
            require(
                self.producer == expected
                and not self.wrappers
                and programs.count(expected) == 1
                and all(program in software for program in programs)
                and "wedgetomo" in software
                and self.adapter == f"wedgetomo/{software['wedgetomo'].version}"
                and (
                    programs[-1] == "newstack"
                    if expected == "tiltalign"
                    else programs == (expected,)
                ),
                "native execution and producer disagree",
            )
        require(self.producer in {b.name for b in self.builds}, "unknown producer")
        require(
            self.verdict != "fully-supported" or not self.losses,
            "lossless verdict cannot hide losses",
        )
        require(
            self.verdict != "partially-supported" or self.losses,
            "lossy verdict requires stated loss",
        )
        for group in (self.requested, self.effective, self.resources):
            _unique(tuple(s.name for s in group), "parameter")
        return self


class Missing(Record):
    series: Name
    code: Name
    reason: Name


class Provenance(Record):
    schema_id: Literal["wedge.provenance/1"] = "wedge.provenance/1"
    source: Source
    execution: Execution
    pins: tuple[Pin, ...]
    outputs: tuple[Resource, ...]
    transferred_from: tuple[Source, ...] = ()
    upstream: tuple[Execution, ...] = ()
    upstream_pins: tuple[tuple[Pin, ...], ...] = ()
    upstream_outputs: tuple[tuple[Resource, ...], ...] = ()
    missing: tuple[Missing, ...] = ()

    @model_validator(mode="after")
    def consistent(self) -> Self:
        require(
            len(self.transferred_from)
            == len(self.upstream)
            == len(self.upstream_pins)
            == len(self.upstream_outputs),
            "incomplete transfer lineage",
        )
        _unique(tuple(x.series for x in self.missing), "missing series")
        _unique(
            tuple(x.revision for x in (self.source, *self.transferred_from)),
            "transfer revision",
        )
        lineage = (*self.transferred_from, self.source)
        _unique(tuple(x.attempt for x in lineage), "transfer attempt")
        order = {source.revision: i for i, source in enumerate(lineage)}
        checksums: dict[str, str] = {}
        for i, (pins, outputs) in enumerate(
            zip(
                (*self.upstream_pins, self.pins),
                (*self.upstream_outputs, self.outputs),
                strict=True,
            )
        ):
            _unique(tuple(x.role for x in pins), "input role")
            _unique(tuple(x.role for x in outputs), "output role")
            for pin in pins:
                require(pin.revision != lineage[i].revision, "self-reference")
                require(order.get(pin.revision, -1) < i, "cycle in transfer lineage")
                require(
                    checksums.setdefault(pin.revision, pin.sha256) == pin.sha256,
                    "inconsistent input digests",
                )
        return self


RAMP = "RADIAL .35 .035, FalloffIsTrueSigma 1"
DC = "per-image DC removal"


def radial_filter() -> Treatment:
    return Treatment(
        operation="filter",
        state="applied",
        branch="volume",
        model="IMOD radial ramp with Gaussian falloff",
        evidence="tilt.in",
        settings=(
            Setting(name="cutoff", value=0.35, unit="cycles/px"),
            Setting(name="sigma", value=0.035, unit="cycles/px"),
            Setting(name="FalloffIsTrueSigma", value=1),
        ),
    )


def dc_filter() -> Treatment:
    return Treatment(operation="filter", state="applied", branch="volume", model=DC)


def verify_filter(member: Member) -> None:
    """Enforce the declared interpretation of the two exact CPU controls."""
    v = member.volume
    assert v
    filters = [
        t
        for t in member.history
        if t.operation == "filter" and t.branch == "volume" and t.state == "applied"
    ]
    if v.filter == RAMP or any(t.model == radial_filter().model for t in filters):
        require(
            v.filter == RAMP and filters == [radial_filter()],
            "IMOD filter and history disagree",
        )
    if v.filter == DC or any(t.model == DC for t in filters):
        require(
            v.filter == DC and filters == [dc_filter()],
            "DC filter and history disagree",
        )
