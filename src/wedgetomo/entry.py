"""Public, versioned detector and series import documents. No inferred angle joins."""

from typing import Literal, Self

from pydantic import Field, model_validator

from . import falcon, pixelio
from . import science as s
from .geometry import require
from .measured import Angle, Asset, Name, Positive, Record, Sha, Size, Transform

XY = tuple[Size, Size]
Encoding = Literal["mrc2014-f32", "tiff-lzw-u16"]


class Exposure(Record):
    """Acquisition is one-based, stored ledger position is zero-based."""

    id: Name
    acquisition: Size
    section: s.Index0
    tilt_deg: Angle
    exclusion: Name | None
    prior_e_A2: s.Nonnegative | None
    exposure_e_A2: Positive | None
    acquired_local: Name | None = None


class Series(Record):
    xy: XY
    pitch_A: Positive
    sampling_note: Name
    axis_deg: s.Rotation
    optics: s.Optics
    views: tuple[Exposure, ...] = Field(min_length=2, max_length=pixelio.MAX_PLANES)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(v.id for v in self.views)

    @property
    def selected(self) -> tuple[str, ...]:
        return tuple(v.id for v in self.views if not v.exclusion)

    @model_validator(mode="after")
    def ledger(self) -> Self:
        n = len(self.views)
        pixelio.bounds(self.xy, n)
        s.Setting(name="ids", value=self.ids)
        require(
            len(set(self.ids)) == n
            and [v.section for v in self.views] == list(range(n))
            and sorted(v.acquisition for v in self.views) == list(range(1, n + 1))
            and self.selected,
            "ambiguous section, view or acquisition mapping",
        )
        return self


class Gain(Record):
    file: Asset
    operation: Literal["multiply", "divide"]
    transpose: bool
    flip_x: bool
    flip_y: bool
    oriented_sha256: Sha

    def convention(self) -> s.Gain:
        return s.Gain(
            asset="gain.mrc",
            operation=self.operation,
            transpose=self.transpose,
            flip_x=self.flip_x,
            flip_y=self.flip_y,
        )


class Movie(Record):
    view: Name
    file: Asset
    frames: falcon.Length
    doses_e_A2: tuple[s.Nonnegative, ...] | None = Field(
        default=None, max_length=pixelio.MAX_PLANES
    )
    uniform_e_A2: Positive | None = None


class Movies(Series):
    kind: Literal["movies"]
    encoding: Encoding
    gain: Gain | None
    movies: tuple[Movie, ...]

    @model_validator(mode="after")
    def match(self) -> Self:
        require(
            tuple(row.view for row in self.movies) == self.ids,
            "missing or reordered movie IDs",
        )
        for view, row in zip(self.views, self.movies, strict=True):
            if view.exposure_e_A2 is not None:
                require(
                    row.doses_e_A2 is not None or row.uniform_e_A2 is not None,
                    "declare frame doses or explicit uniform dose",
                )
        return self


class Eer(Record):
    kind: Literal["eer"]
    encoding: Literal["falcon4-65001-native"]
    file: Asset
    pitch_A: Positive
    sampling_note: Name
    expected_frames: falcon.Length
    group_size: falcon.Length
    nominal_e_A2: Positive | None
    allocation: Literal["uniform-header", "none"]


class Image(Record):
    view: Name
    file: Asset
    plane_sha256: Sha


class Prepared(Series):
    encoding: Literal["mrc2014-f32"]
    state: Literal["motion-corrected-unweighted-no-ctf"]
    gain_applied: bool
    preparation: Name


class Views(Prepared):
    kind: Literal["views"]
    images: tuple[Image, ...]

    @model_validator(mode="after")
    def assignments(self) -> Self:
        require(
            tuple(row.view for row in self.images) == self.ids,
            "missing or reordered corrected view IDs",
        )
        return self


class Plane(Record):
    view: Name
    sha256: Sha


class Stack(Prepared):
    file: Asset
    planes: tuple[Plane, ...]

    @model_validator(mode="after")
    def sections(self) -> Self:
        require(
            tuple(row.view for row in self.planes) == self.ids,
            "stack requires a complete ordered section-to-view mapping",
        )
        return self


class Unaligned(Stack):
    kind: Literal["unaligned"]


class Global(Record):
    view: Name
    rigid: Transform


class Fitted(Stack):
    kind: Literal["fitted"]
    direction: Literal["source-to-aligned-centered-px"]
    source_sha256: Sha
    target_xy: XY
    producer: Name
    transforms: tuple[Global, ...]

    @model_validator(mode="after")
    def models(self) -> Self:
        pixelio.bounds(self.target_xy, len(self.views))
        require(
            self.source_sha256 == self.file.sha256
            and tuple(t.view for t in self.transforms) == self.ids,
            "fitted mapping requires the exact source stack and every ordered ID",
        )
        return self


class Resampled(Stack):
    kind: Literal["resampled"]
    frame: Literal["aligned-y-axis"]
    producer: Name


class Volume(Record):
    kind: Literal["volume"]
    file: Asset
    shape_xyz: tuple[Size, Size, Size]
    pitch_A: Positive
    axes: Literal["XYZ"]
    origin_A: tuple[float, float, float] = (0.0, 0.0, 0.0)
    projections: Resampled | None
    parent_sha256: Sha | None
    included: tuple[Name, ...]
    producer: Name | None = None
    weighting: Name | None = None
    algorithm: Name | None = None

    @model_validator(mode="after")
    def linkage(self) -> Self:
        if self.projections:
            p = self.projections
            require(
                self.parent_sha256 == p.file.sha256
                and p.selected == self.included
                and self.shape_xyz[:2] == p.xy
                and self.pitch_A == p.pitch_A,
                "volume grid or alignment pin mismatch",
            )
        else:
            require(
                self.parent_sha256 is None and not self.included,
                "standalone map cannot imply projections",
            )
        return self


class Request(Record):
    format: Literal["wedge.intake/1"]
    series: Name
    source: Movies | Eer | Views | Unaligned | Fitted | Resampled | Volume = Field(
        discriminator="kind"
    )

    @model_validator(mode="after")
    def portable(self) -> Self:
        s.Setting(name="series", value=self.series)
        return self
