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
    gain_applied: bool
    preparation: Name


class Views(Prepared):
    kind: Literal["views"]
    state: Literal["motion-corrected-unweighted-no-ctf"]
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
            tuple(row.view for row in self.planes) in (self.ids, self.selected),
            "stack requires a complete ordered section-to-view mapping",
        )
        return self


class Unaligned(Stack):
    kind: Literal["unaligned"]
    state: Literal["motion-corrected-unweighted-no-ctf"]


class Global(Record):
    view: Name
    rigid: Transform


class Fitted(Stack):
    kind: Literal["fitted"]
    state: Literal["motion-corrected-unweighted-no-ctf"]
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
    state: Literal[
        "motion-corrected-unweighted-no-ctf", "motion-corrected-unweighted-ctf-applied"
    ]
    ctf_correction: Name | None = None

    @model_validator(mode="after")
    def corrections(self) -> Self:
        require(
            (self.state.endswith("ctf-applied")) == bool(self.ctf_correction),
            "aligned correction history requires a matching CTF treatment or explicit no-CTF state",
        )
        return self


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
    filter: Name | None = None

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


class Native(Record):
    """Pinned companions. File order is part of the immutable input document."""

    profile: Literal[
        "wedge-applied-1",
        "imod-xf-5.1.12",
        "imod-patch-5.1.12",
        "aretomo3-global-2.2.2",
        "warp-ctf-2.0.0dev41",
        "warp-motion-2.0.0dev41",
        "warp-tilts-2.0.0dev41",
        "relion-aligned-5.1.1-e7823d2",
        "relion-projections-5.1.1-e7823d2",
        "relion-serialem-5.1.1-e7823d2",
    ]
    files: tuple[Asset, ...] = Field(min_length=1, max_length=256)
    views: tuple[Name, ...] = Field(min_length=1, max_length=pixelio.MAX_PLANES)
    source_sha256: Sha | None = None

    def role(self, index: int) -> str:
        return f"native-{self.profile}-{index:04d}"


class Request(Record):
    format: Literal["wedge.intake/1", "wedge.intake/2"]
    native: Native | None = None
    series: Name
    source: Movies | Eer | Views | Unaligned | Fitted | Resampled | Volume = Field(
        discriminator="kind"
    )

    @model_validator(mode="after")
    def portable(self) -> Self:
        s.Setting(name="series", value=self.series)
        n = self.native
        require(
            (self.format == "wedge.intake/2") == bool(n),
            "version 2 requires native companions, version 1 has none",
        )
        if not n:
            stack = (
                self.source.projections
                if isinstance(self.source, Volume)
                else self.source
            )
            if isinstance(stack, Stack):
                require(
                    len(stack.planes) == len(stack.views),
                    "stack requires every original section",
                )
        if n:
            source = self.source
            if not isinstance(source, Series):
                raise ValueError("a native entry requires a linked image series")
            expected = (
                source.ids
                if n.profile
                in (
                    "imod-xf-5.1.12",
                    "warp-motion-2.0.0dev41",
                    "relion-serialem-5.1.1-e7823d2",
                )
                else source.selected
            )
            if n.profile == "relion-serialem-5.1.1-e7823d2":
                require(
                    isinstance(source, Movies | Views)
                    and n.source_sha256 is None
                    and len(n.files) in (1, 2)
                    and n.files[0].path.lower().endswith(".mdoc")
                    and (
                        len(n.files) == 1 or n.files[1].path.lower().endswith(".star")
                    ),
                    "RELION SerialEM import needs individual movies or images, one original MDOC and optionally a detector MTF STAR",
                )
            elif n.profile == "relion-projections-5.1.1-e7823d2":
                require(
                    isinstance(source, Views) and n.source_sha256 is None,
                    "RELION projection tables require individually linked unweighted views before alignment",
                )
            elif n.profile in ("warp-ctf-2.0.0dev41", "warp-motion-2.0.0dev41"):
                require(
                    isinstance(source, Views) and n.source_sha256 is None,
                    "Warp frame results need their individual corrected images",
                )
            else:
                if not isinstance(source, Stack):
                    raise ValueError("supply the exact native stack")
                require(
                    n.source_sha256 == source.file.sha256,
                    "native stack digest mismatch",
                )
                if n.profile == "wedge-applied-1":
                    require(
                        isinstance(source, Resampled),
                        "an applied mapping requires aligned pixels",
                    )
                elif n.profile.startswith("relion-"):
                    require(
                        isinstance(source, Resampled) and source.ctf_correction is None,
                        "RELION projections need aligned pixels without prior CTF correction",
                    )
                else:
                    require(
                        isinstance(source, Unaligned),
                        "alignment requires unapplied source pixels",
                    )
                require(
                    tuple(p.view for p in source.planes) == expected,
                    "native stack sections must match the profile's exact view order",
                )
            require(
                n.views == expected,
                "native views disagree with the ordered source sections",
            )
        return self
