"""Immutable, backend-independent measured single-axis evidence. No P1 truth."""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .geometry import require

Name = Annotated[
    str,
    Field(min_length=1, max_length=512, pattern=r"^[^\x00-\x20\x7f][^\x00-\x1f\x7f]*$"),
]
Sha = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Size = Annotated[int, Field(gt=0)]
Positive = Annotated[float, Field(gt=0)]
Angle = Annotated[float, Field(ge=-90, le=90)]
XY = tuple[Size, Size]
Pair = tuple[float, float]


class Record(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class Asset(Record):
    path: Name
    sha256: Sha

    @model_validator(mode="after")
    def relative(self) -> Self:
        require(
            "\\" not in self.path
            and ":" not in self.path
            and all(part not in ("", ".", "..") for part in self.path.split("/")),
            "expected canonical relative asset path",
        )
        return self


class Calibration(Record):
    angpix: Positive
    origin: Literal["measured", "derived", "assumed", "override"]
    evidence: Asset
    prior_angpix: Positive | None
    reason: Name | None

    @model_validator(mode="after")
    def history(self) -> Self:
        if self.origin == "override":
            require(
                self.prior_angpix is not None and self.reason is not None,
                "override needs prior sampling and reason",
            )
        else:
            require(self.prior_angpix is None, "unexpected previous calibration")
        if self.origin in ("assumed", "derived"):
            require(self.reason is not None, "explain assumed or derived sampling")
        return self


class Acquisition(Record):
    detector_xy: XY
    sampling: Calibration
    voltage_kv: Positive | None
    nominal_axis_deg: Annotated[float, Field(ge=-180, le=180)]
    metadata: Asset


class CTF(Record):
    defocus_u_A: float
    defocus_v_A: float
    astigmatism_deg: Annotated[float, Field(ge=0, lt=180)]
    evidence: Asset


class Transform(Record):
    """Forward, centered input pixels to centered output pixels at equal scale."""

    matrix: tuple[float, float, float, float]
    shift_px: Pair

    @model_validator(mode="after")
    def rigid(self) -> Self:
        a, b, c, d = self.matrix
        require(
            abs(a - d) <= 2e-6
            and abs(b + c) <= 2e-6
            and abs(math.hypot(a, c) - 1) <= 2e-6,
            "expected proper rigid rotation",
        )
        return self

    def forward(self, x: float, y: float) -> Pair:
        a, b, c, d = self.matrix
        dx, dy = self.shift_px
        return a * x + b * y + dx, c * x + d * y + dy

    def inverse(self, u: float, v: float) -> Pair:
        a, b, c, d = self.matrix
        x, y = u - self.shift_px[0], v - self.shift_px[1]
        det = a * d - b * c
        return (d * x - b * y) / det, (a * y - c * x) / det


class View(Record):
    id: Name
    section: Annotated[int, Field(ge=0)]
    acquisition: Size
    movie: Asset
    frames: Size
    nominal_deg: Angle
    effective_deg: Angle
    pre_exposure_e_A2: Annotated[float, Field(ge=0)] | None
    dose_evidence: Asset | None
    ctf: CTF | None
    exclusion: Name | None
    plane_sha256: Sha
    transform: Transform | None

    @model_validator(mode="after")
    def check(self) -> Self:
        require(
            (self.pre_exposure_e_A2 is None) == (self.dose_evidence is None),
            "pre-exposure requires evidence",
        )
        return self

    def project_A(self, x: float, y: float, z: float) -> Pair:
        """Centered specimen Å to centered aligned detector Å."""
        theta = math.radians(self.effective_deg)
        return x * math.cos(theta) + z * math.sin(theta), y


class Fit(Record):
    model: Literal["global-rigid-fixed-tilts"]
    axis_deg: Annotated[float, Field(ge=-180, le=180)]
    method: Name
    producer: Name
    observations: Size
    mean_residual_nm: Annotated[float, Field(ge=0)]
    tracks: Asset
    transforms: Asset
    diagnostics: Asset


class HandEvidence(Record):
    result: Literal["positive", "negative"]
    method: Name
    evidence: Asset
    correction: Literal["none"]


class Volume(Record):
    file: Asset
    shape_xyz: tuple[Size, Size, Size]
    angpix: Positive
    producer: Name
    weighting: Name
    stack_sha256: Sha
    included_ids: tuple[Name, ...]


Correction = Literal["gain", "motion", "resample", "alignment"]


class Series(Record):
    profile: Literal["wedge.measured/1"]
    series_id: Name
    acquisition: Acquisition
    coordinates: Literal["right-handed-xyz-centered"]
    defocus_hand: HandEvidence | None
    physical_hand: HandEvidence | None
    binning: Size
    binned_angpix: Positive
    sampling: Calibration
    prepared_xy: XY
    stack_xy: XY
    stack: Asset
    gain: Asset | None
    motion: Asset | None
    applied: tuple[Correction, ...]
    dose_weighted: bool
    ctf_corrected: bool
    fit: Fit | None
    views: tuple[View, ...]
    volumes: tuple[Volume, ...]
    provenance: tuple[Asset, ...] = Field(min_length=1)

    def assets(self) -> tuple[Asset, ...]:
        files: dict[str, Asset] = {}

        def collect(value: object) -> None:
            if isinstance(value, Asset):
                require(
                    files.setdefault(value.path, value) == value,
                    "conflicting asset digests",
                )
            elif isinstance(value, Record):
                for field in type(value).model_fields:
                    collect(getattr(value, field))
            elif isinstance(value, tuple):
                for item in value:
                    collect(item)

        collect(self)
        return tuple(files.values())

    @property
    def included(self) -> tuple[str, ...]:
        return tuple(v.id for v in self.views if v.exclusion is None)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        self.assets()
        require(
            not self.dose_weighted and not self.ctf_corrected,
            "unsupported CTF or dose correction",
        )
        # A renamed copy is still the same pixel source. Independent volume
        # branches may legitimately reproduce one another byte for byte.
        sources = [v.movie for v in self.views]
        if self.gain is not None:
            sources.append(self.gain)
        sources.append(self.stack)
        identities = {asset.sha256 for asset in sources}
        require(
            len(identities) == len(sources)
            and all(volume.file.sha256 not in identities for volume in self.volumes),
            "conflicting pixel roles or duplicate source",
        )
        n = len(self.views)
        require(self.included, "no selected views")
        require(
            [v.section for v in self.views] == list(range(n)), "invalid stack order"
        )
        require(
            sorted(v.acquisition for v in self.views) == list(range(1, n + 1)),
            "invalid acquisition permutation",
        )
        require(len({v.id for v in self.views}) == n, "ambiguous view identity")
        doses = [
            v.pre_exposure_e_A2
            for v in sorted(self.views, key=lambda v: v.acquisition)
            if v.pre_exposure_e_A2 is not None
        ]
        require(doses == sorted(doses), "pre-exposure decreases in acquisition order")
        ordered = ("gain", "motion", "resample", "alignment")
        require(
            self.applied == tuple(step for step in ordered if step in self.applied),
            "repeated or unordered correction",
        )
        require(
            ("gain" in self.applied) == (self.gain is not None)
            and ("motion" in self.applied) == (self.motion is not None),
            "gain or motion evidence mismatch",
        )
        require(
            "motion" in self.applied or all(v.frames == 1 for v in self.views),
            "multi-frame preparation requires motion history",
        )
        pitch = self.acquisition.sampling.angpix * self.binning
        require(
            math.isclose(pitch, self.binned_angpix, rel_tol=1e-9),
            "binning and acquisition sampling disagree",
        )
        if "resample" not in self.applied:
            require(
                math.isclose(self.sampling.angpix, pitch, rel_tol=1e-9)
                and all(
                    size == out * self.binning
                    for size, out in zip(
                        self.acquisition.detector_xy, self.prepared_xy, strict=True
                    )
                ),
                "unexplained sampling or crop",
            )
        else:
            require(
                all(
                    abs(
                        size * self.acquisition.sampling.angpix / self.sampling.angpix
                        - out
                    )
                    <= 1.000001
                    for size, out in zip(
                        self.acquisition.detector_xy, self.prepared_xy, strict=True
                    )
                ),
                "unsupported crop or resampling scale",
            )
            require(
                self.sampling.origin in ("derived", "override"),
                "resampling requires derived calibration or override",
            )
        aligned = "alignment" in self.applied
        require(
            not aligned or self.fit is not None, "alignment applied without estimate"
        )
        require(
            aligned or (self.stack_xy == self.prepared_xy and not self.volumes),
            "unexplained output grid or reconstruction",
        )
        for v in self.views:
            require(v.effective_deg == v.nominal_deg, "unsupported tilt adjustment")
            if self.fit is None:
                require(v.transform is None, "transform without fit")
            else:
                require(v.transform is not None, "missing global transform")
                assert v.transform is not None
                theta = math.radians(-self.fit.axis_deg)
                c, s = math.cos(theta), math.sin(theta)
                require(
                    all(
                        abs(x - y) <= 2e-6
                        for x, y in zip(v.transform.matrix, (c, -s, s, c), strict=True)
                    ),
                    "matrix disagrees with global axis",
                )
        require(
            len({v.file.path for v in self.volumes}) == len(self.volumes),
            "duplicate volume",
        )
        for volume in self.volumes:
            require(
                volume.stack_sha256 == self.stack.sha256
                and volume.included_ids == self.included,
                "volume lineage mismatch",
            )
            require(
                volume.shape_xyz[:2] == self.stack_xy
                and volume.angpix == self.sampling.angpix,
                "volume grid mismatch",
            )
        return self


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    values = dict(items)
    require(len(values) == len(items), "duplicate JSON key")
    return values


def read_series(path: Path, expected_sha256: str | None = None) -> Series:
    """Read a versioned record. An external digest also pins exact serialized bytes."""

    with path.open("rb") as stream:
        data = stream.read(16 * 1024 * 1024 + 1)
    require(len(data) <= 16 * 1024 * 1024, "oversized measured record")
    if expected_sha256 is not None:
        require(
            hashlib.sha256(data).hexdigest() == expected_sha256,
            "measured record digest mismatch",
        )
    try:
        json.loads(data, object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting") from exc
    return Series.model_validate_json(data)
