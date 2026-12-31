"""Versioned scientific job requests, independent of folders and SQLite."""

from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from .geometry import require
from .measured import Name, Positive, Record, Sha
from .requests import Gather, Process
from .storage import Record as DictRecord

Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Role = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,63}$")]


class Resources(Record):
    threads: int = Field(default=1, ge=1, le=1)
    timeout_s: int = Field(default=120, ge=1, le=3600)


class Import(Record):
    type: Literal[
        "acquisition", "tilt-series", "alignment", "reference", "mask", "tomogram"
    ]
    source: Name
    sha256: Sha
    assets: Name | None = None
    source_files: dict[Name, str] | None = None
    movies: Name | None = None
    gain: Name | None = None
    dependencies: dict[Name, Sha] | None = None
    angpix: Positive | None = None
    track_source: bool = False
    reason: Name | None = None

    @model_validator(mode="after")
    def fields_match(self) -> Self:
        from pathlib import Path

        require(Path(self.source).is_absolute(), "expected absolute import source")
        if self.source_files is not None:
            require(
                self.source_files
                and all(
                    Path(file).is_absolute() for file in self.source_files.values()
                ),
                "expected frozen absolute source paths",
            )
        if self.type == "acquisition":
            require(
                self.movies
                and Path(self.movies).is_absolute()
                and self.dependencies
                and (not self.gain or Path(self.gain).is_absolute())
                and self.assets is None,
                "acquisition requires a movie directory and frozen dependency hashes",
            )
            return self
        require(
            self.movies is None and self.gain is None and self.dependencies is None,
            "movie and gain options apply only to raw acquisitions",
        )
        if self.type in ("tilt-series", "alignment"):
            require(
                self.assets and Path(self.assets).is_absolute() and self.angpix is None,
                "a measured record needs an asset root and supplies its own sampling",
            )
        else:
            require(self.assets is None, "unexpected asset root for MRC")
        return self


class Intake(Record):
    project: Revision
    source_files: dict[Name, Name]
    source: Name
    assets: Name
    sha256: Sha
    runtime: Sha

    @model_validator(mode="after")
    def original(self) -> Self:
        from pathlib import Path

        require(
            Path(self.source).is_absolute()
            and Path(self.assets).is_absolute()
            and self.source_files
            and all(Path(f).is_absolute() for f in self.source_files.values()),
            "expected absolute intake paths",
        )
        return self


class Transfer(Record):
    source: Name
    sha256: Sha
    trusted_digest: bool
    assets: Name | None
    inventory_sha256: Sha
    source_format: Literal["wtmd", "json"] = "wtmd"
    relink: Name | None = None
    relink_sha256: Sha | None = None

    @model_validator(mode="after")
    def explicit_links(self) -> Self:
        from pathlib import Path

        require(
            (self.relink is None and self.relink_sha256 is None)
            or (
                self.relink is not None
                and self.relink_sha256 is not None
                and self.assets is not None
                and Path(self.relink).is_absolute()
            ),
            "relink requires an asset root, absolute link path and digest",
        )
        return self


class Exclude(Record):
    ids: list[Name] = Field(min_length=1)
    reason: Name

    @model_validator(mode="after")
    def unique(self) -> Self:
        require(len(self.ids) == len(set(self.ids)), "duplicate excluded ID")
        return self


class Collection(Record):
    name: Name


class VolumeIndex(Record):
    index: int = Field(ge=0)


class Link(Record):
    """This operation validates an association. It performs no template search."""


class PatchTracking(Record):
    method: Literal["patch-tracking"] = "patch-tracking"
    binning: int = Field(default=1, ge=1, le=1)
    patch_size_px: int = Field(default=100, ge=100, le=100)
    patches_x: int = Field(default=6, ge=6, le=6)
    patches_y: int = Field(default=4, ge=4, le=4)
    geometry: Literal["global-rigid-fixed-tilts"] = "global-rigid-fixed-tilts"


class MeasuredReconstruction(Record):
    thickness_px: int = Field(default=78, ge=78, le=78)
    ctf: bool = False
    dose_weight: bool = False

    @model_validator(mode="after")
    def supported(self) -> Self:
        require(not self.ctf and not self.dose_weight, "unsupported corrections")
        return self


class Weighted(MeasuredReconstruction):
    method: Literal["weighted-back-projection"] = "weighted-back-projection"


class Unweighted(MeasuredReconstruction):
    method: Literal["unweighted-back-projection"] = "unweighted-back-projection"


MEASURED = {
    "measured-align": "imod",
    "measured-imod": "imod",
    "measured-relion": "relion",
}


class AnalysisRequest(Record):
    format: Literal["wedge.sta/1"] = "wedge.sta/1"
    operation: Role
    series: Name
    settings: dict[Name, JsonValue]


SCIENTIFIC = frozenset({"process", "science-set", "sta"})

SETTINGS: dict[str, type[Record]] = {
    "sta": AnalysisRequest,
    "process": Process,
    "science-set": Gather,
    "measured-align": PatchTracking,
    "measured-imod": Weighted,
    "measured-relion": Unweighted,
    "import": Import,
    "intake": Intake,
    "metadata-import": Transfer,
    "exclude": Exclude,
    "collect": Collection,
    "extract-volume": VolumeIndex,
    "link": Link,
}
FOLDERS = {
    "sta": "SubtomogramAveraging",
    "process": "ScientificJobs",
    "science-set": "ScientificSets",
    "measured-align": "AlignTiltSeries",
    "measured-imod": "ReconstructTomograms",
    "measured-relion": "ReconstructTomograms",
    "import": "Import",
    "intake": "Intake",
    "metadata-import": "MetadataImport",
    "exclude": "ExcludeTiltImages",
    "collect": "Collections",
    "extract-volume": "ExtractVolumes",
    "link": "LinkAssets",
}
SERIES = {"tilt-series", "measured-alignment", "selection"}


class Recipe(Record):
    format: Literal["wedge.job/1"] = "wedge.job/1"
    kind: Literal[
        "sta",
        "process",
        "science-set",
        "import",
        "metadata-import",
        "intake",
        "exclude",
        "collect",
        "extract-volume",
        "link",
        "measured-align",
        "measured-imod",
        "measured-relion",
    ]
    workspace: str = Field(default="main", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    pins: dict[Role, Revision] = Field(default_factory=dict)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    resources: Resources = Field(default_factory=Resources)

    @property
    def input(self) -> str | None:
        """The primary lineage hint. Never use this alone for eligibility."""
        if self.kind == "process":
            return next(iter(self.pins.values()), None)
        if self.kind == "sta":
            return (
                self.pins.get("previous")
                or self.pins.get("particles")
                or next(iter(self.pins.values()), None)
            )
        for key in (
            "series",
            "alignment",
            "volume",
            "reference",
            "previous",
            "acquisition",
        ):
            if key in self.pins:
                return self.pins[key]
        return None

    def effective(self) -> DictRecord:
        require(self.kind in SETTINGS, "historical operation is read-only")
        return (
            SETTINGS[self.kind].model_validate(self.parameters).model_dump(mode="json")
        )

    def roles(self) -> dict[str, set[str]]:
        p = self.effective()
        if self.kind == "sta":
            return {key: {"published scientific revision"} for key in self.pins}
        if self.kind == "process":
            return {p["role"]: {"published scientific revision"}}
        if self.kind == "science-set":
            sources = Gather.model_validate(p).pins()
            require(self.pins == sources, "choices and frozen inputs disagree")
            return {key: {"published scientific revision"} for key in sources}
        if self.kind == "intake" and "previous" in self.pins:
            return {"previous": {"intake", "metadata-import"}}
        if self.kind in ("intake", "metadata-import"):
            return {}
        if self.kind == "import":
            roles: dict[str, set[str]] = {}
            if p["type"] == "mask":
                roles["reference"] = {"reference"}
            if "acquisition" in self.pins:
                require(
                    p["type"] in ("tilt-series", "alignment"),
                    "link an acquisition only to measured pixels",
                )
                roles["acquisition"] = {"acquisition"}
            if "previous" in self.pins:
                roles["previous"] = {
                    "measured-alignment" if p["type"] == "alignment" else p["type"]
                }
                require(p["reason"], "a revised import needs a reason")
            else:
                require(p["reason"] is None, "reason requires a previous revision")
            return roles
        if self.kind == "collect":
            count = len(self.pins) - int("previous" in self.pins)
            require(count > 0, "empty collection")
            roles = {f"member.{i:04}": SERIES for i in range(count)}
            if "previous" in self.pins:
                roles["previous"] = {"collection"}
            return roles
        if self.kind == "exclude":
            return {"series": SERIES}
        if self.kind == "measured-align":
            return {"series": {"tilt-series"}}
        if self.kind in ("extract-volume", "measured-imod", "measured-relion"):
            return {"alignment": {"measured-alignment"}}
        return {"volume": {"tomogram"}, "reference": {"reference"}, "mask": {"mask"}}

    @model_validator(mode="after")
    def supported(self) -> Self:
        expected = self.roles()
        require(
            self.pins.keys() == expected.keys(),
            f"expected input roles {sorted(expected)}",
        )
        require(
            len(set(self.pins.values())) == len(self.pins), "duplicate pinned revision"
        )
        return self


def checked(recipe: Recipe) -> Recipe:
    """Detach mutable containers and check both sides of the JSON boundary."""
    current = Recipe.model_validate(recipe.model_dump(warnings=False))
    saved = Recipe.model_validate_json(current.model_dump_json())
    require(current == saved, "recipe changed during serialization")
    return saved
