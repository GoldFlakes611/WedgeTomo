"""Versioned, detached scientific requests and their public response structures."""

import json
from pathlib import Path
from typing import Annotated, Literal, Self, TypeVar

from pydantic import Field, JsonValue, model_validator

from . import job_budget, profiles
from .bundle import parse_json
from .geometry import require
from .measured import Name, Record, Sha
from .science import Identity, Missing, Setting, Verdict
from .snapshot import fingerprint
from .storage import Record as Document

POSTCHECKS = ("VALIDATE_PRODUCTS", "RECHECK_INPUTS")
MAX_SERIES = 4096
MAX_REQUEST = 8 * 1024 * 1024
Role = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,63}$")]
T = TypeVar("T", bound=Record)


def receipt(obj: object) -> str:
    return fingerprint(
        json.dumps(
            obj,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def read(path: Path, kind: type[T]) -> T:
    with path.open("rb") as stream:
        data = stream.read(MAX_REQUEST + 1)
    require(len(data) <= MAX_REQUEST, "request exceeds 8 MiB")
    try:
        obj = parse_json(data.decode("utf8"))
        return kind.model_validate(obj)
    except RecursionError as exc:
        raise ValueError("excessive nesting") from exc


def unique(series: list[str]) -> None:
    require(len(series) == len(set(series)), "ambiguous repeated series")
    Setting(name="series", value=tuple(series))


def subset(only: list[str]) -> list[str]:
    """Copy an explicit list before membership tests or project changes."""
    if type(only) is not list:
        raise ValueError("only must be a list of series names")
    selected = only.copy()
    require(
        0 < len(selected) <= MAX_SERIES and all(type(s) is str for s in selected),
        "only must be a nonempty list of series names",
    )
    unique(selected)
    return selected


class Target(Record):
    series: Name
    pins: dict[Role, Identity] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def publishable(self) -> Self:
        Setting(name="series", value=self.series)
        return self


class Preference(Record):
    name: Name
    revision: Identity | None = None


class Request(Record):
    format: Literal["wedge.science-request/1"]
    profile: Role
    build: Name | None = None
    inputs: list[Target] = Field(default_factory=list, max_length=MAX_SERIES)
    selection: Preference | None = None
    parameters: dict[Name, JsonValue] = Field(default_factory=dict)
    timeout_s: int = Field(
        default=120,
        ge=1,
        le=3600,
        description="Defaults to 1,800 s for AreTomo3 fitting or movies and 120 s otherwise.",
    )

    @model_validator(mode="before")
    @classmethod
    def fitting_timeout(cls, raw: object) -> object:
        # A measured 31-view CTF fit alone exceeds the older two minute
        # timeout. Retain every explicitly requested cap, including shorter ones.
        if (
            isinstance(raw, dict)
            and raw.get("profile") in ("aretomo3.fit", "aretomo3.movies")
            and "timeout_s" not in raw
        ):
            return {**raw, "timeout_s": 1800}
        return raw

    @model_validator(mode="after")
    def consistent(self) -> Self:
        require(
            bool(self.inputs) != bool(self.selection),
            "supply inputs or one named selection",
        )
        unique([x.series for x in self.inputs])
        profile = profiles.get(self.profile)
        for item in self.inputs:
            require(
                set(item.pins) == {profile.role}, f"expected input role {profile.role}"
            )
        profile.parameters(self.parameters)
        return self


class Finding(Record):
    code: Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]+$")]
    status: Verdict
    field: Name
    source: Name
    destination: Name
    affected: list[Name]
    preserved: dict[str, JsonValue]
    transformation: Name
    discarded: list[Name]
    consequence: Name
    mitigation: Name
    evidence: Name


class Assessment(Record):
    series: Name
    pins: dict[Role, Identity]
    digests: dict[Role, Sha]
    status: Verdict
    findings: list[Finding]
    availability: dict[Name, Name]
    pending: list[Name]
    eligible: bool
    included: list[Name]
    loaded_blocks: int
    receipt: Sha


class Preview(Record):
    format: Literal["wedge.science-preview/1"] = "wedge.science-preview/1"
    project: Identity
    profile: Role
    build: Name
    adapter: Name
    selection: Identity | None
    requested: dict[Name, JsonValue]
    effective: dict[Name, JsonValue]
    resources: dict[str, int]
    storage: job_budget.Space
    runtime: profiles.Runtime
    alternatives: list[Name]
    members: list[Assessment]
    status: Verdict
    eligible: list[Name]
    receipt: Sha
    summary: Name
    launched: Literal[False] = False
    published: Literal[False] = False


class Choice(Record):
    series: Name
    revision: Identity
    reason: Name


class Selection(Record):
    format: Literal["wedge.science-selection/1"]
    name: Name
    previous: Identity | None = None
    choices: list[Choice] = Field(min_length=1, max_length=MAX_SERIES)

    @model_validator(mode="after")
    def consistent(self) -> Self:
        unique([x.series for x in self.choices])
        Setting(name="name", value=self.name)
        Setting(name="reasons", value=tuple(c.reason for c in self.choices))
        return self


class Process(Record):
    """Internal job parameters. Freeze resolved values and applicability together."""

    profile: Role
    build: Name
    role: Role
    series: Name
    requested: dict[Name, JsonValue]
    effective: dict[Name, JsonValue]
    receipt: Sha

    def require_current(self) -> None:
        """Allow inspection of old jobs after changing a default or build."""
        profile = profiles.get(self.profile)
        Setting(name="series", value=self.series)
        require(
            self.role == profile.role
            and self.build == profile.build
            and receipt(profile.parameters(self.requested)) == receipt(self.effective),
            "profile role, build or resolved defaults changed",
        )


class Gather(Record):
    purpose: Literal["selection", "results"]
    name: Name
    choices: list[Choice] = Field(min_length=1, max_length=MAX_SERIES)
    missing: list[Missing] = Field(default_factory=list, max_length=MAX_SERIES)
    previous: Identity | None = None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        unique([x.series for x in self.choices] + [m.series for m in self.missing])
        require(not self.missing or self.purpose == "results", "unresolved choice")
        Setting(name="name", value=self.name)
        Setting(name="reasons", value=tuple(c.reason for c in self.choices))
        return self

    def pins(self) -> dict[str, str]:
        unique_ids = dict.fromkeys(x.revision for x in self.choices)
        result = {f"member.{i:04}": rid for i, rid in enumerate(unique_ids)}
        if self.previous:
            require(
                self.previous not in unique_ids,
                "previous version cannot replace its own members",
            )
            result["previous"] = self.previous
        return result


class Compared(Record):
    format: Literal["wedge.science-comparison/1"] = "wedge.science-comparison/1"
    series: Name
    left: Identity
    right: Identity
    coverage: dict[str, list[Name]]
    compatible: bool
    metrics: list[dict[str, JsonValue]]
    warnings: list[Name]
    summary: Name


class Task(Record):
    job: int
    series: Name
    pins: dict[Role, Identity]
    state: Name
    attempt: Identity | None
    number: int
    revision: Identity | None
    detail: str
    folder: Name
    checks: dict[Name, Literal["passed", "pending", "unconfirmed"]]


class Result(Record):
    format: Literal["wedge.science-batch/1"] = "wedge.science-batch/1"
    batch: Identity
    profile: Role
    preview: Sha
    selection: Identity | None
    state: Name
    tasks: list[Task]
    omitted: list[Name]
    publication: Identity | None
    previous_publication: Identity | None
    publication_pending: bool
    summary: Name
    folder_warnings: list[str] = Field(default_factory=list)


class SelectionResult(Record):
    format: Literal["wedge.selection-result/1"]
    selection: Selection
    job: int
    attempt: Identity
    number: int
    state: Literal["succeeded"]
    detail: str
    metadata_snapshot: dict[str, JsonValue]
    revision: Identity
    folder: Name | None = None
    folder_warning: str | None = None


class Submission(Record):
    format: Literal["wedge.science-submission/1"]
    batch: Identity
    project: Identity
    request: dict[str, JsonValue]
    preview: Sha
    selection: Identity | None
    omitted: list[Name]
    mappings: list[dict[str, JsonValue]]


class Log(Record):
    format: Literal["wedge.science-log/1"]
    batch: Identity
    series: Name
    job: int
    number: int
    log: str


class Lineage(Record):
    format: Literal["wedge.science-lineage/1"]
    revision: Identity
    nodes: list[dict[str, JsonValue]]


class Discovery(Record):
    format: Literal["wedge.discovery/1"]
    adapter: Name
    profiles: list[dict[str, JsonValue]]


class Error(Record):
    format: Literal["wedge.science-error/1"]
    code: Name
    error: str


class Refused(ValueError):
    """Stable machine-readable error for a pre-dispatch refusal."""

    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(detail)


def schemas() -> Document:
    from . import aretomo_options, relion_options, warp_options
    from .backend_catalog import Option
    from .backend_coverage import CoverageReport
    from .backend_quality import QualityReport
    from .backend_recipe import Recipe as BackendRecipe
    from .backend_settings import Draft, Settings
    from .imod_options import Invocation
    from .native_results import NativeResult

    return {
        "format": "wedge.science-schemas/1",
        "models": {
            "AreTomoInvocation": aretomo_options.Invocation.model_json_schema(),
            "WarpInvocation": warp_options.Invocation.model_json_schema(),
            "RelionInvocation": relion_options.Invocation.model_json_schema(),
            **{
                cls.__name__: cls.model_json_schema()
                for cls in (
                    Request,
                    Option,
                    CoverageReport,
                    QualityReport,
                    Settings,
                    Draft,
                    Invocation,
                    NativeResult,
                    BackendRecipe,
                    Preview,
                    Selection,
                    SelectionResult,
                    Compared,
                    Result,
                    Submission,
                    Log,
                    Lineage,
                    Discovery,
                    Error,
                )
            },
        },
        "parameters": {
            key: profile.declaration()["parameters"]
            for key, profile in profiles.REGISTRY.items()
        },
    }
