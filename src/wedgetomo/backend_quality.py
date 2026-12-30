"""Offline definitions for measurements and diagnostics in retained backend results."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .geometry import require
from .measured import Name, Record

Root = Literal["native", "member", "task", "fit"]
Identifier = Annotated[str, Field(pattern=r"^[a-z][a-zA-Z0-9._-]*$")]
FieldPath = Annotated[
    str,
    Field(pattern=r"^[A-Za-z_]\w*(?:\[(?:\*|[0-9]+)\]|\.[A-Za-z_]\w*)*$"),
]


class QualityRoot(Record):
    """Objects relative to which field paths are resolved."""

    id: Root
    formats: tuple[Name, ...]
    source: Name
    cli: Name | None = None
    python: Name | None = None
    limits: Name


class QualityProfile(Record):
    profile: Identifier
    surface: Literal["native", "inherited"]
    engine: Name
    build: Name
    actual: Name
    manager: Name | None = None
    coupled: bool
    effects: Name
    guide: Name
    report_format: Name | None = None
    details_format: Name | None = None


class QualityVersion(Record):
    path: FieldPath
    format: Name


class QualityFamily(Record):
    """The population and conditions shared by a group of measurements."""

    id: Identifier
    profiles: tuple[Identifier, ...] = Field(min_length=1)
    root: Root
    models: Name
    reader: Name
    versions: tuple[QualityVersion, ...]
    population: Name
    availability: Name
    limits: Name


class QualityField(Record):
    """A value or an element of a value, with an optional sibling name selector."""

    id: Identifier
    family: Identifier
    path: FieldPath
    name: Name | None = None
    unit: Name
    kind: Literal["raw", "derived", "context", "placeholder"] = Field(
        description=(
            "Raw preserves a reported quantity at native precision. Derived denotes "
            "a calculation or conversion on readback. Context locates or calibrates "
            "a measurement. A placeholder carries no measured value."
        )
    )
    definition: Name
    source: Name
    condition: Name | None = None


class QualityGap(Record):
    route: Name
    state: Literal[
        "unverified",
        "unsupported",
        "worker evidence unavailable",
        "diagnostic only",
        "standalone controls",
    ]
    reason: Name


class QualityReport(Record):
    """Versioned definitions with enough context to interpret a filtered field."""

    format: Literal["wedge.qc-fields/1"]
    count: int = Field(ge=0)
    paths: Name
    missing: Name
    profiles: tuple[QualityProfile, ...]
    roots: tuple[QualityRoot, ...]
    families: tuple[QualityFamily, ...]
    fields: tuple[QualityField, ...]
    unavailable: tuple[QualityGap, ...]

    @model_validator(mode="after")
    def references(self) -> Self:
        profiles = {v.profile: v for v in self.profiles}
        families = {v.id: v for v in self.families}
        roots = {v.id for v in self.roots}
        routes = {v.route for v in self.unavailable}
        require(
            len(profiles) == len(self.profiles)
            and len(families) == len(self.families)
            and len(roots) == len(self.roots)
            and len(routes) == len(self.unavailable)
            and not routes.intersection(profiles),
            "ambiguous QC definitions",
        )
        require(
            len({v.id for v in self.fields}) == len(self.fields) == self.count
            and (self.count or routes),
            "empty, duplicate or inconsistent QC field inventory",
        )
        require(
            set(profiles) == {p for f in self.families for p in f.profiles}
            and roots == {f.root for f in self.families}
            and set(families) == {v.family for v in self.fields},
            "unresolved QC profile, result or family",
        )
        for profile in self.profiles:
            require(
                (profile.surface == "native") == bool(profile.report_format)
                and (not profile.details_format or profile.report_format),
                f"missing or unexpected native report version for {profile.profile}",
            )
        for family in self.families:
            require(
                all(
                    (profiles[p].surface == "native") == (family.root == "native")
                    for p in family.profiles
                ),
                f"wrong result type for QC family {family.id}",
            )
        for field in self.fields:
            require(
                field.id.startswith(field.family + ".")
                and (field.name is None or field.path.endswith("[*].value")),
                f"invalid QC identifier or selector {field.id}",
            )
        return self


@lru_cache(maxsize=1)
def _load(path: Path, signature: tuple[int, ...]) -> QualityReport:
    return QualityReport.model_validate_json(path.read_bytes())


def discover(profile: str | None = None, *, field: str | None = None) -> QualityReport:
    """Read all definitions, a profile or one exact field ID without probing a host."""
    path = Path(__file__).with_name("catalogs") / "quality.json"
    info = path.stat()
    data = _load(
        path,
        (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size),
    )
    if profile is None and field is None:
        return data.model_copy(deep=True)

    gaps = tuple(v for v in data.unavailable if v.route == profile)
    require(
        profile is None or gaps or any(p.profile == profile for p in data.profiles),
        f"unknown QC profile {profile}",
    )
    rows = tuple(v for v in data.fields if field is None or v.id == field)
    require(rows, f"unknown QC field {field}")
    ids = {row.family for row in rows}
    families = tuple(
        f if profile is None else f.model_copy(update={"profiles": (profile,)})
        for f in data.families
        if f.id in ids and (profile is None or profile in f.profiles)
    )
    if field is not None:
        require(families, f"QC field {field} does not apply to profile {profile}")
    roots = {f.root for f in families}
    ids = {f.id for f in families}
    keys = {p for f in families for p in f.profiles}
    fields = tuple(v for v in rows if v.family in ids)
    return QualityReport(
        format=data.format,
        count=len(fields),
        paths=data.paths,
        missing=data.missing,
        profiles=tuple(p for p in data.profiles if p.profile in keys),
        roots=tuple(r for r in data.roots if r.id in roots),
        families=families,
        fields=fields,
        unavailable=gaps,
    )


def help_text(report: QualityReport) -> str:
    """Use the same typed definitions for an overview, an index and field detail."""
    noun = "field" if report.count == 1 else "fields"
    lines = [f"QC definitions · {report.format} · {report.count} {noun}"]
    if report.count == 1:
        row = report.fields[0]
        family = report.families[0]
        root = report.roots[0]
        selector = f"  name = {row.name}" if row.name else ""
        lines.extend(
            [
                f"{row.id}  [{row.unit}]  {row.kind}",
                row.definition,
                f"  Path        {root.source}  {row.path}{selector}",
                f"  Source      {row.source}",
                f"  Population  {family.population}",
                f"  Available   {family.availability}",
            ]
        )
        if row.condition:
            lines.append(f"  Condition   {row.condition}")
        lines.extend(
            [f"  Limits      {family.limits}", f"  Missing     {report.missing}"]
        )
        if root.cli:
            lines.append(f"  Read        {root.cli}")
        if root.id != "native":
            lines.append(f"  Context     {root.limits}")
    for p in report.profiles:
        manager = f"{p.manager} → " if p.manager else ""
        lines.append(f"{p.profile}  {manager}{p.actual}")
        if len(report.profiles) <= 2:
            lines.extend([f"  {p.effects}", f"  Guide       {p.guide}"])
    if report.count > 1 and len(report.profiles) == 1:
        lines.extend([report.paths, report.missing])
        lines.extend(f"{v.id}  [{v.unit}]  {v.kind}" for v in report.fields)
    for gap in report.unavailable:
        lines.append(f"{gap.route}  [{gap.state}]  {gap.reason}")
    if report.count > 1:
        lines.append(
            "Use --profile PROFILE to list field IDs and --field ID for one definition."
        )
    return "\n".join(lines)
