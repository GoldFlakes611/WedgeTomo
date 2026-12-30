"""Offline, build-specific observations for native options and their actual routes."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from . import backend_catalog as catalog
from .geometry import require
from .measured import Name, Record, Sha, Size

Register = Literal["6B", "6C", "6D", "6E"]
Number = Annotated[int, Field(ge=0)]
Depth = Literal[
    "excluded",
    "deferred",
    "undocumented",
    "native parser",
    "native controls",
    "paired runs",
    "manager parser",
    "manager handoff",
]
_GUIDANCE = (
    "Delivered counts stable options received at the indicated interface, which can be a manager.",
    "Measured counts options linked to operation measurements, including diagnostic controls. A link alone does not establish a separate scientific effect.",
    "Parser only describes the changed value. Related operations can have separate measurements. Handoff only stops at the manager's outgoing arguments. The external worker remains unqualified.",
    "Each engine label describes the native route. Shared switches can select different workers. Check the exact project profile and device separately.",
    "Counts of limitations can overlap. No independent effect counts options marked inactive in their registers. Check scope and gaps for other observed limitations.",
    "These observations apply to the pinned controls. General conversion between packages still requires Stage 7 evidence.",
    "Use the register ID and one-based line with the package register digest to trace an observation. Guide paths refer to the release documentation.",
)
_INDEX = Path(__file__).with_name("catalogs") / "coverage.json"


class Restriction(Record):
    category: Literal["experimental", "undocumented"]
    scope: Name
    note: Name


class _Outcome(Record):
    coverage: catalog.Coverage
    h0: bool
    verdict: Name
    depth: Depth
    measurements: Number
    parser_only: bool = False
    no_independent_effect: bool = False
    handoff_only: bool = False
    diagnostic_only: bool = False
    restriction: Restriction | None = None


class CoverageOption(_Outcome):
    """One canonical catalog key and its linked measurement scope."""

    package: Name
    build: Name
    tool: Name
    option: Name
    aliases: tuple[Name, ...]
    kind: catalog.Kind
    engine: Name
    delivered: bool
    scope: tuple[Name, ...] = Field(min_length=1)
    gaps: tuple[Name, ...]
    guide: Name
    register_id: Register
    line: Size

    @model_validator(mode="after")
    def consistent(self) -> Self:
        stable = self.coverage in ("common", "advanced")
        require(
            self.delivered == stable
            and self.delivered
            == (self.depth not in ("deferred", "excluded", "undocumented"))
            and self.handoff_only == (self.depth == "manager handoff")
            and (not self.handoff_only or bool(self.gaps))
            and (self.coverage != "common" or self.measurements > 0),
            "inconsistent option delivery or control depth",
        )
        partial = catalog.PARTIAL.get((self.package, self.tool, self.option))
        if self.coverage in ("experimental", "undocumented"):
            partial = (self.coverage, "entire option")
        restriction = self.restriction
        require(
            partial
            == ((restriction.category, restriction.scope) if restriction else None),
            "coverage restriction differs from catalog",
        )
        return self


class Counts(Record):
    """Every counter counts selected keys once, even with many control cases."""

    count: Size
    h0: Number
    coverage: dict[catalog.Coverage, Size]
    verdicts: dict[Name, Size]
    depths: dict[Depth, Size]
    delivered: Number
    measured: Number
    parser_only: Number
    no_independent_effect: Number
    handoff_only: Number
    diagnostic_only: Number
    restricted: Number
    with_gaps: Number

    def _check(self, items: Sequence[CoverageOption]) -> None:
        expected = _counts(items)
        require(
            all(
                getattr(self, key) == getattr(expected, key)
                for key in Counts.model_fields
            ),
            "inconsistent coverage counts",
        )


class PackageSummary(Counts):
    package: Name
    build: Name
    register_id: Register
    register_sha256: Sha
    catalog_sha256: Sha


class EngineSummary(Counts):
    package: Name
    build: Name
    engine: Name
    tools: tuple[Name, ...]


class CoverageReport(Counts):
    format: Literal["wedge.backend-coverage/1"]
    baseline_sha256: Sha
    guidance: tuple[Name, ...] = Field(min_length=4)
    packages: tuple[PackageSummary, ...]
    engines: tuple[EngineSummary, ...]
    options: tuple[CoverageOption, ...]

    @model_validator(mode="after")
    def references(self) -> Self:
        packages = {p.package: p for p in self.packages}
        by_package, by_engine = _groups(self.options)
        require(
            self.count
            == len(self.options)
            == len({(o.package, o.tool, o.option) for o in self.options})
            == len({(o.register_id, o.line) for o in self.options})
            and len(packages) == len(self.packages)
            and packages.keys() == by_package.keys()
            and len(by_engine) == len(self.engines)
            and by_engine.keys() == {(e.package, e.engine) for e in self.engines}
            and all(e.build == packages[e.package].build for e in self.engines)
            and all(
                (o.register_id, o.build)
                == (packages[o.package].register_id, packages[o.package].build)
                for o in self.options
            ),
            "inconsistent coverage totals, builds or register references",
        )
        self._check(self.options)
        for p in self.packages:
            p._check(by_package[p.package])
        for e in self.engines:
            items = by_engine[e.package, e.engine]
            e._check(items)
            require(
                e.tools == tuple(sorted({o.tool for o in items})),
                "inconsistent engine tools",
            )
        return self


# The compact package stores each scope description once and retains register order.
class _Receipt(_Outcome):
    tool: Name
    option: Name
    section: Name
    scope: tuple[Number, ...] = Field(min_length=1)
    gaps: tuple[Number, ...] = ()


class _Evidence(Record):
    package: Name
    build: Name
    register_id: Register
    register_sha256: Sha
    catalog_sha256: Sha
    rows: tuple[_Receipt, ...] = Field(min_length=1)


class _Index(Record):
    format: Literal["wedge.backend-coverage-index/1"]
    baseline_sha256: Sha
    text: tuple[Name, ...]
    registers: tuple[_Evidence, ...]


_Key = tuple[str, str, str]


@lru_cache(maxsize=1)
def _load(
    path: Path, signature: tuple[int, ...]
) -> tuple[_Index, dict[_Key, tuple[int, _Receipt]]]:
    data = _Index.model_validate_json(path.read_bytes())
    require(
        len(data.registers) == len(catalog.PACKAGES)
        and len({r.register_id for r in data.registers}) == len(data.registers)
        and {r.package: r.build for r in data.registers}
        == {p: v[1] for p, v in catalog.PACKAGES.items()},
        "coverage package or build mismatch",
    )
    lookup: dict[_Key, tuple[int, _Receipt]] = {}
    for source in data.registers:
        for line, row in enumerate(source.rows, 1):
            key = (source.package, row.tool, row.option)
            require(key not in lookup, "duplicate coverage option")
            require(
                all(n < len(data.text) for n in (*row.scope, *row.gaps)),
                "missing coverage description",
            )
            lookup[key] = (line, row)
    return data, lookup


def _groups(
    items: Sequence[CoverageOption],
) -> tuple[
    dict[str, list[CoverageOption]], dict[tuple[str, str], list[CoverageOption]]
]:
    packages: dict[str, list[CoverageOption]] = defaultdict(list)
    engines: dict[tuple[str, str], list[CoverageOption]] = defaultdict(list)
    for row in items:
        packages[row.package].append(row)
        engines[row.package, row.engine].append(row)
    return packages, engines


def _counts(items: Sequence[CoverageOption]) -> Counts:
    return Counts(
        count=len(items),
        h0=sum(o.h0 for o in items),
        coverage=dict(Counter(o.coverage for o in items)),
        verdicts=dict(Counter(o.verdict for o in items)),
        depths=dict(Counter(o.depth for o in items)),
        delivered=sum(o.delivered for o in items),
        measured=sum(bool(o.measurements) for o in items),
        parser_only=sum(o.parser_only for o in items),
        no_independent_effect=sum(o.no_independent_effect for o in items),
        handoff_only=sum(o.handoff_only for o in items),
        diagnostic_only=sum(o.diagnostic_only for o in items),
        restricted=sum(o.restriction is not None for o in items),
        with_gaps=sum(bool(o.gaps) for o in items),
    )


def discover(
    package: str | None = None,
    *,
    tool: str | None = None,
    option: str | None = None,
    coverage: catalog.Coverage | None = None,
) -> CoverageReport:
    """Join the native catalog selection to the same build's observation register."""
    selected = catalog.discover(package, tool=tool, option=option, coverage=coverage)
    info = _INDEX.stat()
    data, lookup = _load(
        _INDEX,
        (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size),
    )
    sources = {r.package: r for r in data.registers}
    for name, digest in selected["sha256"].items():
        require(
            digest == sources[name].catalog_sha256, "coverage catalog digest mismatch"
        )
    if tool is None and option is None and coverage is None:
        require(
            sum(len(sources[name].rows) for name in selected["sha256"])
            == selected["count"],
            "incomplete coverage register",
        )
    options: list[CoverageOption] = []
    for native in selected["options"]:
        name = native["package"]
        source = sources[name]
        key = (name, native["tool"], native["option"])
        require(key in lookup, "missing coverage option")
        line, receipt = lookup[key]
        require(
            source.build == native["build"] and receipt.coverage == native["coverage"],
            "coverage build or classification mismatch",
        )
        guide = f"docs/stages/stage-6/{catalog.PACKAGES[name][0]}.md#{receipt.section}"
        row = CoverageOption(
            **receipt.model_dump(exclude={"section", "scope", "gaps"}),
            package=name,
            build=source.build,
            engine=native["engine"],
            aliases=tuple(native["aliases"]),
            kind=native["kind"],
            delivered=receipt.coverage in ("common", "advanced"),
            scope=tuple(data.text[n] for n in receipt.scope),
            gaps=tuple(data.text[n] for n in receipt.gaps),
            guide=guide,
            register_id=source.register_id,
            line=line,
        )
        options.append(row)
    packages, engines = _groups(options)
    return CoverageReport(
        **_counts(options).model_dump(),
        format="wedge.backend-coverage/1",
        baseline_sha256=data.baseline_sha256,
        guidance=_GUIDANCE,
        packages=tuple(
            PackageSummary(
                **_counts(items).model_dump(),
                package=name,
                build=sources[name].build,
                register_id=sources[name].register_id,
                register_sha256=sources[name].register_sha256,
                catalog_sha256=sources[name].catalog_sha256,
            )
            for name, items in packages.items()
        ),
        engines=tuple(
            EngineSummary(
                **_counts(items).model_dump(),
                package=name,
                build=sources[name].build,
                engine=engine,
                tools=tuple(sorted({o.tool for o in items})),
            )
            for (name, engine), items in engines.items()
        ),
        options=tuple(options),
    )


def _totals(row: Counts) -> str:
    return (
        f"{row.count} {'option' if row.count == 1 else 'options'} · {row.h0} H0 · {row.delivered} delivered · {row.measured} measured"
        f" · {row.parser_only} parser only · {row.handoff_only} handoff only"
    )


def help_text(report: CoverageReport) -> str:
    """Print an overview or the evidence and limits of one selected setting."""
    lines = [
        f"Native coverage · {_totals(report)}",
        " · ".join(f"{n} {name}" for name, n in report.coverage.items()),
        f"{report.no_independent_effect} without independent effect here · {report.diagnostic_only} diagnostic only · {report.restricted} restricted in part or full · {report.with_gaps} with gaps",
        *report.guidance[:3],
    ]
    if report.count == 1:
        o = report.options[0]
        lines.extend(
            [
                f"{o.package} {o.build} · {o.tool} · {', '.join((o.option, *o.aliases))} ({o.kind})",
                f"{o.engine} · {o.depth} · {o.verdict}",
                f"{o.measurements} measurement {'link' if o.measurements == 1 else 'links'} · {o.register_id} line {o.line} · SHA-256 {report.packages[0].register_sha256}",
            ]
        )
        if o.restriction:
            r = o.restriction
            lines.append(f"  {r.category} · {r.scope} · {r.note}")
        lines.extend(f"  {s}" for s in o.scope)
        lines.extend(f"  Gap · {s}" for s in o.gaps)
        lines.append(f"  Guide · {o.guide}")
    else:
        lines.append(report.guidance[3])
        for p in report.packages:
            lines.append(f"{p.package} {p.build} · {_totals(p)}")
            for engine in report.engines:
                if engine.package == p.package:
                    lines.append(f"  {engine.engine} · {_totals(engine)}")
        if report.count <= 20:
            lines.extend(
                f"  {o.package} {o.tool} {o.option} · {o.verdict}"
                for o in report.options
            )
        lines.append(
            "Select one package, tool and option for its observations, gaps and guide."
        )
    return "\n".join(lines)
