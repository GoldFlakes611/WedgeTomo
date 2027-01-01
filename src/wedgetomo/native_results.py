"""Reload a measured native result while keeping its raw project inputs intact."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from . import (
    aretomo_products,
    imod_beads,
    imod_optics,
    metadata,
    native_profiles,
    relion_jobs,
    relion_profiles,
    science,
    snapshot,
    storage,
    warp_jobs,
)
from .geometry import require
from .measured import Name, Record, Sha

Report = Annotated[
    imod_beads.Report
    | imod_beads.Application
    | imod_optics.Report
    | warp_jobs.Result
    | relion_jobs.Result
    | aretomo_products.Report,
    Field(discriminator="format"),
]


def participation(report: Report, sections: list[str]) -> tuple[str, list[str]]:
    """Resolve engine numbering to explicit source section identifiers."""
    if isinstance(report, relion_jobs.Result):
        ids_in_run = set(report.view_ids)
        require(ids_in_run <= set(sections), "unknown RELION view identity")
        if report.operation == relion_profiles.SERIAL:
            require(ids_in_run == set(sections), "incomplete SerialEM chronology")
        return report.operation, [uid for uid in sections if uid in ids_in_run]
    if isinstance(report, warp_jobs.Result):
        ids_in_run = set(report.view_ids)
        require(ids_in_run <= set(sections), "unknown Warp view identity")
        return report.operation, [v for v in sections if v in ids_in_run]
    if isinstance(report, aretomo_products.Report):
        geometry = report.geometry
        ids = geometry.model.inputs.sections
        require(
            all(
                v.source_section < len(sections) and sections[v.source_section] == v.id
                for v in ids
            ),
            "native section identities disagree with the original detector",
        )
        selected = {ids[i - 1].id for i in geometry.selection_secs}
        return report.operation, [name for name in sections if name in selected]
    if isinstance(report, imod_optics.Report):
        op = "imod." + report.operation
        if report.operation == "alignframes":
            movie_id = report.parameters.movie_id
            if not movie_id or movie_id not in sections:
                raise ValueError("missing source movie identity")
            return op, [movie_id]
        if report.operation == "mtffilter":
            return op, sections
        indices = tuple(f.view - 1 for f in report.defocus)
    elif isinstance(report, imod_beads.Report):
        op = "imod.beadtrack"
        indices = report.model.included
    else:
        op = "imod.bead-reconstruct"
        indices = report.applied_sections
    require(
        all(0 <= i < len(sections) for i in indices), "unknown native section number"
    )
    return op, [sections[i] for i in indices]


class NativeResult(Record):
    format: Literal["wedge.native-result/1"] = "wedge.native-result/1"
    operation: Name
    engine: Name
    build: Name
    series: Name
    input_revision: Name
    inputs: dict[Name, Sha]
    included: list[Name] = Field(
        min_length=1,
        description="Input selection before any operation-specific subsetting",
    )
    processed: list[Name] = Field(
        min_length=1, description="Actual participating views, in source section order"
    )
    sections: list[Name]
    excluded: list[Name]
    commands: list[science.Command]
    archive_sha256: Sha
    contents: dict[Name, Sha] = Field(min_length=1)
    report: Report

    @model_validator(mode="after")
    def consistent(self) -> Self:
        operation, selected = participation(self.report, self.sections)
        require(
            self.operation == operation
            and selected == self.processed
            and (
                operation == relion_profiles.SERIAL
                or set(selected) <= set(self.included)
            ),
            "native report differs from the operation or processed view identities",
        )
        return self


def project(db: sqlite3.Connection) -> Path:
    """Read native companions from the open project's directory, including after relocation."""
    return Path(
        storage.one(db, "SELECT file FROM pragma_database_list WHERE name = 'main'")[0]
    ).parent


def stored(m: science.Member) -> dict[str, tuple[str, str]]:
    table = m.resources()
    roles: dict[str, tuple[str, str]] = {}
    for key in native_profiles.KEYS:
        report, archive = native_profiles.products(key)
        expected = set(native_profiles.roles(key))
        if expected.intersection(table):
            require(expected.issubset(table), "missing native report or archive")
            roles[report] = ("metadata", "unknown")
            roles.update({name: ("native", "unknown") for name in expected - {report}})
    return roles


def read(
    root: Path, m: science.Member, operation: str, *, audit: bool = False
) -> NativeResult:
    """Inspect the compact record offline. An explicit audit also checks the archive."""
    from . import profiles

    require(operation in native_profiles.KEYS, "unknown native result profile")
    files = m.resources()
    role, archive = native_profiles.products(operation)
    require(role in files and archive in files, "missing published native results")
    with snapshot.open_asset(root, files[role]) as f:
        raw = f.read(snapshot.MAX_DOCS + 1)
    require(
        len(raw) <= snapshot.MAX_DOCS
        and hashlib.sha256(raw).hexdigest() == files[role].sha256,
        "missing or changed native report",
    )
    report = NativeResult.model_validate_json(raw)
    p = profiles.get(operation)
    require(
        report.operation == operation
        and report.series == m.series
        and report.engine == p.producer
        and report.build == p.producer_build
        and report.archive_sha256 == files[archive].sha256
        and all(
            name in files and files[name].sha256 == value
            for name, value in report.inputs.items()
        ),
        "native result differs from the parent series, input files or producer",
    )
    require(
        report.sections == [v.id for v in sorted(m.views, key=lambda v: v.section)]
        and set(report.excluded).isdisjoint(report.included)
        and set(report.excluded) | set(report.included) == set(report.sections),
        "native result has different section identities",
    )
    if isinstance(report.report, aretomo_products.Report):
        aretomo_products.validate_archive_map(report.report, report.contents)
        if audit:
            aretomo_products.audit_device(root, m, report.report)
    if isinstance(report.report, relion_jobs.Result):
        report.report.check(report.contents)
        if audit:
            relion_jobs.audit_device(root, m, report.report)
    if isinstance(report.report, warp_jobs.Result):
        report.report.check(report.contents)
        if audit:
            warp_jobs.audit(root, m, report.report)
    if audit:
        with snapshot.open_asset(root, files[archive]) as stream:
            digest = hashlib.sha256()
            while chunk := stream.read(4 << 20):
                digest.update(chunk)
            require(
                digest.hexdigest() == report.archive_sha256, "changed native archive"
            )
    return report


def inspect(
    root: Path, revision: str, series: str, operation: str, *, audit: bool = False
) -> NativeResult:
    with storage.transaction(root, reading=True) as db:
        member = metadata.load(db, revision, series).members[series]
    return read(root, member, operation, audit=audit)
