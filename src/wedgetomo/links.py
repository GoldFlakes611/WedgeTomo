"""Checked inputs for one scientific task or an immutable per-series selection."""

import sqlite3
from pathlib import Path

from . import catalog, checks, metadata, profiles, snapshot
from .bundle import parse_json
from .execution import Payload
from .fields import Block
from .geometry import require
from .recipes import Recipe
from .requests import Gather, Process, Target
from .science import Member
from .storage import Record, one


def load(
    db: sqlite3.Connection, request: Process, recipe: Recipe
) -> tuple[Member, snapshot.Snapshot]:
    rev = recipe.pins[profiles.get(request.profile).role]
    data = metadata.load(db, rev, request.series)
    return data.members[request.series], data


def _sources(group: Gather) -> dict[str, list[str]]:
    """Visit each source once per check, never cache between transactions."""
    sources: dict[str, list[str]] = {}
    for choice in group.choices:
        sources.setdefault(choice.revision, []).append(choice.series)
    return sources


def require_current(root: Path, db: sqlite3.Connection, c: Recipe) -> Record:
    """Resolve a compact set of actual inputs, with no recursive copies of prior plans."""
    graph = checks.Graph(db)
    if c.kind == "process":
        p = Process.model_validate(c.parameters)
        p.require_current()
        profile = profiles.get(p.profile)
        runtime = profiles.runtime(profile)
        if runtime.device == "busy":
            from .gpu_lease import Busy

            raise Busy(runtime.device_detail or "physical GPU busy")
        result = checks.evaluate(
            root,
            graph,
            Target(series=p.series, pins=c.pins),
            profile,
            p.build,
            runtime,
            p.effective,
        )
        require(
            result.eligible and result.receipt == p.receipt,
            "stale or blocked scientific plan",
        )
    elif c.kind == "science-set":
        group = Gather.model_validate(c.parameters)
        require(
            checks.latest(db, group.name, group.purpose) == group.previous,
            "stale selection or result version",
        )
        if group.purpose == "results":
            from . import dispatch

            live = dispatch.inspect(db, group.name)
            require(
                group == dispatch.gather(live),
                "batch results disagree with validated task outcomes",
            )
            if group.previous:
                prior = Gather.model_validate(
                    catalog.history(db, group.previous)["metadata"]
                )
                require(
                    prior.choices != group.choices or prior.missing != group.missing,
                    "no changed task outcomes to publish",
                )
        # A saved child may have finished in an earlier process. Confirm its
        # complete member index against the original publication once per input.
        # The database remains authoritative for all values we actually gather.
        for revision, names in _sources(group).items():
            expected = graph.verify(revision)
            data = metadata.load(db, revision, frozenset(names))
            publication = one(
                db, "SELECT * FROM publications WHERE revision=?", revision
            )
            path = metadata.location(root, db, publication)
            try:
                frozen = snapshot.read(path, series=names[0], expected=expected)
            except OSError as error:
                raise ValueError("missing publication for selected member") from error
            require(
                frozen.header == data.header,
                f"{names[0]} disagrees with its published scientific snapshot",
            )
            if group.purpose == "results":
                require(
                    all(
                        graph.file_state(root, a) == "verified"
                        for a in data.header.provenance.outputs
                    ),
                    f"{names[0]} has missing or damaged task outputs",
                )
            for name in names:
                member = data.members[name]
                if group.purpose == "selection":
                    require(
                        member.stage in ("fitted", "resampled"),
                        "select a fitted or resampled alignment",
                    )
                require(
                    all(
                        graph.file_state(root, asset) == "verified"
                        for asset in member.assets
                    ),
                    f"{name} has missing or damaged assets",
                )
        if group.previous:
            graph.verify(group.previous)
            row = one(
                db, "SELECT kind,metadata FROM revisions WHERE id=?", group.previous
            )

            require(
                row["kind"] == f"science-{group.purpose}"
                and parse_json(row["metadata"])["name"] == group.name,
                "previous version differs in purpose or name",
            )
    return {
        role: {
            "kind": one(db, "SELECT kind FROM revisions WHERE id=?", rid)[0],
            "revision": rid,
            "sha256": graph.verify(rid),
            "lineage_sha256": graph.bindings[rid],
        }
        for role, rid in c.pins.items()
    }


def gather(db: sqlite3.Connection, group: Gather) -> Payload:
    members: dict[str, Member] = {}
    blocks: dict[str, Block] = {}
    for revision, names in _sources(group).items():
        data = metadata.load(db, revision, frozenset(names))
        members.update(data.members)
        blocks.update(data.blocks)
    ordered = tuple(members[c.series] for c in group.choices)
    return Payload(ordered, blocks, missing=tuple(group.missing))
