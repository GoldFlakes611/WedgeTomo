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
        witnessed: dict[str, snapshot.Header] = {}
        for choice in group.choices:
            revision = choice.revision
            expected = graph.verify(revision)
            data = metadata.load(db, revision, choice.series)
            if revision not in witnessed:
                publication = one(
                    db, "SELECT * FROM publications WHERE revision=?", revision
                )
                path = metadata.location(root, db, publication)
                try:
                    frozen = snapshot.read(
                        path, series=choice.series, expected=expected
                    )
                except OSError as error:
                    raise ValueError(
                        "missing publication for selected member"
                    ) from error
                witnessed[revision] = frozen.header
            require(
                witnessed[revision] == data.header,
                f"{choice.series} disagrees with its published scientific snapshot",
            )
            member = data.members[choice.series]
            if group.purpose == "results":
                require(
                    all(
                        graph.file_state(root, a) == "verified"
                        for a in data.header.provenance.outputs
                    ),
                    f"{choice.series} has missing or damaged task outputs",
                )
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
                f"{choice.series} has missing or damaged assets",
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
    members = []
    blocks: dict[str, Block] = {}
    for choice in group.choices:
        data = metadata.load(db, choice.revision, choice.series)
        members.append(data.members[choice.series])
        blocks.update(data.blocks)
    return Payload(tuple(members), blocks, missing=tuple(group.missing))
