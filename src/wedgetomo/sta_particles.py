"""Particle lookup and edit operations on immutable scientific project revisions."""

from __future__ import annotations

from pathlib import Path

from . import particles as p
from . import selections, sta_jobs, storage
from .geometry import require
from .recipes import AnalysisRequest, Recipe
from .storage import Record


def population(result: Record) -> selections.Population:
    value = (
        result
        if result.get("format") == "wedge.particles/1"
        else result.get("particles")
    )
    require(value, "this result has no particle records")
    return selections.Population.model_validate_json(storage.encode(value))


def load(
    root: Path, revision: str, cache: dict[str, selections.Resolved] | None = None
) -> selections.Resolved:
    """Resolve only scientific metadata. Particle images can be offline."""
    if cache is None:
        cache = {}
    if revision not in cache:
        result = sta_jobs.inspect(root, revision).result
        if result.get("format") == "wedge.m-population/1" and result.get(
            "trajectories"
        ):
            raise ValueError(
                "M particle trajectories cannot be flattened to a single pose"
            )
        data = population(result)
        parents = (
            {r: load(root, r, cache) for r in data.selection.parents}
            if data.selection
            else {}
        )
        cache[revision] = selections.resolve(revision, data, parents)
        if result.get("format") == "wedge.m-population/1":
            cache[revision].m_sources = dict.fromkeys(cache[revision].rows, revision)
    return cache[revision]


def export(root: Path, revision: str) -> Record:
    data = load(root, revision)
    used = {k for r in data.rows.values() for k in r.observations}
    return {
        "format": "wedge.resolved-particles/1",
        "revision": revision,
        "population": data.population,
        "rows": [r.model_dump(mode="json") for r in data.rows.values()],
        "sources": {k: data.sources[k].model_dump(mode="json") for k in sorted(used)},
    }


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    if req.operation == "observations":
        data = p.Picks.model_validate_json(storage.encode(req.settings))
        frames = set()
        for frame in data.frames.values():
            frames.add(frame.reconstruction)
            if frame.reconstruction in c.pins.values():
                with storage.transaction(root, reading=True) as db:
                    require(
                        db.execute(
                            "SELECT 1 FROM science_members WHERE revision=? AND series=?",
                            (frame.reconstruction, frame.series),
                        ).fetchone(),
                        "series and reconstruction disagree",
                    )
            else:
                require(
                    data.source_sha256,
                    "pin each reconstruction or identify an external source by SHA-256",
                )
        templates = {obs.template for obs in data.observations if obs.template}
        require(set(c.pins.values()) <= frames | templates, "unrelated particle input")
        new = selections.Population(picks=data)
        resolved = selections.resolve("0" * 32, new, {})
        return sta_jobs.Step(
            {
                "population": data.population,
                "count": len(resolved.rows),
                "ids": list(resolved.rows),
                "series": sorted({f.series for f in data.frames.values()}),
                "external_frames": sorted(frames - set(c.pins.values())),
            },
            lambda _: sta_jobs.Result(new),
        )
    edit = selections.Edit.model_validate_json(storage.encode(req.settings))
    cache: dict[str, selections.Resolved] = {}
    parents = {rev: load(root, rev, cache) for _, rev in sorted(c.pins.items())}
    decision = selections.decide(parents, edit)

    def finish() -> sta_jobs.Result:
        require(decision.selection, "resolve ambiguous groups before publishing")
        return sta_jobs.Result(selections.Population(selection=decision.selection))

    return sta_jobs.Step(decision.model_dump(mode="json"), lambda _: finish())
