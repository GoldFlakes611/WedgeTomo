"""Stage 4 service entry points. All persisted operations share normal job attempts."""

import math
import sqlite3
from pathlib import Path
from typing import Literal

from . import checks, dispatch, jobs, metadata, profiles, runner
from .geometry import require
from .recipes import Recipe
from .requests import Compared, Gather, Request, Result, Selection, Task, subset
from .science import Member, Metric
from .snapshot import Snapshot
from .storage import Record, transaction

discover = profiles.discover
preview = checks.preview
status = dispatch.status


def select(root: Path, selection: Selection) -> Record:
    """Compare-and-swap the named head. Referencing older selections remains valid."""
    selection = Selection.model_validate(selection.model_dump(warnings=False))
    group = Gather(
        purpose="selection",
        name=selection.name,
        choices=selection.choices,
        previous=selection.previous,
    )
    result = _publish(root, group)
    return {
        "format": "wedge.selection-result/1",
        "selection": selection.model_dump(mode="json"),
        **result,
    }


def _publish(root: Path, group: Gather) -> Record:
    c = Recipe(
        kind="science-set", pins=group.pins(), parameters=group.model_dump(mode="json")
    )
    job = jobs.create(root, c)
    outcome = runner.run(root, job["job"])
    require(
        outcome["state"] == "succeeded",
        f"set publication failed at job {job['job']}: {outcome['detail']}",
    )
    return outcome


def _identity(m: Member, observed: set[str]) -> dict[str, tuple[object, ...]]:
    files = m.resources()
    stack = m.stack or m.aligned
    sections = {
        uid: i for i, uid in enumerate(m.stack_ids if m.stack else m.aligned_ids)
    }
    result: dict[str, tuple[object, ...]] = {}
    pixels: tuple[object, ...]
    for v in m.views:
        if v.exclusion and v.id not in observed:
            continue
        if stack and v.id in sections:
            source = files[stack]
            pixels = (
                source.sha256,
                source.kind,
                source.branch,
                sections[v.id],
                v.transform.target if not m.stack and v.transform else None,
            )
        elif v.image:
            pixels = (files[v.image].sha256, "view", files[v.image].branch)
        elif v.frames and v.frames.movie in files:
            pixels = (files[v.frames.movie].sha256, "movie", v.frames.count)
        else:
            pixels = (v.plane_sha256, "plane", v.section)
        result[v.id] = (
            v.exposure,
            v.acquisition,
            v.nominal_deg,
            *pixels,
            v.plane_sha256,
            v.frames,
            v.source_label,
            files[v.frames.movie].sha256
            if v.frames and v.frames.movie in files
            else None,
            files[v.image].sha256 if v.image else None,
            v.acquired_local,
            v.prior_e_A2,
            v.dose_e_A2,
            v.section,
            v.tilt_order,
            v.confidence,
            v.motion_state,
            v.motion,
            v.reported_defocus_A,
            files[v.dose_evidence].sha256 if v.dose_evidence else None,
        )
    return result


def _acquisition(m: Member) -> tuple[object, ...]:
    """Binding even when the original movies are unavailable in both snapshots."""
    acq = m.acquisition
    files = m.resources()
    gain = m.gain
    evidence = (
        (acq.metadata, acq.sampling.evidence, acq.prepared.evidence) if acq else ()
    )
    return (
        m.window,
        m.optics,
        m.axis_deg,
        tuple((h, files[h.evidence].sha256) for h in m.hand_evidence),
        acq,
        tuple(files[role].sha256 for role in evidence if role),
        gain,
        files[gain.asset].sha256 if gain else None,
        tuple(
            (event, files[event.evidence].sha256 if event.evidence else None)
            for event in m.history
            if event.operation
            in ("gain", "motion", "integrate", "bin", "crop", "flip", "normalization")
            and event.state in ("applied", "unknown")
        ),
    )


def _population(data: Snapshot, series: str) -> tuple[tuple[object, ...], set[str]]:
    """Exclusion after fitting preserves metrics and all underlying observations."""
    member = data.members[series]
    observed: set[str] = set()
    populations = []
    for t in member.tracks:
        observations = data.blocks[t.block].decode()
        pairs = sorted(
            (t.track_ids[int(i)], t.view_ids[int(j)], tuple(float(x) for x in values))
            for i, j, *values in observations
        )
        # Sparse omissions can themselves carry information (such as
        # tracking completeness). Include the full declared denominator.
        observed.update(t.view_ids)
        populations.append(
            (
                t.kind,
                t.frame,
                t.residual or "",
                t.confidence,
                tuple(sorted(t.track_ids)),
                tuple(sorted(t.view_ids)),
                tuple(pairs),
            )
        )
    native = member.fit.tracks if member.fit else None
    evidence = member.resources()[native].sha256 if native else None
    if native or (member.metrics and not member.tracks):
        # An external residual summary cannot prove which views contributed.
        # Conservatively bind all declared source exposures, including retakes.
        observed.update(row.id for row in member.views)
    return (tuple(sorted(populations)), member.p1_reference_A, evidence), observed


def _grids(member: Member) -> tuple[object, ...] | None:
    """Physical populations are ordered by volume role, not fitted to one another."""
    volumes = (*((member.volume,) if member.volume else ()), *member.associated)
    if any(v.origin_A is None for v in volumes):
        return None
    return (
        member.volume is not None,
        member.density.grid if member.density else None,
        tuple(
            (
                v.shape_xyz,
                v.voxel_A,
                v.origin_A,
                v.axes_crs,
                v.convention,
                v.included,
                v.landmarks_A,
            )
            for v in volumes
        ),
    )


def _support(member: Member) -> tuple[object, ...]:
    """A metric can depend on any linked mask, reference, or half-set population."""
    resources = tuple(
        sorted(
            (a.role, a.kind, a.branch, a.sha256)
            for a in member.assets
            if a.kind in ("mask", "reference", "half")
        )
    )
    density = member.density
    # Minima and maxima can legitimately differ when measuring two results.
    semantics = (density.values, density.sampling_source) if density else None
    # Identical inventories can select different half pairs, or attach them
    # to different outputs. Preserve order within each selected pair.
    # An inventory can also contain several masks or references, with
    # the active one selected only by its digest in the parent ledger.
    primary = (member.volume.parents, member.volume.halves) if member.volume else None
    associated = tuple((v.asset, v.parents, v.halves) for v in member.associated)
    return semantics, resources, primary, associated


def _metrics(
    member: Member,
) -> dict[tuple[str, str, str, int, str, bool, float], Metric]:
    metrics = {
        (
            m.name,
            m.unit,
            m.population,
            m.count,
            m.method,
            m.limit is not None,
            m.limit or 0.0,
        ): m
        for m in member.metrics
    }
    require(len(metrics) == len(member.metrics), "ambiguous metric definitions")
    return metrics


def compare(root: Path, series: str, left: str, right: str) -> Compared:
    require(left != right, "choose two distinct revisions")
    with transaction(root, reading=True) as db:
        graph = checks.Graph(db)
        for rid in (left, right):
            graph.verify(rid)
        x_data, y_data = (metadata.load(db, rid, series) for rid in (left, right))
        a, b = x_data.members[series], y_data.members[series]
        require(
            not (a.models or b.models),
            "compare the named models with the physical evaluator before comparing fits",
        )
        stale = [
            name
            for name, m in (("left", a), ("right", b))
            if any(
                graph.file_state(root.resolve(), asset) != "verified"
                for asset in m.assets
            )
        ]
    warnings = []
    if stale:
        warnings.append("Unavailable evidence on " + " and ".join(stale) + ".")
    if a.included != b.included:
        warnings.append("Selected projection order or coverage differs.")
    a_population, a_observed = _population(x_data, series)
    b_population, b_observed = _population(y_data, series)
    a_ids, b_ids = _identity(a, a_observed), _identity(b, b_observed)
    if (
        not a_ids
        or a_ids != b_ids
        or any(row[3] is None for row in a_ids.values())
        or a.frame != b.frame
        or _acquisition(a) != _acquisition(b)
    ):
        warnings.append(
            "Matching acquisitions, detector grids, exposure identities, confidence and source pixels could not be established."
        )
    if a_population != b_population:
        warnings.append(
            "Observed track populations, residual definitions or calibration landmarks differ."
        )
    grids = _grids(a)
    if grids is None or grids != _grids(b):
        warnings.append(
            "Volume grids, voxel origins, axes or identification of sample positions differ or are unknown."
        )
    if _support(a) != _support(b):
        warnings.append(
            "Volume parents, linked mask, reference, half-set pixels or density semantics differ."
        )
    compatible = not warnings
    old, new = _metrics(a), _metrics(b)
    metrics: list[Record] = []
    if compatible:
        for key in sorted(old.keys() & new.keys()):
            x, y = old[key], new[key]
            if not math.isfinite(y.value - x.value):
                warnings.append("A difference exceeds the finite measurement range.")
                continue
            metrics.append(
                {
                    "name": x.name,
                    "unit": x.unit,
                    "method": x.method,
                    "count": x.count,
                    "population": x.population,
                    "limit": x.limit,
                    "left": x.value,
                    "right": y.value,
                    "delta": y.value - x.value,
                    "left_uncertainty": x.uncertainty,
                    "right_uncertainty": y.uncertainty,
                }
            )
    if old.keys() != new.keys():
        warnings.append(
            "Some metric methods, units, populations, limits or counts differ."
        )
    if not metrics:
        warnings.append("No like-for-like metric is available.")
        if old or new:
            compatible = False
    selected_a, selected_b = set(a.included), set(b.included)
    coverage = {
        "left": list(a.included),
        "right": list(b.included),
        "common": [x for x in a.included if x in selected_b],
        "left_only": [x for x in a.included if x not in selected_b],
        "right_only": [x for x in b.included if x not in selected_a],
    }
    return Compared(
        series=series,
        left=left,
        right=right,
        coverage=coverage,
        compatible=compatible,
        metrics=metrics,
        warnings=warnings,
        summary=f"{len(coverage['common'])} common views and {len(metrics)} comparable metrics.",
    )


def _finish(root: Path, batch: str) -> Result:
    result = status(root, batch)
    if not result.publication_pending:
        return result
    outcome = _publish(root, dispatch.gather(result))
    result = status(root, batch)
    if "folder_warning" in outcome:
        result.folder_warnings.append(
            f"Job {outcome['job']} {outcome['folder_warning']}"
        )
    return result


def _series(result: Result, only: list[str] | None) -> list[Task]:
    if only is None:
        return result.tasks
    selected = set(subset(only))
    require(
        selected <= {t.series for t in result.tasks},
        "name distinct members of this batch",
    )
    return [t for t in result.tasks if t.series in selected]


def _mark(
    root: Path,
    batch: str,
    task: Task,
    action: Literal["blocked", "retry", "cancelled"],
    detail: str,
) -> None:
    with transaction(root) as db:
        current = next(
            t for t in dispatch.inspect(db, batch).tasks if t.job == task.job
        )
        require(current == task, "task state changed before request")
        dispatch.record(db, current, action, detail)


def _run(root: Path, batch: str, targets: list[Task], retry: bool) -> Result:
    warnings = []
    for task in targets:
        if retry:
            _mark(root, batch, task, "retry", "Explicit retry requested")
        try:
            outcome = runner.run(root, task.job, retry=bool(task.number))
            if "folder_warning" in outcome:
                warnings.append(f"Job {task.job} {outcome['folder_warning']}")
        except (ValueError, OSError, sqlite3.Error) as exc:
            # A preflight failure has no attempt. Preserve it as a distinct
            # event without fabricating a worker start or adopted files.
            live = dispatch.task(root, batch, task.series)
            if live.state in ("running", "cancelling", "succeeded"):
                raise
            if live.state != "cancelled":
                _mark(root, batch, live, "blocked", str(exc))
    result = _finish(root, batch)
    result.folder_warnings.extend(warnings)
    return result


def execute(
    root: Path,
    request: Request,
    *,
    expected: str,
    only: list[str] | None = None,
    save: bool = False,
) -> Result:
    require(type(save) is bool, "save must be a boolean")
    batch = dispatch.freeze(root, request, expected, only)
    result = status(root, batch)
    if save:
        return result
    return _run(root, batch, result.tasks, False)


def resume(root: Path, batch: str) -> Result:
    return _run(
        root, batch, [t for t in status(root, batch).tasks if t.state == "new"], False
    )


def retry(root: Path, batch: str, only: list[str]) -> Result:
    require(only is not None, "name the members to retry")
    selected = _series(status(root, batch), only)
    require(
        all(
            t.state in ("failed", "interrupted", "cancelled", "blocked")
            for t in selected
        ),
        "retry only failed, interrupted, blocked or cancelled members",
    )
    return _run(root, batch, selected, True)


def cancel(root: Path, batch: str, only: list[str] | None = None) -> Result:
    for t in _series(status(root, batch), only):
        if t.state in ("running", "cancelling", "queued"):
            jobs.cancel(root, t.job)
        elif t.state == "new":
            _mark(root, batch, t, "cancelled", "Cancelled before dispatch")
    return _finish(root, batch)


def reconcile(root: Path, batch: str, series: str) -> Result:
    t = dispatch.task(root, batch, series)
    require(t.attempt, "task has no attempt")
    runner.reconcile(root, t.job)
    return _finish(root, batch)


def logs(root: Path, batch: str, series: str, number: int | None = None) -> Record:
    t = dispatch.task(root, batch, series)
    return {
        "format": "wedge.science-log/1",
        "batch": batch,
        "series": series,
        **jobs.logs(root, t.job, number),
    }


def submission(root: Path, batch: str) -> Record:
    """Return the original request, named selection revision and exact job IDs."""
    with transaction(root, reading=True) as db:
        return dispatch.definition(db, batch)


def lineage(root: Path, revision: str) -> Record:
    """Read all local parent roles, including the boundary at transferred records."""
    with transaction(root, reading=True) as db:
        graph = checks.Graph(db)
        graph.verify(revision)
        nodes = []
        for rid in sorted(graph.visited):
            row = db.execute(
                "SELECT kind, attempt FROM revisions WHERE id=?", (rid,)
            ).fetchone()
            node: Record = {
                "revision": rid,
                "kind": row["kind"],
                "attempt": row["attempt"],
                "snapshot_sha256": graph.hashes.get(rid),
            }
            if row["attempt"]:
                header = db.execute(
                    "SELECT header FROM science_jobs WHERE revision=?", (rid,)
                ).fetchone()[0]
                from .snapshot import Header, parse

                prov = parse(Header, header).provenance
                node["provenance"] = prov.model_dump(mode="json")
            nodes.append(node)
        return {
            "format": "wedge.science-lineage/1",
            "revision": revision,
            "nodes": nodes,
        }
