"""Project-owned scientific groups. Jobs and attempts remain the execution authority."""

import json
import sqlite3
from pathlib import Path
from typing import Literal

from . import capacity, catalog, checks, folders, jobs, native_profiles, schema
from .geometry import require
from .recipes import Recipe, Resources
from .requests import (
    POSTCHECKS,
    Choice,
    Gather,
    Preview,
    Process,
    Refused,
    Request,
    Result,
    Submission,
    Task,
    receipt,
    subset,
)
from .science import Missing
from .storage import Record, encode, one, transaction, uid

# Kept in the same transaction as frozen jobs. This optional catalogue extension
# is independent of whether the project also owns a queue or Slurm submissions.
TABLES = (
    """CREATE TABLE science_batches(
     id TEXT PRIMARY KEY NOT NULL,document TEXT NOT NULL,sha256 TEXT NOT NULL,
     created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE science_tasks(
     batch TEXT NOT NULL REFERENCES science_batches(id),series TEXT NOT NULL,
     job INTEGER NOT NULL UNIQUE REFERENCES jobs(id),PRIMARY KEY(batch,series))""",
    """CREATE TABLE science_events(
     job INTEGER NOT NULL REFERENCES science_tasks(job), after_number INTEGER NOT NULL,
     event TEXT NOT NULL CHECK(event IN ('blocked','cancelled','retry')),
     detail TEXT NOT NULL,created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
    "CREATE INDEX science_events_by_task ON science_events(job,after_number)",
    *(
        f"""CREATE TRIGGER immutable_{table}_{op} BEFORE {op} ON {table}
         BEGIN SELECT RAISE(ABORT,'immutable {table}'); END"""
        for table in ("science_batches", "science_tasks", "science_events")
        for op in ("UPDATE", "DELETE")
    ),
)


def enabled(db: sqlite3.Connection) -> bool:
    return bool(
        db.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='science_batches'"
        ).fetchone()
    )


def freeze(
    root: Path, request: Request, expected: str, only: list[str] | None = None
) -> str:
    """Compare the whole preview and save every named eligible member atomically."""
    root = root.resolve(strict=True)
    request = Request.model_validate(request.model_dump(warnings=False))
    chosen = None if only is None else subset(only)
    with transaction(root) as db:
        view = checks.assess(root, db, request, selected=chosen)
        if view.receipt != expected:
            raise Refused("STALE_PREVIEW", "stale science preview, inspect again")
        selected = [m.series for m in view.members] if chosen is None else chosen
        if not selected or not set(selected) <= set(view.eligible):
            raise Refused(
                "INELIGIBLE_MEMBERS",
                "blocked or unknown member, explicitly name only eligible series",
            )
        capacity.check_space(
            root,
            view.storage.peak_growth_bytes
            + view.storage.reserve_bytes
            + view.storage.concurrent_reservation_bytes,
        )
        batch = uid()
        if not enabled(db):
            for statement in TABLES:
                db.execute(statement)
        mappings = []
        for m in view.members:
            if m.series not in selected:
                continue
            c = task_recipe(request, view, m.series)
            registered = jobs.register_recipe(root, db, c, defer_folder=True)
            mappings.append(
                {
                    "series": m.series,
                    "job": registered["job"],
                    "config_sha256": receipt(registered["config"]),
                }
            )
        body = {
            "format": "wedge.science-submission/1",
            "batch": batch,
            "project": view.project,
            "request": request.model_dump(mode="json"),
            "preview": view.receipt,
            "selection": view.selection,
            "omitted": [m.series for m in view.members if m.series not in selected],
            "mappings": mappings,
        }
        db.execute(
            "INSERT INTO science_batches(id,document,sha256) VALUES(?,?,?)",
            (batch, encode(body), receipt(body)),
        )
        db.executemany(
            "INSERT INTO science_tasks VALUES(?,?,?)",
            [(batch, row["series"], row["job"]) for row in mappings],
        )
    return batch


def task_recipe(request: Request, view: Preview, series: str) -> Recipe:
    m = next(m for m in view.members if m.series == series)
    p = Process(
        profile=view.profile,
        role=next(iter(m.pins)),
        build=view.build,
        series=series,
        requested=view.requested,
        effective=view.effective,
        receipt=m.receipt,
    )
    return Recipe(
        kind="process",
        pins=m.pins,
        parameters=p.model_dump(mode="json"),
        resources=Resources(timeout_s=request.timeout_s),
    )


def definition(db: sqlite3.Connection, batch: str) -> Record:
    require(enabled(db), "project has no scientific batches")
    row = one(db, "SELECT * FROM science_batches WHERE id=?", batch)
    body = Submission.model_validate_json(row["document"]).model_dump(mode="json")
    require(
        receipt(body) == row["sha256"]
        and body["batch"] == batch
        and body["project"] == one(db, "SELECT id FROM project")[0],
        "batch definition changed",
    )
    actual = [
        {
            "series": r["series"],
            "job": r["job"],
            "config_sha256": receipt(json.loads(r["config"])),
        }
        for r in db.execute(
            """SELECT t.series,t.job,j.config FROM science_tasks t
                   JOIN jobs j ON t.job=j.id WHERE t.batch=? ORDER BY t.rowid""",
            (batch,),
        )
    ]
    require(body["mappings"] == actual and actual, "batch membership or job changed")
    return body


def event(db: sqlite3.Connection, job: int, number: int) -> sqlite3.Row | None:
    row: sqlite3.Row | None = db.execute(
        """SELECT event,detail FROM science_events WHERE job=? AND after_number=?
                        ORDER BY rowid DESC LIMIT 1""",
        (job, number),
    ).fetchone()
    if not row and number == 0 and schema.managed(db):
        # Before this event was recorded atomically, a ticket could be the
        # only surviving evidence of a pre-launch cancellation or rejection.
        row = db.execute(
            """SELECT CASE state WHEN 'cancelled' THEN 'cancelled' ELSE 'blocked' END AS event,
                      coalesce(detail, state) AS detail FROM local_queue
               WHERE job=? AND state IN ('cancelled','rejected') ORDER BY rowid DESC LIMIT 1""",
            (job,),
        ).fetchone()
    return row


def queue_closed(
    db: sqlite3.Connection,
    job: int,
    action: Literal["cancelled", "blocked"],
    detail: str,
) -> None:
    """Record an unstarted scientific ticket in the same transaction as its queue decision."""
    if enabled(db):
        db.execute(
            """INSERT INTO science_events(job,after_number,event,detail)
               SELECT t.job,coalesce((SELECT max(number) FROM attempts WHERE job=t.job),0),?,?
               FROM science_tasks t WHERE t.job=?""",
            (action, detail, job),
        )


def admit(db: sqlite3.Connection, job: int, number: int, retry: bool) -> None:
    """Run again under the attempt insertion lock to close cancellation races."""
    if not enabled(db):
        return
    row = db.execute("SELECT batch FROM science_tasks WHERE job=?", (job,)).fetchone()
    if not row:
        return
    definition(db, row["batch"])
    action = event(db, job, number - 1)
    require(
        not action or action["event"] == "retry",
        "scientific task was cancelled or blocked",
    )
    require(
        number == 1 or (retry and action and action["event"] == "retry"),
        "use targeted retry for a failed scientific task",
    )


def record(db: sqlite3.Connection, task: Task, action: str, detail: str) -> None:
    db.execute(
        "INSERT INTO science_events(job,after_number,event,detail) VALUES(?,?,?,?)",
        (task.job, task.number, action, detail),
    )


def _task(db: sqlite3.Connection, series: str, job: int) -> Task:
    c = jobs.get(db, job, visible=False)
    require(
        isinstance(c, Recipe)
        and c.kind == "process"
        and c.parameters["series"] == series,
        "incorrect scientific member",
    )
    assert isinstance(c, Recipe)
    row = db.execute(
        """SELECT a.id,a.number,a.state,a.detail,r.id AS revision,r.metadata FROM attempts a
      LEFT JOIN revisions r ON a.id=r.attempt WHERE job=? ORDER BY a.number DESC LIMIT 1""",
        (job,),
    ).fetchone()
    number = row["number"] if row else 0
    state = row["state"] if row else "new"
    detail = (row["detail"] or "") if row else ""
    action = event(db, job, number)
    if action and state not in ("running", "cancelling", "succeeded"):
        if action["event"] != "retry":
            state = action["event"]
        detail = action["detail"]
    if (
        schema.managed(db)
        and db.execute(
            "SELECT 1 FROM local_queue WHERE job=? AND state='queued'", (job,)
        ).fetchone()
    ):
        state = "queued"
    confirmation: Literal["pending", "unconfirmed", "passed"] = (
        "pending" if state in ("new", "running", "queued") else "unconfirmed"
    )
    if state == "succeeded":
        require(
            row
            and row["revision"]
            and json.loads(row["metadata"]).get("checks")
            == dict.fromkeys(POSTCHECKS, "passed"),
            "missing successful task checks",
        )
        confirmation = "passed"
    return Task(
        checks={k: confirmation for k in POSTCHECKS},
        job=job,
        series=series,
        pins=c.pins,
        state=state,
        detail=detail,
        number=number,
        attempt=row["id"] if row else None,
        revision=row["revision"] if row else None,
        folder=folders.path(db, job),
    )


def inspect(db: sqlite3.Connection, batch: str) -> Result:
    body = definition(db, batch)
    tasks = [_task(db, item["series"], item["job"]) for item in body["mappings"]]
    states = {t.state for t in tasks}
    success = sum(t.state == "succeeded" for t in tasks)
    if states == {"succeeded"}:
        state = "succeeded"
    elif states == {"new"}:
        state = "saved"
    elif states & {"running", "new", "queued", "cancelling"}:
        state = "in-progress"
    elif success:
        state = "partial"
    elif states == {"cancelled"}:
        state = "cancelled"
    else:
        state = "failed"
    previous = checks.latest(db, batch, "results")
    summary = f"{success} of {len(tasks)} succeeded. {len(body['omitted'])} omitted by explicit request."
    request = body["request"]
    if request["profile"] in native_profiles.ARETOMO and request["parameters"].get(
        "correct_ctf"
    ):
        from .aretomo_jobs import CORRECTION_NOTE

        summary += " Correction requested. " + CORRECTION_NOTE
    if request["profile"] in native_profiles.WARP:
        from .warp_jobs import explanation

        summary += " " + explanation(request["profile"])
    if request["profile"] in native_profiles.RELION:
        from .relion_profiles import explanation as relion_explanation

        summary += " " + relion_explanation(request["profile"], request["parameters"])
    result = Result(
        batch=batch,
        profile=body["request"]["profile"],
        preview=body["preview"],
        selection=body["selection"],
        state=state,
        tasks=tasks,
        omitted=body["omitted"],
        previous_publication=previous,
        publication=None,
        publication_pending=state in ("partial", "succeeded"),
        summary=summary,
    )
    if previous and result.publication_pending:
        frozen = Gather.model_validate(catalog.history(db, previous)["metadata"])
        current = gather(result)
        if frozen.choices == current.choices and frozen.missing == current.missing:
            return result.model_copy(
                update={
                    "previous_publication": frozen.previous,
                    "publication": previous,
                    "publication_pending": False,
                }
            )
    return result


def status(root: Path, batch: str) -> Result:
    with transaction(root, reading=True) as db:
        return inspect(db, batch)


def task(root: Path, batch: str, series: str) -> Task:
    item = next((t for t in status(root, batch).tasks if t.series == series), None)
    if item is None:
        raise ValueError("unknown scientific task")
    return item


def check_history(db: sqlite3.Connection) -> None:
    if not enabled(db):
        return
    for row in db.execute("SELECT id FROM science_batches"):
        definition(db, row[0])


def gather(result: Result) -> Gather:
    """Resolve the only result set valid for the current terminal tasks."""
    require(result.state in ("partial", "succeeded"), "batch has no final results")
    choices = [
        Choice(series=t.series, revision=t.revision, reason="validated task result")
        for t in result.tasks
        if t.state == "succeeded" and t.revision
    ]
    missing = [
        Missing(
            series=t.series,
            code=t.state.upper(),
            reason=f"Scientific job {t.job} ended {t.state}",
        )
        for t in result.tasks
        if t.state != "succeeded"
    ]
    return Gather(
        purpose="results",
        name=result.batch,
        choices=choices,
        missing=missing,
        previous=result.publication or result.previous_publication,
    )
