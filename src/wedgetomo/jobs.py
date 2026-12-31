"""Persistent job definitions and pins. Execution is deliberately separate."""

import json
import sqlite3
import time
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from . import process_guard, schema
from .bundle import Strict, parse_json
from .geometry import require
from .recipes import FOLDERS, Recipe, checked
from .recipes import Resources as Resources
from .storage import ACTIVE, Record, one, transaction


class Probe(Strict):
    behavior: Literal[
        "success",
        "fail",
        "incomplete",
        "wrong",
        "stale",
        "extra",
        "resistant",
        "checksum",
    ] = "success"
    delay_s: float = Field(default=0, ge=0, le=60)


class Align(Strict):
    method: Literal["global-fiducials"] = "global-fiducials"
    binning: int = Field(default=1, ge=1, le=1)


class Reconstruction(Strict):
    thickness_px: int = Field(default=64, ge=64, le=64)
    ctf: bool = False
    dose_weight: bool = False

    @model_validator(mode="after")
    def supported(self) -> Self:
        require(not self.ctf and not self.dose_weight, "unsupported corrections")
        return self


PARAMETERS: dict[str, type[Strict]] = {
    "probe": Probe,
    "align": Align,
    "imod": Reconstruction,
    "relion": Reconstruction,
}
INPUTS = {
    "probe": {"probe", "prepared", "alignment", "imod", "relion"},
    "align": {"prepared"},
    "imod": {"alignment"},
    "relion": {"alignment"},
}
PRIMARY = {
    "probe": "result.json",
    "alignment": "aligned.mrc",
    "imod": "volume.mrc",
    "relion": "volume.mrc",
    "tomogram": "volume.mrc",
    "measured-alignment": "aligned.mrc",
}


class Config(Strict):
    kind: Literal["probe", "align", "imod", "relion"]
    workspace: str = Field(default="main", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    input: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    parameters: dict[str, object] = Field(default_factory=dict)
    resources: Resources = Field(default_factory=Resources)

    @model_validator(mode="after")
    def supported(self) -> Self:
        if self.effective().get("behavior") == "checksum":
            require(self.input, "checksum probe needs a pinned input")
        return self

    def effective(self) -> Record:
        return PARAMETERS[self.kind].model_validate(self.parameters).model_dump()


def template(kind: str) -> Record:
    require(kind in PARAMETERS, "unknown job template")
    return Config.model_validate(
        {"kind": kind, "parameters": PARAMETERS[kind]().model_dump()}
    ).model_dump()


Definition = Config | Recipe


def read(path: Path) -> Definition:
    raw = parse_json(path.read_text(encoding="utf8"))
    if isinstance(raw, dict) and "format" in raw:
        return Recipe.model_validate(raw)
    return Config.model_validate(raw)


def check_pin(db: sqlite3.Connection, c: Config) -> None:
    if c.input is not None:
        kind = one(db, "SELECT kind FROM revisions WHERE id=?", c.input)[0]
        require(kind in INPUTS[c.kind], f"{c.kind} cannot consume {kind}")


def check_number(number: int) -> None:
    require(
        type(number) is int and 1 <= number < 2**63,
        "expected a positive job or attempt number",
    )


def get(db: sqlite3.Connection, job: int, *, visible: bool = True) -> Definition:
    check_number(job)
    row = one(db, "SELECT * FROM jobs WHERE id=?", job)
    require(not visible or not row["hidden"], "job is hidden")
    c: Definition
    if row["kind"] not in PARAMETERS:
        from .catalog import check_job

        check_job(db, job)
        c = Recipe.model_validate(parse_json(row["config"]))
    else:
        c = Config.model_validate_json(row["config"])
    require(
        row["input"] == c.input
        and row["kind"] == c.kind
        and row["workspace"] == c.workspace,
        "job configuration mismatch",
    )
    return c


def idle(db: sqlite3.Connection, job: int, ticket: str | None = None) -> None:
    if schema.managed(db):
        pending = db.execute(
            "SELECT ticket FROM local_queue WHERE job=? AND state='queued'", (job,)
        ).fetchone()
        require(
            (pending[0] if pending else None) == ticket,
            "job queue reservation mismatch or already queued",
        )
    else:
        require(ticket is None, "job requires a managed project")
    require(
        db.execute(
            f"SELECT 1 FROM attempts WHERE job=? AND {ACTIVE}", (job,)
        ).fetchone()
        is None,
        "attempt still active or uncertain, check status and reconcile",
    )


def _validated(config: Config) -> Config:
    # A frozen model can still contain a mutated dictionary. Validate
    # again from plain fields and persist only this private deep copy.
    require(isinstance(config, Config), "expected a job configuration")
    checked = Config.model_validate(config.model_dump(warnings=False))
    # Pydantic accepts some Python numeric values that JSON serializes
    # as strings. A job must reopen with the exact requested parameters.
    require(
        all(
            type(value) in (int, float, bool, str)
            for value in checked.parameters.values()
        ),
        "job parameters require JSON scalar values",
    )
    saved = Config.model_validate_json(checked.model_dump_json())
    require(saved == checked, "job configuration changed during serialization")
    return saved


def with_sources(c: Recipe, plan: Record) -> Recipe:
    """Retain all source paths even for a saved import with no attempts."""
    if c.kind != "import":
        return c
    return checked(
        c.model_copy(
            update={
                "parameters": {**c.parameters, "source_files": plan["product"]["files"]}
            }
        )
    )


def register_recipe(
    root: Path,
    db: sqlite3.Connection,
    c: Recipe,
    *,
    output: str | None = None,
    defer_folder: bool = False,
) -> Record:
    """Freeze a checked definition in the caller's transaction, optionally in a group."""
    from . import folders

    if c.kind == "sta":
        from . import metadata

        metadata.activate(root, db)
        schema.enable_sta(db)
    job = db.execute(
        "INSERT INTO jobs(kind,workspace,config,input) VALUES(?,?,?,?)",
        (c.kind, c.workspace, c.model_dump_json(), c.input),
    ).lastrowid
    assert job is not None
    db.executemany(
        "INSERT INTO job_roles VALUES(?,?,?)",
        [(job, role, rid) for role, rid in c.pins.items()],
    )
    if defer_folder:
        # A group reserves all names atomically. The runner materializes
        # each browsing view only when the corresponding task is launched.
        folder = folders.destination(root, db, FOLDERS[c.kind], job, output)
        db.execute("INSERT INTO job_folders VALUES(?,?)", (job, folder))
    else:
        folder = folders.register(root, db, job, FOLDERS[c.kind], output)
    return {"job": job, "folder": folder, "config": c.model_dump()}


def create(
    root: Path, config: Definition, *, output: str | None = None, browse: bool = False
) -> Record:
    from . import folders

    root = root.resolve(strict=True)
    if isinstance(config, Recipe):
        from . import catalog, workflow

        c = checked(config)
        plan = workflow.plan(root.resolve(), c)
        if c.kind == "intake":
            from .capacity import ImportBudget

            budget = ImportBudget(**plan["import_budget"])
            budget.check(root, budget.asset_bytes)
        c = with_sources(c, plan)
        with transaction(root) as db:
            require(
                catalog.inherit(root, db, c) == plan["inherited"],
                "inputs changed during inspection",
            )
            return register_recipe(root, db, c, output=output)
    require(browse or output is None, "unexpected P1 output")
    config = _validated(config)
    with transaction(root) as db:
        check_pin(db, config)
        job = db.execute(
            "INSERT INTO jobs(kind,workspace,config,input) VALUES(?,?,?,?)",
            (config.kind, config.workspace, config.model_dump_json(), config.input),
        ).lastrowid
        if browse:
            assert job is not None
            require(
                config.kind in ("align", "imod", "relion") and config.input,
                "expected connected P1 alignment or reconstruction",
            )
            operation = (
                "AlignTiltSeries" if config.kind == "align" else "ReconstructTomograms"
            )
            folder = folders.register(root, db, job, operation, output)
            return {"job": job, "folder": folder, "config": config.model_dump()}
        return {"job": job, "config": config.model_dump()}


def change(root: Path, job: int, config: Definition | str) -> Record:
    with transaction(root) as db:
        old = get(db, job)
        if not isinstance(old, Config) or isinstance(config, Recipe):
            raise ValueError("use a new scientific job to change the inputs")
        idle(db, job)
        c = (
            Config.model_validate({**old.model_dump(), "input": config})
            if isinstance(config, str)
            else _validated(config)
        )
        require(c.kind == old.kind, "cannot change job type")
        if schema.scheduled(db):
            pin = db.execute(
                """SELECT p.revision FROM subset_consumers c
                JOIN subset_pins p ON c.subset=p.subset AND p.series=c.series WHERE c.job=?""",
                (job,),
            ).fetchone()
            require(
                not pin or c.input == pin[0],
                "snapshot consumer has a pinned input, create a new job",
            )
        check_pin(db, c)
        db.execute(
            "UPDATE jobs SET workspace=?,config=?,input=? WHERE id=?",
            (c.workspace, c.model_dump_json(), c.input, job),
        )
        return {"job": job, "config": c.model_dump()}


def clone(root: Path, job: int, *, output: str | None = None) -> Record:
    with transaction(root) as db:
        c = get(db, job, visible=False)
        browse = bool(
            db.execute("SELECT 1 FROM job_folders WHERE job=?", (job,)).fetchone()
        )
    return create(root, c, output=output, browse=browse)


def remove(root: Path, job: int) -> Record:
    with transaction(root) as db:
        get(db, job)
        idle(db, job)
        db.execute("UPDATE jobs SET hidden=1 WHERE id=?", (job,))
    return {"hidden": job}


def queued(db: sqlite3.Connection) -> dict[int, Record]:
    if not schema.managed(db):
        return {}
    return {
        row["job"]: dict(row)
        for row in db.execute(
            "SELECT ticket,job,memory_mib,submitted FROM local_queue WHERE state='queued'"
        )
    }


def current(db: sqlite3.Connection, row: sqlite3.Row) -> Record:
    data = dict(row)
    if not schema.scheduled(db):
        return data
    if row["number"] and row["number"] <= schema.boundary(db, row["id"]):
        data.update(state="building", number=None, revision=None)
    elif row["state"] == "running":
        task = db.execute(
            """SELECT s.batch,k.attempt,o.phase FROM tasks t
            JOIN submissions s ON s.token=t.token JOIN attempts a ON t.attempt=a.id
            LEFT JOIN cancellation_requests k ON k.attempt=t.attempt
            LEFT JOIN observations o ON o.rowid=(SELECT MAX(rowid) FROM observations WHERE attempt=t.attempt)
            WHERE t.job=? AND a.number=?""",
            (row["id"], row["number"]),
        ).fetchone()
        if task:
            data.update(
                batch=task["batch"],
                state="cancelling" if task["attempt"] else task["phase"] or "waiting",
            )
    return data


def status(root: Path, job: int | None = None) -> Record | list[Record]:
    with transaction(root, reading=True) as db:
        pending = queued(db)
        if job is None:
            return [
                {
                    **current(db, row),
                    **(
                        {"state": "queued", "queued": pending[row["id"]]}
                        if row["id"] in pending
                        else {}
                    ),
                }
                for row in db.execute("""SELECT j.id,j.kind,j.workspace,j.input,
            COALESCE(a.state,'new') AS state,a.number,r.id AS revision
            FROM jobs j LEFT JOIN attempts a ON a.job=j.id AND a.number=(SELECT MAX(number) FROM attempts WHERE job=j.id)
            LEFT JOIN revisions r ON r.attempt=a.id WHERE j.hidden=0 ORDER BY j.id""")
            ]
        c = get(db, job, visible=False)
        cutoff = schema.boundary(db, job)
        rows = db.execute(
            """SELECT a.*,r.id AS revision FROM attempts a LEFT JOIN revisions r ON r.attempt=a.id WHERE job=? ORDER BY number""",
            (job,),
        )
        return {
            "job": job,
            **({"queued": pending[job]} if job in pending else {}),
            "hidden": bool(one(db, "SELECT hidden FROM jobs WHERE id=?", job)[0]),
            "config": c.model_dump(),
            "effective": c.effective(),
            **(
                {
                    "retired_through": cutoff,
                    "history": [
                        {**dict(r), "snapshot": json.loads(r["snapshot"])}
                        for r in db.execute(
                            """SELECT a.*,r.id AS revision FROM attempts a LEFT JOIN revisions r
               ON r.attempt=a.id WHERE job=? AND a.number<=? ORDER BY number""",
                            (job, cutoff),
                        )
                    ],
                }
                if cutoff
                else {}
            ),
            "attempts": [
                {**dict(r), "snapshot": json.loads(r["snapshot"])}
                for r in rows
                if r["number"] > cutoff
            ],
        }


def cancel(root: Path, job: int) -> Record:
    check_number(job)
    with transaction(root) as db:
        if schema.managed(db):
            ticket = db.execute(
                "UPDATE local_queue SET state='cancelled',detail='cancelled before launch' WHERE job=? AND state='queued' RETURNING ticket",
                (job,),
            ).fetchone()
            if ticket:
                from .dispatch import queue_closed

                queue_closed(db, job, "cancelled", "cancelled before launch")
                return {"cancelled": ticket[0]}
        row = one(
            db,
            """SELECT id,snapshot,state,detail,ended FROM attempts
            WHERE job=? AND number>? ORDER BY number DESC LIMIT 1""",
            job,
            schema.boundary(db, job),
        )
        if row["ended"] is not None:
            return {
                "already_terminal": row["id"],
                "state": row["state"],
                "detail": "already completed"
                if row["state"] == "succeeded"
                else row["detail"],
            }
        scheduled = schema.scheduled_attempt(db, row[0])
        if scheduled:
            from .batches import request_cancel

            request_cancel(db, row[0], time.time_ns())
        else:
            db.execute("UPDATE attempts SET state='cancelling' WHERE id=?", (row[0],))
    if scheduled:
        from .batches import signal_stops

        return {
            "cancelling": row[0],
            "lane": "slurm",
            "stop_marker_pending": row[0] in signal_stops(root.resolve()),
            "acknowledged_ns": time.time_ns(),
        }
    if json.loads(row["snapshot"]).get("guarded"):
        try:
            process_guard.request_stop(root.resolve() / "runs" / row["id"])
        except (OSError, ValueError) as exc:
            return {"cancelling": row[0], "unconfirmed": str(exc)}
    return {"cancelling": row[0]}


def logs(root: Path, job: int, number: int | None = None) -> Record:
    from .runner import read_log

    check_number(job)
    if number is not None:
        check_number(number)
    with transaction(root, reading=True) as db:
        row = one(
            db,
            """SELECT a.id,a.number,l.content FROM attempts a LEFT JOIN logs l ON l.attempt=a.id
            WHERE job=? AND ((? IS NULL AND a.number>?) OR a.number=?) ORDER BY number DESC LIMIT 1""",
            job,
            number,
            schema.boundary(db, job),
            number,
        )
        return {
            "job": job,
            "number": row["number"],
            "log": row["content"]
            if row["content"] is not None
            else read_log(root, row["id"]),
        }
