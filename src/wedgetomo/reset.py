"""A logical generation boundary. Revision cleanup is a separate, explicit operation."""

import sqlite3
import time
from pathlib import Path

from . import jobs, schema
from .geometry import require
from .storage import ACTIVE, Record, encode, one, transaction


def _affected(db: sqlite3.Connection, job: int, after: int) -> list[Record]:
    results = []
    for row in db.execute(
        """SELECT r.id,a.number,a.id AS attempt,r.kind FROM attempts a
        JOIN revisions r ON r.attempt=a.id WHERE a.job=? AND a.number>? ORDER BY a.number""",
        (job, after),
    ):
        revision = row["id"]
        consumers = [
            dict(r)
            for r in db.execute(
                """SELECT id,hidden FROM jobs WHERE id IN (
            SELECT id FROM jobs WHERE input=? UNION SELECT job FROM attempts WHERE input=?
            UNION SELECT job FROM job_roles WHERE revision=?
            UNION SELECT a.job FROM attempt_roles ar JOIN attempts a ON ar.attempt=a.id WHERE ar.revision=?
            ) ORDER BY id""",
                (revision,) * 4,
            )
        ]
        descendants = [
            x[0]
            for x in db.execute(
                """WITH RECURSIVE lineage(id) AS (
            SELECT child FROM dependencies WHERE revision=? UNION SELECT child FROM dependencies
            JOIN lineage ON revision=lineage.id) SELECT id FROM lineage ORDER BY id""",
                (revision,),
            )
        ]
        snapshots = (
            [
                x[0]
                for x in db.execute(
                    "SELECT subset FROM subset_pins WHERE revision=?", (revision,)
                )
            ]
            if schema.scheduled(db)
            else []
        )
        files = [
            dict(x)
            for x in db.execute(
                "SELECT role,size,sha256,retention FROM artifacts WHERE revision=? ORDER BY role",
                (revision,),
            )
        ]
        results.append(
            {
                **dict(row),
                "consumers": consumers,
                "descendants": descendants,
                "snapshots": snapshots,
                "retained_files": files,
            }
        )
    return results


def reset(root: Path, job: int, *, apply: bool = False) -> Record:
    require(type(apply) is bool, "apply must be boolean")
    with transaction(root, reading=not apply) as db:
        config = jobs.get(db, job)
        require(
            isinstance(config, jobs.Config),
            "role-based scientific workflows are immutable, use a new job",
        )
        jobs.idle(db, job)
        previous = schema.boundary(db, job)
        last = one(db, "SELECT COALESCE(MAX(number),0) FROM attempts WHERE job=?", job)[
            0
        ]
        require(
            last > previous, "job is already building, no current attempts to reset"
        )
        affected = _affected(db, job, previous)
        report = {
            "job": job,
            "through_attempt": last,
            "attempts_to_retire": last - previous,
            "outputs": affected,
            "retained": "immutable attempts, logs, revisions, inputs and pinned consumers",
            "files_deleted": 0,
            "after": "building",
            "config": config.model_dump(),
            "applied": apply,
        }
        if apply:
            if not schema.managed(db):
                require(
                    not db.execute(f"SELECT 1 FROM attempts WHERE {ACTIVE}").fetchone(),
                    "quiesce standalone jobs before enrolling project",
                )
                schema.enroll(db)
            schema.enable_batches(db)
            db.execute(
                "INSERT INTO job_resets VALUES(?,?,?,?)",
                (job, last, time.time_ns(), encode({"config": config.model_dump()})),
            )
        return report
