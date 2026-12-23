"""Plan the impact before removing a primary result. Revisions are permanent."""

import json
import os
import shutil
import sqlite3
from pathlib import Path

from . import schema
from .geometry import require
from .jobs import PRIMARY, idle
from .storage import (
    ACTIVE,
    Record,
    availability,
    digest,
    location,
    one,
    regular,
    same_location,
    sync_dir,
    transaction,
    within,
)


def _source_users(
    db: sqlite3.Connection, root: Path, attempt: str, path: Path
) -> tuple[list[int], list[str]]:
    """Protect both a managed primary and any export accepted later as an original."""
    paths = [path]
    folder = db.execute(
        """SELECT f.path,a.number FROM attempts a JOIN job_folders f ON a.job=f.job
                         WHERE a.id=?""",
        (attempt,),
    ).fetchone()
    if folder:
        paths.append(
            root
            / folder["path"]
            / f"attempt-{folder['number']:03}"
            / "outputs"
            / path.name
        )

    def used(value: str) -> bool:
        source = Path(value)
        return any(same_location(source, candidate) for candidate in paths)

    tracked = sorted(
        {
            r[0]
            for r in db.execute("SELECT revision,path FROM external_refs")
            if used(r[1])
        }
    )
    users = set()
    for job, config in db.execute(
        "SELECT id,config FROM jobs WHERE kind IN ('import','intake')"
    ):
        parameters = json.loads(config)["parameters"]
        if parameters.get("source_files"):
            if any(used(file) for file in parameters["source_files"].values()):
                users.add(job)
            continue
        # Pre-release definitions did not include a complete path inventory.
        if any(
            used(parameters[key]) for key in ("source", "gain") if parameters.get(key)
        ):
            users.add(job)
            continue
        if parameters.get("movies") and any(
            used(str(Path(parameters["movies"]) / name))
            for name in parameters.get("dependencies", {})
            if name.lower().endswith((".tif", ".tiff"))
        ):
            users.add(job)
        # A saved definition can depend on a measured asset before the first attempt.
        if parameters.get("assets"):
            from .measured import read_series

            source = Path(parameters["source"])
            if regular(source) and digest(source) == parameters["sha256"]:
                series = read_series(source, parameters["sha256"])
                if any(
                    used(str(Path(parameters["assets"]) / asset.path))
                    for asset in series.assets()
                ):
                    users.add(job)
            elif any(
                candidate.is_relative_to(parameters["assets"]) for candidate in paths
            ):
                # No readable manifest and no frozen list to disprove a dependency.
                users.add(job)
    for job, plan in db.execute(
        """SELECT j.id,a.snapshot FROM attempts a JOIN jobs j ON a.job=j.id WHERE j.kind='import'"""
    ):
        if any(used(value) for value in json.loads(plan)["product"]["files"].values()):
            users.add(job)
    return sorted(users), tracked


def clear(
    root: Path, revision: str, *, apply: bool = False, archive: Path | None = None
) -> Record:
    require(type(apply) is bool, "apply must be boolean")
    root = root.resolve()
    with transaction(root, reading=not apply) as db:
        rev = one(db, "SELECT kind,attempt FROM revisions WHERE id=?", revision)
        require(
            rev["attempt"] and rev["kind"] in PRIMARY, "cannot clear original inputs"
        )
        job, operation = one(
            db,
            "SELECT j.id,j.kind FROM attempts a JOIN jobs j ON j.id=a.job WHERE a.id=?",
            rev["attempt"],
        )
        require(operation != "import", "cannot clear original inputs")
        role = PRIMARY[rev["kind"]]
        item = one(
            db, "SELECT * FROM artifacts WHERE revision=? AND role=?", revision, role
        )
        consumers = [
            r[0]
            for r in db.execute(
                """SELECT id FROM jobs WHERE input=?
            UNION SELECT job FROM attempts WHERE input=?
            UNION SELECT job FROM job_roles WHERE revision=?
            UNION SELECT a.job FROM attempts a JOIN attempt_roles p ON p.attempt=a.id
            WHERE p.revision=? ORDER BY 1""",
                (revision, revision, revision, revision),
            )
        ]
        descendants = [
            r[0]
            for r in db.execute(
                """WITH RECURSIVE deps(id) AS (
            SELECT child FROM dependencies WHERE revision=? UNION SELECT r.child FROM dependencies r JOIN deps ON r.revision=deps.id
        ) SELECT id FROM deps ORDER BY id""",
                (revision,),
            )
        ]
        snapshots = (
            [
                r[0]
                for r in db.execute(
                    "SELECT subset FROM subset_pins WHERE revision=?", (revision,)
                )
            ]
            if schema.scheduled(db)
            else []
        )
        current = availability(root, item)
        source_jobs, tracked = _source_users(
            db, root, rev["attempt"], location(root, item)
        )
        report = {
            "revision": revision,
            "role": role,
            "status": current,
            "consumers": consumers,
            "source_jobs": source_jobs,
            **({"snapshots": snapshots} if snapshots else {}),
            "tracked_by": tracked,
            "descendants": descendants,
            "bytes": item["size"],
            "applied": False,
            "warning": "Rerunning consumers needs regeneration and explicit reconnection. Existing revisions remain pinned.",
        }
        if not apply:
            return report
        schema.require_empty_queue(db)
        # A detached master releases the lease while scheduled work can
        # continue. Even a historical result belongs to the active job.
        idle(db, job)
        require(not snapshots, "retained for pinned snapshot")
        require(not source_jobs and not tracked, "retained as an import source")
        require(
            rev["kind"] not in ("tomogram", "measured-alignment") or not consumers,
            "retained for pinned consumers",
        )
        require(current == "available", f"refuse to clear {current} file")
        require(
            not db.execute(
                f"""WITH RECURSIVE deps(id) AS (
                VALUES(?) UNION SELECT child FROM dependencies d JOIN deps ON d.revision=deps.id
                ) SELECT 1 FROM attempts a WHERE {ACTIVE} AND
                (a.input IN deps OR EXISTS (SELECT 1 FROM attempt_roles p
                WHERE p.attempt=a.id AND p.revision IN deps))""",
                (revision,),
            ).fetchone(),
            "active consumer",
        )
        path = location(root, item)
        state = "removed"
        if archive is not None:
            require(
                not within(archive, root),
                "archive must be outside project",
            )
            with archive.open("xb") as out, path.open("rb") as inp:
                shutil.copyfileobj(inp, out)
                out.flush()
                os.fsync(out.fileno())
            sync_dir(archive.parent)
            require(digest(archive) == item["sha256"], "archive verification failed")
            db.execute(
                "INSERT INTO external_refs VALUES(?,?,?)",
                (revision, str(archive.resolve()), item["sha256"]),
            )
            state = "archived"
        db.execute(
            "UPDATE artifacts SET retention=? WHERE revision=? AND role=?",
            (state, revision, role),
        )
        # The tombstone must be durable before unlink. Retain the coordinator lock.
        db.commit()
        require(
            regular(path) and digest(path) == item["sha256"],
            "file changed, retained on disk",
        )
        path.unlink()
        sync_dir(path.parent)
        from .folders import discard_copy

        warning = discard_copy(root, db, revision, role, item["sha256"])
        if warning:
            report["folder_warning"] = warning
        return {**report, "applied": True, "status": state}
