"""Preview and release selected, unreferenced STA intermediates.

The coordinator owns the project lock across the retention commit and unlink.
A retained file is never unlinked before a durable tombstone. A subsequent
preview can finish an interrupted removal after repeating the same checks.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from . import retention, schema, snapshot, sta_files, sta_io, storage
from .geometry import require
from .storage import Record


def _busy(db: sqlite3.Connection, revision: str) -> list[str]:
    reasons = []
    # A job may be reading an earlier branch for extraction reuse, outside
    # its direct recipe pins. Attempts stay active through worker retirement.
    if db.execute(f"SELECT 1 FROM attempts WHERE {storage.ACTIVE} LIMIT 1").fetchone():
        reasons.append("active work, wait for worker release or reconcile")
    if (
        schema.managed(db)
        and db.execute(
            "SELECT 1 FROM local_queue WHERE state='queued' LIMIT 1"
        ).fetchone()
    ):
        reasons.append("queued work, finish or cancel first")
    if (
        schema.scheduled(db)
        and db.execute(
            "SELECT 1 FROM subset_pins WHERE revision=?", (revision,)
        ).fetchone()
    ):
        reasons.append("pinned snapshot")
    return reasons


def _plan(
    root: Path, db: sqlite3.Connection, revision: str, names: list[str] | None
) -> Record:
    require(schema.has_sta(db), "project has no STA intermediates")
    attempt = storage.one(db, "SELECT attempt FROM revisions WHERE id=?", revision)[0]
    busy = _busy(db, revision)
    items: list[Record] = []
    selected = sorted(names or [])
    for link in db.execute(
        """SELECT l.name,l.kind,l.role,a.* FROM sta_links l JOIN artifacts a
           ON a.revision=l.owner AND a.role=l.role
           WHERE l.consumer=? AND l.owner=l.consumer AND l.external=0
             AND l.kind='intermediate' ORDER BY l.name""",
        (revision,),
    ):
        name, role = link["name"], link["role"]
        ref = sta_files.File(
            revision=revision,
            role=role,
            kind=link["kind"],
            sha256=link["sha256"],
            size=link["size"],
        )
        if not ref.removable(name) or (selected and name not in selected):
            continue
        path = storage.location(root, link)
        stamp = storage.version(path)
        status = link["retention"]
        if status == "removed" and not path.exists() and not path.is_symlink():
            continue
        blocked = busy.copy()
        if not stamp or stamp.size != ref.size or status not in ("retained", "removed"):
            blocked.append("missing or changed, check the registered file")
        consumers = [
            r[0]
            for r in db.execute(
                """SELECT DISTINCT consumer FROM sta_links
               WHERE owner=? AND role=? AND consumer!=owner ORDER BY consumer""",
                (revision, role),
            )
        ]
        if consumers:
            blocked.append("shared by another revision")
        jobs, tracked = retention._source_users(db, root, attempt, path)
        if jobs or tracked:
            blocked.append("registered as an original input")
        items.append(
            dict(
                name=name,
                role=role,
                path=link["path"],
                sha256=ref.sha256,
                bytes=ref.size,
                version=list(stamp) if stamp else None,
                retry=status == "removed",
                consumers=consumers,
                source_jobs=jobs,
                tracked_by=tracked,
                blocked=blocked,
            )
        )
    require(
        not selected or selected == [i["name"] for i in items],
        "choose distinct intermediate files in the current preview",
    )
    plan: Record = dict(
        format="wedge.sta-cleanup/1",
        project=storage.one(db, "SELECT id FROM project")[0],
        revision=revision,
        files=items,
        selected=selected,
        applied=False,
        estimated_bytes=sum(i["bytes"] for i in items if not i["blocked"]),
    )
    if selected and not any(i["blocked"] for i in items):
        plan["confirmation"] = snapshot.fingerprint(storage.encode(plan))
    return plan


def cleanup(
    root: Path,
    revision: str,
    *,
    names: list[str] | None = None,
    confirm: str | None = None,
) -> Record:
    """List optional files, preview an explicit selection, or confirm that preview."""
    root = root.resolve(strict=True)
    with storage.transaction(root, reading=True) as db:
        plan = _plan(root, db, revision, names)
    if confirm is None:
        return plan
    require(
        confirm and plan.get("confirmation") == confirm,
        "blocked or stale cleanup selection, preview the named files again",
    )
    # Checking a large stack must not hold the status/cancellation lock.
    for item in plan["files"]:
        path = root / item["path"]
        require(
            sta_io.verify(path) == item["sha256"],
            f"{item['name']} changed, retaining file",
        )
    with storage.transaction(root) as db:
        require(
            _plan(root, db, revision, names) == plan,
            "cleanup preview changed during verification",
        )
        for item in plan["files"]:
            db.execute(
                "UPDATE artifacts SET retention='removed' WHERE revision=? AND role=?",
                (revision, item["role"]),
            )
        db.commit()
        failures = []
        removed = 0
        for item in plan["files"]:
            path = root / item["path"]
            try:
                require(
                    storage.version(path) == tuple(item["version"]),
                    "changed during removal, preserving file",
                )
                path.unlink()
                storage.sync_dir(path.parent)
                removed += item["bytes"]
            except (OSError, ValueError) as exc:
                failures.append(
                    dict(
                        file=item["name"],
                        path=str(path),
                        bytes=item["bytes"],
                        reason=str(exc),
                    )
                )
        return {
            **plan,
            "applied": not failures,
            "removed_bytes": removed,
            "unresolved": failures,
        }
