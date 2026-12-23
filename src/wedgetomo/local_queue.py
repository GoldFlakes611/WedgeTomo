"""Project-owned tickets and CPU admission for a private local coordinator."""

import contextlib
import sqlite3
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

from pydantic import Field

from . import authority, folders, jobs, process_guard, runner, schema
from .bundle import Strict, parse_json
from .catalog import check_history
from .geometry import require
from .storage import ACTIVE, Record, encode, integrity, one, transaction, uid


class Limits(Strict):
    max_tasks: int = Field(default=1, gt=0)
    cpus: int = Field(default=1, gt=0)
    memory_mib: int = Field(default=1024, gt=0, lt=2**63)

    @property
    def slots(self) -> int:
        # Current operations are all single-threaded. Never oversubscribe a lane.
        return min(self.cpus, self.max_tasks)


@contextlib.contextmanager
def own(root: Path) -> Iterator[str]:
    """Serialize the transition with every legacy writer and keep the directory lease."""
    with contextlib.ExitStack() as stack:
        with transaction(root) as db:
            stack.enter_context(authority.lease(root))
            # Do not displace a standalone runner between its short transactions.
            for row in db.execute(f"SELECT id FROM attempts WHERE {ACTIVE}"):
                require(
                    schema.scheduled_attempt(db, row[0])
                    or schema.managed(db)
                    and db.execute(
                        "SELECT 1 FROM local_queue WHERE ticket=? AND state='started'",
                        (row[0],),
                    ).fetchone(),
                    "standalone attempt still active, reconcile first",
                )
            check_history(db)
            schema.enroll(db)
            schema.check_queue(db)
            integrity(db)
            identity = str(one(db, "SELECT id FROM project")[0])
        yield identity


def enqueue(root: Path, numbers: list[int], memory_mib: int, retry: bool) -> list[str]:
    """Freeze an entire submission or none of it. The ticket is the future attempt ID."""
    require(
        numbers and len(set(numbers)) == len(numbers), "expected distinct job numbers"
    )
    require(
        type(memory_mib) is int and 0 < memory_mib < 2**63 and type(retry) is bool,
        "invalid queue settings",
    )
    tickets = []
    with transaction(root) as db:
        for job in numbers:
            config = jobs.get(db, job)
            jobs.idle(db, job)
            if config.kind == "process":
                from .dispatch import admit

                number = one(
                    db,
                    "SELECT coalesce(max(number),0)+1 FROM attempts WHERE job=?",
                    job,
                )[0]
                admit(db, job, number, retry)
            if retry:
                last = one(
                    db,
                    "SELECT state FROM attempts WHERE job=? AND number>? ORDER BY number DESC LIMIT 1",
                    job,
                    schema.boundary(db, job),
                )
                require(
                    last[0] in ("failed", "interrupted", "cancelled"),
                    "retry requires an unsuccessful attempt",
                )
            ticket = uid()
            db.execute(
                "INSERT INTO local_queue(ticket,job,config,memory_mib,retry) VALUES(?,?,?,?,?)",
                (ticket, job, config.model_dump_json(), memory_mib, retry),
            )
            tickets.append(ticket)
    return tickets


def entries(root: Path, *, pending: bool = False) -> list[Record]:
    where = (
        "WHERE q.state='queued' OR a.state IN ('running','cancelling') OR (a.id IS NOT NULL AND p.ticket IS NULL)"
        if pending
        else ""
    )
    with transaction(root, reading=True) as db:
        results: list[Record] = []
        for row in db.execute(f"""
            SELECT q.ticket,q.job,q.memory_mib,q.submitted,q.retry,
                   COALESCE(a.state,q.state) AS state,COALESCE(a.detail,q.detail) AS detail,
                   a.number,a.started,a.ended,r.id AS revision,p.fields
            FROM local_queue q LEFT JOIN attempts a ON q.ticket=a.id AND q.job=a.job
            LEFT JOIN revisions r ON r.attempt=a.id
            LEFT JOIN local_reports p ON p.ticket=q.ticket {where} ORDER BY q.rowid"""):
            item = dict(row)
            fields = item.pop("fields")
            if fields is not None:
                extra = parse_json(fields)
                require(
                    isinstance(extra, dict) and extra.keys() <= REPORT_FIELDS,
                    "invalid local report",
                )
                item.update(extra)
            elif item["ended"] is not None:
                item["report_pending"] = True
            if not pending and not item["ended"] and item["number"] is not None:
                try:
                    item["processes"] = process_guard.records(
                        runner.directory(root, item["ticket"])
                    )
                except (ValueError, OSError) as exc:
                    item["process_warning"] = str(exc)
            results.append(item)
        return results


REPORT_FIELDS = {
    "folder",
    "folder_warning",
    "eligibility",
    "processes",
    "process_warning",
}


def save_report(root: Path, ticket: str, outcome: Record | None) -> None:
    """A committed revision survives a failed or interrupted browsing export."""
    with transaction(root) as db:
        if outcome is None:
            row = one(
                db,
                """SELECT f.path,r.metadata FROM attempts a
                LEFT JOIN job_folders f ON f.job=a.job LEFT JOIN revisions r ON r.attempt=a.id
                WHERE a.id=? AND a.ended IS NOT NULL""",
                ticket,
            )
            outcome = {}
            if row["path"]:
                outcome.update(
                    folder=row["path"],
                    folder_warning="Export not confirmed after interruption. Inspect the saved attempt.",
                )
            if row["metadata"]:
                metadata = parse_json(row["metadata"])
                if "eligibility" in metadata:
                    outcome["eligibility"] = metadata["eligibility"]
        fields = {key: value for key, value in outcome.items() if key in REPORT_FIELDS}
        try:
            work = runner.directory(root, ticket)
            if work.with_suffix(".processes").exists():
                fields["processes"] = process_guard.verify(work)
        except (ValueError, OSError) as exc:
            fields["process_warning"] = str(exc)
        db.execute("INSERT INTO local_reports VALUES(?,?)", (ticket, encode(fields)))


def execute(root: Path, item: Record) -> None:
    try:
        outcome = runner._run(
            root, item["job"], retry=bool(item["retry"]), ticket=item["ticket"]
        )
        save_report(root, item["ticket"], folders.project_attempt(root, outcome))
    except Exception as exc:
        # Only a failure *before* the attempt transaction can reject a ticket.
        # After that boundary the immutable attempt and its lease are authoritative.
        with transaction(root) as db:
            from .dispatch import queue_closed

            rejected = db.execute(
                "UPDATE local_queue SET state='rejected',detail=? WHERE ticket=? AND state='queued' RETURNING job,detail",
                (str(exc) or type(exc).__name__, item["ticket"]),
            ).fetchone()
            if rejected:
                queue_closed(db, rejected["job"], "blocked", rejected["detail"])


class Coordinator:
    def __init__(
        self, root: Path, limits: Limits, pool: ThreadPoolExecutor, paused: bool
    ):
        self.root = root
        self.limits = limits
        self.pool = pool
        with transaction(root) as db:
            self.paused = bool(
                one(db, "SELECT paused FROM local_dispatch WHERE id=1")[0]
            )
        if paused:
            self.pause(True)
        self.stopping = False
        self.detach = False
        self.work: dict[str, tuple[Future[None], int]] = {}
        self.unresolved: dict[str, str] = {}

    def pause(self, paused: bool) -> None:
        with transaction(self.root) as db:
            db.execute("UPDATE local_dispatch SET paused=? WHERE id=1", (paused,))
        self.paused = paused

    def submit(self, numbers: list[int], memory_mib: int, retry: bool) -> list[str]:
        require(not self.stopping, "master is stopping")
        require(memory_mib <= self.limits.memory_mib, "task exceeds memory budget")
        return enqueue(self.root, numbers, memory_mib, retry)

    def tick(self) -> None:
        for ticket, (future, _) in list(self.work.items()):
            if future.done():
                future.result()
                del self.work[ticket]
        waiting = []
        self.unresolved.clear()
        for item in entries(self.root, pending=True):
            ticket = item["ticket"]
            if ticket in self.work:
                continue
            if item["state"] == "queued":
                waiting.append(item)
                continue
            if item.get("report_pending"):
                save_report(self.root, ticket, None)
                continue
            # A former master may have died while a native child held the lease.
            try:
                result = runner.reconcile(self.root, item["job"])
                save_report(self.root, ticket, result)
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.unresolved[ticket] = str(exc)
        if self.paused or self.stopping or self.unresolved:
            return
        available = self.limits.memory_mib - sum(
            memory for _, memory in self.work.values()
        )
        for item in waiting:
            if len(self.work) >= self.limits.slots:
                break
            memory = item["memory_mib"]
            if memory > available:
                continue
            future = self.pool.submit(copy_context().run, execute, self.root, item)
            self.work[item["ticket"]] = (future, memory)
            available -= memory
