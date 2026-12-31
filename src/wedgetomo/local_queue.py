"""Project-owned tickets and resource admission for a private local coordinator."""

import contextlib
import sqlite3
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

from pydantic import Field

from . import authority, folders, jobs, process_guard, runner, schema
from .bundle import Strict, parse_json
from .catalog import check_history
from .geometry import require
from .gpu_lease import Busy, RecoveryPending
from .storage import ACTIVE, Record, encode, integrity, one, transaction, uid


class Limits(Strict):
    max_tasks: int = Field(default=1, gt=0)
    cpus: int = Field(default=1, gt=0)
    gpus: int = Field(default=0, ge=0, le=1)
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


def _demand(config: Record) -> Record:
    if config["kind"] == "sta":
        # Persist the request, never the submitting host's visible ordinals.
        # An automatic layout needs at least one slot. Recheck the resolved
        # worker allocation before claiming devices.
        devices = config["parameters"]["settings"].get("devices")
        if devices is None:
            return {}
        from . import sta_devices

        request = sta_devices.Request.model_validate_json(encode(devices))
        names = {str(name) for group in request.layout for name in group}
        return {"gpus": max(1, len(names)), "vram_mib": request.vram_mib}
    if config["kind"] != "process":
        return {}
    from . import profiles

    profile = profiles.get(config["parameters"]["profile"])
    if profile.hardware != profiles.GPU:
        return {"memory_mib": profile.memory_mib}
    return {
        "gpu_profile": profile.key,
        "gpus": 1,
        "vram_mib": profile.vram_mib,
        "memory_mib": profile.memory_mib,
    }


def enqueue(
    root: Path,
    numbers: list[int],
    memory_mib: int,
    retry: bool,
    *,
    limits: Limits | None = None,
) -> list[str]:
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
            demand = _demand(config.model_dump())
            requested = max(memory_mib, demand.get("memory_mib", 0))
            if limits is not None:
                require(
                    demand.get("gpus", 0) <= 1,
                    "local master supports one GPU, run multi-GPU STA jobs directly",
                )
                require(
                    demand.get("gpus", 0) <= limits.gpus,
                    "start the local master with --gpus 1 for physical GPU work",
                )
                require(requested <= limits.memory_mib, "task exceeds memory budget")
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
                (ticket, job, config.model_dump_json(), requested, retry),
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
            SELECT q.ticket,q.job,q.memory_mib,q.submitted,q.retry,q.config,
                   COALESCE(a.state,q.state) AS state,COALESCE(a.detail,q.detail) AS detail,
                   a.number,a.started,a.ended,r.id AS revision,p.fields
            FROM local_queue q LEFT JOIN attempts a ON q.ticket=a.id AND q.job=a.job
            LEFT JOIN revisions r ON r.attempt=a.id
            LEFT JOIN local_reports p ON p.ticket=q.ticket {where} ORDER BY q.rowid"""):
            item = dict(row)
            config = item.pop("config")
            if item["state"] in ("queued", "running", "cancelling"):
                demand = _demand(parse_json(config))
                item["memory_mib"] = max(
                    item["memory_mib"], demand.pop("memory_mib", 0)
                )
                item.update(demand)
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
    "gpu",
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
        revision = db.execute(
            "SELECT metadata FROM revisions WHERE attempt=?", (ticket,)
        ).fetchone()
        if revision:
            summary = (
                parse_json(revision["metadata"]).get("measurements", {}).get("gpu")
            )
            if summary is not None:
                fields["gpu"] = summary
        try:
            work = runner.directory(root, ticket)
            if work.with_suffix(".processes").exists():
                fields["processes"] = process_guard.verify(work)
        except (ValueError, OSError) as exc:
            fields["process_warning"] = str(exc)
        db.execute("INSERT INTO local_reports VALUES(?,?)", (ticket, encode(fields)))


def execute(root: Path, item: Record) -> str | None:
    try:
        outcome = runner._run(
            root, item["job"], retry=bool(item["retry"]), ticket=item["ticket"]
        )
        save_report(root, item["ticket"], folders.project_attempt(root, outcome))
    except Busy as exc:
        # A temporary conflict occurs before creation of a running attempt.
        return str(exc)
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
    return None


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
        self.work: dict[str, tuple[Future[str | None], int, int]] = {}
        self.deferred: dict[str, tuple[float, str]] = {}
        self.unresolved: dict[str, str] = {}
        self.pending_gpu: set[str] = set()

    @property
    def processes_uncertain(self) -> bool:
        return any(ticket not in self.pending_gpu for ticket in self.unresolved)

    def pause(self, paused: bool) -> None:
        with transaction(self.root) as db:
            db.execute("UPDATE local_dispatch SET paused=? WHERE id=1", (paused,))
        self.paused = paused

    def submit(self, numbers: list[int], memory_mib: int, retry: bool) -> list[str]:
        require(not self.stopping, "master is stopping")
        require(memory_mib <= self.limits.memory_mib, "task exceeds memory budget")
        return enqueue(self.root, numbers, memory_mib, retry, limits=self.limits)

    def tick(self) -> None:
        for ticket, (future, _, _) in list(self.work.items()):
            if future.done():
                reason = future.result()
                if reason:
                    self.deferred[ticket] = (time.monotonic() + 0.5, reason)
                del self.work[ticket]
        waiting = []
        self.unresolved.clear()
        self.pending_gpu.clear()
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
            except RecoveryPending as exc:
                self.pending_gpu.add(ticket)
                self.unresolved[ticket] = str(exc)
            except (OSError, ValueError, sqlite3.Error) as exc:
                self.unresolved[ticket] = str(exc)
        pending = {item["ticket"] for item in waiting}
        self.deferred = {k: v for k, v in self.deferred.items() if k in pending}
        if self.paused or self.stopping or self.processes_uncertain:
            return
        available = self.limits.memory_mib - sum(
            memory for _, memory, _ in self.work.values()
        )
        devices = self.limits.gpus - sum(g for _, _, g in self.work.values())
        for item in waiting:
            if len(self.work) >= self.limits.slots:
                break
            memory = item["memory_mib"]
            gpus = item.get("gpus", 0)
            delay = self.deferred.get(item["ticket"])
            if delay and time.monotonic() < delay[0]:
                continue
            if memory > available or gpus > devices or (gpus and self.pending_gpu):
                continue
            future = self.pool.submit(copy_context().run, execute, self.root, item)
            self.deferred.pop(item["ticket"], None)
            self.work[item["ticket"]] = (future, memory, gpus)
            devices -= gpus
            available -= memory
