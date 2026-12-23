"""Crash-safe master loop. Scheduler I/O always runs outside project transactions."""

import os
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager
from contextvars import copy_context
from pathlib import Path

from . import batches, dispatch_files, folders, runner, schema, slurm
from .bundle import parse_json
from .geometry import require
from .lane import Batch
from .storage import DB, Record, _connect, encode, one, transaction

SECOND = 10**9


def active(db: sqlite3.Connection) -> list[Record]:
    if not schema.scheduled(db):
        return []
    return [
        dict(row)
        for row in db.execute("""
        SELECT s.batch,s.token,s.created_ns,x.scheduler_id,z.sent_ns,c.next_ns,c.live_ns,c.history_ns,
               c.misses,c.error,COUNT(*) AS outstanding,COUNT(k.attempt) AS cancelling
        FROM submissions s JOIN contacts c ON c.token=s.token JOIN tasks t ON t.token=s.token
        JOIN attempts a ON a.id=t.attempt LEFT JOIN cancellation_requests k ON k.attempt=a.id
        LEFT JOIN calls z ON z.token=s.token LEFT JOIN receipts x ON x.token=s.token
        WHERE a.ended IS NULL GROUP BY s.token
        ORDER BY c.next_ns,s.created_ns""")
    ]


def summary(root: Path) -> Record:
    eligible = slurm.eligible()
    with transaction(root, reading=True) as db:
        if not schema.scheduled(db):
            return {
                "active": [],
                "enabled": eligible,
                "cluster": "wtlab" if eligible else None,
                "last_live_ns": None,
                "last_history_ns": None,
            }
        # Reset also creates these tables on local-only projects. Only an
        # eligible account or a saved submission identifies the lab profile.
        contact = one(db, "SELECT max(live_ns),max(history_ns),count(*) FROM contacts")
        return {
            "active": active(db),
            "enabled": eligible,
            "cluster": "wtlab" if eligible or contact[2] else None,
            "last_live_ns": contact[0],
            "last_history_ns": contact[1],
        }


def fetch(root: Path, token: str) -> tuple[Record, list[Record]]:
    with transaction(root, reading=True) as db:
        submission = dict(
            one(
                db,
                """SELECT s.*,x.scheduler_id,z.sent_ns,z.spec_sha256,z.settings
            FROM submissions s LEFT JOIN calls z ON z.token=s.token
            LEFT JOIN receipts x ON x.token=s.token WHERE s.token=?""",
                token,
            )
        )
        tasks = [
            dict(r)
            for r in db.execute(
                """
            SELECT t.*,a.snapshot,a.state,a.input,a.ended,k.requested_ns
            FROM tasks t JOIN attempts a ON a.id=t.attempt
            LEFT JOIN cancellation_requests k ON k.attempt=t.attempt
            WHERE t.token=? ORDER BY t.idx""",
                (token,),
            )
        ]
        return submission, tasks


def observe(db: sqlite3.Connection, task: Record, phase: str, status: Record) -> None:
    db.execute(
        "INSERT INTO observations VALUES(?,?,?,?)",
        (task["attempt"], time.time_ns(), phase, encode(status)),
    )


def finish(root: Path, task: Record, state: str, detail: str, evidence: Record) -> None:
    """Observe, verify and finish together. Unmatched staging stays quarantined."""
    with transaction(root) as db:
        attempt = task["attempt"]
        db.execute(
            "INSERT INTO outcomes VALUES(?,?,?)",
            (attempt, time.time_ns(), encode(evidence)),
        )
        result = runner.finish(db, root, attempt, state, detail)
    folders.project_attempt(root, result)


def receipt(root: Path, token: str, job: int, source: str, raw: str) -> None:
    with transaction(root) as db:
        db.execute(
            "INSERT INTO receipts VALUES(?,?,?,?,?)",
            (token, job, time.time_ns(), source, raw),
        )


@contextmanager
def _checked_call(
    root: Path, token: str, spec: Batch, tasks: list[Record], checksum: str
) -> Iterator[sqlite3.Connection | None]:
    """Only authorize a call from an uninterrupted validation interval."""
    # The master can acknowledge both pause and resume while files are being
    # checked. Compare data_version on ONE autocommit connection, without
    # holding a read transaction across hashing or blocking the command loop.
    with closing(_connect(root / DB, "ro")) as watch:
        version = one(watch, "PRAGMA data_version")[0]
        if one(watch, "SELECT paused FROM local_dispatch")[0]:
            yield None
            return
        try:
            dispatch_files.recheck(root, token, spec, tasks, checksum)
        except (ValueError, OSError):
            if one(watch, "PRAGMA data_version")[0] == version:
                raise
            # Even a negative result may have observed temporary maintenance.
            yield None
            return
        with transaction(root) as db:
            # The writer now excludes any further control change through the
            # call commit. An unrelated write costs one extra check, never a send.
            if (
                one(db, "SELECT paused FROM local_dispatch")[0]
                or one(watch, "PRAGMA data_version")[0] != version
            ):
                yield None
            else:
                yield db


def launch(
    root: Path, row: Record, tasks: list[Record], spec: Batch, paused: bool
) -> None:
    """Only the transaction creating calls can authorize an sbatch invocation."""
    token = row["token"]
    for task in tasks:
        if task["ended"] is None and task["requested_ns"] is not None:
            finish(
                root,
                task,
                "cancelled",
                "cancelled before submission",
                {"submitted": False},
            )
            task["ended"] = True
    if paused or all(t["ended"] for t in tasks):
        return
    pool = slurm.capacity()
    try:
        with transaction(root, reading=True) as db:
            saved = db.execute(
                "SELECT staged FROM prepared_calls WHERE token=?", (token,)
            ).fetchone()
        if saved:
            staged = parse_json(saved[0])
            require(
                staged
                == dispatch_files.invocation(
                    dispatch_files.folder(root, token),
                    token,
                    spec.settings(pool),
                    staged["spec_sha256"],
                ),
                "staging, executable path or layout changed during pause",
            )
        else:
            staged = dispatch_files.stage(root, token, spec, tasks, pool)
            with transaction(root) as db:
                db.execute(
                    "INSERT INTO prepared_calls VALUES(?,?)", (token, encode(staged))
                )
        # Check both newly staged and recovered calls before recording any
        # authority to submit. Never re-enter this path after a possible send.
        with _checked_call(root, token, spec, tasks, staged["spec_sha256"]) as checked:
            if checked is None:
                return
            db = checked
            pending = {
                i
                for (i,) in db.execute(
                    """SELECT idx FROM tasks t
                JOIN cancellation_requests k ON k.attempt=t.attempt WHERE t.token=?""",
                    (token,),
                )
            }
            selected = [str(i) for i in range(len(tasks)) if i not in pending]
            require(selected, "cancelled before submission")
            if pending and spec.array:
                options = staged["argv"]
                for i, option in enumerate(options):
                    if option.startswith("--array="):
                        options[i] = (
                            "--array=" + ",".join(selected) + "%" + option.split("%")[1]
                        )
                staged["settings"]["sbatch"] = options[:-4]
            for index in pending:
                dispatch_files.cancellation(root, token, index)
                task = tasks[index]
                if not task["ended"]:
                    attempt = task["attempt"]
                    db.execute(
                        "INSERT INTO outcomes VALUES(?,?,?)",
                        (attempt, time.time_ns(), encode({"submitted": False})),
                    )
                    runner.finish(
                        db,
                        root,
                        attempt,
                        "cancelled",
                        "cancelled before submission",
                        "",
                    )
                    task["ended"] = True
            db.execute(
                "INSERT INTO calls VALUES(?,?,?,?,?,?)",
                (
                    token,
                    time.time_ns(),
                    staged["spec_sha256"],
                    encode(staged["settings"]),
                    encode(staged["argv"]),
                    staged["script"],
                ),
            )
    except (ValueError, OSError) as exc:
        for task in fetch(root, token)[1]:
            if not task["ended"]:
                cancelled = bool(task["requested_ns"])
                finish(
                    root,
                    task,
                    "cancelled" if cancelled else "failed",
                    "cancelled before submission"
                    if cancelled
                    else f"not submitted: {exc}",
                    {"submitted": False, "detail": str(exc)},
                )
        return
    try:
        job, raw = slurm.submit(staged["argv"], staged["script"])
    except slurm.Rejected as exc:
        with transaction(root) as db:
            for task in tasks:
                if not task["ended"]:
                    attempt = task["attempt"]
                    db.execute(
                        "INSERT INTO outcomes VALUES(?,?,?)",
                        (attempt, time.time_ns(), encode({"rejected": str(exc)})),
                    )
                    runner.finish(
                        db,
                        root,
                        attempt,
                        "failed",
                        f"scheduler rejected submission: {exc}",
                        "",
                    )
        return
    # An exception or crash after creating calls *never* authorizes another
    # invocation. The original correlation token is our only recovery path.
    receipt(root, token, job, "sbatch", raw)


def contact(
    root: Path,
    token: str,
    *,
    live: bool = False,
    history: bool = False,
    error: str | None = None,
) -> None:
    with transaction(root) as db:
        now = time.time_ns()
        misses = (
            one(db, "SELECT misses FROM contacts WHERE token=?", token)[0] + 1
            if error
            else 0
        )
        delay = min(30, 2 ** min(5, max(1, misses)))
        db.execute(
            """UPDATE contacts SET live_ns=COALESCE(?,live_ns),history_ns=COALESCE(?,history_ns),
                     next_ns=?,misses=?,error=? WHERE token=?""",
            (
                now if live else None,
                now if history else None,
                now + delay * SECOND,
                misses,
                error,
                token,
            ),
        )


def failure(exc: Exception) -> str:
    return (str(exc) or type(exc).__name__)[:2048]


def _fixed_history(
    root: Path, ident: slurm.Submission, verified: list[tuple[Record, Record]]
) -> list[Record]:
    # A fixed submission maps all its members to a single Slurm job.
    parent = verified[0][1]
    require(
        parent["raw"] == parent["id"] == str(ident.job)
        and all(row == parent for _, row in verified),
        "conflicting fixed allocation identity",
    )
    first, last = parent["start"], parent["end"]
    require(
        last.isdecimal()
        and len(last) <= 12
        and int(parent["submit"]) <= int(last) <= time.time_ns() // SECOND,
        "invalid allocation end",
    )
    if first in ("Unknown", "None"):
        # A queued allocation that was withdrawn has no step records.
        require(
            parent["state"] != "COMPLETED"
            and parent["nodes"] in ("None assigned", "")
            and parent["resources"] in ("", "billing=1,cpu=1")
            and not any(dispatch_files.step_recorded(root, t) for t, _ in verified),
            "missing start for an active allocation",
        )
        return []
    require(
        first.isdecimal()
        and len(first) <= 12
        and int(parent["submit"]) <= int(first) <= int(last),
        "invalid allocation interval",
    )
    return ident.steps(parent)


def _step_interval(parent: Record, step: Record) -> bool:
    """A stopped allocation can close while its workers are still exiting."""
    fields = parent["start"], parent["end"], step["start"], step["end"]
    if not all(value.isdecimal() and len(value) <= 12 for value in fields):
        return False
    first, last, start, end = map(int, fields)
    return (
        first <= start <= last
        and start <= end <= time.time_ns() // SECOND
        and (parent["state"] != "COMPLETED" or end <= last)
    )


def confirmed(
    root: Path, row: Record, task: Record, account: Record, step: Record | None
) -> None:
    def worker_receipt(*, stopped: bool = False) -> Record:
        worker = dispatch_files.verify_worker(
            root, task, row, account, step, stopped=stopped
        )
        if step:
            require(
                int(step["start"])
                <= worker["started_ns"] // SECOND
                <= worker["finished_ns"] // SECOND
                <= int(step["end"]),
                "step timing conflicts with the worker",
            )
        return worker

    evidence: Record = {"accounting": account}
    outcome = account
    if step:
        evidence["step"] = step
        # An allocation-wide stop can follow a successful srun. In that
        # case the parent proves release, not the outcome of this member.
        if account["state"] != "COMPLETED":
            outcome = step
    state = outcome["state"].split()[0]
    if task["requested_ns"] and (
        (step and step["state"] == "FAILED") or (not step and state == "FAILED")
    ):
        try:
            evidence["worker"] = worker_receipt(stopped=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            evidence["worker_cancellation_unverified"] = failure(exc)
        else:
            finish(root, task, "cancelled", evidence["worker"]["detail"], evidence)
            return
    if state != "COMPLETED" or outcome["exit"] != "0:0":
        detail = f"{outcome['state']} (exit {outcome['exit']}), staging quarantined"
        finish(
            root,
            task,
            "cancelled" if state == "CANCELLED" else "failed",
            detail,
            evidence,
        )
        return
    try:
        worker = worker_receipt()
        evidence["worker"] = worker
        requested = task["requested_ns"]
        if requested and worker["finished_ns"] > requested:
            # A cancellation marker is advisory until scheduler evidence also
            # confirms termination. Preserve late bytes without adopting them.
            finish(
                root,
                task,
                "interrupted",
                "finished after cancellation, output quarantined",
                evidence,
            )
            return
        if requested:
            evidence["cancellation"] = "already completed"
        result = dispatch_files.publish(root, task, evidence)
    except Exception as exc:
        # A commit error may have an uncertain outcome. Re-read before writing
        # any failure. Retain copies if interrupted before metadata commit.
        with transaction(root, reading=True) as db:
            if one(db, "SELECT ended FROM attempts WHERE id=?", task["attempt"])[0]:
                return
        if isinstance(exc, sqlite3.Error):
            raise
        finish(root, task, "failed", "product quarantined: " + failure(exc), evidence)
        return
    folders.project_attempt(root, result)


def poll(root: Path, row: Record, tasks: list[Record], spec: Batch) -> None:
    token = row["token"]
    if any(t["requested_ns"] and not t["ended"] for t in tasks):
        batches.signal_stops(root)
    ident = slurm.Submission(
        token, row["owner"], row["uid"], row["sent_ns"], spec, row["scheduler_id"]
    )
    ident.check_owner()
    error = []
    live = []
    history = []
    live_ok = history_ok = False
    try:
        live = ident.query(history=False)
        live_ok = True
    except Exception as exc:
        error.append("live queue unavailable: " + failure(exc))
    try:
        history = ident.query(history=True)
        history_ok = True
    except Exception as exc:
        error.append("accounting unavailable: " + failure(exc))
    if not live and not history:
        contact(
            root,
            token,
            live=live_ok,
            history=history_ok,
            error=", ".join(error)
            or "missing from live queue and accounting, checking original submission",
        )
        return
    job, matches = ident.match(live, history)
    if row["scheduler_id"] is None:
        receipt(root, token, job, "recovered", encode(matches))
        ident = slurm.Submission(
            token, row["owner"], row["uid"], row["sent_ns"], spec, job
        )
    # Refresh intent after possibly slow controller calls. A durable cancellation
    # can arrive while the monitor is outside the project.
    _, tasks = fetch(root, token)
    active_tasks = [t for t in tasks if not t["ended"]]
    fixed = parse_json(row["settings"])["mode"] == "fixed"
    whole = all(t["requested_ns"] for t in active_tasks)
    stops: dict[str, Record] = {}
    observations = []
    verified = []
    for task in active_tasks:
        match = matches.get(task["idx"] if spec.array else 0, {})
        current = match.get("live")
        record = match.get("history")
        phase = "unresolved"
        status = dict(match)
        if current:
            phase = "waiting" if current["state"] == "PENDING" else "running"
            if task["requested_ns"]:
                if fixed and not whole:
                    dispatch_files.cancellation(root, token, task["idx"])
                else:
                    stops[current["id"]] = current
        elif (
            live_ok
            and history_ok
            and record
            and record["state"].split()[0] in slurm.TERMINAL
            and record["end"].isdigit()
        ):
            phase = "validating"
            verified.append((task, record))
        else:
            status["reason"] = status.get(
                "ambiguous", "waiting for live and terminal accounting evidence"
            )
        observations.append((task, phase, status))
    rows: list[Record] = []
    if fixed and verified:
        try:
            rows = _fixed_history(root, ident, verified)
        except Exception as exc:
            # A good summary cannot reset the miss counter if the step
            # query failed. Keep every member pending until both agree.
            history_ok = False
            reason = "fixed allocation accounting unresolved: " + failure(exc)
            error.append(reason)
            observations = [
                (task, "unresolved", {"history": parent, "reason": reason})
                for task, parent in verified
            ]
            verified.clear()
    with transaction(root) as db:
        for task, phase, status in observations:
            observe(db, task, phase, status)
        if live_ok and history_ok:
            # A validator can take several seconds on an emulated CPU. Do not
            # continue to display an old outage against this new observation.
            now = time.time_ns()
            db.execute(
                "UPDATE contacts SET live_ns=?,history_ns=?,misses=0,error=NULL WHERE token=?",
                (now, now, token),
            )
    # Never delay durable acknowledgment for scancel or terminal confirmation.
    if (
        whole
        and spec.array
        and len(stops) > 1
        and all("ambiguous" not in m for m in matches.values())
    ):
        try:
            ident.cancel_array(list(stops.values()))
        except Exception as exc:
            error.append("array cancellation unconfirmed: " + failure(exc))
    else:
        for target in stops.values():
            try:
                ident.cancel(target)
            except Exception as exc:
                error.append("cancellation unconfirmed: " + failure(exc))
    if verified:
        step_ids = Counter(s["id"] for s in rows)
        raw_ids = Counter(s["raw"] for s in rows)
        names = Counter(s["name"] for s in rows)
        steps = {s["name"]: s for s in rows}
        for task, record in verified:
            step = steps.get("wt-" + task["attempt"])
            # Even a completed allocation can precede final step history.
            # Fixed allocations in this lab have no array or heterogeneous
            # suffix, so the numeric and raw step identifiers must agree.
            incomplete = step is not None and (
                names[step["name"]] != 1
                or step_ids[step["id"]] != 1
                or raw_ids[step["raw"]] != 1
                or not slurm.valid_step(record, step)
                or not _step_interval(record, step)
            )
            if incomplete or (
                fixed
                and not step
                and (
                    record["state"] == "COMPLETED"
                    or dispatch_files.step_recorded(root, task)
                )
            ):
                skipped = (
                    None
                    if incomplete
                    else dispatch_files.skipped_step(root, task, row, record)
                )
                if skipped:
                    finish(
                        root,
                        task,
                        "cancelled",
                        "step cancelled before start",
                        {"accounting": record, "skipped_step": skipped},
                    )
                else:
                    with transaction(root) as db:
                        observe(
                            db,
                            task,
                            "unresolved",
                            {
                                "history": record,
                                "reason": "waiting for identified step accounting",
                            },
                        )
                continue
            confirmed(root, row, task, record, step)
    contact(
        root,
        token,
        live=live_ok,
        history=history_ok,
        error=", ".join(error)[:2048] or None,
    )


def cycle(root: Path, token: str, paused: bool) -> None:
    try:
        row, tasks = fetch(root, token)
        require(
            row["owner"] == slurm.owner()
            and row["uid"] == os.geteuid()
            and row["root"] == str(root),
            "outstanding work requires original owner and path",
        )
        spec = Batch.model_validate_json(row["request"])
        if not row["sent_ns"]:
            launch(root, row, tasks, spec, paused)
        else:
            poll(root, row, tasks, spec)
    except Exception as exc:
        contact(root, token, error=failure(exc))


class Monitor:
    """One asynchronous scheduler client per master, regardless of array size."""

    def __init__(self, root: Path, pool: ThreadPoolExecutor):
        self.root = root
        self.pool = pool
        self.future: Future[None] | None = None
        self.pending = False
        self.next_scan = 0.0
        self.enabled = bool(summary(root)["active"])

    def wake(self) -> None:
        self.enabled = True
        self.next_scan = 0

    def tick(self, paused: bool, detach: bool = False) -> None:
        if self.future:
            if not self.future.done():
                return
            self.future.result()
            self.future = None
        if not self.enabled or time.monotonic() < self.next_scan:
            return
        self.next_scan = time.monotonic() + 0.5
        with transaction(self.root, reading=True) as db:
            rows = active(db)
        self.enabled = bool(rows)
        self.pending = bool([r for r in rows if r["sent_ns"] or r["cancelling"]])
        if detach:
            return
        due = [
            r
            for r in rows
            if r["next_ns"] <= time.time_ns()
            and (not paused or r["sent_ns"] or r["cancelling"])
        ]
        if due:
            selected = min(
                due, key=lambda x: (not x["cancelling"], not x["sent_ns"], x["next_ns"])
            )
            self.future = self.pool.submit(
                copy_context().run, cycle, self.root, selected["token"], paused
            )
            self.next_scan = 0


def recheck(root: Path, batch: str | None) -> Record:
    with transaction(root) as db:
        require(schema.scheduled(db), "no scheduled batches")
        if batch:
            batches.definition(db, batch)
        tokens = [
            r["token"] for r in active(db) if batch is None or r["batch"] == batch
        ]
        db.executemany(
            "UPDATE contacts SET next_ns=0 WHERE token=?", [(t,) for t in tokens]
        )
    return {"checking": tokens, "resubmitted": False}


def cancel_all(root: Path) -> None:
    with transaction(root) as db:
        from .dispatch import queue_closed

        stopped = db.execute(
            "UPDATE local_queue SET state='cancelled',detail='cancelled before launch' WHERE state='queued' RETURNING job"
        ).fetchall()
        for item in stopped:
            queue_closed(db, item["job"], "cancelled", "cancelled before launch")
        when = time.time_ns()
        for row in db.execute("SELECT id FROM attempts WHERE ended IS NULL").fetchall():
            if schema.scheduled_attempt(db, row[0]):
                batches.request_cancel(db, row[0], when)
            else:
                db.execute(
                    "UPDATE attempts SET state='cancelling' WHERE id=?", (row[0],)
                )
    batches.signal_stops(root)
