"""Project records for a frozen set of independent series and its Slurm attempts."""

import hashlib
import os
import re
import shutil
import sqlite3
import time
from pathlib import Path

from . import __version__, jobs, runner, schema, slurm
from .bundle import parse_json
from .geometry import require
from .lane import Batch, private_path
from .storage import Record, encode, one, transaction, uid, verified


def fingerprint(value: object) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()


def _members(root: Path, db: sqlite3.Connection, spec: Batch) -> list[Record]:
    members = []
    for index, member in enumerate(spec.members):
        c = jobs.get(db, member.job)
        jobs.idle(db, member.job)
        if not isinstance(c, jobs.Config) or c.kind != spec.request.task.engine:
            raise ValueError(
                f"job {member.job} is incompatible with requested task engine"
            )
        require(
            c.effective().get("behavior") != "resistant",
            "resistant process test is local only",
        )
        data = runner.inherited(root, db, c)
        item = {
            "series": member.series,
            "job": member.job,
            "product": c.kind,
            "input": c.input,
            "input_digests": data.get("digests", {}),
            "requested": c.model_dump(),
            "effective": c.effective(),
        }
        members.append({"index": index, **item, "definition": fingerprint(item)})
    return members


def inspect(root: Path, spec: Batch, *, live: bool = False) -> Record:
    require(type(live) is bool, "live must be boolean")
    # A frozen model can still contain a mutated list supplied by Python.
    spec = Batch.model_validate(spec.model_dump())
    private_path(root)
    require(os.access(root / "runs", os.W_OK | os.X_OK), "runs directory not writable")
    with transaction(root, reading=True) as db:
        project = one(db, "SELECT id FROM project")[0]
        members = _members(root, db, spec)
    needed = reserve_bytes(spec)
    free = shutil.disk_usage(root).free
    require(free >= needed, "insufficient staging space")
    return {
        "project": project,
        "members": members,
        "settings": spec.settings(slurm.capacity() if live else None),
        "storage": {
            "free_bytes": free,
            "minimum_bytes": needed,
            "mapping": "same absolute path on lab ext4",
        },
        "digest": fingerprint([project, members, spec.model_dump()]),
    }


def reserve_bytes(spec: Batch) -> int:
    mib = 1 if spec.request.task.engine == "probe" else 64
    return (16 + len(spec.members) * mib) * 1024**2


def submit(
    root: Path, spec: Batch, expected: str, *, retry_of: str | None = None
) -> Record:
    """Reserve every job and freeze its plan atomically, before any scheduler RPC."""
    if retry_of is not None:
        require(
            isinstance(retry_of, str) and re.fullmatch("[a-f0-9]{32}", retry_of),
            "invalid retry batch ID",
        )
    owner = slurm.owner()
    spec = Batch.model_validate(spec.model_dump())
    proposal = inspect(root, spec)
    require(
        proposal["digest"] == expected, "preview changed, inspect before submitting"
    )
    token = uid()
    batch = uid() if retry_of is None else retry_of
    plans = []
    for member in proposal["members"]:
        attempt = uid()
        c = jobs.Config.model_validate(member["requested"])
        # Native executable discovery and planning happen outside write locks.
        plans.append((attempt, c, runner._plan(root, c, attempt)))
    now = time.time_ns()
    with transaction(root) as db:
        schema.enable_batches(db)
        project = one(db, "SELECT id FROM project")[0]
        members = _members(root, db, spec)
        require(
            fingerprint([project, members, spec.model_dump()]) == expected,
            "submission changed",
        )
        if retry_of is not None:
            number = one(
                db, "SELECT MAX(number)+1 FROM submissions WHERE batch=?", batch
            )[0]
            verify_retry(root, db, batch, spec, members)
        else:
            number = 1
            definition = {
                "project": project,
                "members": members,
                "request": spec.model_dump(),
            }
            db.execute(
                "INSERT INTO batches VALUES(?,?,?,?)",
                (batch, now, encode(definition), fingerprint(definition)),
            )
        db.execute(
            "INSERT INTO submissions VALUES(?,?,?,?,?,?,?,?)",
            (
                token,
                batch,
                number,
                spec.model_dump_json(),
                str(root),
                owner,
                os.geteuid(),
                now,
            ),
        )
        db.execute("INSERT INTO contacts(token,next_ns) VALUES(?,?)", (token, now))
        for item, (attempt, c, plan) in zip(members, plans, strict=True):
            job = item["job"]
            sequence = one(
                db, "SELECT COALESCE(MAX(number),0)+1 FROM attempts WHERE job=?", job
            )[0]
            held = runner.inherited(root, db, c)
            if db.execute("SELECT 1 FROM job_folders WHERE job=?", (job,)).fetchone():
                from . import folders

                folders.ensure(root, db, job)
                plan["output"] = folders.path(db, job)
            plan.update(
                attempt=attempt,
                inherited=held,
                requested=c.model_dump(),
                effective=c.effective(),
                resources=c.resources.model_dump(),
                wedgetomo=__version__,
                workdir="runs/" + attempt,
                slurm={
                    "batch": batch,
                    "token": token,
                    "index": item["index"],
                    "series": item["series"],
                    "definition": item["definition"],
                    "request": spec.request.model_dump(),
                    "site": spec.site.model_dump(),
                },
            )
            db.execute(
                """INSERT INTO attempts(id,job,number,input,snapshot,state)
                           VALUES(?,?,?,?,?,'running')""",
                (attempt, job, sequence, c.input, encode(plan)),
            )
            db.execute(
                "INSERT INTO tasks VALUES(?,?,?,?,?)",
                (attempt, token, item["index"], item["series"], job),
            )
    return {
        "batch": batch,
        "submission": token,
        "round": number,
        "tasks": len(members),
        "state": "waiting",
        "created_ns": now,
    }


def latest(db: sqlite3.Connection, batch: str) -> list[sqlite3.Row]:
    # A selective retry gives one series a new index. The series key lives
    # across rounds. Older results do not count toward current coverage twice.
    return db.execute(
        """
        SELECT t.*,s.number AS round,s.created_ns,a.number,a.state,a.detail,a.input,
               a.started,a.ended,r.id AS revision,c.next_ns,c.live_ns,c.history_ns,
               c.error,c.misses,k.requested_ns,x.scheduler_id,z.sent_ns,
               o.phase,o.seen_ns,o.status,v.verified_ns
        FROM submissions s JOIN tasks t ON t.token=s.token
        JOIN attempts a ON a.id=t.attempt
        JOIN contacts c ON c.token=s.token
        LEFT JOIN calls z ON z.token=s.token
        LEFT JOIN receipts x ON x.token=s.token
        LEFT JOIN cancellation_requests k ON k.attempt=t.attempt
        LEFT JOIN outcomes v ON v.attempt=t.attempt
        LEFT JOIN revisions r ON r.attempt=t.attempt
        LEFT JOIN observations o ON o.rowid=(SELECT max(p.rowid) FROM observations p WHERE p.attempt=t.attempt)
        WHERE s.batch=? AND NOT EXISTS (
            SELECT 1 FROM submissions newer JOIN tasks other ON newer.token=other.token
            WHERE newer.batch=s.batch AND newer.number>s.number AND other.series=t.series)
        ORDER BY s.number,t.idx""",
        (batch,),
    ).fetchall()


def definition(db: sqlite3.Connection, batch: str) -> Record:
    row = one(db, "SELECT * FROM batches WHERE id=?", batch)
    data: Record = parse_json(row["definition"])
    require(
        row["digest"] == fingerprint(data)
        and data["project"] == one(db, "SELECT id FROM project")[0],
        "batch definition identity mismatch",
    )
    return data


def check_mappings(db: sqlite3.Connection) -> None:
    """Check all frozen indexes, attempt bindings and retries on restart or transfer."""
    for (batch,) in db.execute("SELECT id FROM batches"):
        try:
            data = definition(db, batch)
            expected = {m["series"]: m for m in data["members"]}
            initial = Batch.model_validate(data["request"])
            require(
                len(expected) == len(initial.members), "incomplete batch definition"
            )
            remaining = set(expected)
            rounds = db.execute(
                "SELECT token,request,number FROM submissions WHERE batch=? ORDER BY number",
                (batch,),
            ).fetchall()
            require(rounds, "missing batch submission history")
            for i, (token, request, number) in enumerate(rounds, 1):
                spec = Batch.model_validate_json(request)
                require(
                    number == i
                    and (spec == initial if i == 1 else spec.site == initial.site)
                    and {m.series for m in spec.members} == remaining,
                    "invalid retry coverage",
                )
                rows = db.execute(
                    """SELECT t.idx,t.series,t.job,a.id,a.snapshot,a.input,
                         a.state,a.ended,r.id FROM tasks t JOIN attempts a ON t.attempt=a.id
                         LEFT JOIN revisions r ON r.attempt=a.id WHERE t.token=? ORDER BY t.idx""",
                    (token,),
                ).fetchall()
                require(len(rows) == len(spec.members), "missing scheduled element")
                for idx, (member, row) in enumerate(
                    zip(spec.members, rows, strict=True)
                ):
                    (
                        index,
                        series,
                        job,
                        attempt,
                        snapshot,
                        source,
                        state,
                        ended,
                        revision,
                    ) = row
                    plan = parse_json(snapshot)
                    binding = plan["slurm"]
                    frozen = expected[series]
                    require(
                        idx == index == binding["index"]
                        and series == member.series == binding["series"]
                        and job == member.job == frozen["job"]
                        and attempt == plan["attempt"]
                        and token == binding["token"]
                        and batch == binding["batch"]
                        and frozen["definition"] == binding["definition"]
                        and plan["requested"] == frozen["requested"]
                        and source == frozen["input"]
                        and spec.request.model_dump() == binding["request"]
                        and spec.site.model_dump() == binding["site"]
                        and (state == "succeeded") == bool(revision)
                        and (i == len(rounds) or ended),
                        "scheduled attempt mapping mismatch",
                    )
                    if revision:
                        remaining.remove(series)
        except (TypeError, KeyError, IndexError) as exc:
            raise ValueError("malformed scheduled attempt mapping") from exc


def product(root: Path, db: sqlite3.Connection, revision: str) -> Record:
    row = one(
        db,
        """SELECT r.*,a.job,a.state FROM revisions r JOIN attempts a ON a.id=r.attempt
                  WHERE r.id=?""",
        revision,
    )
    require(
        row["state"] == "succeeded" and row["kind"] in ("imod", "relion", "probe"),
        "expected a validated batch product",
    )
    artifacts = {}
    for entry in db.execute(
        "SELECT role,sha256 FROM artifacts WHERE revision=? ORDER BY role", (revision,)
    ):
        verified(root, db, revision, entry["role"])
        artifacts[entry["role"]] = entry["sha256"]
    require(jobs.PRIMARY[row["kind"]] in artifacts, "missing primary product")
    return {
        "job": row["job"],
        "attempt": row["attempt"],
        "revision": revision,
        "kind": row["kind"],
        "parent": row["parent"],
        "artifacts": artifacts,
    }


def verify_retry(
    root: Path, db: sqlite3.Connection, batch: str, spec: Batch, members: list[Record]
) -> None:
    """Recheck the full reuse contract inside the attempt reservation transaction."""
    rows = latest(db, batch)
    require(
        all(x["verified_ns"] for x in rows),
        "wait for confirmed outcomes before retrying",
    )
    initial = definition(db, batch)
    require(initial["request"]["site"] == spec.site.model_dump(), "retry site changed")
    frozen = {x["series"]: x for x in initial["members"]}
    pending = {x["series"] for x in rows if x["state"] != "succeeded"}
    require(
        pending and pending == {m["series"] for m in members},
        "retry requires exactly unfinished series",
    )
    for row in rows:
        job = row["job"]
        require(
            jobs.get(db, job).model_dump() == frozen[row["series"]]["requested"]
            and one(db, "SELECT MAX(number) FROM attempts WHERE job=?", job)[0]
            == row["number"]
            and not db.execute(
                "SELECT 1 FROM job_resets WHERE job=? AND through_number>=?",
                (job, row["number"]),
            ).fetchone(),
            "job changed since this batch, use a fresh calculation",
        )
        jobs.idle(db, job)
        if row["state"] == "succeeded":
            require(row["revision"], "missing retained revision")
            retained = product(root, db, row["revision"])
            require(
                retained["job"] == job and retained["attempt"] == row["attempt"],
                "wrong retained product",
            )
    for m in members:
        require(
            frozen[m["series"]]["definition"] == m["definition"],
            "incompatible scientific definition",
        )


def request_cancel(db: sqlite3.Connection, attempt: str, when: int) -> None:
    db.execute(
        "INSERT OR IGNORE INTO cancellation_requests VALUES(?,?)", (attempt, when)
    )
    db.execute(
        "UPDATE contacts SET next_ns=? WHERE token=(SELECT token FROM tasks WHERE attempt=?)",
        (when, attempt),
    )


def signal_stops(root: Path) -> list[str]:
    """Propagate committed intent even if the scheduler is temporarily offline.

    This only prevents new process starts in the exact attempt's sealed staging
    directory. Active shared-allocation steps also check it while running.
    Monitor cycles redeliver missing markers before contacting Slurm.
    """
    from .dispatch_files import cancellation

    with transaction(root, reading=True) as db:
        if not schema.scheduled(db):
            return []
        rows = db.execute("""
            SELECT t.token,t.idx,t.attempt,s.uid,s.root FROM tasks t
            JOIN submissions s ON s.token=t.token JOIN calls c ON c.token=t.token
            JOIN attempts a ON a.id=t.attempt
            JOIN cancellation_requests k ON k.attempt=t.attempt WHERE a.ended IS NULL
        """).fetchall()
    pending = []
    for row in rows:
        try:
            require(
                row["uid"] == os.geteuid() and row["root"] == str(root),
                "wrong owner or path",
            )
            cancellation(root, row["token"], row["idx"])
        except (ValueError, OSError):
            pending.append(row["attempt"])
    return pending


def cancel(root: Path, batch: str, job: int | None = None) -> Record:
    if job is not None:
        jobs.check_number(job)
    when = time.time_ns()
    with transaction(root) as db:
        definition(db, batch)
        selected = [x for x in latest(db, batch) if job is None or x["job"] == job]
        require(selected, "no such batch task")
        requested = {}
        terminal = {}
        for row in selected:
            if row["verified_ns"]:
                terminal[row["attempt"]] = row["state"]
            else:
                request_cancel(db, row["attempt"], when)
                requested[row["attempt"]] = row["requested_ns"] or when
    return {
        "batch": batch,
        "cancelling": requested,
        "pending_stop_markers": [a for a in signal_stops(root) if a in requested],
        "already_terminal": terminal,
        "acknowledged_ns": time.time_ns(),
        "outstanding": len(requested),
    }


def task_detail(row: sqlite3.Row, now: int) -> Record:
    item = dict(row)
    status = parse_json(item.pop("status") or "{}")
    seen = row["seen_ns"]
    age = (now - seen) / 1e9 if seen is not None else None
    waiting = (now - (seen or row["sent_ns"] or row["created_ns"])) / 1e9
    stale = bool(row["sent_ns"] and (row["misses"] >= 2 or waiting > 30))
    phase = row["phase"] or ("submitting" if row["sent_ns"] else "waiting")
    if row["verified_ns"] is not None:
        group = "terminal"
        phase = row["state"]
        stale = False
        item["error"] = None
        item["next_ns"] = None
    elif phase == "unresolved" or stale:
        item["error"] = status.get("ambiguous") or item["error"] or status.get("reason")
        group = "unresolved"
    elif row["requested_ns"]:
        group = "cancelling"
    elif phase in {"running", "validating"}:
        group = "running"
    else:
        group = "waiting"
    actions = {
        "terminal": ["inspect", "export"] if row["revision"] else ["inspect"],
        "waiting": ["cancel"],
        "running": ["logs", "cancel"],
        "cancelling": ["inspect", "cancel"],
        "unresolved": ["inspect", "cancel", "recheck"],
    }
    return {
        **item,
        "group": group,
        "phase": phase,
        "last": status,
        "observed_age_s": age,
        "stale": stale,
        "elapsed_s": ((row["verified_ns"] or now) - row["created_ns"]) / 1e9,
        "cancellation_elapsed_s": ((row["verified_ns"] or now) - row["requested_ns"])
        / 1e9
        if row["requested_ns"]
        else None,
        "cancellation_unconfirmed": bool(row["requested_ns"] and group == "unresolved"),
        "actions": actions[group],
        "log_command": f"wedge job logs ROOT {row['job']} --attempt {row['number']}",
    }


def status(root: Path, batch: str, *, history: bool = False) -> Record:
    require(type(history) is bool, "history must be boolean")
    with transaction(root, reading=True) as db:
        data = definition(db, batch)
        now = time.time_ns()
        items = {r["series"]: task_detail(r, now) for r in latest(db, batch)}
        tasks = [items[m["series"]] for m in data["members"]]
        require(len(tasks) == len(items), "batch mapping changed")
        counts = {
            group: sum(i["group"] == group for i in tasks)
            for group in ("waiting", "running", "cancelling", "unresolved", "terminal")
        }
        # Validation is still work, but does not occupy a Slurm allocation.
        # Several fixed steps may refer to the same live scheduler record.
        live = {
            (t["token"], t["last"]["live"]["id"]): t["last"]["live"]["state"]
            for t in tasks
            if t["group"] not in ("unresolved", "terminal") and "live" in t["last"]
        }
        activity = {
            "slurm_running_allocations": sum(s == "RUNNING" for s in live.values()),
            "slurm_pending_allocations": sum(s == "PENDING" for s in live.values()),
            "slurm_other_allocations": sum(
                s not in ("RUNNING", "PENDING") for s in live.values()
            ),
            "validating_results": sum(
                t["phase"] == "validating" and t["group"] != "unresolved" for t in tasks
            ),
        }
        success = sum(t["state"] == "succeeded" for t in tasks)
        submissions = []
        for row in db.execute(
            """SELECT s.*,x.scheduler_id,x.received_ns,x.source,z.sent_ns,z.settings,z.argv
                           FROM submissions s LEFT JOIN calls z ON z.token=s.token
                           LEFT JOIN receipts x ON x.token=s.token WHERE s.batch=? ORDER BY s.number""",
            (batch,),
        ):
            item = dict(row)
            for key in ("request", "settings", "argv"):
                item[key] = parse_json(item[key]) if item[key] else None
            if history:
                item["attempts"] = [
                    {**dict(a), "evidence": parse_json(a["evidence"] or "{}")}
                    for a in db.execute(
                        """SELECT t.*,a.state,a.detail,v.verified_ns,v.evidence,r.id AS revision
                       FROM tasks t JOIN attempts a ON t.attempt=a.id
                       LEFT JOIN outcomes v ON v.attempt=t.attempt LEFT JOIN revisions r ON r.attempt=t.attempt
                       WHERE t.token=? ORDER BY t.idx""",
                        (row["token"],),
                    )
                ]
            submissions.append(item)
    return {
        "batch": batch,
        "project": data["project"],
        "expected": len(tasks),
        "counts": counts,
        "last_observed_activity": activity,
        "succeeded": success,
        "complete": success == len(tasks),
        "as_of_ns": now,
        "outstanding": len(tasks) - counts["terminal"],
        "tasks": tasks,
        "submissions": submissions,
    }


def listing(root: Path) -> list[Record]:
    with transaction(root, reading=True) as db:
        if not schema.scheduled(db):
            return []
        return [
            dict(row)
            for row in db.execute("""SELECT b.id AS batch,b.created_ns,
            MAX(s.number) AS rounds,COUNT(DISTINCT t.series) AS expected,
            SUM(a.ended IS NULL) AS outstanding FROM batches b JOIN submissions s ON b.id=s.batch
            JOIN tasks t ON t.token=s.token JOIN attempts a ON t.attempt=a.id
            GROUP BY b.id ORDER BY b.created_ns""")
        ]
