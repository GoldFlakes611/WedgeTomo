"""Fail-closed local coordinator. No automatic relaunch or adoption of orphan files."""

import contextlib
import json
import re
import sqlite3
import time
from pathlib import Path

from . import __version__, jobs, process_guard, schema
from .execution import Execution, Product, probe, probe_plan, stage_probe
from .geometry import require
from .recipes import SCIENTIFIC, Recipe
from .storage import (
    ACTIVE,
    Record,
    availability,
    digest,
    encode,
    locked,
    one,
    publish,
    regular,
    sync_dir,
    transaction,
    uid,
    verified,
)


def directory(root: Path, attempt: str) -> Path:
    require(re.fullmatch("[a-f0-9]{32}", attempt), "invalid attempt ID")
    d = root / "runs" / attempt
    require(
        not d.is_symlink() and not d.parent.is_symlink(), "unsafe attempt directory"
    )
    return d


def read_log(root: Path, attempt: str) -> str:
    path = directory(root, attempt) / "run.log"
    return path.read_text(errors="replace") if regular(path) else ""


def _check_recovery(root: Path, db: sqlite3.Connection) -> None:
    """A released lease on unfinished private work calls for reconciliation."""
    for row in db.execute(
        """SELECT a.id,a.job,a.snapshot FROM attempts a JOIN jobs j ON j.id=a.job
        WHERE a.state IN ('running','cancelling') AND j.kind IN ('process','science-set','sta')"""
    ):
        if "work_owner" not in json.loads(row["snapshot"]):
            continue
        lease = directory(root, row["id"]).with_suffix(".lock")
        require(regular(lease), f"missing lease for job {row['job']}, reconcile first")
        try:
            with locked(lease, blocking=False):
                raise ValueError(
                    f"unfinished work for job {row['job']}, reconcile first"
                )
        except BlockingIOError:
            continue


def inherited(root: Path, db: sqlite3.Connection, c: jobs.Definition) -> Record:
    if isinstance(c, Recipe):
        from .catalog import inherit

        return inherit(root, db, c)
    if not c.input:
        require(c.kind == "probe", "connect an input revision first")
        return {}
    jobs.check_pin(db, c)
    row = one(db, "SELECT * FROM revisions WHERE id=?", c.input)
    assets = {}
    for item in db.execute(
        "SELECT * FROM artifacts WHERE revision=? ORDER BY role", (c.input,)
    ):
        state = availability(root, item)
        require(
            state == "available", f"{item['role']} is {state}, regenerate or reconnect"
        )
        assets[item["role"]] = item["sha256"]
    require(assets, "no input artifacts")
    return {
        "revision": c.input,
        "kind": row["kind"],
        "metadata": json.loads(row["metadata"]),
        "digests": assets,
    }


def finish(
    db: sqlite3.Connection,
    root: Path,
    attempt: str,
    state: str,
    detail: str,
    captured: str | None = None,
) -> Record:
    row = one(db, f"SELECT * FROM attempts WHERE id=? AND {ACTIVE}", attempt)
    saved = json.loads(row["snapshot"])
    if saved.get("guarded"):
        process_guard.verify(directory(root, attempt))
    if "import_owner" in saved and state != "succeeded":
        from . import transfer

        transfer.discard(root, db, directory(root, attempt), saved)
    if "gpu" in saved:
        from . import gpu_lease

        gpu_lease.verify(directory(root, attempt), saved["gpu"]["board"]["uuid"])
    if "sta_gpu" in saved:
        from . import sta_reservation

        sta_reservation.verify(directory(root, attempt), saved["sta_gpu"])
    if "work_owner" in saved and state != "succeeded":
        from . import job_workspace, transfer

        work = directory(root, attempt)
        job_workspace.retire(work, saved)
        transfer.discard(root, db, work, saved)
    if row["state"] == "cancelling":
        require(state != "succeeded", "cancelled before publication")
        state = "cancelled"
    db.execute(
        "INSERT INTO logs VALUES(?,?)",
        (attempt, read_log(root, attempt) if captured is None else captured),
    )
    db.execute(
        "UPDATE attempts SET state=?,detail=?,ended=CURRENT_TIMESTAMP WHERE id=?",
        (state, detail, attempt),
    )
    return {
        "job": row["job"],
        "attempt": attempt,
        "number": row["number"],
        "state": state,
        "detail": detail,
    }


def reconcile(root: Path, job: int) -> Record:
    """The coordinator and each live native child inherit one flock lease."""
    jobs.check_number(job)
    with transaction(root) as db:
        row = one(
            db,
            "SELECT id,state,snapshot,number FROM attempts WHERE job=? ORDER BY number DESC LIMIT 1",
            job,
        )
        if row["state"] not in ("running", "cancelling"):
            if {"import_budget", "work_owner"}.intersection(
                json.loads(row["snapshot"])
            ):
                from .folders import recover_attempt

                recover_attempt(root, db, job, row["number"], row["id"])
            return {"id": row["id"], "state": row["state"]}
        attempt = row["id"]
        from .schema import scheduled_attempt

        require(
            not scheduled_attempt(db, attempt),
            "scheduler reconciliation requires the master",
        )
        if row["state"] == "cancelling" and json.loads(row["snapshot"]).get("guarded"):
            process_guard.request_stop(directory(root, attempt))
        lease = directory(root, attempt).with_suffix(".lock")
        require(regular(lease), "cannot prove inactivity, missing lease")
        try:
            with locked(lease, blocking=False), contextlib.ExitStack() as stack:
                saved = json.loads(row["snapshot"])
                if "sta_gpu" in saved:
                    from . import device, gpu_lease, sta_reservation

                    work = directory(root, attempt)
                    process_guard.verify(work)
                    try:
                        group = stack.enter_context(
                            sta_reservation.reserve(
                                work, saved["sta_gpu"], 0, recover=True
                            )
                        )
                        group.complete()
                    except device.ERRORS as exc:
                        raise gpu_lease.RecoveryPending(
                            f"STA device cleanup pending: {exc}"
                        ) from exc
                if "gpu" in saved:
                    from . import device, gpu_lease

                    # The attempt lock and complete supervisor record are
                    # prerequisites for treating this as a device-only issue.
                    process_guard.verify(directory(root, attempt))
                    try:
                        owner = stack.enter_context(
                            gpu_lease.reserve(
                                directory(root, attempt),
                                0,
                                0,
                                recover=saved["gpu"]["board"]["uuid"],
                            )
                        )
                        owner.complete()
                    except device.ERRORS as exc:
                        raise gpu_lease.RecoveryPending(
                            f"native group exited, GPU reconciliation pending: {exc}"
                        ) from exc
                result = finish(
                    db,
                    root,
                    attempt,
                    "interrupted",
                    "lease released without publication, private work removed"
                    if "work_owner" in saved
                    else "lease released without publication, staged files ignored",
                )
        except BlockingIOError as exc:
            raise ValueError("runner or child still active") from exc
    from .folders import project_attempt

    return project_attempt(root.resolve(), result)


def _plan(root: Path, c: jobs.Definition, attempt: str) -> Record:
    if isinstance(c, Recipe):
        from .workflow import plan as scientific_plan

        return scientific_plan(root, c, launch=True)
    if c.kind == "probe":
        return probe_plan(c, attempt)
    from .native import plan

    return plan(root, c)


def _execute(ctx: Execution, c: jobs.Definition) -> Product:
    if isinstance(c, Recipe):
        from .workflow import execute as scientific_execute

        return scientific_execute(ctx, c)
    if c.kind == "probe":
        stage_probe(ctx, c)
        return probe(ctx, c)
    from .native import execute

    return execute(ctx, c)


def _commit(
    ctx: Execution,
    c: jobs.Definition,
    product: Product,
    *,
    scheduler: Record | None = None,
) -> Record:
    ctx.check()
    ctx.check_capacity(final=True)
    ctx.check_log()
    ctx.check_receipts()
    expected = product.hashes
    with transaction(ctx.root) as db:
        row = one(db, "SELECT * FROM attempts WHERE id=?", ctx.attempt)
        require(row["state"] == "running", "cancelled before publication")
        if scheduler is not None:
            db.execute(
                "INSERT INTO outcomes VALUES(?,?,?)",
                (ctx.attempt, time.time_ns(), encode(scheduler)),
            )
        if c.kind != "probe":
            from . import metadata

            metadata.activate(ctx.root, db)
        owner = ctx.plan.get("work_owner") or ctx.plan.get("import_owner")
        rev = owner["revision"] if owner else uid()
        db.execute(
            "INSERT INTO revisions(id,kind,parent,attempt,metadata) VALUES(?,?,?,?,?)",
            (rev, product.kind, c.input, ctx.attempt, encode(product.metadata)),
        )
        if owner:
            from . import transfer

            if "work_owner" in ctx.plan:
                from . import job_workspace

                job_workspace.collect(ctx, product)
            transfer.publish(ctx, db, product)
            if c.kind == "intake" or "work_owner" in ctx.plan:
                # The directory move preserves the files used for readback.
                for role in product.files:
                    product.files[role] = ctx.root / "objects" / rev / role
        else:
            publish(ctx.root, db, rev, product.files)
        # The success state is provisional until the transaction exits. A
        # source or an earlier output can be lost during a later file copy.
        result = finish(
            db, ctx.root, ctx.attempt, "succeeded", "published", ctx.log_text()
        )
        ctx.check_receipts()
        ctx.check_log()
        revision = one(db, "SELECT * FROM revisions WHERE id=?", rev)
        stored = one(
            db,
            "SELECT snapshot,content FROM attempts JOIN logs ON logs.attempt=attempts.id "
            "WHERE attempts.id=? AND attempts.state='succeeded'",
            ctx.attempt,
        )
        require(
            revision["attempt"] == ctx.attempt
            and revision["parent"] == c.input
            and revision["kind"] == product.kind
            and revision["metadata"] == encode(product.metadata)
            and stored["snapshot"] == encode(ctx.plan)
            and stored["content"] == ctx.log_text(),
            "changed publication evidence",
        )
        actual = dict(
            db.execute("SELECT role,sha256 FROM artifacts WHERE revision=?", (rev,))
        )
        require(expected == actual, "artifact changed during publication")
        require(
            inherited(ctx.root, db, c) == ctx.plan["inherited"],
            "input changed while running",
        )
        if isinstance(c, Recipe):
            from .workflow import validate

            validate(ctx, db, rev, c, product)
            if "eligibility" in product.metadata:
                result["eligibility"] = product.metadata["eligibility"]
        elif c.kind == "probe":
            for role in actual:
                verified(ctx.root, db, rev, role)
        else:
            from .provenance import verify_publication

            verify_publication(ctx.root, db, revision)
        if c.kind != "probe":
            from .canonical import capture

            result["metadata_snapshot"] = metadata.store(
                ctx.root,
                db,
                capture(ctx.root, db, rev, product.payload),
                reserved="work_owner" in ctx.plan,
            )
        if "work_owner" in ctx.plan:
            job_workspace.retire(ctx.directory, ctx.plan)
        return {**result, "revision": rev}


def run(root: Path, job: int, *, retry: bool = False) -> Record:
    from .folders import project_attempt

    result = _run(root, job, retry=retry)
    return project_attempt(root.resolve(), result)


def _run(
    root: Path, job: int, *, retry: bool = False, ticket: str | None = None
) -> Record:
    require(type(retry) is bool, "retry must be boolean")
    root = root.resolve(strict=True)
    attempt = ticket if ticket is not None else uid()
    with transaction(root) as db:
        c = jobs.get(db, job)
        jobs.idle(db, job, ticket)
        if ticket is not None:
            queued = one(db, "SELECT * FROM local_queue WHERE ticket=?", ticket)
            require(
                queued["config"] == c.model_dump_json() and queued["retry"] == retry,
                "queued definition changed",
            )
        previous = db.execute(
            "SELECT number,state FROM attempts WHERE job=? ORDER BY number DESC LIMIT 1",
            (job,),
        ).fetchone()
        if retry:
            require(
                previous
                and previous["number"] > schema.boundary(db, job)
                and previous["state"] in ("failed", "cancelled", "interrupted"),
                "retry requires a failed, interrupted or cancelled attempt",
            )
        number = previous["number"] + 1 if previous else 1
        if c.kind == "process":
            from .dispatch import admit

            admit(db, job, number, retry)
    d = directory(root, attempt)
    with contextlib.ExitStack() as stack:
        # Plan after a concurrent producer has published its per-particle
        # index or released the incomplete private workspace.
        if (
            isinstance(c, Recipe)
            and c.kind == "sta"
            and c.parameters.get("operation") in ("relion-extract", "warp-extract")
        ):
            stack.enter_context(
                locked(root / "runs" / "sta-extraction.lock", create=True)
            )
        plan = _plan(root, c, attempt)
        reservation = None
        sta_group = None
        work_fd = None
        if c.kind == "sta":
            from . import capacity, sta_io

            stack.enter_context(sta_io.validation())
            memory = (plan["work_budget"]["working"] + capacity.MIB - 1) // capacity.MIB
            if ticket is not None:
                require(
                    queued["memory_mib"] >= memory,
                    f"underfunded STA reservation, request at least {memory} MiB",
                )
            if "sta_gpu" in plan:
                from . import sta_reservation

                if ticket is not None:
                    from . import local_queue

                    required = local_queue._demand(c.model_dump())
                    binding = sta_reservation.binding_from(plan["sta_gpu"])
                    require(
                        len(binding.boards) == required.get("gpus") == 1,
                        "local master requires one GPU, specify its ID or run directly",
                    )
                sta_group = stack.enter_context(
                    sta_reservation.reserve(d, plan["sta_gpu"], memory)
                )
        if c.kind in ("metadata-import", "intake"):
            from . import capacity, transfer

            stack.enter_context(capacity.writer(root))
            budget = capacity.ImportBudget(**plan["import_budget"])
            budget.check(root, budget.asset_bytes)
        if c.kind == "process":
            from . import profiles
            from .requests import Process

            profile = profiles.get(Process.model_validate(c.parameters).profile)
            if profile.hardware == profiles.GPU:
                from . import gpu_lease

                require(
                    profile.verdict == profiles.READY and plan["commands"],
                    "unqualified physical GPU operation",
                )
                try:
                    reservation = stack.enter_context(
                        gpu_lease.reserve(d, profile.memory_mib, profile.vram_mib)
                    )
                except BlockingIOError as conflict:
                    raise gpu_lease.Busy(
                        "GPU is reserved by another attempt"
                    ) from conflict
                plan["gpu"] = {
                    "profile": profile.key,
                    "board": reservation.board.record(),
                    "demand": profile.demand(),
                    "evidence": "NVML and CUPTI",
                }
        if "work_budget" in plan:
            from . import capacity

            work_fd = stack.enter_context(
                capacity.processing(root, **plan["work_budget"])
            )
        with transaction(root) as db:
            require(jobs.get(db, job) == c, "job changed, inspect and retry")
            jobs.idle(db, job, ticket)
            if c.kind == "process":
                admit(db, job, number, retry)
            data = inherited(root, db, c)
            if db.execute("SELECT 1 FROM job_folders WHERE job=?", (job,)).fetchone():
                from . import folders

                folders.ensure(root, db, job)
                plan["output"] = folders.path(db, job)
            if isinstance(c, Recipe):
                require(
                    data == plan["inherited"], "pinned inputs changed during planning"
                )
            if c.kind in ("metadata-import", "intake"):
                transfer.ready(db)
            if c.kind in SCIENTIFIC or c.kind in ("metadata-import", "intake"):
                _check_recovery(root, db)
            d.mkdir(mode=0o700)
            if c.kind in ("metadata-import", "intake"):
                plan["import_owner"] = transfer.prepare(root, d)
            elif c.kind in SCIENTIFIC:
                from . import job_workspace

                plan["work_owner"] = job_workspace.prepare(root, d)
            d.with_suffix(".processes").mkdir(mode=0o700)
            lockfile = d.with_suffix(".lock")
            lockfile.touch(mode=0o600, exist_ok=False)
            lease = stack.enter_context(locked(lockfile))
            require(
                one(
                    db,
                    "SELECT COALESCE(MAX(number),0)+1 FROM attempts WHERE job=?",
                    job,
                )[0]
                == number,
                "another attempt started, inspect before running",
            )

            sync_dir(d.parent)
            plan.update(
                guarded=True,
                inherited=data,
                requested=c.model_dump(),
                effective=c.effective(),
                resources=c.resources.model_dump(),
                workdir=d.relative_to(root).as_posix(),
                wedgetomo=__version__,
                attempt=attempt,
            )
            if ticket is not None:
                plan["local_queue"] = {
                    "ticket": ticket,
                    "memory_mib": queued["memory_mib"],
                    "submitted": queued["submitted"],
                }
                if reservation is not None:
                    require(
                        queued["memory_mib"] >= reservation.memory_mib,
                        "underfunded GPU reservation",
                    )
                    plan["local_queue"].update(gpus=1, vram_mib=reservation.vram_mib)
                if sta_group is not None:
                    plan["local_queue"].update(
                        gpus=len(sta_group.leases), vram_mib=sta_group.binding.vram_mib
                    )
                db.execute(
                    "UPDATE local_queue SET state='started' WHERE ticket=?", (ticket,)
                )
            db.execute(
                "INSERT INTO attempts(id,job,number,input,snapshot,state) VALUES(?,?,?,?,?,'running')",
                (attempt, job, number, c.input, encode(plan)),
            )
            if isinstance(c, Recipe):
                db.executemany(
                    "INSERT INTO attempt_roles VALUES(?,?,?)",
                    [(attempt, role, rid) for role, rid in c.pins.items()],
                )
        ctx = Execution(
            root,
            attempt,
            d,
            lease,
            plan,
            time.monotonic() + c.resources.timeout_s,
            gpu=reservation,
            sta_group=sta_group,
            work_fd=work_fd,
        )
        try:
            expected = (
                {d / "incoming"}
                if "import_owner" in plan or "work_owner" in plan
                else set()
            )
            require(set(d.iterdir()) == expected, "stale staging files")
            (d / "run.log").touch(mode=0o600, exist_ok=False)
            if reservation is not None:
                try:
                    reservation.start()
                    product = _execute(ctx, c)
                    require(
                        ctx.index == len(ctx.device_evidence) and ctx.index > 0,
                        "no verified GPU step",
                    )
                finally:
                    reservation.complete()
            elif sta_group is not None:
                try:
                    sta_group.start()
                    product = _execute(ctx, c)
                    require(
                        tuple(e["step"] for e in ctx.device_evidence)
                        == sta_group.steps,
                        "missing STA GPU activity",
                    )
                finally:
                    sta_group.complete()
            else:
                product = _execute(ctx, c)
            require(ctx.index == len(plan["commands"]), "missing native steps")
            result = _commit(ctx, c, product)
        except (Exception, KeyboardInterrupt) as exc:
            with transaction(root) as db:
                # The durable decision can precede an interrupted file install.
                # Entry to the transaction reconciles it before any retry.
                committed = db.execute(
                    """SELECT a.job,a.id AS attempt,a.number,a.state,a.detail,r.id AS revision
                     FROM attempts a JOIN revisions r ON r.attempt=a.id
                     WHERE a.id=? AND a.state='succeeded'""",
                    (attempt,),
                ).fetchone()
                if committed:
                    return dict(committed)
                return finish(
                    db,
                    root,
                    attempt,
                    "failed",
                    str(exc) or type(exc).__name__,
                    ctx.log_text(),
                )
        if "work_owner" in plan:
            return result
        # Only drop verified staging duplicates. Published copies and logs persist.
        for role, path in product.files.items():
            with contextlib.suppress(OSError):
                if (
                    path.resolve().is_relative_to(d)
                    and regular(path)
                    and digest(path) == product.hashes[role]
                ):
                    path.unlink()
        return result
