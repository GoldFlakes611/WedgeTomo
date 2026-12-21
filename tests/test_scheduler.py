"""Portable state and worker tests. Real Slurm qualification is a separate exercise."""

import json
import os
import shutil
import sqlite3
import subprocess
import time

import pytest
from pydantic import ValidationError

from wedgetomo import (
    batches,
    dispatch_files,
    jobs,
    local_queue,
    projects,
    runner,
    scheduler,
    schema,
    slurm,
    slurm_worker,
    storage,
    subsets,
)
from wedgetomo.lane import Batch
from wedgetomo.placement import Capacity, Pool

POOL = Pool(nodes=2, per_node=Capacity(cpus=1, memory_mib=768, gpus=2))


def definition(numbers=(2, 1), engine="probe", **updates):
    value = {
        "members": [{"job": n, "series": f"s{n}"} for n in numbers],
        "request": {
            "task": {"engine": engine, "memory_mib": 128},
            "tasks": len(numbers),
            "max_concurrent": min(2, len(numbers)),
            "wall_time_s": 121,
            "placement": {"mode": "array"},
            **updates,
        },
    }
    return Batch.model_validate(value)


@pytest.fixture
def scheduled(project, monkeypatch):
    for _ in range(2):
        jobs.create(project, jobs.Config(kind="probe"))
    monkeypatch.setattr(slurm, "owner", lambda: "wta")
    monkeypatch.setattr(slurm, "cluster", lambda: None)
    monkeypatch.setattr(slurm, "capacity", lambda: POOL)
    monkeypatch.setattr(slurm, "submit", lambda *args: (35, "35"))
    with local_queue.own(project):
        yield project


def reserve(root, spec=None):
    spec = spec or definition()
    return batches.submit(root, spec, batches.inspect(root, spec)["digest"])


@pytest.mark.parametrize("number", [True, 1.0, False, 0, 2**63, "1"])
def test_cancel_requires_a_positive_integer_target(scheduled, number):
    batch = reserve(scheduled)["batch"]
    with pytest.raises(ValueError, match="positive job"):
        batches.cancel(scheduled, batch, number)
    with storage.transaction(scheduled, reading=True) as db:
        assert not db.execute("SELECT 1 FROM cancellation_requests").fetchall()
    assert batches.cancel(scheduled, batch, 1)["outstanding"] == 1
    assert batches.status(scheduled, batch)["outstanding"] == 2


@pytest.mark.parametrize("selection", [[True], [1.0], [1, False], "", (), None])
def test_invalid_snapshot_selection_is_never_implicit(scheduled, selection):
    batch = reserve(scheduled)["batch"]
    with pytest.raises(ValueError, match="positive job|list of job"):
        subsets.freeze(scheduled, batch, selection)
    with storage.transaction(scheduled, reading=True) as db:
        assert not db.execute("SELECT 1 FROM subsets").fetchall()


@pytest.mark.parametrize("bad", ["", False, 0])
def test_invalid_retry_cannot_become_a_fresh_submission(scheduled, bad):
    spec = definition()
    preview = batches.inspect(scheduled, spec)
    with pytest.raises(ValueError, match="retry batch"):
        batches.submit(scheduled, spec, preview["digest"], retry_of=bad)
    assert not jobs.status(scheduled, 1)["attempts"]
    assert not jobs.status(scheduled, 2)["attempts"]
    batch = reserve(scheduled, spec)["batch"]
    with pytest.raises(ValueError, match="resource request"):
        subsets.retry(scheduled, batch, bad)


def test_preview_and_history_require_explicit_boolean_flags(scheduled, monkeypatch):
    monkeypatch.setattr(slurm, "capacity", lambda: pytest.fail("unexpected query"))
    with pytest.raises(ValueError, match="boolean"):
        batches.inspect(scheduled, definition(), live="false")
    batch = reserve(scheduled)["batch"]
    with pytest.raises(ValueError, match="boolean"):
        batches.status(scheduled, batch, history=1)


def launch(root, spec=None):
    info = reserve(root, spec)
    token = info["submission"]
    scheduler.cycle(root, token, False)
    row, tasks = scheduler.fetch(root, token)
    assert row["sent_ns"], (tasks, batches.status(root, info["batch"]))
    return info["batch"], row, tasks


def execute(root, row, index, monkeypatch):
    folder = dispatch_files.folder(root, row["token"])
    array = json.loads(row["settings"])["mode"] == "array"
    with monkeypatch.context() as patch:
        for name, value in {
            "SLURM_CLUSTER_NAME": "wtlab",
            "SLURM_JOB_NAME": "wt-" + row["token"],
            "SLURM_JOB_ID": str(35 + index),
            "SLURMD_NODENAME": "wt1",
        }.items():
            patch.setenv(name, value)
        if array:
            patch.setenv("SLURM_ARRAY_JOB_ID", "35")
            patch.setenv("SLURM_ARRAY_TASK_ID", str(index))
        return slurm_worker.main([str(folder / "manifest.json"), row["spec_sha256"]])


def record(row, index=0, **updates):
    array = json.loads(row["settings"])["mode"] == "array"
    submit = str(row["sent_ns"] // 10**9)
    record = {
        "id": f"35_{index}" if array else "35",
        "raw": str(35 + index),
        "name": "wt-" + row["token"],
        "owner": "wta",
        "cluster": "wtlab",
        "uid": str(os.geteuid()),
        "comment": "wt-" + row["token"],
        "account": "lab",
        "partition": "lab",
        "state": "COMPLETED",
        "submit": submit,
        "start": submit,
        "end": str(int(time.time())),
        "nodes": "wt1",
        "exit": "0:0",
        "resources": "billing=1,cpu=1,mem=128M,node=1",
    }
    return {**record, **updates}


def observe(root, row, patch, accounting=(), live=()):
    patch.setattr(
        slurm.Submission, "query", lambda _, history: accounting if history else live
    )
    scheduler.cycle(root, row["token"], False)


def test_mapping_and_interleaved_results(scheduled, monkeypatch):
    root = scheduled
    spec = definition()
    assert spec.settings(POOL)["effective_wall_time_s"] == 180
    assert "--array=0-1%2" in spec.settings(POOL)["sbatch"]
    batch, row, tasks = launch(root, spec)
    assert [t["job"] for t in tasks] == [2, 1]
    assert execute(root, row, 1, monkeypatch) == 0
    observe(root, row, monkeypatch, [record(row, 1)], [record(row, 0, state="RUNNING")])
    first = batches.status(root, batch)
    assert first["counts"] == dict(
        waiting=0, running=1, cancelling=0, unresolved=0, terminal=1
    ), first
    assert first["succeeded"] == 1 and not first["complete"], first
    assert first["last_observed_activity"]["slurm_running_allocations"] == 1
    assert first["last_observed_activity"]["validating_results"] == 0
    assert execute(root, row, 0, monkeypatch) == 0
    for _ in range(2):
        observe(root, row, monkeypatch, [record(row, 1), record(row, 0)])
    final = batches.status(root, batch, history=True)
    assert final["complete"] and final["outstanding"] == 0
    assert first["tasks"][1]["revision"] == final["tasks"][1]["revision"]
    for t in final["tasks"]:
        p = root / "objects" / t["revision"] / "result.json"
        assert json.loads(p.read_text())["attempt"] == t["attempt"]
        assert jobs.logs(root, t["job"])["log"].endswith("}\n")
    with storage.transaction(root, reading=True) as db:
        assert db.execute("SELECT COUNT(*) FROM revisions").fetchone()[0] == 2
        schema.check_queue(db)
    assert projects.inspect(root)["schema"] == 5


@pytest.mark.parametrize(
    "corrupt", ["missing", "wrong", "extra", "swap", "receipt", "manifest", "links"]
)
def test_quarantine(scheduled, monkeypatch, corrupt):
    root = scheduled
    batch, row, tasks = launch(root)
    for i in (0, 1):
        assert execute(root, row, i, monkeypatch) == 0
    folder = dispatch_files.folder(root, row["token"])
    p = runner.directory(root, tasks[0]["attempt"]) / "result.json"
    if corrupt == "missing":
        p.unlink()
    if corrupt == "wrong":
        p.write_text(p.read_text().replace("11", "12"))
    if corrupt == "extra":
        (p.parent / "extra").touch()
    if corrupt == "swap":
        (folder / "result-0.json").write_bytes((folder / "result-1.json").read_bytes())
    if corrupt == "receipt":
        (folder / "result-0.json").write_text('{"attempt":')
    if corrupt == "manifest":
        (folder / "manifest.json").chmod(0o600)
        (folder / "manifest.json").write_text("[]")
    if corrupt == "links":
        (root / "link").hardlink_to(p)
    observe(root, row, monkeypatch, [record(row, 1), record(row, 0)])
    final = batches.status(root, batch)
    assert final["succeeded"] == (0 if corrupt == "manifest" else 1)
    assert final["tasks"][0]["state"] == "failed" and not final["tasks"][0]["revision"]


def test_lost_receipt_and_delayed_evidence(scheduled, monkeypatch):
    sent = []

    def accepted(*args):
        sent.append(args)
        raise subprocess.TimeoutExpired("sbatch", 12)

    monkeypatch.setattr(slurm, "submit", accepted)
    batch, row, _ = launch(scheduled, definition((1,)))
    assert not row["scheduler_id"]
    with pytest.raises(ValueError, match="scheduler reconciliation"):
        runner.reconcile(scheduled, 1)
    with pytest.raises(ValueError, match="active"):
        reserve(scheduled, definition((1,)))
    observe(scheduled, row, monkeypatch)
    assert batches.status(scheduled, batch)["counts"]["unresolved"] == 1
    observe(scheduled, row, monkeypatch, [], [record(row, state="PENDING")])
    assert scheduler.fetch(scheduled, row["token"])[0]["scheduler_id"] == 35
    assert execute(scheduled, row, 0, monkeypatch) == 0
    observe(scheduled, row, monkeypatch, [record(row)])
    assert len(sent) == 1 and batches.status(scheduled, batch)["complete"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("owner", "wtb"),
        ("uid", "1"),
        ("comment", "other"),
        ("name", "job"),
        ("cluster", "other"),
        ("partition", "other"),
        ("account", "other"),
        ("submit", "0"),
        ("id", "36_1"),
        ("id", "35_5"),
        ("id", "35"),
        ("id", "35_[0-1]"),
        ("id", "35_0.batch"),
    ],
)
def test_unrelated_or_ambiguous_evidence(scheduled, monkeypatch, field, value):
    batch, row, _ = launch(scheduled)
    result = batches.cancel(scheduled, batch, 2)
    assert result["outstanding"] == 1

    def sentinel(*args):
        pytest.fail(f"unexpected cancellation {args}")

    monkeypatch.setattr(slurm.Submission, "cancel", sentinel)
    bad = record(row, 0, **{field: value})
    for _ in range(2):
        observe(scheduled, row, monkeypatch, [], [bad])
    item = batches.status(scheduled, batch)["tasks"][0]
    assert item["stale"] and item["cancellation_unconfirmed"] and item["error"]
    observe(scheduled, row, monkeypatch, [record(row), record(row)])
    assert "duplicate" in batches.status(scheduled, batch)["tasks"][0]["error"]


@pytest.mark.parametrize(
    "value", ["x|y", "x y", "%a", "-z", "$VAR", "lab;echo", "lab/../x", "ab\n", "ab*"]
)
def test_unsafe_lane_text(value):
    base = definition().model_dump()
    for name in ("cluster", "partition", "account", "qos", "constraint"):
        with pytest.raises(ValidationError):
            Batch.model_validate({**base, "site": {name: value}})


def test_invalid_and_mismatched_requests(scheduled):
    with pytest.raises(ValueError, match="duplicate job"):
        definition((1, 1))
    with pytest.raises(ValueError, match="task count"):
        definition(tasks=5)
    with pytest.raises(ValueError, match="two probes"):
        definition(max_concurrent=4)
    with pytest.raises(ValueError, match="one rank"):
        definition(task={"engine": "probe", "memory_mib": 32, "threads_per_rank": 2})
    with pytest.raises(ValueError, match="one host"):
        definition(task={"engine": "probe", "memory_mib": 128, "gpus": 4}).settings(
            POOL
        )
    with pytest.raises(ValueError, match="placement"):
        definition(
            placement={"mode": "local", "budget": {"cpus": 1, "memory_mib": 128}}
        )
    with pytest.raises(ValueError, match="preview changed"):
        batches.submit(scheduled, definition(), "0" * 64)
    assert batches.listing(scheduled) == []


def test_signed_rejection(scheduled, monkeypatch):
    def rejected(*args):
        raise slurm.Rejected("invalid account")

    monkeypatch.setattr(slurm, "submit", rejected)
    batch, _, _ = launch(scheduled)
    assert all(
        t["state"] == "failed" and "rejected" in t["detail"]
        for t in batches.status(scheduled, batch)["tasks"]
    )


def test_migration_is_transactional(scheduled):
    for index in range(len(schema.BATCH) + 1):
        with pytest.raises(InterruptedError), storage.transaction(scheduled) as db:
            for pos, sql in enumerate((*schema.BATCH, "PRAGMA user_version=5")):
                db.execute(sql)
                if pos == index:
                    raise InterruptedError
        with storage.transaction(scheduled, reading=True) as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 4
            assert not db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='batches'"
            ).fetchone()
    reserve(scheduled)
    with storage.transaction(scheduled) as db, pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE tasks SET idx=5")


def test_split_before_targeted_cancellation(scheduled, monkeypatch):
    _, row, _ = launch(scheduled)
    calls = []

    def fake(*args):
        calls.append(args)
        return (
            f"JobName=wt-{row['token']} Comment=wt-{row['token']} UserId=wta({os.geteuid()}) "
            f"Account=lab Partition=lab SubmitTime={row['sent_ns'] // 10**9} Restarts=0 "
            "ArrayJobId=35 ArrayTaskId=1 JobState=PENDING"
        )

    monkeypatch.setattr(slurm, "command", fake)
    target = slurm.Submission(
        row["token"], "wta", os.geteuid(), row["sent_ns"], definition(), 35
    )
    target.cancel(record(row, 1, state="PENDING"))
    assert calls[1] == ("scontrol", "hold", "35_1")
    assert calls[0] == calls[2] and calls[-1] == ("scancel", "35_1")


def test_snapshot_and_selective_retry(scheduled, monkeypatch, tmp_path):
    from wedgetomo import retention

    root = scheduled
    batch, row, tasks = launch(root)
    assert execute(root, row, 1, monkeypatch) == 0
    observe(root, row, monkeypatch, [record(row, 1)], [record(row, 0, state="RUNNING")])
    with pytest.raises(ValueError, match="confirmed"):
        subsets.retry(root, batch, None)
    with pytest.raises(ValueError, match="no validated"):
        subsets.freeze(root, batch, [2])
    # A real success exists. Numeric aliases must not acquire an unintended pin.
    for bad in ([True], [1.0], ""):
        with pytest.raises(ValueError, match="positive job|list of job"):
            subsets.freeze(root, batch, bad)
    with storage.transaction(root, reading=True) as db:
        assert not db.execute("SELECT 1 FROM subset_pins").fetchall()
    snap = subsets.freeze(root, batch, [])
    assert not snap["complete"] and snap["missing"] == ["s2"] and snap["failed"] == {}
    subset = snap["snapshot"]
    actual = snap["products"]["s1"]
    revision = actual["revision"]
    assert retention.clear(root, revision)["snapshots"] == [subset]
    with pytest.raises(ValueError, match="pinned snapshot"):
        retention.clear(root, revision, apply=True)
    copy = tmp_path / "outside"
    assert subsets.export(root, subset, copy)["products"] == snap["products"]
    assert (
        storage.digest(copy / revision / "result.json")
        == actual["artifacts"]["result.json"]
    )
    with pytest.raises(FileExistsError):
        subsets.export(root, subset, copy)
    consumer = subsets.consume(root, subset)["consumers"][0]
    run = runner.run(root, consumer["job"])
    assert run["state"] == "succeeded", run
    output = json.loads(
        (root / "objects" / run["revision"] / "result.json").read_text()
    )
    assert (
        output["input"] == revision
        and output["input_sha256"] == actual["artifacts"]["result.json"]
    )
    observe(root, row, monkeypatch, [record(row, 1), record(row, 0, state="TIMEOUT")])
    with pytest.raises(ValueError, match="resource request"):
        subsets.retry(root, batch, False)
    request = definition(
        (2,), wall_time_s=300, task={"engine": "probe", "memory_mib": 256}
    ).request
    spec = subsets.retry(root, batch, request)
    assert [m.job for m in spec.members] == [2]
    info = batches.submit(
        root, spec, batches.inspect(root, spec)["digest"], retry_of=batch
    )
    scheduler.cycle(root, info["submission"], False)
    newer, retries = scheduler.fetch(root, info["submission"])
    assert len(retries) == 1 and retries[0]["attempt"] != tasks[0]["attempt"]
    assert execute(root, newer, 0, monkeypatch) == 0
    observe(
        root, newer, monkeypatch, [record(newer, 0, resources="cpu=1,mem=256M,node=1")]
    )
    status = batches.status(root, batch, history=True)
    assert status["complete"] and status["tasks"][1]["revision"] == revision, status
    assert subsets.inspect(root, subset) == snap
    assert len(jobs.status(root, 2)["attempts"]) == 2
    assert len(jobs.status(root, 1)["attempts"]) == 1
    assert jobs.status(root, consumer["job"])["config"]["input"] == revision
    with pytest.raises(ValueError, match="pinned input"):
        jobs.change(root, consumer["job"], jobs.Config(kind="probe"))
    with storage.transaction(root, reading=True) as db:
        schema.check_queue(db)
    with pytest.raises(ValueError, match="nothing left"):
        subsets.retry(root, batch, None)


def test_foreign_cluster_environment(monkeypatch):
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "other")
    with pytest.raises(ValueError, match="wrong worker cluster"):
        slurm_worker.cluster_name()
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "(null)")
    monkeypatch.setattr(
        os, "uname", lambda: os.uname_result(("Linux", "other", "6", "", "x86_64"))
    )
    with pytest.raises(ValueError, match="wrong worker cluster"):
        slurm_worker.cluster_name()


@pytest.mark.parametrize("change", ["account", "product", "missing", "cleared"])
def test_retry_rechecks_retained_outputs_and_site_at_commit(
    scheduled, monkeypatch, change
):
    from wedgetomo import retention

    root = scheduled
    batch, row, _ = launch(root)
    assert execute(root, row, 0, monkeypatch) == 0
    observe(root, row, monkeypatch, [record(row, 0), record(row, 1, state="TIMEOUT")])
    proposal = subsets.retry(root, batch, None)
    before = batches.status(root, batch)
    success = before["tasks"][0]["revision"]
    path = root / "objects" / success / "result.json"
    original = path.read_bytes()
    if change == "account":
        body = proposal.model_dump()
        body["site"]["account"] = "another"
        proposal = Batch.model_validate(body)
    preview = batches.inspect(root, proposal)
    if change == "product":
        path.write_bytes(original.replace(b"11", b"12"))
        assert path.read_bytes() != original
    elif change == "missing":
        path.unlink()
    elif change == "cleared":
        retention.clear(root, success, apply=True)
    with pytest.raises(ValueError, match="site|damaged|missing|removed"):
        batches.submit(root, proposal, preview["digest"], retry_of=batch)
    assert len(batches.status(root, batch)["submissions"]) == 1
    assert all(len(jobs.status(root, n)["attempts"]) == 1 for n in (1, 2))
    with storage.transaction(root, reading=True) as db:
        schema.check_queue(db)


def test_python_batch_revalidates_a_mutated_member_list(scheduled):
    spec = definition()
    spec.members.pop()
    with pytest.raises(ValueError, match="task count"):
        batches.inspect(scheduled, spec)


def test_late_product_and_rejection_of_change(scheduled, monkeypatch):
    batch, row, tasks = launch(scheduled)

    def race(folder, index):
        # The worker has checked the marker but hasn't started its command yet.
        existed = (folder / f"stop-{index}").exists()
        batches.cancel(scheduled, batch, 1)
        return existed

    monkeypatch.setattr(slurm_worker, "stop", race)
    assert execute(scheduled, row, 1, monkeypatch) == 0
    observe(
        scheduled,
        row,
        monkeypatch,
        [record(row, 1), record(row, 0, state="CANCELLED by 1000")],
    )
    status = batches.status(scheduled, batch)
    assert not status["succeeded"] and status["tasks"][1]["state"] == "interrupted"
    assert not any((scheduled / "objects").iterdir())
    jobs.change(scheduled, 1, jobs.Config(kind="probe", parameters={"delay_s": 0.15}))
    with pytest.raises(ValueError, match="changed since"):
        subsets.retry(scheduled, batch, None)


def test_detached_older_revision_clear_waits_for_verified_termination(
    project, monkeypatch
):
    from wedgetomo import retention
    from wedgetomo.reset import reset

    jobs.create(project, jobs.Config(kind="probe"))
    revision = runner.run(project, 1)["revision"]
    original = project / "objects" / revision / "result.json"
    data = original.read_bytes()
    monkeypatch.setattr(slurm, "owner", lambda: "wta")
    monkeypatch.setattr(slurm, "cluster", lambda: None)
    monkeypatch.setattr(slurm, "capacity", lambda: POOL)
    monkeypatch.setattr(slurm, "submit", lambda *args: (35, "35"))
    with local_queue.own(project):
        batch, row, _ = launch(project, definition((1,)))
        batches.cancel(project, batch, 1)
    # No live master holds a writer lease. A direct legacy CLI caller still
    # cannot clean up this job while its next attempt is unconfirmed.
    assert retention.clear(project, revision)["status"] == "available"
    with pytest.raises(ValueError, match="active or uncertain"):
        reset(project, 1, apply=True)
    with pytest.raises(ValueError, match="active or uncertain"):
        retention.clear(project, revision, apply=True)
    assert original.read_bytes() == data
    with local_queue.own(project):
        observe(project, row, monkeypatch, [record(row, state="CANCELLED by 1000")])
    assert not batches.status(project, batch)["outstanding"]
    assert retention.clear(project, revision, apply=True)["status"] == "removed"


def test_pending_cancellation_stops_process_without_controller(scheduled, monkeypatch):
    batch, row, tasks = launch(scheduled)
    assert batches.cancel(scheduled, batch, 1)["pending_stop_markers"] == []
    folder = dispatch_files.folder(scheduled, row["token"])
    assert (folder / "stop-1").read_text() == row["token"]
    assert not (folder / "stop-0").exists()
    assert execute(scheduled, row, 1, monkeypatch) == 1
    assert not (
        runner.directory(scheduled, tasks[1]["attempt"]) / "result.json"
    ).exists()
    assert execute(scheduled, row, 0, monkeypatch) == 0
    observe(scheduled, row, monkeypatch)
    assert batches.status(scheduled, batch)["counts"]["cancelling"] == 1
    observe(
        scheduled,
        row,
        monkeypatch,
        [record(row, 1, state="FAILED", exit="1:0"), record(row)],
    )
    result = batches.status(scheduled, batch)
    assert [t["state"] for t in result["tasks"]] == ["succeeded", "cancelled"]
    assert result["tasks"][1]["detail"] == "cancelled before worker launch"


def completed_fixed_step(root, monkeypatch, *, late=False):
    spec = definition(
        placement={
            "mode": "fixed",
            "allocation": {
                "nodes": 2,
                "per_node": {"cpus": 1, "memory_mib": 128, "gpus": 0},
            },
        }
    )
    batch, row, tasks = launch(root, spec)
    task = tasks[0]
    folder = dispatch_files.folder(root, row["token"])
    # A coordinator can receive the cancellation after a valid step has
    # finished but before the enclosing allocation's other steps terminate.
    with monkeypatch.context() as worker:
        for name, value in {
            "SLURM_CLUSTER_NAME": "wtlab",
            "SLURM_JOB_NAME": "wt-" + task["attempt"],
            "SLURM_JOB_ID": "35",
            "SLURM_STEP_ID": "4",
            "SLURM_STEP_GPUS": "",
            "SLURMD_NODENAME": "wt1",
        }.items():
            worker.setenv(name, value)
        if late:
            invoke = slurm_worker.invoke

            def race(*args, **kwargs):
                result = invoke(*args, **kwargs)
                batches.cancel(root, batch)
                return result

            worker.setattr(slurm_worker, "invoke", race)
        assert (
            slurm_worker.main([str(folder / "manifest.json"), row["spec_sha256"], "0"])
            == 0
        )
    slurm_worker.write_new(
        folder / "step-0.json",
        {
            "index": 0,
            "attempt": task["attempt"],
            "exit": 0,
            "ended_ns": time.time_ns(),
        },
    )
    step = record(row, id="35.4", raw="35.4", name="wt-" + task["attempt"])
    parent = record(
        row,
        nodes="wt[1-2]",
        resources="cpu=2,mem=256M,node=2",
        state="CANCELLED by 1000",
        exit="0:0",
    )
    return batch, row, parent, step


@pytest.mark.parametrize(
    "failure", ["CANCELLED by 1000", "TIMEOUT", "FAILED", "NODE_FAIL"]
)
def test_preserve_completed_fixed_step(scheduled, monkeypatch, failure):
    batch, row, parent, step = completed_fixed_step(scheduled, monkeypatch)
    parent["state"] = failure
    cancelled = failure.startswith("CANCELLED")
    if cancelled:
        assert batches.cancel(scheduled, batch)["outstanding"] == 2
    monkeypatch.setattr(slurm.Submission, "steps", lambda self, parent: [step])
    observe(scheduled, row, monkeypatch, [parent])
    result = batches.status(scheduled, batch, history=True)
    assert [t["state"] for t in result["tasks"]] == [
        "succeeded",
        "cancelled" if cancelled else "failed",
    ]
    assert (
        result["succeeded"] == 1
        and not result["complete"]
        and not result["outstanding"]
    )
    evidence = result["submissions"][0]["attempts"][0]["evidence"]
    assert evidence["accounting"]["state"] == failure
    assert evidence["step"]["id"] == "35.4"
    if cancelled:
        assert evidence["cancellation"] == "already completed"
    assert [m.job for m in subsets.retry(scheduled, batch, None).members] == [1]
    observe(scheduled, row, monkeypatch, [parent])
    assert (
        batches.status(scheduled, batch)["tasks"][0]["revision"]
        == result["tasks"][0]["revision"]
    )


@pytest.mark.parametrize("delay", ["missing", "no-end", "conflict"])
def test_missing_completed_step_after_parent_cancel(scheduled, monkeypatch, delay):
    batch, row, parent, step = completed_fixed_step(scheduled, monkeypatch)
    batches.cancel(scheduled, batch)
    rows = {}
    if delay == "no-end":
        rows[step["name"]] = {**step, "end": "Unknown"}
    if delay == "conflict":
        rows[step["name"]] = step
        rows["wt-other"] = {**step, "name": "wt-other"}
    monkeypatch.setattr(
        slurm.Submission, "steps", lambda self, parent: list(rows.values())
    )
    observe(scheduled, row, monkeypatch, [parent])
    result = batches.status(scheduled, batch)
    assert result["counts"]["unresolved"] == 1
    assert result["tasks"][0]["cancellation_unconfirmed"]
    assert result["tasks"][1]["state"] == "cancelled"
    with pytest.raises(ValueError, match="wait for confirmed"):
        subsets.retry(scheduled, batch, None)
    rows.clear()
    rows[step["name"]] = step
    observe(scheduled, row, monkeypatch, [parent])
    assert batches.status(scheduled, batch)["succeeded"] == 1


@pytest.mark.parametrize(
    "case",
    [
        "late",
        "bad-output",
        "wrong-step",
        "step-time",
        "missing-report",
        "stale-receipt",
    ],
)
def test_reject_invalid_step_after_parent_cancel(scheduled, monkeypatch, case):
    batch, row, parent, step = completed_fixed_step(
        scheduled, monkeypatch, late=case == "late"
    )
    batches.cancel(scheduled, batch)
    folder = dispatch_files.folder(scheduled, row["token"])
    if case == "bad-output":
        attempt = step["name"].removeprefix("wt-")
        (runner.directory(scheduled, attempt) / "result.json").write_bytes(b"{}")
    if case == "wrong-step":
        # The scheduler agrees internally but disagrees with the worker.
        step["id"] = step["raw"] = "35.5"
    if case == "step-time":
        # An ordered interval that excludes the worker fails validation.
        # Reversed or incomplete accounting stays unresolved (tested below).
        later = int(parent["end"]) + 5
        monkeypatch.setattr(time, "time_ns", lambda: (later + 1) * 10**9)
        step["start"] = step["end"] = parent["end"] = str(later)
    if case == "missing-report":
        (folder / "step-0.json").unlink()
    if case == "stale-receipt":
        path = folder / "result-0.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "series": "other"}))
    monkeypatch.setattr(slurm.Submission, "steps", lambda self, parent: [step])
    observe(scheduled, row, monkeypatch, [parent])
    result = batches.status(scheduled, batch)
    first = result["tasks"][0]
    assert not first["revision"] and "quarantined" in first["detail"]
    assert first["state"] == ("interrupted" if case == "late" else "failed")
    assert result["tasks"][1]["state"] == "cancelled"


@pytest.mark.parametrize(
    "case",
    [
        "stopped",
        "same-second",
        "wrong-step",
        "bad-marker",
        "wrong-exit",
        "unmatched-signal",
        "early-end",
        "late-start",
        "wrong-report",
        "bad-report-exit",
        "uncancelled-parent",
        "worker-after-parent",
    ],
)
def test_stopped_step_during_parent_teardown(scheduled, monkeypatch, case):
    batch, row, parent, step = completed_fixed_step(scheduled, monkeypatch, late=True)
    folder = dispatch_files.folder(scheduled, row["token"])
    # Slurm can close the cancelled allocation before the step exits.
    # The batch process then cannot record the return from srun.
    (folder / "step-0.json").unlink()
    result = folder / "result-0.json"
    info = json.loads(result.read_text())
    end = info["finished_ns"] // 10**9
    parent["end"] = str(end)
    finish = end if case == "same-second" else end + 1
    info.update(
        exit=-15,
        detail="task cancelled",
        finished_ns=info["finished_ns"] + (finish - end) * 10**9,
    )
    monkeypatch.setattr(time, "time_ns", lambda: (end + 2) * 10**9)
    step.update(state="FAILED", exit="1:0", end=str(finish))
    if case == "wrong-step":
        step["id"] = step["raw"] = "35.8"
    if case == "bad-marker":
        (folder / "stop-0").unlink()
        (folder / "stop-0").write_text("other")
    if case == "wrong-exit":
        step["exit"] = "8:0"
    if case == "unmatched-signal":
        info["exit"] = -11
    if case == "early-end":
        step["end"] = str(end)
    if case == "late-start":
        # The worker claims to have started before a valid step.
        step["start"] = parent["end"] = str(finish)
    if case == "wrong-report":
        (folder / "step-0.json").write_text(
            json.dumps({"index": 0, "attempt": "wrong", "exit": 1})
        )
    if case == "bad-report-exit":
        (folder / "step-0.json").write_text(
            json.dumps({"index": 0, "attempt": info["attempt"], "exit": "1"})
        )
    if case == "uncancelled-parent":
        parent["state"] = "FAILED"
    if case == "worker-after-parent":
        info["started_ns"] = info["finished_ns"]
    result.write_text(json.dumps(info))
    monkeypatch.setattr(slurm.Submission, "steps", lambda self, parent: [step])
    observe(scheduled, row, monkeypatch, [parent])
    status = batches.status(scheduled, batch, history=True)
    first = status["tasks"][0]
    assert not first["revision"] and not status["outstanding"]
    evidence = status["submissions"][0]["attempts"][0]["evidence"]
    assert evidence["step"]["state"] == "FAILED"
    if case in ("stopped", "same-second"):
        assert first["state"] == "cancelled"
        assert first["detail"] == "task cancelled"
        assert evidence["worker"] == info
    else:
        assert first["state"] == "failed"
        assert "worker_cancellation_unverified" in evidence


def cooperative_pair(root, monkeypatch):
    """One finished step and one that verified its stop marker before launch."""
    batch, row, parent, done = completed_fixed_step(root, monkeypatch)
    batches.cancel(root, batch)
    _, tasks = scheduler.fetch(root, row["token"])
    attempt = tasks[1]["attempt"]
    folder = dispatch_files.folder(root, row["token"])
    with monkeypatch.context() as worker:
        for name, value in {
            "SLURM_CLUSTER_NAME": "wtlab",
            "SLURM_JOB_NAME": "wt-" + attempt,
            "SLURM_JOB_ID": "35",
            "SLURM_STEP_ID": "9",
            "SLURM_STEP_GPUS": "",
            "SLURMD_NODENAME": "wt2",
        }.items():
            worker.setenv(name, value)
        assert (
            slurm_worker.main([str(folder / "manifest.json"), row["spec_sha256"], "1"])
            == 1
        )
    slurm_worker.write_new(
        folder / "step-1.json",
        {"index": 1, "attempt": attempt, "exit": 1, "ended_ns": time.time_ns()},
    )
    stopped = record(
        row,
        id="35.9",
        raw="35.9",
        name="wt-" + attempt,
        state="FAILED",
        exit="1:0",
        nodes="wt2",
    )
    parent.update(state="COMPLETED", end=stopped["end"])
    return batch, row, parent, [done, stopped]


@pytest.mark.parametrize(
    "case",
    [
        "live",
        "different-terminal",
        "exit",
        "start",
        "end",
        "raw",
        "submit",
        "owner",
        "resources",
        "nodes",
        "missing",
        "duplicate",
        "offline",
        "both-raw",
        "both-reversed",
        "both-unknown",
        "both-future",
        "cancelled",
    ],
)
def test_fixed_parent_history_must_be_consistent(scheduled, monkeypatch, case):
    from wedgetomo.reset import reset

    batch, row, parent, steps = cooperative_pair(scheduled, monkeypatch)
    if case == "cancelled":
        parent.update(state="CANCELLED by 1000", exit="0:15")
    first = parent.copy()
    second = parent.copy()
    if case.startswith("both-"):
        for record in (first, second):
            if case == "both-raw":
                record["raw"] = "36"
            elif case == "both-reversed":
                record["end"] = str(int(record["start"]) - 1)
            elif case == "both-future":
                record["end"] = str(int(record["end"]) + 600)
            else:
                record.update(state="CANCELLED", start="Unknown")
    elif case == "live":
        second.update(state="RUNNING", end="Unknown", comment="")
    elif case == "different-terminal":
        second.update(state="FAILED", exit="1:0")
    elif case == "cancelled":
        second.update(state="CANCELLED", exit="0:0")
    elif case == "submit":
        second["submit"] = str(int(parent["submit"]) - 1)
    elif case not in ("missing", "duplicate", "offline"):
        second[case] = {
            "exit": "1:0",
            "start": "Unknown",
            "end": "Unknown",
            "raw": "36",
            "owner": "wtb",
            "resources": "cpu=1,mem=128M,node=1",
            "nodes": "wt2",
        }[case]

    recovered = False

    def response(binary, *args):
        if binary == "squeue":
            return ""
        assert binary == "sacct"
        if "-nPX" in args:
            records = [parent if recovered else first]
        elif recovered:
            # The parent need not be first, and the steps may be reordered.
            records = [steps[1], parent, steps[0]]
        else:
            if case == "offline":
                raise TimeoutError("step accounting offline")
            n = {"missing": 0, "duplicate": 2}.get(case, 1)
            records = [second] * n + steps
        return "\n".join("|".join(r[k] for k in slurm.HISTORY) for r in records)

    monkeypatch.setattr(slurm, "command", response)
    for count in (1, 2):
        scheduler.cycle(scheduled, row["token"], False)
        report = batches.status(scheduled, batch)
        assert report["outstanding"] == 2 and not report["succeeded"]
        for task in report["tasks"]:
            assert task["group"] == "unresolved" and task["cancellation_unconfirmed"]
            assert not task["revision"] and not task["verified_ns"]
            assert "allocation" in task["error"]
        with storage.transaction(scheduled, reading=True) as db:
            assert db.execute("SELECT misses FROM contacts").fetchone()[0] == count
        with pytest.raises(ValueError, match="wait for confirmed"):
            subsets.retry(scheduled, batch, None)
        with pytest.raises(ValueError, match="active or uncertain"):
            reset(scheduled, 1, apply=True)
    assert scheduler.recheck(scheduled, batch)["checking"] == [row["token"]]
    recovered = True
    scheduler.cycle(scheduled, row["token"], False)
    result = batches.status(scheduled, batch)
    assert [t["state"] for t in result["tasks"]] == ["succeeded", "cancelled"]
    assert not result["outstanding"] and result["succeeded"] == 1
    assert [m.job for m in subsets.retry(scheduled, batch, None).members] == [1]
    with storage.transaction(scheduled, reading=True) as db:
        assert db.execute("SELECT misses FROM contacts").fetchone()[0] == 0


@pytest.mark.parametrize("affected", [0, 1])
@pytest.mark.parametrize("parent_state", ["COMPLETED", "CANCELLED by 1000"])
@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "duplicate-raw",
        "duplicate-name",
        "malformed-duplicate",
        "nonterminal",
        "wrong-raw",
        "owner",
        "account",
        "cluster",
        "missing-exit",
        "start",
        "end",
        "inverted",
        "before",
        "after",
    ],
)
def test_incomplete_fixed_step_rechecks_only_affected_member(
    scheduled, monkeypatch, affected, parent_state, case
):
    from wedgetomo.reset import reset

    batch, row, parent, steps = cooperative_pair(scheduled, monkeypatch)
    parent["state"] = parent_state
    observed = [dict(step) for step in steps]
    item = observed[affected]
    if case == "duplicate-name":
        observed.append({**item, "id": "35.3", "raw": "35.3"})
    elif case == "malformed-duplicate":
        observed.append({**item, "id": "35.other", "raw": "35.other"})
    elif case == "nonterminal":
        item.update(state="RUNNING", end="Unknown")
    elif case in ("owner", "account", "cluster"):
        item[case] = "different"
    elif case == "missing-exit":
        item["exit"] = ""
    elif case.startswith("duplicate"):
        extra = {**item, "name": "wt-" + "a" * 32}
        if case == "duplicate-raw":
            extra["id"] = "35.3"
        observed.append(extra)
    elif case == "wrong-raw":
        item["raw"] = "35.3"
    elif case == "inverted":
        item["start"] = str(int(item["end"]) + 10)
    elif case == "before":
        item.update(
            start=str(int(parent["start"]) - 8), end=str(int(parent["start"]) - 4)
        )
    elif case == "after":
        item.update(start=str(int(parent["end"]) + 1), end=str(int(parent["end"]) + 2))
    else:
        item[case] = "Unknown"

    def history(binary, *args):
        assert binary == "sacct" and "35" in args
        return "\n".join(
            "|".join(record[key] for key in slurm.HISTORY)
            for record in [parent, *observed]
        )

    monkeypatch.setattr(slurm, "command", history)
    expected = ["succeeded", "cancelled"]
    for _ in range(2):
        observe(scheduled, row, monkeypatch, [parent])
        report = batches.status(scheduled, batch)
        suspect = report["tasks"][affected]
        sibling = report["tasks"][1 - affected]
        assert report["outstanding"] == 1 and suspect["group"] == "unresolved"
        assert suspect["cancellation_unconfirmed"] and not suspect["revision"]
        assert sibling["state"] == expected[1 - affected]
        with pytest.raises(ValueError, match="wait for confirmed"):
            subsets.retry(scheduled, batch, None)
        with pytest.raises(ValueError, match="active or uncertain"):
            reset(scheduled, suspect["job"], apply=True)
        reply = scheduler.recheck(scheduled, batch)
        assert reply["checking"] == [row["token"]] and not reply["resubmitted"]
    observed[:] = steps
    observe(scheduled, row, monkeypatch, [parent])
    result = batches.status(scheduled, batch)
    assert [t["state"] for t in result["tasks"]] == expected
    assert not result["outstanding"] and result["succeeded"] == 1
    assert result["tasks"][1 - affected]["verified_ns"] == sibling["verified_ns"]
    assert not scheduler.recheck(scheduled, batch)["checking"]
    assert [m.job for m in subsets.retry(scheduled, batch, None).members] == [1]


@pytest.mark.parametrize("affected", [0, 1])
def test_completed_parent_does_not_extend_step_times(scheduled, monkeypatch, affected):
    batch, row, parent, steps = cooperative_pair(scheduled, monkeypatch)
    # Even valid-looking parent times cannot enlarge the worker's own interval.
    later = int(parent["end"]) + 5
    monkeypatch.setattr(time, "time_ns", lambda: (later + 1) * 10**9)
    parent["end"] = str(later)
    steps[affected].update(start=str(later - 1), end=str(later))
    monkeypatch.setattr(slurm.Submission, "steps", lambda self, parent: steps)
    observe(scheduled, row, monkeypatch, [parent])
    first, second = batches.status(scheduled, batch)["tasks"]
    assert first["state"] == ("failed" if affected == 0 else "succeeded")
    assert second["state"] == ("failed" if affected == 1 else "cancelled")
    assert not (first, second)[affected]["revision"]


@pytest.mark.parametrize("case", ["wrong-exit", "wrong-signal"])
def test_unexpected_stop_exit_under_completed_parent(scheduled, monkeypatch, case):
    batch, row, parent, steps = cooperative_pair(scheduled, monkeypatch)
    if case == "wrong-exit":
        steps[1]["exit"] = "8:0"
    else:
        receipt = dispatch_files.folder(scheduled, row["token"]) / "result-1.json"
        contents = json.loads(receipt.read_text())
        contents.update(exit=-11, detail="task cancelled")
        receipt.write_text(json.dumps(contents))
    monkeypatch.setattr(slurm.Submission, "steps", lambda self, parent: steps)
    observe(scheduled, row, monkeypatch, [parent])
    result = batches.status(scheduled, batch, history=True)
    assert [t["state"] for t in result["tasks"]] == ["succeeded", "failed"]
    second = result["submissions"][0]["attempts"][1]["evidence"]
    assert "worker_cancellation_unverified" in second


def test_never_started_fixed_allocation_cancelled(scheduled, monkeypatch):
    spec = definition(
        placement={
            "mode": "fixed",
            "allocation": {
                "nodes": 2,
                "per_node": {"cpus": 1, "memory_mib": 128, "gpus": 0},
            },
        }
    )
    batch, row, _ = launch(scheduled, spec)
    batches.cancel(scheduled, batch)
    monkeypatch.setattr(
        slurm.Submission, "steps", lambda self, parent: pytest.fail("no started steps")
    )
    parent = record(
        row,
        state="CANCELLED by 1000",
        start="Unknown",
        nodes="None assigned",
        resources="",
    )
    observe(scheduled, row, monkeypatch, [parent])
    assert [t["state"] for t in batches.status(scheduled, batch)["tasks"]] == [
        "cancelled",
        "cancelled",
    ]


def test_missing_step_is_not_proof_of_termination(scheduled, monkeypatch):
    spec = definition(
        placement={
            "mode": "fixed",
            "allocation": {
                "nodes": 2,
                "per_node": {"cpus": 1, "memory_mib": 128, "gpus": 0},
            },
        }
    )
    batch, row, tasks = launch(scheduled, spec)
    batches.cancel(scheduled, batch, 2)
    monkeypatch.setattr(slurm.Submission, "steps", lambda self, parent: [])
    finished = record(row, nodes="wt[1-2]", resources="cpu=2,mem=256M,node=2")
    observe(scheduled, row, monkeypatch, [finished])
    result = batches.status(scheduled, batch)
    assert result["counts"]["unresolved"] == 2
    assert result["tasks"][0]["cancellation_unconfirmed"]
    assert all("step accounting" in t["error"] for t in result["tasks"])
    folder = dispatch_files.folder(scheduled, row["token"])
    slurm_worker.write_new(
        folder / "step-0.json",
        {
            "index": 0,
            "attempt": tasks[0]["attempt"],
            "skipped": True,
            "spec_sha256": row["spec_sha256"],
            "scheduler_id": 35,
            "ended_ns": time.time_ns(),
        },
    )
    observe(scheduled, row, monkeypatch, [{**finished, "end": str(int(time.time()))}])
    result = batches.status(scheduled, batch)
    assert result["tasks"][0]["state"] == "cancelled"
    assert result["tasks"][1]["group"] == "unresolved"


def test_already_completed_cancel(scheduled, monkeypatch):
    batch, row, _ = launch(scheduled, definition((1,)))
    assert execute(scheduled, row, 0, monkeypatch) == 0
    batches.cancel(scheduled, batch)
    observe(scheduled, row, monkeypatch, [record(row)])
    status = batches.status(scheduled, batch, history=True)
    assert status["complete"]
    assert (
        status["submissions"][0]["attempts"][0]["evidence"]["cancellation"]
        == "already completed"
    )
    reply = batches.cancel(scheduled, batch)
    assert reply["outstanding"] == 0 and list(reply["already_terminal"].values()) == [
        "succeeded"
    ]


def test_paused_during_staging(scheduled, monkeypatch):
    original = dispatch_files.stage

    def pause(*args):
        result = original(*args)
        with storage.transaction(scheduled) as db:
            db.execute("UPDATE local_dispatch SET paused=1")
        return result

    monkeypatch.setattr(dispatch_files, "stage", pause)
    info = reserve(scheduled)
    token = info["submission"]
    scheduler.cycle(scheduled, token, False)
    assert not scheduler.fetch(scheduled, token)[0]["sent_ns"]
    batches.cancel(scheduled, info["batch"], 2)
    with storage.transaction(scheduled) as db:
        db.execute("UPDATE local_dispatch SET paused=0")
    scheduler.cycle(scheduled, token, False)
    status = batches.status(scheduled, info["batch"])
    assert status["tasks"][0]["state"] == "cancelled"
    assert "--array=1%2" in status["submissions"][0]["argv"]
    assert scheduler.fetch(scheduled, token)[0]["scheduler_id"] == 35


@pytest.mark.parametrize("change", ["executable", "permissions", "manifest", "space"])
def test_prepared_call_never_bypasses_preflight(
    scheduled, monkeypatch, tmp_path, change
):
    # Use a disposable stand-in for an executable. Nothing may invoke it.
    program = tmp_path / "planned"
    program.write_text("original")
    program.chmod(0o700)
    plan = runner._plan

    def custom_plan(*args):
        result = plan(*args)
        result["commands"][0][0] = str(program)
        return result

    monkeypatch.setattr(runner, "_plan", custom_plan)
    info = reserve(scheduled)
    token = info["submission"]
    with storage.transaction(scheduled) as db:
        db.execute("UPDATE local_dispatch SET paused=1")
    # Simulate a monitor that observed a running lane before pause committed.
    scheduler.cycle(scheduled, token, False)
    with storage.transaction(scheduled) as db:
        assert db.execute("SELECT token FROM prepared_calls").fetchone()[0] == token
        db.execute("UPDATE local_dispatch SET paused=0")
    if change == "executable":
        program.write_text("replaced")
    elif change == "permissions":
        program.chmod(0o600)
    elif change == "space":
        usage = shutil.disk_usage(scheduled)._replace(free=0)
        monkeypatch.setattr(shutil, "disk_usage", lambda path: usage)
    else:
        manifest = dispatch_files.folder(scheduled, token) / "manifest.json"
        manifest.chmod(0o600)
        manifest.write_text("{}")
    scheduler.cycle(scheduled, token, False)
    row, tasks = scheduler.fetch(scheduled, token)
    assert not row["sent_ns"] and not row["scheduler_id"]
    assert all(t["state"] == "failed" and t["ended"] for t in tasks)


@pytest.mark.parametrize(
    "change,prepared",
    [
        ("missing", False),
        ("damaged", False),
        ("missing", True),
        ("damaged", True),
        ("copy", False),
        ("copy", True),
        ("work", True),
        ("folder", True),
        ("valid", True),
    ],
)
def test_dispatch_rechecks_pinned_and_staged_inputs(
    project, monkeypatch, change, prepared
):
    jobs.create(project, jobs.Config(kind="probe"))
    revision = runner.run(project, 1)["revision"]
    source = project / "objects" / revision / "result.json"
    # Even a probe that never opens its inherited revision still promises
    # that exact input. A checksum probe also has a private staged copy.
    behavior = "checksum" if change in {"copy", "valid"} else "success"
    jobs.create(
        project,
        jobs.Config(kind="probe", input=revision, parameters={"behavior": behavior}),
    )
    sent = []

    def submit(argv, body):
        sent.append(argv)
        return 35, "35"

    monkeypatch.setattr(slurm, "owner", lambda: "wta")
    monkeypatch.setattr(slurm, "cluster", lambda: None)
    monkeypatch.setattr(slurm, "capacity", lambda: POOL)
    monkeypatch.setattr(slurm, "submit", submit)
    original = dispatch_files.stage

    def stage(*args):
        staged = original(*args)
        if not prepared and change == "copy":
            (work / "input.bin").unlink()
        if prepared:
            with storage.transaction(project) as db:
                db.execute("UPDATE local_dispatch SET paused=1")
        return staged

    monkeypatch.setattr(dispatch_files, "stage", stage)
    with local_queue.own(project):
        info = reserve(project, definition((2,)))
        token = info["submission"]
        work = project / "runs" / scheduler.fetch(project, token)[1][0]["attempt"]
        scheduler.cycle(project, token, not prepared)
        assert not scheduler.fetch(project, token)[0]["sent_ns"] and not sent
        if change == "missing":
            source.unlink()
        elif change == "damaged":
            data = source.read_bytes()
            source.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        elif change == "copy" and prepared:
            (work / "input.bin").chmod(0o600)
            (work / "input.bin").write_bytes(b"wrong")
        elif change == "folder":
            dispatch_files.folder(project, token).chmod(0o755)
        elif change == "work":
            work.rmdir()
        if prepared:
            with storage.transaction(project) as db:
                db.execute("UPDATE local_dispatch SET paused=0")
        scheduler.cycle(project, token, False)
        row, tasks = scheduler.fetch(project, token)
        if change == "valid":
            assert row["scheduler_id"] == 35 and len(sent) == 1
        else:
            assert not sent and not row["sent_ns"] and not row["scheduler_id"]
            assert tasks[0]["state"] == "failed" and tasks[0]["ended"]
            status = batches.status(project, info["batch"], history=True)
            assert (
                not status["outstanding"]
                and "not submitted" in status["tasks"][0]["detail"]
            )
            assert (
                status["submissions"][0]["attempts"][0]["evidence"]["submitted"]
                is False
            )


def test_duplicate_element_never_blocks_valid_sibling(scheduled, monkeypatch):
    batch, row, _ = launch(scheduled)
    assert execute(scheduled, row, 0, monkeypatch) == 0
    observe(
        scheduled, row, monkeypatch, [record(row, 1), record(row, 1), record(row, 0)]
    )
    detail = batches.status(scheduled, batch)
    assert detail["succeeded"] == 1 and detail["counts"]["unresolved"] == 1
    assert "duplicate" in detail["tasks"][1]["error"]


def test_active_reset_blocked_until_confirmed(scheduled, monkeypatch):
    from wedgetomo.reset import reset

    batch, row, _ = launch(scheduled)
    for _ in range(2):
        with pytest.raises(ValueError, match="active"):
            reset(scheduled, 1, apply=True)
        jobs.cancel(scheduled, 1)
        observe(scheduled, row, monkeypatch)
    observe(scheduled, row, monkeypatch, [record(row, 1, state="CANCELLED by 1000")])
    assert reset(scheduled, 1, apply=True)["applied"]
    assert batches.status(scheduled, batch)["outstanding"] == 1


def test_transfer_detects_missing_or_reassigned_index(scheduled):
    _, row, tasks = launch(scheduled)
    with storage.transaction(scheduled) as db:
        schema.check_queue(db)
        db.execute("DROP TRIGGER immutable_tasks_UPDATE")
        db.execute("UPDATE tasks SET idx=45 WHERE attempt=?", (tasks[1]["attempt"],))
        with pytest.raises(ValueError, match="mapping"):
            schema.check_queue(db)


def test_work_in_validation_is_separate_from_observed_allocations(
    scheduled, monkeypatch
):
    batch, row, tasks = launch(scheduled)
    with storage.transaction(scheduled) as db:
        scheduler.observe(db, tasks[0], "validating", {"history": record(row, 0)})
        scheduler.observe(
            db, tasks[1], "running", {"live": record(row, 1, state="RUNNING")}
        )
    result = batches.status(scheduled, batch)
    assert result["counts"]["running"] == 2
    assert result["last_observed_activity"] == {
        "slurm_running_allocations": 1,
        "slurm_pending_allocations": 0,
        "slurm_other_allocations": 0,
        "validating_results": 1,
    }


def test_fixed_steps_count_one_scheduler_allocation(scheduled, monkeypatch):
    spec = definition(
        placement={
            "mode": "fixed",
            "allocation": {
                "nodes": 2,
                "per_node": {"cpus": 1, "memory_mib": 128, "gpus": 0},
            },
        }
    )
    batch, row, _ = launch(scheduled, spec)
    observe(scheduled, row, monkeypatch, [], [record(row, state="RUNNING")])
    report = batches.status(scheduled, batch)
    assert report["counts"]["running"] == 2
    assert report["last_observed_activity"]["slurm_running_allocations"] == 1


def test_local_schema_upgrade_does_not_suggest_a_cluster(project, monkeypatch):
    def unavailable():
        raise ValueError("outside test profile")

    monkeypatch.setattr(slurm, "owner", unavailable)
    with local_queue.own(project):
        original = scheduler.summary(project)
        assert not original["enabled"] and original["cluster"] is None
        with storage.transaction(project) as db:
            schema.enable_batches(db)
        assert scheduler.summary(project) == original


def test_history_on_standalone_machine_does_not_enable_slurm(
    project, tmp_path, monkeypatch
):
    jobs.create(project, jobs.Config(kind="probe"))
    monkeypatch.setattr(slurm, "owner", lambda: "wta")
    monkeypatch.setattr(slurm, "capacity", lambda: pytest.fail("unexpected query"))
    with local_queue.own(project):
        assert scheduler.summary(project)["cluster"] == "wtlab"
        submitted = reserve(project, definition((1,)))
        batches.cancel(project, submitted["batch"])
        scheduler.cycle(project, submitted["submission"], False)
    copy = tmp_path / "copy"
    moved = tmp_path / "moved"
    projects.backup(project, copy)
    projects.restore(copy, moved)
    monkeypatch.setattr(slurm, "eligible", lambda: False)
    status = scheduler.summary(moved)
    # The recorded request identifies a cluster even without controller contact.
    assert status["cluster"] == "wtlab" and not status["enabled"]
    assert status["last_live_ns"] is status["last_history_ns"] is None
    assert status["active"] == []


def test_stale_accounting_names_mismatched_fields_and_holds_task(
    scheduled, monkeypatch
):
    batch, row, _ = launch(scheduled, definition((1,)))
    for _ in range(2):
        observe(scheduled, row, monkeypatch, [record(row, uid="0", submit="Unknown")])
    t = batches.status(scheduled, batch)["tasks"][0]
    assert t["group"] == "unresolved" and not t["verified_ns"]
    assert t["error"] == "accounting identity mismatch for 35 in uid, submit"
    observe(scheduled, row, monkeypatch, [], [record(row, state="RUNNING")])
    fresh = batches.status(scheduled, batch)["tasks"][0]
    assert fresh["group"] == "running" and not fresh["stale"] and fresh["error"] is None


@pytest.mark.parametrize("reverse", [False, True])
def test_expanded_pending_placeholder_requires_live_split_proof(
    scheduled, monkeypatch, reverse
):
    _, row, _ = launch(scheduled)
    target = slurm.Submission(
        row["token"], "wta", os.geteuid(), row["sent_ns"], definition(), 35
    )
    current = record(row, 0, state="RUNNING", raw="37", end="Unknown")
    shadow = record(
        row,
        0,
        state="PENDING",
        raw="35",
        nodes="None assigned",
        resources="",
        comment="",
        start="Unknown",
        end="Unknown",
    )
    sibling = {**shadow, "id": "35_1"}
    rows = [shadow, current, sibling]
    if reverse:
        rows.reverse()
    _, observed = target.match([current], rows)
    assert observed[0]["placeholder"] == shadow
    live = observed[0]["live"]
    assert live["split_raw"] == "37" and observed[0]["history"] == current
    calls = []
    raw = "39"

    def fake(*args):
        calls.append(args)
        return (
            f"JobName=wt-{row['token']} Comment=wt-{row['token']} UserId=wta({os.geteuid()}) "
            f"Account=lab Partition=lab SubmitTime={row['sent_ns'] // 10**9} Restarts=0 "
            f"JobId={raw} ArrayJobId=35 ArrayTaskId=0 JobState=RUNNING"
        )

    monkeypatch.setattr(slurm, "command", fake)
    with pytest.raises(ValueError, match="split element"):
        target.cancel(live)
    assert not any(c[0] == "scancel" for c in calls)
    raw = "37"
    target.cancel(live)
    assert calls[-1] == ("scancel", "35_0")
    for bad_live, bad_history in [
        ([], rows),
        ([current], rows + [current]),
        ([current], [shadow, current]),
        ([current], [current, {**shadow, "nodes": "wt1"}, sibling]),
        ([current], [record(row), shadow, sibling]),
    ]:
        _, entries = target.match(bad_live, bad_history)
        assert entries[0] == {"ambiguous": "duplicate scheduler record"}


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("change", ["original", "copy", "valid", "cancel", "restored"])
def test_pause_and_resume_during_final_check(project, monkeypatch, prepared, change):
    """The first check must not authorize a call across an intervening pause."""
    jobs.create(project, jobs.Config(kind="probe"))
    revision = runner.run(project, 1)["revision"]
    jobs.create(
        project,
        jobs.Config(kind="probe", input=revision, parameters={"behavior": "checksum"}),
    )
    sent = []
    checked = []

    def submit(argv, body):
        sent.append(argv)
        return 35, "35"

    def pause(value):
        with storage.transaction(project) as db:
            db.execute("UPDATE local_dispatch SET paused=?", (value,))

    monkeypatch.setattr(slurm, "owner", lambda: "wta")
    monkeypatch.setattr(slurm, "cluster", lambda: None)
    monkeypatch.setattr(slurm, "capacity", lambda: POOL)
    monkeypatch.setattr(slurm, "submit", submit)
    verify = dispatch_files.recheck

    def interrupted(*args):
        checked.append(args[1])
        if len(checked) > 1:
            return verify(*args)
        if change != "restored":
            verify(*args)
        # Pause and resume both commit before the verifier returns. For
        # "restored", even a negative check made during maintenance is stale.
        pause(True)
        if change == "cancel":
            batches.cancel(project, info["batch"], 2)
        elif change == "copy":
            staged.unlink()
        elif change == "original":
            source.unlink()
        elif change == "restored":
            hidden = staged.with_suffix(".aside")
            staged.rename(hidden)
            try:
                verify(*args)
            finally:
                hidden.rename(staged)
                pause(False)
            pytest.fail("a missing staged input passed validation")
        pause(False)

    with local_queue.own(project):
        info = reserve(project, definition((2,)))
        token = info["submission"]
        source = project / "objects" / revision / "result.json"
        attempt = scheduler.fetch(project, token)[1][0]["attempt"]
        staged = project / "runs" / attempt / "input.bin"
        if prepared:
            pause(True)
            scheduler.cycle(project, token, False)
            pause(False)
            assert staged.is_file()
        monkeypatch.setattr(dispatch_files, "recheck", interrupted)
        scheduler.cycle(project, token, False)
        row, tasks = scheduler.fetch(project, token)
        assert checked == [token] and not sent and not row["sent_ns"]
        assert not row["scheduler_id"] and not tasks[0]["ended"]
        scheduler.cycle(project, token, False)
        row, tasks = scheduler.fetch(project, token)
        if change == "cancel":
            assert not sent and tasks[0]["state"] == "cancelled"
        elif change in {"valid", "restored"}:
            assert checked == [token, token] and len(sent) == 1
            assert row["sent_ns"] and row["scheduler_id"] == 35
        else:
            assert checked == [token, token] and not sent
            assert not row["sent_ns"] and not row["scheduler_id"]
            assert tasks[0]["state"] == "failed" and tasks[0]["ended"]
            result = batches.status(project, info["batch"], history=True)
            assert not result["outstanding"]
            assert "not submitted" in result["tasks"][0]["detail"]


def test_an_independent_reservation_does_not_lose_a_prepared_call(
    scheduled, monkeypatch
):
    initial = reserve(scheduled, definition((2,)))
    token = initial["submission"]
    other = {}
    sent = []
    verify = dispatch_files.recheck

    def submit(argv, body):
        sent.append(argv)
        return len(sent) + 40, str(len(sent) + 40)

    def interleaved(*args):
        verify(*args)
        # Status reads leave the observation current. A new reservation is
        # a write, so the original call must wait for another validation.
        batches.status(scheduled, initial["batch"])
        if not other:
            other.update(reserve(scheduled, definition((1,))))

    monkeypatch.setattr(dispatch_files, "recheck", interleaved)
    monkeypatch.setattr(slurm, "submit", submit)
    scheduler.cycle(scheduled, token, False)
    assert not sent and not scheduler.fetch(scheduled, token)[0]["sent_ns"]
    scheduler.cycle(scheduled, other["submission"], False)
    assert scheduler.fetch(scheduled, other["submission"])[0]["scheduler_id"] == 41
    scheduler.cycle(scheduled, token, False)
    assert scheduler.fetch(scheduled, token)[0]["scheduler_id"] == 42
    assert len(sent) == 2
