"""Exercise a real local group. No scheduler or system services needed."""

import json
import os
import signal
import subprocess
import sys
import time

import pytest

from wedgetomo import jobs, master, process_guard, runner, storage
from wedgetomo.master import Command, Limits


def wait_for(check, seconds=18):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out observing a private test process")


def test_resistant_process_across_restart(project, tmp_path):
    jobs.create(
        project,
        jobs.Config(kind="probe", parameters={"behavior": "resistant", "delay_s": 30}),
    )
    home = tmp_path / "client"

    def control(action="status", **args):
        return master.request(
            home, Command(action=action, project=str(project), **args)
        )

    leader = master.start(home, project, Limits())
    try:
        attempt = control("enqueue", numbers=[1])["tickets"][0]
        work = project / "runs" / attempt
        wait_for(lambda: "probe started" in runner.read_log(project, attempt))
        before = process_guard.records(work)
        group = next(r["leader"] for r in before if r["event"] == "owned")
        assert os.getpgid(group) == group
        assert control("cancel", numbers=[1]) == {"cancelling": attempt}
        wait_for(lambda: any(r["event"] == "term" for r in process_guard.records(work)))
        assert control()["requests"][0]["state"] == "cancelling"
        os.kill(leader["pid"], signal.SIGKILL)
        wait_for(lambda: not master.online(home))
        with pytest.raises(ValueError, match="active"):
            runner.reconcile(project, 1)
        master.start(home, project, Limits())
        # The guardian can finish during a slow restart. Terminal status
        # requires a proof of group exit, even on the first observation.
        recovered = control()["requests"][0]
        assert recovered["state"] in ("cancelling", "cancelled")
        if recovered["state"] == "cancelled":
            assert any(
                event["event"] == "verified" and event["empty"]
                for event in recovered["processes"]
            )
            with pytest.raises(ProcessLookupError):
                os.killpg(group, 0)
        wait_for(lambda: control()["drained"])
        record = control()["requests"][0]
        assert record["state"] == "cancelled"
        events = {v["event"]: v for v in record["processes"]}
        assert events.keys() >= {"stop", "term", "kill", "verified"}
        assert events["kill"]["grace_s"] >= 2
        assert events["verified"]["empty"]
        with pytest.raises(ProcessLookupError):
            os.killpg(group, 0)
        assert not list((project / "objects").iterdir())
    finally:
        if master.online(home):
            control("cancel_stop")
            wait_for(lambda: not master.online(home))


def test_pid_record_cannot_authorize_signalling(monkeypatch):
    with subprocess.Popen(
        [sys.executable, "-I", "-c", "pass"], start_new_session=True
    ) as child:
        child.wait()
        monkeypatch.setattr(
            os, "killpg", lambda *args: pytest.fail("reused leader signalled")
        )
        with pytest.raises(ValueError, match="no longer owned"):
            process_guard.signal_owned(child, signal.SIGKILL)


def test_lost_guard_proof_blocks_reconciliation(project):
    jobs.create(project, jobs.Config(kind="probe"))
    attempt = "a" * 32
    work = runner.directory(project, attempt)
    work.mkdir()
    work.with_suffix(".processes").mkdir(mode=0o700)
    work.with_suffix(".lock").touch()
    process_guard.event(work, 1, "starting", guardian=os.getpid())
    with storage.transaction(project) as db:
        db.execute(
            "INSERT INTO attempts(id,job,number,snapshot,state) VALUES(?,1,1,?,'cancelling')",
            (attempt, json.dumps({"guarded": True})),
        )
    with pytest.raises(ValueError, match="unconfirmed"):
        runner.reconcile(project, 1)
    assert jobs.status(project, 1)["attempts"][0]["state"] == "cancelling"
    with pytest.raises(ValueError, match="active"):
        runner.run(project, 1, retry=True)
    process_guard.event(work, 1, "verified", empty=True, exit=-15)
    assert runner.reconcile(project, 1)["state"] == "cancelled"


def test_unpaired_or_contradictory_leader_is_not_a_terminal_record(project):
    work = runner.directory(project, "b" * 32)
    work.with_suffix(".processes").mkdir(mode=0o700)
    process_guard.event(work, 1, "owned", leader=41)
    with pytest.raises(ValueError, match="unconfirmed"):
        process_guard.verify(work)
    process_guard.event(work, 1, "starting", guardian=40)
    process_guard.event(work, 1, "verified", empty=True, leader=42, exit=0)
    with pytest.raises(ValueError, match="identity unconfirmed"):
        process_guard.verify(work)


def test_completed_before_cancel_reports_original_result(project):
    jobs.create(project, jobs.Config(kind="probe"))
    done = runner.run(project, 1)
    before = jobs.status(project, 1)
    assert jobs.cancel(project, 1) == {
        "already_terminal": done["attempt"],
        "state": "succeeded",
        "detail": "already completed",
    }
    assert jobs.status(project, 1) == before
