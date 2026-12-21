"""Disposable local master, including abrupt writer loss and old schema boundaries."""

import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import pytest

from wedgetomo import jobs, local_queue, master, projects, runner, schema, storage
from wedgetomo.authority import ManagedProject
from wedgetomo.master import Command


def cli(home, *words, code=0):
    p = subprocess.run(
        [sys.executable, "-m", "wedgetomo.cli", "--home", str(home), *map(str, words)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert p.returncode == code, (p.stdout, p.stderr)
    return json.loads(p.stdout if code == 0 else p.stderr)


def probes(root, *delays):
    return [
        jobs.create(root, jobs.Config(kind="probe", parameters={"delay_s": d}))["job"]
        for d in delays
    ]


def control(home, action="status", **kwargs):
    return master.request(home, Command(action=action, **kwargs))


def until(check, *, timeout=15):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(0.04)
    raise AssertionError("master condition timed out")


def finished(home):
    status = control(home)
    if status["drained"] and all(r["state"] != "queued" for r in status["requests"]):
        return status["requests"]


@contextmanager
def live(home, project, *args):
    record = cli(home, "master", "start", project, *args)
    try:
        yield record
    finally:
        if (home / master.ENDPOINT).exists():
            control(home, "stop")
            until(lambda: not (home / master.ENDPOINT).exists())


def test_owner_and_legacy_cli(tmp_path, project):
    home = tmp_path / "private"
    probes(project, 0.1, 0)
    with live(home, project, "--paused") as result:
        assert result["instance"] == cli(home, "master", "status")["instance"]
        for other in [home, tmp_path / "another"]:
            assert "failed" in cli(other, "master", "start", project, code=1)["error"]
        with pytest.raises(ManagedProject):
            jobs.remove(project, 1)
        with pytest.raises(ManagedProject):
            runner.run(project, 1)
        with pytest.raises(ValueError, match="wrong project"):
            control(home, "enqueue", project=str(tmp_path), numbers=[1])
        with pytest.raises(ValueError):
            control(home, "enqueue", project=str(project), numbers=[1, 99])
        assert not control(home)["requests"]
        ticket = cli(home, "master", "enqueue", project, 1)["tickets"][0]
        assert control(home)["requests"][0]["state"] == "queued"
        assert cli(home, "job", "status", project, 1)["queued"]["ticket"] == ticket
        assert (
            cli(home, "job", "list", "--project", project, "--json")[0]["state"]
            == "queued"
        )
        with pytest.raises(ValueError, match="queued"):
            control(home, "enqueue", project=str(project), numbers=[1])
        assert cli(home, "job", "cancel", project, 1) == {"cancelled": ticket}
        control(home, "resume")
        completed = cli(home, "job", "run", project, 1)
        assert completed["state"] == "succeeded"
        assert "probe finished" in cli(home, "job", "logs", project, 1)["log"]
        assert (
            cli(home, "job", "info", 1, "--project", project, "--json")["attempts"][0][
                "id"
            ]
            == completed["attempt"]
        )
        assert control(home, "drain")["dispatch"] == "paused"
    assert projects.inspect(project)["schema"] == 4
    assert runner.run(project, 2)["state"] == "succeeded"


def test_disconnect_pause_restart_and_transfer(tmp_path, project):
    home = tmp_path / "private"
    probes(project, 1, 0, 0)
    before = projects.backup(project, tmp_path / "before")
    with live(home, project) as first:
        ts = cli(home, "master", "enqueue", project, 1, 2, 3)["tickets"]
        until(lambda: control(home)["requests"][0]["state"] == "running")
        assert not control(home, "drain")["drained"]
        until(lambda: control(home)["drained"])
        assert [r["state"] for r in control(home)["requests"]] == [
            "succeeded",
            "queued",
            "queued",
        ]
    with pytest.raises(ValueError, match="queued"):
        projects.backup(project, tmp_path / "unsafe")
    with pytest.raises(ValueError, match="queued"):
        jobs.remove(project, 2)
    with live(home, project, "--memory-mib", 128):
        status = control(home)
        assert "blocked" in status["requests"][1]
    with live(home, project) as second:
        assert first["instance"] != second["instance"]
        assert control(home)["dispatch"] == "paused"
        control(home, "resume")
        rows = until(lambda: finished(home))
        assert [r["ticket"] for r in rows] == ts
        assert all(r["number"] == 1 and r["state"] == "succeeded" for r in rows)
    backup = tmp_path / "snapshot"
    projects.backup(project, backup)
    moved = tmp_path / "restored"
    assert projects.restore(backup, moved)["id"] == before["id"]
    assert local_queue.entries(moved) == rows
    for job, ticket in enumerate(ts, 1):
        attempt = jobs.status(moved, job)["attempts"][0]
        assert attempt["snapshot"]["local_queue"]["ticket"] == ticket == attempt["id"]
        with storage.transaction(moved) as db, pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE local_queue SET memory_mib=42")
    assert projects.restore(tmp_path / "before", tmp_path / "rollback")["schema"] == 3


@pytest.mark.parametrize(
    "cpus,memory,max_tasks,peak",
    [(2, 512, 2, 2), (1, 512, 2, 1), (2, 511, 2, 1), (2, 512, 1, 1)],
)
def test_capacity_and_dynamic_assignment(
    tmp_path, project, cpus, memory, max_tasks, peak
):
    if (os.cpu_count() or 1) < cpus:
        pytest.skip("requires two logical CPUs")
    home = tmp_path / "personal"
    probes(project, 1.4, 0.25, 0.25)
    seen = []
    with live(
        home, project, "--max-tasks", max_tasks, "--cpus", cpus, "--memory-mib", memory
    ):
        with pytest.raises(ValueError, match="memory budget"):
            control(
                home,
                "enqueue",
                project=str(project),
                numbers=[1],
                memory_mib=memory + 1,
            )
        ts = control(home, "enqueue", project=str(project), numbers=[1, 2, 3])[
            "tickets"
        ]

        def observe():
            s = control(home)
            assert s["reserved_mib"] <= memory
            active = {r["ticket"] for r in s["requests"] if r["state"] == "running"}
            seen.append(active)
            return all(r["state"] == "succeeded" for r in s["requests"])

        until(observe)
    assert max(map(len, seen)) == peak
    if peak == 2:
        assert {ts[0], ts[1]} in seen and {ts[0], ts[2]} in seen


def test_abrupt_restart_uses_attempt_lease(tmp_path, project):
    home = tmp_path / "private"
    probes(project, 2, 0)
    record = cli(home, "master", "start", project)
    address = Path(master.read_endpoint(home / master.ENDPOINT).address)
    try:
        ts = control(home, "enqueue", project=str(project), numbers=[1, 2])["tickets"]
        log = project / "runs" / ts[0] / "run.log"
        until(lambda: log.exists() and "probe started" in log.read_text())
    finally:
        os.kill(record["pid"], signal.SIGKILL)
    until(lambda: released(home))
    # The real orphan must retain its lease even after its parent dies.
    with pytest.raises(ValueError, match="child still active"):
        runner.reconcile(project, 1)
    assert control(home)["health"] == "offline"
    with ExitStack() as service:
        # A cold CLI under emulation can take longer than the probe. Take
        # over the same lock only after the orphan releases it, then hold it
        # until we have observed the new master's admission decision.
        with storage.locked(project / "runs" / f"{ts[0]}.lock"):
            service.enter_context(live(home, project))
            assert not address.parent.exists()
            status = control(home)
            assert "child still active" in status["unresolved"][ts[0]]
            assert status["requests"][1]["state"] == "queued"
            assert not jobs.status(project, 2)["attempts"]
        rows = until(lambda: finished(home))
        assert [r["state"] for r in rows] == ["interrupted", "succeeded"]
        assert [r["ticket"] for r in rows] == ts
        assert len(jobs.status(project, 1)["attempts"]) == 1
        control(home, "enqueue", project=str(project), numbers=[1], retry=True)
        retried = until(lambda: finished(home))[-1]
        assert retried["state"] == "succeeded" and retried["number"] == 2
        assert retried["ticket"] not in ts


def released(home):
    try:
        with storage.locked(home / "master.lock", blocking=False):
            return True
    except BlockingIOError:
        return False


def test_invalid_controls_and_insecure_home(tmp_path, project, monkeypatch):
    home = tmp_path / "private"
    home.mkdir()
    home.chmod(0o755)
    assert "owner-only" in cli(home, "master", "start", project, code=1)["error"]
    assert projects.inspect(project)["schema"] == 3
    home.chmod(0o700)
    with live(home, project):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.connect(master.read_endpoint(home / master.ENDPOINT).address)
            sock.sendall(b'{"action":"stop","action":"resume"}\n')
            assert "duplicate" in json.loads(sock.recv(4096))["error"]
        assert control(home)["health"] == "ready"
        with monkeypatch.context() as patch:
            patch.setattr(os, "geteuid", lambda: 1234567)
            left, right = socket.socketpair()
            with left, right, pytest.raises(ValueError, match="unauthorized"):
                master.authenticate(left)


@pytest.mark.parametrize("after", range(1, len(schema.QUEUE) + 2))
def test_kill_during_enrollment(project, after):
    probes(project, 0)
    runner.run(project, 1)
    before = jobs.status(project, 1)
    program = """
from wedgetomo import local_queue,schema
import os,sys
from pathlib import Path
def crash(db):
    for i,stmt in enumerate((*schema.QUEUE,"PRAGMA user_version=4"),1):
        db.execute(stmt)
        if i==int(sys.argv[2]):
            os._exit(61)
schema.enroll=crash
with local_queue.own(Path(sys.argv[1])): pass
"""
    assert (
        subprocess.run(
            [sys.executable, "-c", program, project, str(after)], timeout=10
        ).returncode
        == 61
    )
    with sqlite3.connect(project / storage.DB) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (3,)
        assert not db.execute(
            "SELECT name FROM sqlite_master WHERE name='local_queue'"
        ).fetchall()
    with local_queue.own(project):
        assert jobs.status(project, 1) == before


def test_crash_between_file_copy_and_commit(tmp_path, project):
    """A published file alone must never make a queued job look complete."""
    probes(project, 0)
    program = """
import os,sys
from pathlib import Path
from wedgetomo import runner,local_queue
root=Path(sys.argv[1])
publish=runner.publish
def crash(*args):
    publish(*args)
    os._exit(67)
runner.publish=crash
with local_queue.own(root):
    local_queue.enqueue(root,[1],128,False)
    local_queue.execute(root,local_queue.entries(root)[0])
"""
    assert (
        subprocess.run([sys.executable, "-c", program, project], timeout=15).returncode
        == 67
    )
    old = local_queue.entries(project)[0]
    assert old["state"] == "running" and old["revision"] is None
    (orphan,) = list((project / "objects").glob("*/result.json"))
    assert json.loads(orphan.read_text())["attempt"] == old["ticket"]
    with pytest.raises(ValueError, match="active"):
        projects.backup(project, tmp_path / "unsafe")
    home = tmp_path / "private"
    with live(home, project):
        assert control(home)["requests"][0]["state"] == "interrupted"
        new = cli(home, "job", "retry", project, 1)
        assert new["state"] == "succeeded" and new["attempt"] != old["ticket"]
        assert new["revision"] != orphan.parent.name
    with storage.transaction(project, reading=True) as db:
        assert db.execute("SELECT COUNT(*) FROM revisions").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 2
    assert orphan.exists()


def test_rejected_request_does_not_block_other_jobs(tmp_path, project):
    jobs.create(project, jobs.Config(kind="align"))
    probes(project, 0)
    home = tmp_path / "private"
    with live(home, project):
        control(home, "enqueue", project=str(project), numbers=[1, 2])
        failed, ok = until(lambda: finished(home))
        assert failed["state"] == "rejected" and failed["detail"]
        assert failed["number"] is None and ok["state"] == "succeeded"
    assert control(home)["health"] == "offline"


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_INTEGRATION") != "1", reason="requires real IMOD and RELION"
)
def test_native_single_fit_on_master(tmp_path, project, prepared):
    from wedgetomo.comparison import compare

    home = tmp_path / "private"
    jobs.create(project, jobs.Config(kind="align", input=prepared))
    with live(home, project):
        alignment = cli(home, "job", "run", project, 1)["revision"]
    for kind in ("imod", "relion"):
        jobs.create(project, jobs.Config(kind=kind, input=alignment))
    with live(home, project):
        control(home, "enqueue", project=str(project), numbers=[2, 3])
        # The single slot runs two native jobs in sequence. Allow their two
        # 120 s execution budgets plus setup and publication on emulated CPUs.
        rows = until(lambda: finished(home), timeout=300)
        assert all(r["state"] == "succeeded" for r in rows), rows
        pair = compare(project, rows[1]["revision"], rows[2]["revision"])
        assert pair["alignment"] == alignment and pair["pair"]["max_distance_A"] <= 20
        assert pair["excluded"] == {"e31": "superseded repeat"}
        assert pair["history"] == ["motion_corrected", "global_translation"]
    projects.backup(project, tmp_path / "sealed")
    moved = tmp_path / "moved"
    projects.restore(tmp_path / "sealed", moved)
    assert compare(moved, rows[1]["revision"], rows[2]["revision"]) == pair


@pytest.mark.parametrize("kind", ["regular", "symlink", "directory", "hardlink"])
def test_endpoint_collision_before_migration(tmp_path, project, kind):
    home = tmp_path / "private"
    home.mkdir(mode=0o700)
    endpoint = home / master.ENDPOINT
    sentinel = tmp_path / "original"
    sentinel.write_bytes(b"preserve")
    if kind == "regular":
        endpoint.write_bytes(b"preserve")
        endpoint.chmod(0o600)
    elif kind == "symlink":
        endpoint.symlink_to(sentinel)
    elif kind == "directory":
        endpoint.mkdir()
    else:
        endpoint.hardlink_to(sentinel)
    before = endpoint.lstat()
    assert "failed" in cli(home, "master", "start", project, code=1)["error"]
    assert projects.inspect(project)["schema"] == 3
    assert os.path.samestat(endpoint.lstat(), before)
    assert sentinel.read_bytes() == b"preserve"
    if kind != "directory":
        assert endpoint.read_bytes() == b"preserve"


def test_endpoint_shutdown_preserves_replacement(tmp_path, project):
    home = tmp_path / "private"
    cli(home, "master", "start", project)
    path = home / master.ENDPOINT
    original = master.read_endpoint(path)
    replacement = home / "replacement"
    replacement.write_bytes(path.read_bytes())
    replacement.chmod(0o600)
    replacement.replace(path)
    control(home, "stop")
    until(lambda: released(home))
    assert master.read_endpoint(path) == original
    assert not Path(original.address).exists()


def test_export_warning_survives_master_restart(tmp_path, project):
    source = tmp_path / "source"
    subprocess.run(
        [
            sys.executable,
            Path(__file__).resolve().parents[1] / "scripts/miniature.py",
            source,
        ],
        check=True,
    )
    home = tmp_path / "private"
    cli(
        home,
        "job",
        "import",
        "--project",
        project,
        "--input",
        source / "A",
        "--save-only",
        "--json",
    )
    folder = project / "Import/job001"
    for i in (1, 2):
        directory = folder / f"attempt-{i:03}"
        directory.mkdir()
        (directory / "unrelated").write_text("retain")
    standalone = cli(home, "job", "run", project, 1)
    with live(home, project):
        managed = cli(home, "job", "run", project, 1)
    with live(home, project):
        row = control(home)["requests"][0]
        assert row["state"] == managed["state"] == "succeeded"
        for key in ("folder", "eligibility", "folder_warning"):
            assert row[key] == managed[key] == standalone[key]
    assert (folder / "attempt-002" / "unrelated").read_text() == "retain"
    assert managed["revision"] != standalone["revision"]


def test_interrupted_export_after_commit(tmp_path, project):
    source = tmp_path / "source"
    subprocess.run(
        [
            sys.executable,
            Path(__file__).resolve().parents[1] / "scripts/miniature.py",
            source,
        ],
        check=True,
    )
    home = tmp_path / "private"
    cli(
        home,
        "job",
        "import",
        "--project",
        project,
        "--input",
        source / "A",
        "--save-only",
        "--json",
    )
    program = """
import os,sys
from pathlib import Path
from wedgetomo import runner,local_queue
root=Path(sys.argv[1])
with local_queue.own(root):
    ticket,=local_queue.enqueue(root,[1],128,False)
    assert runner._run(root,1,ticket=ticket)["state"]=="succeeded"
    os._exit(68)
"""
    assert (
        subprocess.run([sys.executable, "-c", program, project], timeout=10).returncode
        == 68
    )
    (row,) = local_queue.entries(project)
    assert row["report_pending"] and row["state"] == "succeeded"
    with live(home, project):
        (saved,) = control(home)["requests"]
        assert saved["revision"] == row["revision"] and saved["ticket"] == row["ticket"]
        assert (
            saved["folder"] == "Import/job001"
            and saved["eligibility"]["exclude"] == "available"
        )
        assert "not confirmed" in saved["folder_warning"]
        assert "report_pending" not in saved
        assert len(jobs.status(project, 1)["attempts"]) == 1
    assert not (project / "Import/job001/attempt-001").exists()


def test_live_project_inspection_preserves_authority(tmp_path, project):
    home = tmp_path / "home"
    probes(project, 1)
    identity = projects.inspect(project)["id"]
    with live(home, project, "--paused"):
        control(home, "enqueue", project=str(project), numbers=[1])
        for state in ("queued", "running", "drained"):
            if state == "running":
                control(home, "resume")
                until(lambda: control(home)["requests"][0]["state"] == "running")
            elif state == "drained":
                until(lambda: finished(home))
                control(home, "drain")
            (current,) = cli(home, "project", "list")
            assert current["id"] == identity and current["status"] == "available"
            opened = cli(home, "project", "open", project)
            assert opened["schema"] == 4 and opened["id"] == identity
            assert opened["jobs"][0]["id"] == 1
            with pytest.raises(ManagedProject):
                jobs.remove(project, 1)
        assert opened["artifacts"][0]["status"] == "available"
        with pytest.raises(ManagedProject):
            projects.backup(project, tmp_path / "forbidden")
    assert projects.inspect(project) == opened
