"""Whole job reset keeps immutable historical data and all downstream pins."""

import json
import subprocess
import sys

import pytest

from wedgetomo import jobs, master, operations, projects, retention, runner, scheduler
from wedgetomo.reset import reset


def test_reset_distinguishes_current_and_historical_generations(project, tmp_path):
    c = jobs.Config(kind="probe")
    number = jobs.create(project, c)["job"]
    with pytest.raises(ValueError, match="already building"):
        reset(project, number)
    item = runner.run(project, number)
    rid = item["revision"]
    child = jobs.create(project, jobs.Config(kind="probe", input=rid))["job"]
    pinned = runner.run(project, child)["revision"]
    jobs.remove(project, child)
    original = jobs.status(project, number)
    report = reset(project, number)
    assert report["outputs"][0]["consumers"] == [{"id": child, "hidden": 1}]
    assert report["outputs"][0]["descendants"] == [pinned]
    assert (
        jobs.status(project, number) == original
        and projects.inspect(project)["schema"] == 3
    )
    before = scheduler.summary(project)
    assert reset(project, number, apply=True)["files_deleted"] == 0
    assert scheduler.summary(project) == before
    retired = jobs.status(project, number)
    assert retired["history"] == original["attempts"] and not retired["attempts"]
    assert operations.listing(project)[0]["state"] == "building"
    with pytest.raises(ValueError, match="no current"):
        operations.pin(project, str(number))
    with pytest.raises(ValueError):
        jobs.logs(project, number)
    assert jobs.logs(project, number, 1)["log"]
    assert operations.pin(project, f"{number}@1") == rid
    assert jobs.status(project, child)["config"]["input"] == rid
    jobs.change(project, number, jobs.Config(kind="probe", parameters={"delay_s": 0.1}))
    newer = runner.run(project, number)
    assert newer["number"] == 2 and newer["revision"] != rid
    assert operations.pin(project, str(number)) == newer["revision"]
    assert operations.pin(project, f"{number}@1") == rid
    assert all(
        x["status"] == "available" for x in projects.inspect(project)["artifacts"]
    )
    snap = tmp_path / "backup"
    projects.backup(project, snap)
    restored = tmp_path / "restored"
    projects.restore(snap, restored)
    assert jobs.status(restored, number) == jobs.status(project, number)


def test_interrupt_reset_rolls_back(project):
    jobs.create(project, jobs.Config(kind="probe"))
    rid = runner.run(project, 1)["revision"]
    source = """
import os,sys
from pathlib import Path
from contextlib import contextmanager
from wedgetomo import reset
previous=reset.transaction
@contextmanager
def transaction(root,**kwargs):
    with previous(root,**kwargs) as db:
        yield db
        os._exit(81)
reset.transaction=transaction
reset.reset(Path(sys.argv[1]),1,apply=True)
"""
    assert subprocess.run([sys.executable, "-c", source, project]).returncode == 81
    assert projects.inspect(project)["schema"] == 3
    assert operations.pin(project, "1") == rid
    assert reset(project, 1, apply=True)["applied"]


@pytest.mark.parametrize("point", ["before-commit", "before-unlink", "after-unlink"])
def test_interrupted_revision_cleanup_never_revives_an_output(project, tmp_path, point):
    jobs.create(project, jobs.Config(kind="probe"))
    revision = runner.run(project, 1)["revision"]
    first = project / "objects" / revision / "result.json"
    original = first.read_bytes()
    reset(project, 1, apply=True)
    current = runner.run(project, 1)["revision"]
    newer = project / "objects" / current / "result.json"
    preserved = newer.read_bytes()
    archive = tmp_path / "archive.json"
    source = """
import os,sys
from pathlib import Path
from wedgetomo import retention
root, revision, archive, point = sys.argv[1:]
original = Path.unlink
target = Path(root) / 'objects' / revision / 'result.json'
def stop_after_copy(directory):
    if point == 'before-commit' and directory == Path(archive).parent:
        os._exit(82)
def unlink(path,*a,**kw):
    if path == target and point == 'before-unlink':
        os._exit(82)
    original(path,*a,**kw)
    if path == target and point == 'after-unlink':
        os._exit(82)
retention.sync_dir = stop_after_copy
Path.unlink = unlink
retention.clear(Path(root),revision,apply=True,archive=Path(archive))
"""
    call = [sys.executable, "-c", source, project, revision, archive, point]
    assert subprocess.run(call, timeout=30).returncode == 82
    assert archive.read_bytes() == original
    assert first.exists() == (point != "after-unlink")
    assert newer.read_bytes() == preserved
    assert operations.pin(project, "1") == current
    expected = "available" if point == "before-commit" else "archived"
    assert retention.clear(project, revision)["status"] == expected
    if expected == "archived":
        with pytest.raises(ValueError, match="archived"):
            retention.clear(project, revision, apply=True)
        assert projects.inspect(project)["external"][0]["status"] == "available"
    else:
        assert not projects.inspect(project)["external"]
    snapshot, moved = tmp_path / "backup", tmp_path / "restored"
    projects.backup(project, snapshot)
    projects.restore(snapshot, moved)
    assert jobs.status(moved, 1) == jobs.status(project, 1)
    assert retention.clear(moved, revision)["status"] == expected
    assert (moved / first.relative_to(project)).exists() == (expected == "available")
    assert (moved / newer.relative_to(project)).read_bytes() == preserved


def test_managed_reset_and_edit_via_cli(project, tmp_path):
    home = tmp_path / "user"
    jobs.create(project, jobs.Config(kind="probe", parameters={"behavior": "fail"}))
    assert runner.run(project, 1)["state"] == "failed"
    config = tmp_path / "new.json"
    config.write_text('{"kind":"probe"}')

    def run(*words, code=0):
        p = subprocess.run(
            [sys.executable, "-m", "wedgetomo.cli", "--home", home, *map(str, words)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert p.returncode == code, (p.stdout, p.stderr)
        return json.loads(p.stdout if code == 0 else p.stderr)

    master.start(home, project, master.Limits())
    try:
        assert not run("job", "reset", project, 1)["applied"]
        assert run("job", "reset", project, 1, "--apply")["applied"]
        run("job", "edit", project, 1, config)
        assert run("job", "run", project, 1)["state"] == "succeeded"
        assert jobs.status(project, 1)["attempts"][0]["number"] == 2
    finally:
        master.request(home, master.Command(action="stop"))
