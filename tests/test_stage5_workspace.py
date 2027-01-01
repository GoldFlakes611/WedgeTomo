"""Recover only a verified attempt's own generated files, even across a crash."""

import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_image_steps import request, start

from wedgetomo import (
    job_workspace,
    jobs,
    metadata,
    processing,
    runner,
    services,
    storage,
)


@pytest.fixture
def aretomo_work(project, tmp_path):
    directory = tmp_path / "work"
    directory.mkdir()
    plan = {
        "work_owner": job_workspace.prepare(project, directory),
        "working_files": sorted(job_workspace.ARETOMO_AUXILIARY),
    }
    # The attempt plan must be valid UTF-8 even for a raw native log name.
    storage.encode(plan).encode("utf-8")
    return directory, plan


@pytest.mark.parametrize(
    "marker", [b" ", b"`", b"\xa0", b"\xe0"], ids=["space", "backtick", "a0", "e0"]
)
def test_retire_aretomo_auxiliary_logs(aretomo_work, marker):
    directory, plan = aretomo_work
    prefix = os.fsdecode(marker)
    logs = directory / "out" / f"{prefix}_Log"
    logs.mkdir(parents=True)
    (logs / f"{prefix}_AT_GL.csv").write_bytes(b"alignment log")
    (logs / f"{prefix}_MC_GL.csv").touch()
    neighbors = [
        directory / "out" / f"{label}_Log" / f"{label}_AT_GL.csv"
        for label in ("lab", "x", "µ")
    ]
    for other in neighbors:
        other.parent.mkdir()
        other.write_bytes(b"keep")
    for _ in range(2):
        job_workspace.retire(directory, plan)
        assert not logs.exists()
        assert all(other.read_bytes() == b"keep" for other in neighbors)


def test_aretomo_log_removal_uses_matching_marker_and_plan(aretomo_work):
    directory, plan = aretomo_work
    prefix = os.fsdecode(b"\xa0")
    logs = directory / "out" / f"{prefix}_Log"
    logs.mkdir(parents=True)
    generated = logs / f"{prefix}_MC_GL.csv"
    generated.touch()
    other = logs / " _AT_GL.csv"
    other.write_bytes(b"keep")
    job_workspace.retire(directory, {**plan, "working_files": ["out/other.txt"]})
    assert generated.is_file()
    job_workspace.retire(directory, plan)
    assert not generated.exists()
    assert other.read_bytes() == b"keep"


@pytest.mark.parametrize("operation", ["unlink", "rmdir"])
def test_aretomo_log_cleanup_error_can_be_saved_and_retried(
    aretomo_work, monkeypatch, operation
):
    directory, plan = aretomo_work
    prefix = os.fsdecode(b"\xa0")
    log = directory / "out" / f"{prefix}_Log" / f"{prefix}_AT_GL.csv"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"fit")
    target = log if operation == "unlink" else log.parent
    remove = getattr(Path, operation)

    def busy(path, *args, **kwargs):
        if path == target:
            raise OSError(errno.EBUSY, "log still busy")
        remove(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, operation, busy)
        with pytest.raises(ValueError, match="log still busy") as error:
            job_workspace.retire(directory, plan)
    detail = str(error.value)
    detail.encode("utf-8")
    assert r"\xa0_Log" in detail and f"{target.stat().st_size} bytes" in detail
    if operation == "unlink":
        assert "_AT_GL.csv" in detail and log.read_bytes() == b"fit"
    job_workspace.retire(directory, plan)
    assert not (directory / "out").exists()


@pytest.mark.parametrize("has_notes", [False, True])
def test_retire_warp_import_logs(project, tmp_path, has_notes):
    directory = tmp_path / "work"
    directory.mkdir()
    plan = {
        "work_owner": job_workspace.prepare(project, directory),
        "working_files": ["tilts/proc/S4.xml", "tilts/proc/processed_items.json"],
    }
    logs = directory / "tilts" / "proc" / "logs"
    logs.mkdir(parents=True)
    for name in plan["working_files"]:
        (directory / name).touch()
    if has_notes:
        (logs / "notes.txt").write_bytes(b"keep")
    job_workspace.retire(directory, plan)
    assert not any((directory / name).exists() for name in plan["working_files"])
    if has_notes:
        assert (logs / "notes.txt").read_bytes() == b"keep"
    else:
        assert not (directory / "tilts").exists()


@pytest.fixture
def ready(project, tmp_path):
    original = start(project, tmp_path, "views")
    req = request(original, "wedge.stack")
    preview = services.preview(project, req)
    result = services.execute(project, req, expected=preview.receipt, save=True)
    assert result.tasks[0].state == "new"
    return result.batch, original


def verify_files(root, batch, rid):
    (task,) = services.status(root, batch).tasks
    work = runner.directory(root, task.attempt)
    assert {item.name for item in work.iterdir()} == {"run.log"}
    assert not list((root / "runs").glob(".*.wtmd*"))
    assert {x.name for x in (root / "objects").iterdir()} == {rid}
    with storage.transaction(root, reading=True) as db:
        data = metadata.load(db, rid)
        for item in data.members["setB"].assets:
            assert storage.digest(root / item.path) == item.sha256
    assert not task.revision
    result = services.retry(root, batch, ["setB"])
    assert result.state == "succeeded", result
    next_task = result.tasks[0]
    assert next_task.number == task.number + 1 and next_task.attempt != task.attempt
    assert (root / "objects" / next_task.revision / "stack.mrc").is_file()
    assert {p.name for p in runner.directory(root, next_task.attempt).iterdir()} == {
        "run.log"
    }


@pytest.mark.parametrize("when", ["failed", "cancelled", "publishing"])
def test_work_is_retired_after_unsuccessful_stack(project, ready, monkeypatch, when):
    batch, rid = ready
    execute = processing.execute
    save = metadata.store

    def stop(ctx, recipe):
        result = execute(ctx, recipe)
        assert (ctx.directory / "stack.mrc").exists()
        assert (ctx.directory / "record.json").exists()
        if when == "cancelled":
            task = services.status(project, batch).tasks[0]
            jobs.cancel(project, task.job)
            return result
        raise OSError(errno.ENOSPC, "simulated stop after writing images")

    def late(*args, **kwargs):
        save(*args, **kwargs)
        raise OSError(errno.ENOSPC, "simulated stop during publication")

    with monkeypatch.context() as patch:
        if when == "publishing":
            patch.setattr(metadata, "store", late)
        else:
            patch.setattr(processing, "execute", stop)
        result = services.resume(project, batch)
    assert result.tasks[0].state == ("cancelled" if when == "cancelled" else "failed")
    verify_files(project, batch, rid)


@pytest.mark.parametrize("when", ["produced", "publishing"])
def test_recover_work_after_coordinator_exit(project, ready, when):
    batch, rid = ready
    command = """
import os,sys
from pathlib import Path
from wedgetomo import processing,metadata,services
if sys.argv[3]=='produced':
    original = processing.execute
    def interrupt(*args):
        original(*args)
        os._exit(93)
    processing.execute=interrupt
else:
    original=metadata.store
    def interrupt(*args,**kwargs):
        original(*args,**kwargs)
        os._exit(93)
    metadata.store=interrupt
services.resume(Path(sys.argv[1]),sys.argv[2])
"""
    run = subprocess.run(
        [sys.executable, "-c", command, project, batch, when], timeout=30
    )
    assert run.returncode == 93
    task = services.status(project, batch).tasks[0]
    assert task.state == "running"
    directory = runner.directory(project, task.attempt)
    note = directory / "lab notes.txt"
    note.write_text("preserve this observation")
    # A second scientific job cannot bypass recovery by choosing a new number.
    other = request(rid, "wedge.stack")
    duplicate = services.execute(
        project, other, expected=services.preview(project, other).receipt, save=True
    )
    with pytest.raises(ValueError, match=f"job {task.job}, reconcile first"):
        runner.run(project, duplicate.tasks[0].job)
    result = services.reconcile(project, batch, "setB")
    assert result.tasks[0].state == "interrupted"
    assert note.read_text() == "preserve this observation"
    note.unlink()
    verify_files(project, batch, rid)


def test_reconciliation_never_cleans_a_running_writer(project, ready, monkeypatch):
    batch, _ = ready
    execute = processing.execute
    seen = []

    def observe(ctx, recipe):
        product = execute(ctx, recipe)
        if recipe.kind == "process":
            task = services.status(project, batch).tasks[0]
            before = storage.digest(ctx.directory / "stack.mrc")
            with pytest.raises(ValueError, match="still active"):
                runner.reconcile(project, task.job)
            assert storage.digest(ctx.directory / "stack.mrc") == before
            seen.append((ctx.directory / "stack.mrc").stat().st_ino)
        return product

    monkeypatch.setattr(processing, "execute", observe)
    task = services.resume(project, batch).tasks[0]
    assert task.state == "succeeded"
    result = project / "objects" / task.revision / "stack.mrc"
    assert seen == [result.stat().st_ino]
    assert result.stat().st_nlink == 1
    assert {p.name for p in runner.directory(project, task.attempt).iterdir()} == {
        "run.log"
    }


def test_failed_cleanup_remains_recoverable_with_path_size_and_cause(
    project, ready, monkeypatch
):
    batch, rid = ready
    execute = processing.execute
    unlink = Path.unlink
    paths = []

    def stop(ctx, recipe):
        execute(ctx, recipe)
        paths.append(ctx.directory / "stack.mrc")
        raise OSError(errno.ENOSPC, "interrupted after stack")

    def fault(self, *args, **kwargs):
        if self in paths:
            raise OSError(errno.EBUSY, "temporary storage problem")
        return unlink(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(processing, "execute", stop)
        patch.setattr(Path, "unlink", fault)
        with pytest.raises(ValueError, match="temporary storage problem") as error:
            services.resume(project, batch)
        (partial,) = paths
        assert str(partial) in str(error.value)
        assert f"{partial.stat().st_size} bytes" in str(error.value)
        assert services.status(project, batch).tasks[0].state == "running"
        with pytest.raises(ValueError, match="temporary storage problem"):
            services.reconcile(project, batch, "setB")
        assert partial.exists()
    assert services.reconcile(project, batch, "setB").tasks[0].state == "interrupted"
    verify_files(project, batch, rid)


def test_finished_result_survives_browsing_copy_interruption(project, ready):
    batch, _ = ready
    command = """
import os,sys
from pathlib import Path
from wedgetomo import capacity,folders,services
def crash(source, target,*args,**kwargs):
    if target.name=="stack.mrc" and "outputs" in target.parts:
        target.write_bytes(b"stopped while exporting the analysis view")
        os._exit(81)
    return original(source,target,*args,**kwargs)
original = capacity.copy_file
capacity.copy_file = crash
services.resume(Path(sys.argv[1]),sys.argv[2])
"""
    run = subprocess.run([sys.executable, "-c", command, project, batch], timeout=30)
    assert run.returncode == 81
    task = services.status(project, batch).tasks[0]
    assert task.state == "succeeded"
    managed = project / "objects" / task.revision / "stack.mrc"
    digest = storage.digest(managed)
    assert len(list(project.rglob(".wedge-*.partial"))) == 1
    runner.reconcile(project, task.job)
    assert not list(project.rglob(".wedge-*.partial"))
    (copy,) = project.glob("ScientificJobs/*/attempt-*/outputs/stack.mrc")
    assert not managed.samefile(copy)
    assert storage.digest(copy) == storage.digest(managed) == digest
    copy.write_bytes(b"new analysis")
    runner.reconcile(project, task.job)
    assert copy.read_bytes() == b"new analysis" and storage.digest(managed) == digest


def test_analysis_copy_loss_is_reported_and_recoverable(project, ready, monkeypatch):
    from wedgetomo import capacity

    batch, _ = ready
    copy = capacity.copy_file

    def interrupted(source, target, reserve):
        if target.name == "stack.mrc" and "outputs" in target.parts:
            target.write_bytes(b"partial")
            raise OSError(errno.ENOSPC, "analysis drive full")
        copy(source, target, reserve)

    with monkeypatch.context() as patch:
        patch.setattr(capacity, "copy_file", interrupted)
        result = services.resume(project, batch)
    assert result.state == "succeeded"
    task = result.tasks[0]
    assert len(result.folder_warnings) == 1
    assert (
        f"Job {task.job}" in result.folder_warnings[0]
        and "analysis drive full" in result.folder_warnings[0]
    )
    assert not list(project.rglob(".wedge-*.partial"))
    original = project / "objects" / task.revision / "stack.mrc"
    visible = project / task.folder / "attempt-001/outputs/stack.mrc"
    assert original.exists() and not visible.exists()
    assert services.reconcile(project, batch, "setB").state == "succeeded"
    assert storage.digest(visible) == storage.digest(original)
