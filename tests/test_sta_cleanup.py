"""Exercise small, real project transactions with deterministic test operations."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import mrcfile
import numpy as np
import pytest
from test_sta_selections import cli

from wedgetomo import (
    capacity,
    jobs,
    local_queue,
    runner,
    sta_cleanup,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_native,
    storage,
)
from wedgetomo.measured import Record


class Product(Record):
    tree: sta_files.Tree


class Allocation(Record):
    devices: sta_devices.Request


STACK = "IMOD/input.st"


@pytest.fixture
def sample(tmp_path, monkeypatch):
    """Build a stack of three measured planes and an independent sum.

    Test-only CPU producer and consumer exercise the ordinary STA staging,
    queue, registration and publication paths without a cluster or GPU.
    """
    root = tmp_path / "project"
    storage.initialize(root, "series")
    orig = tmp_path / "source.mrc"
    with mrcfile.new(orig) as f:
        f.set_data(np.arange(3 * 20 * 24, dtype="f4").reshape(3, 20, 24))
        f.voxel_size = 2.0
    identity = storage.digest(orig)
    saved = sta_jobs._prepare
    started = Event()
    resume = Event()

    def prepare(project, recipe, request):
        if request.operation not in {"test-stack", "test-consumer", "test-link"}:
            return saved(project, recipe, request)

        def make(work):
            if request.operation == "test-stack":
                work.external("source.mrc", orig, "view", identity)
                (work.path / "IMOD").mkdir()
                with mrcfile.open(work.path / "source.mrc") as inp:
                    stack = inp.data.copy()
                with mrcfile.new(work.path / STACK) as f:
                    f.set_data(stack)
                    f.voxel_size = 2.0
                    # Override mrcfile's creation timestamp for exact replay.
                    f.header.label[0] = b"Detector planes, deterministic fixture"
                work.collect(STACK, "intermediate")
                with mrcfile.new(work.path / "sum.mrc") as f:
                    f.set_data(stack.sum(axis=0))
                work.collect("sum.mrc", "image")
            else:
                tree = sta_files.tree(project, recipe.pins["series"])
                work.bind(tree, [STACK])
                with mrcfile.open(work.path / STACK) as src:
                    with mrcfile.new(work.path / "mean.mrc") as f:
                        f.set_data(src.data.mean(axis=0))
                if request.operation == "test-consumer":
                    started.set()
                    assert resume.wait(12)
                    work.ctx.check()
                    del work.files[STACK]
                work.collect("mean.mrc", "image")
            return Product(tree=work.tree)

        return sta_native.step({}, [], make, retained=1024 * 1024)

    monkeypatch.setattr(sta_jobs, "_prepare", prepare)
    producer = sta_jobs.request("test-stack", "A", {}, Record())
    outcome = sta_jobs.submit(root, producer)
    assert outcome["state"] == "succeeded", outcome
    rev = outcome["revision"]
    tree = sta_files.tree(root, rev)
    paths = tree.inputs(root, verify=True)
    yield root, rev, paths, started, resume, producer
    assert storage.digest(orig) == identity
    assert storage.digest(paths["sum.mrc"]) == tree.need("sum.mrc").sha256
    assert sta_files.tree(root, rev) == tree


def consumer(rev, op="test-consumer"):
    return sta_jobs.request(op, "A", {"series": rev}, Record())


def preview(root, rev):
    return sta_cleanup.cleanup(root, rev, names=[STACK])


def apply(root, rev, token):
    return sta_cleanup.cleanup(root, rev, names=[STACK], confirm=token)


@pytest.mark.parametrize("layout", [(), ((1,),), ((1,), (0,))])
def test_queue_owns_slots_before_planning_on_worker(sample, layout):
    root, rev, *_ = sample
    spec = Allocation(devices=sta_devices.Request(layout=layout))
    job = sta_jobs.request("test-consumer", "A", {"series": rev}, spec)
    number = sta_jobs.submit(root, job, save=True)["job"]
    cpu = local_queue.Limits(memory_mib=4096)
    gpu = local_queue.Limits(memory_mib=4096, gpus=1)
    with local_queue.own(root), ThreadPoolExecutor(max_workers=1) as pool:
        queue = local_queue.Coordinator(root, cpu, pool, paused=True)
        with pytest.raises(ValueError, match="GPU|gpus"):
            queue.submit([number], 4096, False)
        assert not local_queue.entries(root)
        queue = local_queue.Coordinator(root, gpu, pool, paused=True)
        if len(layout) > 1:
            with pytest.raises(ValueError, match="multi-GPU"):
                queue.submit([number], 4096, False)
            assert not local_queue.entries(root)
            return
        queue.submit([number], 4096, False)
    with local_queue.own(root), ThreadPoolExecutor(max_workers=1) as pool:
        queue = local_queue.Coordinator(root, cpu, pool, paused=False)
        queue.pause(False)
        queue.tick()
        (item,) = local_queue.entries(root)
        assert item["gpus"] == 1 and item["vram_mib"] == 4096
        assert item["state"] == "queued" and not queue.work


def test_queued_sta_memory_floor_before_worker(sample):
    root, rev, _, started, *_ = sample
    number = sta_jobs.submit(root, consumer(rev), save=True)["job"]
    with local_queue.own(root), ThreadPoolExecutor(max_workers=1) as pool:
        limits = local_queue.Limits(memory_mib=512)
        queue = local_queue.Coordinator(root, limits, pool, paused=False)
        (ticket,) = queue.submit([number], 16, False)
        queue.tick()
        assert queue.work[ticket][0].result(timeout=5) is None
        queue.tick()
        (item,) = local_queue.entries(root)
        assert item["state"] == "rejected" and "256 MiB" in item["detail"]
        assert not started.is_set() and not jobs.status(root, number)["attempts"]
        assert not runner.directory(root, ticket).exists()


def test_confirm_specific_stack_only_and_regenerate(sample, tmp_path):
    from wedgetomo import projects

    root, rev, paths, _, _, producer = sample
    report = cli("cleanup", root, rev)
    assert report["estimated_bytes"] == paths[STACK].stat().st_size
    assert "confirmation" not in report
    plan = cli("cleanup", root, rev, "--file", STACK)
    assert plan == preview(root, rev)
    token = plan["confirmation"]
    for names in (None, ["sum.mrc"], ["source.mrc"], [STACK, STACK]):
        with pytest.raises(ValueError):
            sta_cleanup.cleanup(root, rev, names=names, confirm=token)
    assert paths[STACK].exists()
    expected = storage.digest(paths[STACK])
    result = cli("cleanup", root, rev, "--file", STACK, "--confirm", token)
    assert result["applied"] and not paths[STACK].exists()
    assert result["removed_bytes"] == plan["estimated_bytes"]
    assert not sta_cleanup.cleanup(root, rev)["files"]
    with pytest.raises(ValueError):
        apply(root, rev, token)
    assert sta_jobs.inspect(root, rev).operation == "test-stack"
    new = sta_jobs.submit(root, producer)
    assert new["state"] == "succeeded"
    assert sta_files.tree(root, new["revision"]).need(STACK).sha256 == expected
    backup = tmp_path / "backup"
    restored = tmp_path / "copy"
    projects.backup(root, backup)
    projects.restore(backup, restored)
    assert not sta_cleanup.cleanup(restored, rev)["files"]
    assert sta_files.tree(restored, rev).inputs(restored, ["sum.mrc"], verify=True)
    assert (
        preview(restored, new["revision"])["estimated_bytes"] == plan["estimated_bytes"]
    )


def test_protect_shared_files_and_active_references(sample, monkeypatch):
    root, rev, paths, *_ = sample
    token = preview(root, rev)["confirmation"]
    verify = sta_cleanup.sta_io.verify
    linked = []

    def during_validation(path, *args):
        if path == paths[STACK] and not linked:
            # Publish a new consumer after preview, before the commit.
            monkeypatch.setattr(sta_cleanup.sta_io, "verify", verify)
            result = sta_jobs.submit(root, consumer(rev, "test-link"))
            assert result["state"] == "succeeded", result
            linked.append(result["revision"])
        return verify(path, *args)

    monkeypatch.setattr(sta_cleanup.sta_io, "verify", during_validation)
    with pytest.raises(ValueError, match="changed during"):
        apply(root, rev, token)
    status = preview(root, rev)
    assert not status["estimated_bytes"] and "confirmation" not in status
    assert status["files"][0]["consumers"] == linked
    assert (
        sta_files.tree(root, linked[0]).inputs(root, [STACK], verify=True)[STACK]
        == paths[STACK]
    )


def test_pending_unlink_retry_and_edited_stack(sample, monkeypatch):
    root, rev, paths, *_ = sample
    token = preview(root, rev)["confirmation"]
    unlink = Path.unlink

    def interrupted(path, *args, **kwargs):
        if path == paths[STACK]:
            raise OSError("writer still closing")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "unlink", interrupted)
        failure = apply(root, rev, token)
    assert not failure["applied"] and failure["removed_bytes"] == 0
    assert failure["unresolved"][0]["bytes"] == paths[STACK].stat().st_size
    retry = preview(root, rev)
    assert retry["files"][0]["retry"] and retry["confirmation"] != token
    assert apply(root, rev, retry["confirmation"])["applied"]
    assert not paths[STACK].exists()


def test_stale_preview_after_change(sample):
    root, rev, paths, *_ = sample
    token = preview(root, rev)["confirmation"]
    with paths[STACK].open("ab") as stream:
        stream.write(b"trailing partial image")
    with pytest.raises(ValueError, match="stale"):
        apply(root, rev, token)
    assert paths[STACK].is_file() and preview(root, rev)["estimated_bytes"] == 0


def test_queued_restart_live_cancellation_and_resume(sample):
    root, rev, paths, started, resume, _ = sample
    token = preview(root, rev)["confirmation"]
    job = sta_jobs.submit(root, consumer(rev), save=True)["job"]
    limits = local_queue.Limits(memory_mib=768)
    with local_queue.own(root), ThreadPoolExecutor(max_workers=1) as pool:
        queue = local_queue.Coordinator(root, limits, pool, paused=True)
        queue.submit([job], 512, False)
        queue.tick()
        assert (
            not queue.work and "queued" in preview(root, rev)["files"][0]["blocked"][0]
        )
        with pytest.raises(ValueError, match="stale"):
            apply(root, rev, token)
    with local_queue.own(root), ThreadPoolExecutor(max_workers=1) as pool:
        queue = local_queue.Coordinator(root, limits, pool, paused=False)
        assert queue.paused
        queue.pause(False)
        queue.tick()
        try:
            assert started.wait(8), local_queue.entries(root)
            start = time.monotonic()
            attempt = jobs.status(root, job)["attempts"][-1]
            assert attempt["state"] == "running"
            scratch = root / "runs" / attempt["id"] / "sta-work"
            assert (scratch / "mean.mrc").exists()
            with pytest.raises(ValueError, match="stale"):
                apply(root, rev, token)
            jobs.cancel(root, job)
            assert time.monotonic() - start < 2
            assert not preview(root, rev)["estimated_bytes"] and scratch.exists()
            assert paths[STACK].exists()
        finally:
            resume.set()

        def finish():
            for future, _, _ in queue.work.values():
                assert future.result(timeout=10) is None
            queue.tick()
            return local_queue.entries(root)[-1]

        assert finish()["state"] == "cancelled"
        assert not scratch.exists() and paths[STACK].exists()
        queue.pause(True)
        queue.submit([job], 512, True)
        assert "confirmation" not in preview(root, rev)
        queue.pause(False)
        queue.tick()
        result = finish()
        assert result["state"] == "succeeded", result
        assert sta_files.tree(root, result["revision"]).inputs(root, verify=True)
    assert apply(root, rev, preview(root, rev)["confirmation"])["applied"]


def test_low_space_preserves_previous_branch(sample, monkeypatch):
    root, rev, paths, _, resume, _ = sample
    resume.set()
    job = sta_jobs.submit(root, consumer(rev), save=True)["job"]
    with monkeypatch.context() as fault:
        fault.setattr(capacity, "free", lambda _: 0)
        with pytest.raises(ValueError, match="disk space"):
            runner.run(root, job)
    assert not list((root / "runs").glob("*/sta-work"))
    assert paths[STACK].exists()
    assert runner.run(root, job)["state"] == "succeeded"


def test_reconcile_staged_sta_map_after_owned_coordinator_exit(sample, tmp_path):
    import subprocess
    import sys

    from test_sta_assets import density, register

    from wedgetomo import sta_assets

    root, rev, paths, *_ = sample
    photo = tmp_path / "map.mrc"
    density(photo)
    old = storage.digest(photo)
    recipe = sta_jobs.request(
        "map-import",
        "map",
        {},
        sta_assets.Import(
            path=str(photo), registration=register(), sha256=old, retain=True
        ),
    )
    number = sta_jobs.submit(root, recipe, save=True)["job"]
    # Exit just our isolated test coordinator after preparing a real import.
    script = """
import os,sys
from pathlib import Path
from wedgetomo import runner,sta_jobs
stage=sta_jobs.execute
def stop(*args):
    stage(*args)
    os._exit(93)
sta_jobs.execute=stop
runner.run(Path(sys.argv[1]),int(sys.argv[2]))
"""
    outcome = subprocess.run(
        [sys.executable, "-c", script, root, str(number)], timeout=25
    )
    assert outcome.returncode == 93
    item = jobs.status(root, number)["attempts"][-1]
    assert item["state"] == "running"
    folder = runner.directory(root, item["id"])
    assert (folder / "sta-work").is_dir()
    assert not preview(root, rev)["estimated_bytes"]
    recovered = runner.reconcile(root, number)
    assert recovered["state"] == "interrupted"
    assert not (folder / "sta-work").exists() and not (folder / "record.json").exists()
    assert preview(root, rev)["estimated_bytes"] == paths[STACK].stat().st_size
    result = runner.run(root, number, retry=True)
    assert result["state"] == "succeeded"
    assert (
        storage.digest(photo)
        == old
        == sta_assets.load(root, result["revision"]).file.sha256
    )
