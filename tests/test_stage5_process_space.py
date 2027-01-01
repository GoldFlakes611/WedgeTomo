"""Preview costs and actual limits for processing on recovered image revisions."""

import time

import pytest
from test_image_steps import load, request, start

from wedgetomo import capacity, jobs, processing, services, storage


@pytest.fixture
def stack(project, tmp_path, monkeypatch):
    monkeypatch.setenv("WEDGE_RESERVE_MIB", "64")
    monkeypatch.setenv("WEDGE_MEMORY_RESERVE_MIB", "64")
    source = start(project, tmp_path, "views")
    return request(source, "wedge.stack")


def test_preview_charges_for_one_stack_and_one_independent_view(project, stack):
    old = {
        p: storage.digest(p) for p in (project / "objects").rglob("*") if p.is_file()
    }
    source = stack.inputs[0].pins["views"]
    data = load(project, source)
    sizes = {a.path: (project / a.path).stat().st_size for a in data.assets}
    p = services.preview(project, stack)
    cost = p.storage
    assert cost.reserve_bytes == 64 << 20 and cost.shortfall_bytes == 0
    assert cost.shared_bytes == sum(sizes.values())
    assert cost.working_bytes == p.resources["memory_mib"] << 20
    assert cost.retained_asset_bytes == cost.browsing_asset_bytes == 2464
    assert cost.peak_growth_bytes >= 2 * 2464 + cost.peak_scratch_bytes
    before = sum(i.stat().st_blocks * 512 for i in project.rglob("*"))
    result = services.execute(project, stack, expected=p.receipt)
    after = sum(i.stat().st_blocks * 512 for i in project.rglob("*"))
    assert 0 < after - before <= cost.peak_growth_bytes
    (task,) = result.tasks
    actual = project / "objects" / task.revision / "stack.mrc"
    copy = project / task.folder / "attempt-001" / "outputs" / "stack.mrc"
    assert actual.stat().st_size == cost.retained_asset_bytes
    assert copy.stat().st_size == cost.browsing_asset_bytes and not copy.samefile(
        actual
    )
    assert storage.digest(copy) == storage.digest(actual)
    for path, digest in old.items():
        assert storage.digest(path) == digest


def test_disk_shortfall_blocks_before_creating_jobs(project, stack, monkeypatch):
    view = services.preview(project, stack)
    cost = view.storage
    before = jobs.status(project)
    monkeypatch.setattr(
        capacity, "free", lambda _: cost.peak_growth_bytes + cost.reserve_bytes - 1
    )
    smaller = services.preview(project, stack)
    assert smaller.storage.shortfall_bytes == 1 and smaller.receipt == view.receipt
    with pytest.raises(ValueError, match="short by 1 bytes"):
        services.execute(project, stack, expected=view.receipt)
    assert jobs.status(project) == before


@pytest.mark.parametrize("fault", ["disk", "host", "pressure"])
def test_recheck_capacity_after_launch_before_commit(
    project, stack, monkeypatch, fault
):
    p = services.preview(project, stack)
    handle = services.execute(project, stack, expected=p.receipt, save=True)
    before = set((project / "objects").iterdir())
    execute = processing.execute

    def stop(ctx, c):
        result = execute(ctx, c)
        if c.kind == "process":
            if fault == "disk":
                monkeypatch.setattr(capacity, "free", lambda _: (64 << 20) - 1)
            else:
                measurement = (1 << 20, 0.0) if fault == "host" else (32 << 30, 1.01)
                monkeypatch.setattr(capacity, "memory", lambda: measurement)
            begin = time.monotonic()
            assert services.status(project, handle.batch).tasks[0].state == "running"
            assert time.monotonic() - begin <= 2.0
        return result

    with monkeypatch.context() as patch:
        patch.setattr(processing, "execute", stop)
        result = services.resume(project, handle.batch)
    assert result.tasks[0].state == "failed" and not result.publication
    assert ("disk space" if fault == "disk" else "memory") in result.tasks[0].detail
    assert set((project / "objects").iterdir()) == before
    assert not list((project / "runs").rglob("*.mrc"))
    assert not list((project / "runs").rglob("incoming"))


def test_same_filesystem_reservations_bound_concurrent_workers(tmp_path, monkeypatch):
    home = tmp_path / "reservations"
    left, right = (tmp_path / n for n in ("left", "right"))
    left.mkdir()
    right.mkdir()
    monkeypatch.setattr(capacity, "_home", lambda: home)
    monkeypatch.setattr(capacity, "free", lambda _: 300)
    monkeypatch.setattr(capacity, "memory", lambda: (500, 0.0))
    with capacity.processing(left, 100, 150, 64, 64):
        assert capacity._reserved(right) == (164, 214)
        with capacity.processing(right, 136, 286, 64, 64):
            assert capacity._reserved(left) == (300, 500)
        with (
            pytest.raises(ValueError, match="short by 1 bytes"),
            capacity.processing(right, 137, 100, 64, 64),
        ):
            pytest.fail()
        with (
            pytest.raises(ValueError, match="memory"),
            capacity.processing(right, 70, 287, 64, 64),
        ):
            pytest.fail()
        with pytest.raises(ValueError, match="reserve"), capacity.writer(right):
            pytest.fail()
    assert not list(home.glob("work-*.lock"))
    with capacity.writer(left):
        with (
            pytest.raises((ValueError, BlockingIOError)),
            capacity.processing(right, 100, 150, 64, 64),
        ):
            pytest.fail()


def test_dead_coordinator_claim_is_reclaimed(tmp_path, monkeypatch):
    import subprocess
    import sys

    home = tmp_path / "claims"
    monkeypatch.setattr(capacity, "_home", lambda: home)
    script = """
from pathlib import Path
import os, sys
from wedgetomo import capacity
root = Path(sys.argv[1])
capacity._home = lambda: root / "claims"
with capacity.processing(root, 16384, 1024, 8192, 1024):
    os._exit(91)
"""
    assert (
        subprocess.run([sys.executable, "-c", script, tmp_path], timeout=20).returncode
        == 91
    )
    assert len(list(home.iterdir())) == 1
    with capacity.processing(tmp_path, 4096, 1024, 8192, 1024):
        assert capacity._reserved(tmp_path) == (12288, 2048)
        assert len(list(home.iterdir())) == 1
    assert not list(home.iterdir())


@pytest.mark.parametrize("excess", [False, True])
def test_local_worker_log_limits_and_exit_proof(tmp_path, monkeypatch, excess):
    import sys

    from wedgetomo import execution, job_budget, process_guard

    monkeypatch.setattr(capacity, "_home", lambda: tmp_path / "claims")
    monkeypatch.setattr(job_budget, "LOG", 1 << 16)
    work = tmp_path / ("e" * 32)
    work.mkdir(mode=0o700)
    work.with_suffix(".processes").mkdir(mode=0o700)
    (work / "run.log").touch()
    count = 100 if excess else 42
    budget = dict(
        growth=32 << 20, working=8 << 20, reserve=64 << 20, memory_floor=64 << 20
    )
    cmd = [
        sys.executable,
        "-I",
        "-c",
        f"import sys;sys.stdout.buffer.write(b'Z'*({count}*1024))",
    ]
    plan = {"work_budget": budget, "commands": [cmd], "outputs": [[]]}
    with (
        storage.locked(work.with_suffix(".lock"), create=True) as lease,
        capacity.processing(tmp_path, **budget) as claim,
    ):
        ctx = execution.Execution(
            tmp_path, work.name, work, lease, plan, time.monotonic() + 10, work_fd=claim
        )
        ctx.check = ctx.check_capacity
        if excess:
            with pytest.raises(ValueError, match="job log exceeds"):
                ctx.run()
        else:
            assert ctx.run() == "Z" * (count * 1024)
        assert len(ctx.captured) <= job_budget.LOG
        assert bytes(ctx.captured) == (work / "run.log").read_bytes()
        assert any(r["event"] == "verified" for r in process_guard.verify(work))
    assert not list((tmp_path / "claims").iterdir())


def test_active_cost_is_visible_and_cannot_be_hidden_with_a_smaller_floor(
    project, stack, monkeypatch, tmp_path
):
    home = tmp_path / "claims"
    monkeypatch.setattr(capacity, "_home", lambda: home)
    original = services.preview(project, stack)
    assert not home.exists()
    floor = original.storage.reserve_bytes
    with capacity.processing(tmp_path, 12345, 100, floor + 1000, 100):
        # Another independent CPU worker can proceed when both demands fit,
        # including the independent post-commit browsing export.
        changed = services.preview(project, stack)
        assert changed.receipt == original.receipt
        assert changed.storage.concurrent_reservation_bytes == 13345
        result = services.execute(project, stack, expected=original.receipt)
        assert result.state == "succeeded" and not result.folder_warnings
        with monkeypatch.context() as patch:
            patch.setattr(
                capacity,
                "free",
                lambda _: floor + 13344 + original.storage.peak_growth_bytes,
            )
            assert services.preview(project, stack).storage.shortfall_bytes == 1
            with pytest.raises(ValueError, match="short by 1 bytes"):
                services.execute(project, stack, expected=changed.receipt)
    assert not list(home.iterdir())
