"""A recording MPI launcher with distinct physical and process-local ordinals."""

import json
import subprocess
import sys

import pytest

from wedgetomo import science as s
from wedgetomo import sta_devices as gpu
from wedgetomo import sta_native, sta_options


def boards(n):
    return tuple(
        gpu.Board(
            index=i,
            name=f"board {i}",
            uuid=f"GPU-12345678-1234-1234-abcd-{i:012d}",
            driver="simulation",
            total_mib=8192,
        )
        for i in range(n)
    )


def mode(ranks=3, threads=2):
    return sta_options.RefinementMode(
        ranks=ranks, threads=threads, gpu=True, split_halves=ranks > 1
    )


def command(binding, name="relion_refine_mpi"):
    return s.Command(
        program=name, arguments=("--j", str(binding.threads), "--gpu", binding.relion)
    )


@pytest.fixture
def recording(tmp_path, monkeypatch):
    # The worker receives all native arguments and launcher environment.
    programs = {
        "mpiexec": """import os,subprocess,sys
assert sys.argv[1]=='-n'
for rank in range(int(sys.argv[2])):
    subprocess.run(sys.argv[3:],env=dict(os.environ,TEST_RANK=str(rank)),check=True)
""",
        "relion_refine_mpi": """import json,os,sys
print(json.dumps([os.environ.get('TEST_RANK'),sys.argv[1:],os.environ['CUDA_VISIBLE_DEVICES'],os.environ['OMP_THREAD_LIMIT']]))
""",
    }
    programs["relion_refine"] = programs["relion_refine_mpi"]
    programs["hydra_pmi_proxy"] = ""
    for name, script in programs.items():
        path = tmp_path / name
        path.write_text(f"#!{sys.executable}\n" + script)
        path.chmod(0o700)

    def pin(name):
        if not (tmp_path / name).is_file():
            raise ValueError(f"missing native executable {name}")
        return tmp_path / name, s.Build(
            name=name, version="dispatch control", sha256="a" * 64
        )

    monkeypatch.setattr(sta_native, "executable", pin)
    monkeypatch.setenv("WEDGE_STA_GPU_LIB", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize(
    "visible,layout,wire",
    [
        ("1,0", ((0, 1), (1, 0)), "1,0:0,1"),
        ("3,1,0,2", (), "0,1:2,3"),
    ],
)
def test_real_arguments_and_worker_environment(recording, visible, layout, wire):
    pool = boards(len(visible.split(",")))
    seen = gpu.allocation(pool, visible=visible, container="all")
    req = gpu.Request(layout=layout)
    result = gpu.resolve(
        gpu.Request.model_validate_json(req.model_dump_json()), seen, refinement=mode()
    )
    call = gpu.launcher(command(result), 3, 2, result)
    assert call.argv[:4] == [
        str(recording / "mpiexec"),
        "-n",
        "3",
        str(recording / "relion_refine_mpi"),
    ]
    log = subprocess.run(
        call.argv,
        env=call.env,
        check=True,
        text=True,
        capture_output=True,
        cwd=recording,
    )
    devices = ",".join(pool[int(i)].uuid for i in visible.split(","))
    assert [json.loads(line) for line in log.stdout.splitlines()] == [
        [str(rank), ["--j", "2", "--gpu", wire], devices, "2"] for rank in range(3)
    ]


def test_preview_reuses_only_unchanged_worker_identity(recording, monkeypatch):
    from wedgetomo import selections, sta_activity, sta_jobs, storage

    root = recording / "study"
    storage.initialize(root, "worker preview")
    worker = recording / "relion_refine_mpi"
    recipe = sta_jobs.request(
        "relion-refine", "A", {}, selections.Edit(reason="preview the recording worker")
    )
    reads = []
    digest = storage.file_digest

    def observe(path):
        if path == worker:
            reads.append(path)
        return digest(path)

    def prepare(root, c, req):
        target = sta_activity.target(worker.name, worker)
        return sta_jobs.Step(
            {"worker": target.model_dump(mode="json")}, lambda ctx: pytest.fail()
        )

    monkeypatch.setattr(storage, "file_digest", observe)
    monkeypatch.setattr(sta_jobs, "_prepare", prepare)
    first = sta_jobs.preview(root, recipe)
    assert sta_jobs.preview(root, recipe) == first
    assert len(reads) == 1
    # Submission planning still verifies the worker independently.
    assert sta_jobs.plan(root, recipe) == first
    assert len(reads) == 2
    replacement = recording / "new-worker"
    replacement.write_bytes(worker.read_bytes().replace(b"TEST_RANK", b"WORK_RANK"))
    replacement.chmod(0o700)
    replacement.replace(worker)
    changed = sta_jobs.preview(root, recipe)
    assert changed != first and len(reads) == 3
    result = changed["product"]["metadata"]["preview"]["worker"]
    assert result["sha256"] == digest(worker)
    worker.unlink()
    with pytest.raises(FileNotFoundError):
        sta_jobs.preview(root, recipe)
    replacement.write_bytes(b"#!/bin/sh\nexit 0\n")
    replacement.chmod(0o700)
    replacement.replace(worker)
    assert sta_jobs.plan(root, recipe) == sta_jobs.plan(root, recipe)
    assert len(reads) == 5


def test_relocation_recomputes_indices_and_limits_visibility(recording):
    first = boards(4)
    new = gpu.allocation(first, visible="3,2,1", container="1,2,3")
    req = gpu.Request(layout=((first[1].uuid, 3),))
    original = gpu.resolve(req, first, refinement=mode(1))
    current = gpu.resolve(req, new, refinement=mode(1))
    assert original.relion == "0,1" and current.relion == "1,0"
    assert current.visible == first[3].uuid + "," + first[1].uuid
    call = gpu.launcher(command(current, "relion_refine"), 1, 2, current)
    assert call.argv[0] == str(recording / "relion_refine")
    assert call.env["CUDA_VISIBLE_DEVICES"] == current.visible
    with pytest.raises(ValueError, match="unavailable"):
        gpu.resolve(req, new[:2], refinement=mode(1))
    assert gpu.resolve(gpu.Request(layout=((3,), (1,))), first).devices == [1, 0]


def test_unsupported_assignments_rejected_before_launch(recording):
    pool = boards(2)
    with pytest.raises(ValueError, match="unavailable"):
        gpu.allocation(pool, visible="0,1", container="1")
    with pytest.raises(ValueError, match="ranks"):
        gpu.resolve(gpu.Request(layout=((0, 1),)), pool, refinement=mode())
    with pytest.raises(ValueError, match="thread"):
        gpu.resolve(gpu.Request(layout=((0,), (1,))), pool, refinement=mode())
    result = gpu.resolve(gpu.Request(), pool, refinement=mode())
    with pytest.raises(ValueError, match="unsupported"):
        gpu.launcher(command(result, "relion_tomo_subtomo_mpi"), 3, 2, result)
    with pytest.raises(ValueError, match="mismatch"):
        gpu.launcher(command(result), 5, 2, result)
    (recording / "mpiexec").unlink()
    with pytest.raises(ValueError, match="missing native executable"):
        gpu.launcher(command(result), 3, 2, result)


def test_cancelled_recording_group_releases_both_simulated_devices(
    recording, monkeypatch
):
    """An isolated fixture with no driver, no activity claims and a real job cancel."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from wedgetomo import (
        device,
        gpu_lease,
        jobs,
        process_guard,
        runner,
        selections,
        sta_activity,
        sta_jobs,
        sta_reservation,
        storage,
    )

    project = recording / "project"
    storage.initialize(project, "two devices")
    marker = recording / "worker-entered"
    worker = recording / "relion_refine_mpi"
    worker.write_text(
        f"#!{sys.executable}\nfrom pathlib import Path\nimport time\nPath({str(marker)!r}).touch()\ntime.sleep(45)\n"
    )

    class Simulation:
        def __init__(self, board, index, binding):
            self.device = device.Device(
                board.uuid,
                board.name,
                board.driver,
                board.total_mib * device.MIB,
                binding.visible,
                None,
                board.index,
                index,
            )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def identity(self):
            return self.device

        def sample(self):
            return device.Usage(
                time.time_ns(), 7 * 1024**3, 1024**3, {}, 6 * 1024**3, 0.0
            )

    monkeypatch.setattr(gpu_lease, "_home", lambda: recording / "test-only-locks")
    monkeypatch.setattr(sta_reservation, "Observer", Simulation)
    monkeypatch.setattr(
        sta_activity, "profiler", lambda: recording / "unused-CPU-control"
    )
    physical = boards(2)
    assignment = gpu.resolve(gpu.Request(), physical, refinement=mode())
    call = gpu.launcher(command(assignment), 3, 2, assignment)

    def fixture(root, c, req):
        def perform(work):
            call.run(work)
            raise AssertionError("recording group should be cancelled")

        return sta_native.step({}, [call], perform)

    monkeypatch.setattr(sta_jobs, "_prepare", fixture)
    config = sta_jobs.request(
        "relion-extract",
        "test",
        {},
        selections.Edit(reason="bounded cancellation"),
        timeout_s=80,
    )
    job = sta_jobs.submit(project, config, save=True)["job"]
    with ThreadPoolExecutor(max_workers=1) as executor:
        task = executor.submit(runner.run, project, job)
        deadline = time.monotonic() + 15
        while not marker.exists() and not task.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        if task.done():
            pytest.fail(str(task.result()))
        try:
            assert marker.is_file()
            for board in physical:
                with pytest.raises(gpu_lease.Busy):
                    gpu_lease._available(board.uuid)
        finally:
            jobs.cancel(project, job)
        result = task.result(timeout=35)
    assert result["state"] == "cancelled"
    work = runner.directory(project, result["attempt"])
    events = process_guard.verify(work)
    assert any(ev["event"] == "stop" for ev in events)
    assert any(ev["event"] == "verified" and ev["empty"] for ev in events)
    assert not (work / "sta-work").exists()
    for board in physical:
        gpu_lease._available(board.uuid)
    assert not list((recording / "test-only-locks").glob("*.pending"))


@pytest.mark.parametrize(
    "ranks,device_count,expected", [(1, 1, "4294"), (3, 1, "2147"), (3, 2, "4294")]
)
def test_relion_gpu_headroom(recording, monkeypatch, ranks, device_count, expected):
    from wedgetomo import sta_checkpoint, sta_refine

    monkeypatch.setattr(gpu, "inventory", lambda: boards(device_count))
    spec = sta_refine.Schedule(iterations=3, ranks=ranks, devices=gpu.Request())
    settings = sta_checkpoint.Settings(
        mode="auto" if ranks > 1 else "initial",
        classes=1,
        symmetry="C1",
        skip_align=False,
        skip_rotate=False,
        spa=False,
        diameter_A=100.0,
    )
    for values, value in (({}, expected), ({"free_gpu_memory": 1800}, "1800")):
        call = sta_refine._launch(spec, settings, values, resume=False)
        assert call.argv[call.argv.index("--free_gpu_memory") + 1] == value


@pytest.mark.integration
def test_native_rank_proxy(tmp_path):
    import os

    if os.environ.get("WEDGE_INTEGRATION") != "1":
        pytest.skip("needs qualified local MPICH")
    program = """
import json, os
from wedgetomo import sta_activity, cuda_events
worker, _ = cuda_events.identity(os.getpid())
proxy, _ = cuda_events.identity(worker.parent)
try:
    sta_activity._mpi_parent(worker, worker.pid)
except ValueError:
    pass
else:
    raise AssertionError("expected launcher mismatch")
assert sta_activity._mpi_parent(worker, proxy.parent) == proxy
print(json.dumps([os.environ['PMI_RANK'],proxy.parent,proxy.pid,worker.pid,worker.session]))
"""
    path, _ = sta_native.executable("mpiexec")
    with subprocess.Popen(
        [str(path), "-n", "3", sys.executable, "-c", program],
        env=dict(
            os.environ,
            HYDRA_LAUNCHER="fork",
            CUDA_VISIBLE_DEVICES="",
            UCX_TLS="self,sm",
            LD_LIBRARY_PATH=os.environ["WEDGE_STA_GPU_LIB"],
        ),
        cwd=tmp_path,
        start_new_session=True,
        text=True,
        stdout=subprocess.PIPE,
    ) as proc:
        out, _ = proc.communicate(timeout=45)
        assert proc.returncode == 0
    rows = [json.loads(line) for line in out.splitlines()]
    print("MPI linkage", proc.pid, rows)
    assert sorted(r[0] for r in rows) == ["0", "1", "2"]
    assert {r[1] for r in rows} == {proc.pid}
    assert len({r[2] for r in rows}) == 1
    assert all(r[3] == r[4] for r in rows)
