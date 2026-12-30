"""CPU-only command and queue protocol tests under the real process guardian."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from wedgetomo import process_guard, warp_actor

# These disposable programs only move small text files. They have no GPU
# runtime, profiler or native executable and are run with CUDA disabled.
_SCRIPT = r"""#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path

def emit(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj))
    tmp.rename(path)

q = Path("proc/tasks")
env = os.environ
mode = env["MOCK_MODE"]
n = int(env["MOCK_COUNT"])
assert env["CUDA_VISIBLE_DEVICES"] == "-1"
assert "WEDGE_WARP_GPU_FD" not in env and "WEDGE_GPU_FD" not in env
assert "CUDA_INJECTION64_PATH" not in env
assert env["DOTNET_EnableDiagnostics_IPC"] == env["DOTNET_EnableDiagnostics_Debugger"] == "0"
assert env["MOCK_SETTING"] == "a value"
assert env["PATH"].startswith(env["MOCK_PATH"])
fd = int(env["MOCK_FD"])
print("mock parent", os.getppid(), flush=True)
if sys.argv[1] != "-d":
    try:
        os.fstat(fd)
    except OSError:
        pass
    else:
        raise AssertionError("manager inherited the lease")
    if sys.argv[1] == "create_settings":
        assert sys.argv[2:] == ["--extension", "*.mrc"]
        Path("frame.settings").write_text("settings")
        sys.exit(0)
    if mode == "manager-error":
        sys.exit(6)
    for sub in ("pending", "done", "running", "failed", "sick", "poisoned", "blacklisted_nodes", "logs"):
        (q / sub).mkdir(parents=True)
    emit(q / "manager.state.json", dict(host_failures={}, task_failures={}))
    print(f"Distributing {n} item(s); workers provisioned externally...")
    for i in range(n + (mode == "extra")):
        task = dict(TaskId=f"unit-{i}", CreatedAt=f"queue-{i}", Stage="preprocess",
                    RequiresGpu=True, RetryCount=0, FailedOnHost=None, Error=None, Result=None)
        emit(q / "pending" / f"unit-{i}.json", task)
    deadline = time.monotonic() + 5
    while not Path("worker-finished").exists():
        if time.monotonic() > deadline:
            sys.exit(7)
        time.sleep(.01)
    print(f"Finished: {n} processed, 0 failed")
    if mode == "two-distributions":
        print(f"Finished: {n} processed, 0 failed")
else:
    assert os.pread(fd, 5, 0) == b"lease"
    if mode == "etomo":
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False) as f:
            assert Path(f.name).parent == Path("etomo/runtime/tmp").absolute()
    assert "DOTNET_ROOT" in env
    assert env["LD_LIBRARY_PATH"].split(":")[-1] == "/usr/lib/wsl/lib"
    assert sys.argv[1:] == ["-d", "0", "-q", str(q.absolute()), "--log-dir", str(Path("proc/logs").absolute())]
    if mode == "worker-error":
        sys.exit(8)
    wid = f"local-{os.getpid()}-gpu0"
    (q / "running" / wid).mkdir()
    for p in sorted((q / "pending").glob("*.json"),reverse=True):
        task = json.loads(p.read_bytes())
        p.unlink()
        if mode == "retry":
            task["RetryCount"] = 1
        if mode == "replacement":
            task["CreatedAt"] = "restarted"
        if mode == "missing" and p.stem == "unit-0":
            continue
        emit(q / "done" / p.name, task)
    if mode == "unfinished":
        (q / "pending" / "late.json").write_text("{}")
    if mode == "failed":
        (q / "failed" / "error.json").write_text("{}")
    (q / "logs" / (wid + ".exit")).write_text("timeout" if mode == "unconfirmed" else "queue empty")
    Path("worker-finished").touch()
"""


def _step(folder=".", mode="ok", count=1):
    verb = {".": "fs_motion", "seeds": "fs_ctf", "tilt": "ts_ctf"}[folder]
    return dict(
        folder=folder,
        count=count,
        manager=[
            verb,
            "--device_list",
            "0",
            "--perdevice",
            "1",
            "--external_provisioner",
        ],
        setup=[["create_settings", "--extension", "*.mrc"]],
        copies={},
        environment=dict(
            MOCK_MODE=mode,
            MOCK_SETTING="a value",
            MOCK_COUNT=str(count),
            PATH=f"{Path(sys.executable).parent}:{os.defpath}",
        ),
    )


def _plan(tmp_path, steps):
    attempt = tmp_path / ("a" * 32)
    attempt.mkdir()
    attempt.with_suffix(".processes").mkdir(mode=0o700)
    for step in steps:
        (attempt / step["folder"]).mkdir(exist_ok=True)
    (attempt / "warp-run.json").write_text(
        json.dumps(dict(steps=steps, attempt=attempt.name))
    )
    for program in ("script manager", "script worker"):
        p = tmp_path / program
        p.write_text(_SCRIPT)
        p.chmod(0o700)
    return attempt


def _call(attempt, step=1):
    folder = attempt.parent
    with (
        (folder / "work.lock").open("ab") as lock,
        (folder / "device.lock").open("w+b") as lease,
    ):
        lease.write(b"lease")
        lease.flush()
        args = [
            sys.executable,
            "-I",
            str(Path(process_guard.__file__).resolve()),
            str(step),
            str(lock.fileno()),
            str(time.monotonic() + 12),
            sys.executable,
            "-I",
            str(Path(warp_actor.__file__).resolve()),
            str(folder / "script manager"),
            str(folder / "script worker"),
            "warp-run.json",
        ]
        env = dict(
            PATH=os.defpath,
            TMPDIR=str(folder),
            CUDA_VISIBLE_DEVICES="-1",
            WEDGE_GPU_FD=str(lease.fileno()),
            WEDGE_WARP_GPU_FD=str(lease.fileno()),
            MOCK_FD=str(lease.fileno()),
            MOCK_PATH=str(Path(sys.executable).parent),
        )
        guardian = subprocess.run(
            args,
            cwd=attempt,
            env=env,
            pass_fds=(lock.fileno(), lease.fileno()),
            start_new_session=True,
            capture_output=True,
            text=True,
            timeout=18,
        )
    assert guardian.returncode == 0, guardian.stderr
    events = [e for e in process_guard.verify(attempt) if e["step"] == step]
    assert [e["event"] for e in events] == ["starting", "owned", "verified"]
    end = events[-1]
    assert end["empty"] and not end["reason"]
    return end, guardian.stderr


def _finished(attempt, step, count):
    end, diagnostic = _call(attempt, step)
    assert end["exit"] == 0, diagnostic
    receipt = json.loads((attempt / f"stage-{step}-complete.json").read_bytes())
    assert receipt["format"] == "wedge.warp-stage/1"
    assert receipt["attempt"] == attempt.name and receipt["actor_pid"] == end["leader"]
    assert receipt["step"] == step and receipt["count"] == count
    assert (
        receipt["plan_sha256"]
        == hashlib.sha256((attempt / "warp-run.json").read_bytes()).hexdigest()
    )
    directory = attempt / receipt["folder"]
    calls = [*receipt["setup"], receipt["manager"], receipt["worker"]]
    assert [c["log"] for c in calls] == ["setup-0.log", "manager.log", "worker.log"]
    for call in calls:
        log = (directory / call["log"]).read_text().splitlines()
        assert log[0] == f"mock parent {end['leader']}"
        assert (
            call["exit"] == 0
            and call["started_ns"] <= call["ended_ns"] <= end["time_ns"]
        )
    assert receipt["queue_empty"] is True
    assert receipt["worker_id"] == f"local-{receipt['worker']['pid']}-gpu0"
    assert [t["id"] for t in receipt["tasks"]] == [f"unit-{i}" for i in range(count)]
    for t in receipt["tasks"]:
        task_file = directory / "proc/tasks/done" / (t["id"] + ".json")
        assert t["sha256"] == hashlib.sha256(task_file.read_bytes()).hexdigest()
    return receipt


def test_one_worker_and_private_prior_copy(tmp_path):
    step = _step()
    step["copies"] = {"prior/proc/v0000.xml": "proc/v0000.xml"}
    attempt = _plan(tmp_path, [step])
    prior = attempt / "prior/proc/v0000.xml"
    prior.parent.mkdir(parents=True)
    prior.write_text("prior")
    receipt = _finished(attempt, 1, 1)
    assert receipt["copies"] == step["copies"]
    assert (attempt / "proc/v0000.xml").read_text() == prior.read_text()
    assert not (attempt / "proc/v0000.xml").samefile(prior)
    assert receipt["setup"][0]["argv"][-1] == "*.mrc"
    with pytest.raises(ValueError, match="prior"):
        warp_actor._plan(attempt, "warp-run.json")


@pytest.mark.parametrize("manager", ["ts_etomo_fiducials", "ts_etomo_patches"])
def test_etomo_directive_uses_owned_worker_scratch(tmp_path, manager):
    step = _step(mode="etomo")
    step["manager"][0] = manager
    attempt = _plan(tmp_path, [step])
    private = attempt / "etomo/runtime/tmp"
    private.mkdir(parents=True)
    _finished(attempt, 1, 1)
    assert len(list(private.iterdir())) == 1


def test_two_separate_queues_and_sorted_completion(tmp_path):
    attempt = _plan(tmp_path, [_step("seeds", count=3), _step("tilt")])
    first = _finished(attempt, 1, 3)
    second = _finished(attempt, 2, 1)
    assert first["folder"] == "seeds" and second["folder"] == "tilt"
    assert first["plan_sha256"] == second["plan_sha256"]
    with pytest.raises(ValueError, match="complete"):
        warp_actor._plan(attempt, "warp-run.json")


@pytest.mark.parametrize(
    "mode",
    [
        "worker-error",
        "manager-error",
        "retry",
        "failed",
        "replacement",
        "missing",
        "unconfirmed",
        "unfinished",
        "extra",
        "two-distributions",
    ],
)
def test_incomplete_operation_has_no_completion(tmp_path, mode):
    attempt = _plan(tmp_path, [_step(mode=mode)])
    end, diagnostic = _call(attempt)
    assert end["exit"] and "Warp" in diagnostic
    assert not (attempt / "stage-1-complete.json").exists()


@pytest.mark.parametrize(
    "more",
    [
        ["--do_axis_search"],
        ["--auto_hand", "1"],
        ["--axis_iter", "2"],
        ["--perdevice", "2"],
    ],
)
def test_only_one_external_pass(more):
    step = _step()
    step["manager"] += more
    with pytest.raises(ValueError, match="Warp"):
        warp_actor._step(step)


def test_existing_inputs_are_not_overwritten(tmp_path):
    source, target = tmp_path / "prior.xml", tmp_path / "active.xml"
    source.write_text("prior")
    target.write_text("current")
    with pytest.raises(FileExistsError):
        warp_actor._stage(tmp_path, {source.name: target.name})
    assert target.read_text() == "current"
