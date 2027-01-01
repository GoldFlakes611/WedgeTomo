"""Standard-library supervisor for a single provisioned Warp queue.

Run this file directly with python -I inside process_guard. The outer guard
owns the session, deadline, leases, cancellation and descendant cleanup.
"""

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict


class Step(TypedDict):
    folder: str
    setup: list[list[str]]
    manager: list[str]
    count: int
    environment: dict[str, str]
    copies: dict[str, str]


class Call(TypedDict):
    argv: list[str]
    pid: int
    exit: int
    log: str
    started_ns: int
    ended_ns: int


class Task(TypedDict):
    id: str
    created_at: str
    sha256: str


def _step(obj: Any) -> Step:
    if not isinstance(obj, dict) or obj.keys() != Step.__required_keys__:
        raise ValueError("invalid Warp step fields")
    count = obj["count"]
    if type(count) is not int or count < 1 or not isinstance(obj["setup"], list):
        raise ValueError("invalid Warp task count or setup")
    for name in ("copies", "environment"):
        table = obj[name]
        if not isinstance(table, dict) or not all(
            isinstance(v, str) for v in table.values()
        ):
            raise ValueError(f"invalid Warp {name}")
    for args in [*obj["setup"], obj["manager"]]:
        if (
            not isinstance(args, list)
            or not args
            or not all(isinstance(v, str) for v in args)
        ):
            raise ValueError("expected literal Warp argument vectors")
    manager: list[str] = obj["manager"]
    if manager.count("--external_provisioner") != 1 or "--do_axis_search" in manager:
        raise ValueError("expected one externally provisioned Warp pass")
    for name, value in (
        ("--device_list", "0"),
        ("--perdevice", "1"),
        ("--auto_hand", "0"),
        ("--axis_iter", "0"),
    ):
        if name in ("--auto_hand", "--axis_iter") and name not in manager:
            continue
        if manager.count(name) != 1:
            raise ValueError(f"expected a single Warp {name} value")
        i = manager.index(name) + 1
        if manager[i : i + 1] != [value] or (
            i + 1 < len(manager) and not manager[i + 1].startswith("--")
        ):
            raise ValueError(f"unexpected Warp {name} value")
    return Step(
        folder=obj["folder"],
        setup=obj["setup"],
        manager=manager,
        count=count,
        environment=obj["environment"],
        copies=obj["copies"],
    )


def _plan(root: Path, name: str) -> tuple[Step, int, str]:
    if name != "warp-run.json":
        raise ValueError("unexpected Warp plan name")
    raw = (root / name).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw)
    if (
        not isinstance(doc, dict)
        or doc.keys() != {"attempt", "steps"}
        or doc["attempt"] != root.name
        or not re.fullmatch("[a-f0-9]{32}", root.name)
        or not isinstance(doc["steps"], list)
    ):
        raise ValueError("Warp plan does not match this attempt")
    steps = [_step(item) for item in doc["steps"]]
    if [s["folder"] for s in steps] not in (["."], ["seeds", "tilt"]):
        raise ValueError("unexpected Warp step directories")
    previous = root / "stage-1-complete.json"
    if (root / "stage-2-complete.json").exists():
        raise ValueError("Warp attempt already complete")
    if previous.exists():
        record = json.loads(previous.read_bytes())
        if (
            len(steps) != 2
            or record["attempt"] != root.name
            or record["plan_sha256"] != digest
            or record["step"] != 1
            or record["folder"] != "seeds"
            or record["queue_empty"] is not True
        ):
            raise ValueError("unexpected prior Warp completion")
        return steps[1], 2, digest
    return steps[0], 1, digest


def _stage(folder: Path, copies: dict[str, str]) -> None:
    def local(name: str) -> Path:
        item = folder / name
        if (
            not name
            or name.startswith("/")
            or any(s in ("", ".", "..") for s in name.split("/"))
            or item.resolve() != item
        ):
            raise ValueError("expected a staged relative Warp path")
        return item

    for src, dst in copies.items():
        source, target = local(src), local(dst)
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as f, target.open("xb") as g:
            shutil.copyfileobj(f, g, 1 << 20)


def _environments(
    worker: str, overlay: dict[str, str]
) -> tuple[dict[str, str], dict[str, str], int]:
    # The lease was already checked and inherited in process_guard. Never
    # pass it to manager/setup, and keep the supervisor's own copy open.
    base = dict(os.environ)
    fd = int(base.pop("WEDGE_WARP_GPU_FD"))
    if fd <= 2 or not stat.S_ISREG(os.fstat(fd).st_mode):
        raise ValueError("missing guarded Warp lease")
    if any(
        k.startswith(("CUDA_", "NVIDIA_", "WEDGE_")) or k in {"TMPDIR", "HOME"}
        for k in overlay
    ):
        raise ValueError("unexpected Warp hardware or ownership override")
    base.update(
        DOTNET_CLI_HOME=base["TMPDIR"],
        DOTNET_CLI_TELEMETRY_OPTOUT="1",
        # A terminated .NET child can otherwise leave its diagnostic socket
        # and debugger FIFOs in the attempt. GPU tracing is independent.
        DOTNET_EnableDiagnostics_IPC="0",
        DOTNET_EnableDiagnostics_Debugger="0",
        DOTNET_PROCESSOR_COUNT="1",
        XDG_CACHE_HOME=base["TMPDIR"],
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        LC_ALL="C.UTF-8",
        PYTHONDONTWRITEBYTECODE="1",
    )
    cpu = {**base, **overlay, "CUDA_VISIBLE_DEVICES": "-1"}
    for key in (
        "CUDA_INJECTION64_PATH",
        "WEDGE_TRACE_ATTEMPT",
        "WEDGE_TRACE_DIR",
        "WEDGE_GPU_FD",
    ):
        cpu.pop(key, None)
    directory = Path(worker).parent
    gpu = dict(
        base,
        PATH=f"{directory}:{base['PATH']}",
        LD_LIBRARY_PATH=f"{directory.parent}/lib:{directory}:/usr/lib/wsl/lib",
        DOTNET_ROOT=str(directory.parent / "lib/dotnet"),
    )
    gpu.update(overlay)
    return cpu, gpu, fd


@dataclass
class _Process:
    child: subprocess.Popen[bytes]
    args: list[str]
    log: Path
    start: int
    end: int = 0

    def finished(self) -> bool:
        status = self.child.poll()
        if status is None:
            return False
        self.end = self.end or time.time_ns()
        if status:
            raise ValueError(f"Warp exited with status {status}, see {self.log.name}")
        return True

    def record(self) -> Call:
        self.child.wait()
        self.finished()
        return Call(
            argv=self.args,
            pid=self.child.pid,
            exit=self.child.returncode,
            log=self.log.name,
            started_ns=self.start,
            ended_ns=self.end,
        )


@contextmanager
def _launch(
    log: Path,
    argv: list[str],
    env: dict[str, str],
    *,
    descriptors: tuple[int, ...] = (),
) -> Iterator[_Process]:
    with log.open("xb") as stream:
        start = time.time_ns()
        child = subprocess.Popen(
            argv,
            cwd=log.parent,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            pass_fds=descriptors,
        )
    try:
        yield _Process(child, argv, log, start)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


def _task(path: Path) -> Task:
    raw = path.read_bytes()
    task = json.loads(raw)
    if (
        task["TaskId"] != path.stem
        or task["Stage"] != "preprocess"
        or task["RequiresGpu"] is not True
        or type(task["RetryCount"]) is not int
        or task["RetryCount"] != 0
        or any(task[k] is not None for k in ("Result", "FailedOnHost", "Error"))
        or not isinstance(task["CreatedAt"], str)
        or not task["CreatedAt"]
    ):
        raise ValueError(f"unexpected, failed or retried Warp task {path.name}")
    return Task(
        id=path.stem,
        created_at=task["CreatedAt"],
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _pending(queue: Path, manager: _Process, count: int) -> list[Task]:
    deadline = time.monotonic() + 60
    while True:
        if manager.finished() or time.monotonic() > deadline:
            raise ValueError("Warp manager stopped or timed out before queue admission")
        pending = sorted((queue / "pending").glob("*.json"))
        if len(pending) > count:
            raise ValueError("unexpected number of Warp tasks")
        if len(pending) == count:
            return [_task(p) for p in pending]
        time.sleep(0.02)


def _wait(manager: _Process, worker: _Process, queue: Path) -> None:
    deadline = None
    while True:
        done_manager = manager.finished()
        done_worker = worker.finished()
        if done_manager and done_worker:
            return
        if any(any((queue / x).glob("*.json")) for x in ("failed", "poisoned")):
            raise ValueError("Warp reported a failed task")
        if done_manager or done_worker:
            deadline = deadline or time.monotonic() + 40
            if time.monotonic() > deadline:
                raise ValueError("incomplete Warp manager or worker exit")
        time.sleep(0.04)


def _complete(
    queue: Path, manager: _Process, worker_id: str, expected: list[Task]
) -> list[Task]:
    count = len(expected)
    with manager.log.open(encoding="utf8", errors="replace") as stream:
        milestones = [
            line.rstrip()
            for line in stream
            if line.startswith(("Distributing ", "Finished:"))
        ]
    empty = ("failed", "pending", "sick", "poisoned", "blacklisted_nodes")
    if (
        any(any((queue / d).iterdir()) for d in empty)
        or list((queue / "running").iterdir()) != [queue / "running" / worker_id]
        or any((queue / "running" / worker_id).glob("*.json"))
        or json.loads((queue / "manager.state.json").read_bytes())
        != {"host_failures": {}, "task_failures": {}}
        or (queue / "logs" / f"{worker_id}.exit").read_bytes() != b"queue empty"
        or milestones
        != [
            f"Distributing {count} item(s); workers provisioned externally...",
            f"Finished: {count} processed, 0 failed",
        ]
    ):
        raise ValueError("unconfirmed Warp queue completion or worker exit")
    done = [_task(p) for p in sorted((queue / "done").glob("*.json"))]
    if [(t["id"], t["created_at"]) for t in done] != [
        (t["id"], t["created_at"]) for t in expected
    ]:
        raise ValueError("Warp completed tasks differ from admitted tasks")
    return done


def run(launcher: str, worker: str, name: str) -> None:
    root = Path.cwd()
    step, index, digest = _plan(root, name)
    folder = root / step["folder"]
    if not folder.is_dir() or folder != folder.resolve():
        raise ValueError("expected an isolated Warp stage folder")
    cpu, gpu, fd = _environments(worker, step["environment"])
    if step["manager"][0] in ("ts_etomo_patches", "ts_etomo_fiducials"):
        # WarpWorker2 creates the random .tmp and .adoc pair before it calls
        # batchruntomo. Keep both in the same owned scratch as the Java child.
        temp = root / "etomo/runtime/tmp"
        if not temp.is_dir():
            raise ValueError("missing private Etomo temporary directory")
        gpu["TMPDIR"] = str(temp)
    _stage(folder, step["copies"])
    prepared = []
    for i, args in enumerate(step["setup"]):
        with _launch(folder / f"setup-{i}.log", [launcher, *args], cpu) as proc:
            prepared.append(proc.record())

    output = folder / "proc"
    queue = output / "tasks"
    if queue.exists():
        raise ValueError("expected a fresh Warp work queue")
    cmd = [worker, "-d", "0", "-q", str(queue), "--log-dir", str(output / "logs")]
    with _launch(folder / "manager.log", [launcher, *step["manager"]], cpu) as manager:
        pending = _pending(queue, manager, step["count"])
        with _launch(folder / "worker.log", cmd, gpu, descriptors=(fd,)) as runner:
            _wait(manager, runner, queue)
            worker_id = f"local-{runner.child.pid}-gpu0"
            done = _complete(queue, manager, worker_id, pending)
            receipt = dict(
                format="wedge.warp-stage/1",
                attempt=root.name,
                step=index,
                folder=step["folder"],
                plan_sha256=digest,
                actor_pid=os.getpid(),
                count=step["count"],
                copies=step["copies"],
                setup=prepared,
                manager=manager.record(),
                worker=runner.record(),
                worker_id=worker_id,
                queue_empty=True,
                tasks=done,
            )
    with (root / f"stage-{index}-complete.json").open("x", encoding="utf8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    _, executable, binary, filename = sys.argv
    run(executable, binary, filename)
