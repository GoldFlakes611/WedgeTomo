"""Single-board external provisioner for MCore's three successive queues.

MCore clears the queue at each boundary. A worker which is still draining
the old queue may claim work in the next one. Keep one lease across all
three stages and retain each instruction while its queue still exists.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import warp_actor as actor
from .geometry import require

STAGES = ("0000-preprocess-", "000000-refine-", "0000-postprocess-")


def _observe(queue: Path, folder: Path, tasks: dict[str, actor.Task]) -> None:
    if any(any((queue / d).glob("*.json")) for d in ("failed", "poisoned")):
        raise ValueError("MCore worker reported a failure")
    # In the normal case the running file remains for the full duration of
    # the GPU work. The worker can move it to done between listing and read.
    for path in [
        *(queue / "running").glob("*/*.json"),
        *(queue / "done").glob("*.json"),
    ]:
        if path.stem in tasks:
            continue
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            continue
        saved = folder / path.name
        saved.write_bytes(raw)
        task = actor._task(saved)
        i = len(tasks)
        require(
            i < len(STAGES) and task["id"].startswith(STAGES[i]),
            "unexpected MCore task sequence",
        )
        tasks[path.stem] = task


def run(
    manager: actor._Process, queue: Path, args: list[str], gpu: dict[str, str], fd: int
) -> None:
    root = queue.parent
    logs = root / "worker-logs"
    tasks: dict[str, actor.Task] = {}
    workers: list[actor.Call] = []
    deadline = time.monotonic() + 60
    while not manager.finished():
        require(time.monotonic() < deadline, "MCore queue did not advance")
        if not any((queue / "pending").glob("*.json")):
            time.sleep(0.04)
            continue
        require(len(workers) < len(STAGES), "unexpected extra MCore worker")
        actor._pending(queue, manager, 1)
        log = root / f"worker-{len(workers) + 1}.log"
        with actor._launch(log, args, gpu, descriptors=(fd,)) as worker:
            while not worker.finished():
                manager.finished()
                _observe(queue, logs, tasks)
                time.sleep(0.04)
            _observe(queue, logs, tasks)
            workers.append(worker.record())
            exit_path = queue / "logs" / f"local-{worker.child.pid}-gpu0.exit"
            require(
                exit_path.read_bytes() == b"queue empty", "incomplete MCore worker exit"
            )
        deadline = time.monotonic() + 60
    summary = manager.log.read_text(errors="replace")
    require(
        len(tasks) == len(STAGES)
        and summary.count("Distributing 1 task(s); workers provisioned externally...")
        == len(STAGES)
        and summary.count("1/1") == len(STAGES)
        and all((logs / f"{k}.log").stat().st_size for k in tasks)
        and not any(
            any((queue / d).glob("*.json")) for d in ("pending", "failed", "poisoned")
        )
        and not any((queue / "running").glob("*/*.json"))
        and [p.stem for p in (queue / "done").glob("*.json")] == [next(reversed(tasks))]
        and json.loads((queue / "manager.state.json").read_bytes())
        == {"host_failures": {}, "task_failures": {}},
        "MCore did not complete all three tasks",
    )
    receipt = dict(
        manager=manager.record(), workers=workers, tasks=list(tasks.values())
    )
    with (root / "worker-complete.json").open("x") as stream:
        json.dump(receipt, stream, sort_keys=True, allow_nan=False)
    print(f"Verified MCore tasks {list(tasks)}", flush=True)
