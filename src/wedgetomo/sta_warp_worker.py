"""One WarpTools task queue and its single supervised, reservation-owning worker.

Run as an installed module. Use external provisioning because the pinned local
provisioner kills workers at shutdown before their CUDA streams have flushed.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import warp_actor
from .geometry import require


def run(manager: str, worker: str, count: int, argv: list[str]) -> None:
    root = Path.cwd()
    mcore = Path(manager).name == "MCore"
    name = "MCore" if mcore else argv[0]
    require(
        count > 0 and argv.count("--external_provisioner") == 1,
        "expected a bounded external WarpTools queue",
    )
    for flag, value in (
        ("--devicelist" if mcore else "--device_list", "0"),
        ("--perdevice", "1"),
        ("--task_dir", "tasks"),
    ):
        i = argv.index(flag)
        require(
            argv[i + 1] == value and argv.count(flag) == 1,
            f"invalid Warp assignment {flag}",
        )
    queue = root / "tasks"
    require(not queue.exists(), "Warp queue already exists")
    logs = root / "worker-logs"
    logs.mkdir()
    gpu = dict(os.environ)
    if name == "ts_etomo_patches":
        gpu["TMPDIR"] = str(root / "etomo" / "runtime" / "tmp")
    fd = int(gpu.pop("WEDGE_WARP_GPU_FD"))
    require(fd > 2 and gpu["CUDA_VISIBLE_DEVICES"], "missing single GPU lease")
    cpu = dict(gpu, CUDA_VISIBLE_DEVICES="-1")
    for key in (
        "CUDA_INJECTION64_PATH",
        "WEDGE_TRACE_ATTEMPT",
        "WEDGE_TRACE_DIR",
    ):
        cpu.pop(key, None)
    commands = [manager, *argv]
    args = [worker, "-d", "0", "-q", str(queue), "--log-dir", str(logs)]
    print(
        Path(manager).name, json.dumps(commands), "worker", json.dumps(args), flush=True
    )
    with warp_actor._launch(root / "manager.log", commands, cpu) as controller:
        if mcore:
            from . import sta_m_worker

            require(count == 3, "expected MCore setup, refinement and postprocessing")
            sta_m_worker.run(controller, queue, args, gpu, fd)
            return
        pending = warp_actor._pending(queue, controller, count)
        with warp_actor._launch(
            root / "worker.log", args, gpu, descriptors=(fd,)
        ) as process:
            warp_actor._wait(controller, process, queue)
            worker_id = f"local-{process.child.pid}-gpu0"
            tasks = warp_actor._complete(queue, controller, worker_id, pending)
            receipt = dict(
                program=name,
                count=count,
                manager=controller.record(),
                worker=process.record(),
                worker_id=worker_id,
                tasks=tasks,
                queue_empty=True,
            )
    with (root / "worker-complete.json").open("x") as stream:
        json.dump(receipt, stream, sort_keys=True, allow_nan=False)
    print(f"{name}: verified {count} tasks by {worker_id}", flush=True)


def _tail(p: Path) -> str:
    with p.open("rb") as stream:
        stream.seek(max(p.stat().st_size - 3200, 0))
        return stream.read().decode("utf8", errors="replace")


if __name__ == "__main__":
    try:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:])
    except Exception:
        entries = list(Path("worker-logs").glob("*.log"))
        for path in [
            Path("manager.log"),
            Path("worker.log"),
            *sorted(entries, key=lambda p: p.stat().st_mtime)[-2:],
        ]:
            if path.is_file():
                print(path.name, _tail(path), file=sys.stderr, flush=True)
        raise
