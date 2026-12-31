"""Per-assignment native CUDA evidence for STA jobs with delegated workers."""

from __future__ import annotations

import gzip
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

from . import (
    cuda_events,
    device,
    process_guard,
    profiles,
    sta_devices,
    sta_native,
    sta_reservation,
)
from .capacity import MIB
from .geometry import require
from .measured import Name, Record, Sha
from .storage import Record as Document


class Target(Record):
    name: Name
    sha256: Sha
    device: int
    inode: int
    compute: bool = True


def target(name: str, path: Path, *, compute: bool = True) -> Target:
    info = path.stat()
    return Target(
        name=name,
        sha256=sta_native.dependency_digest(path, info),
        device=info.st_dev,
        inode=info.st_ino,
        compute=compute,
    )


@dataclass(frozen=True)
class Route:
    binding: sta_devices.Binding
    workers: tuple[Target, ...]


def profiler() -> Path:
    tracer = Path(sta_native.variable("WEDGE_GPU_PROFILER"))
    require(
        tracer.is_absolute()
        and tracer.is_file()
        and sta_native.dependency_digest(tracer) == profiles.PROFILER
        and sta_native.dependency_digest(tracer.parent / "libcupti.so.12")
        == profiles.CUPTI,
        "configure the qualified CUDA activity recorder",
    )
    return tracer


def plan(routes: dict[int, Route]) -> Document:
    if not routes:
        return {}
    profiler()
    binding = next(iter(routes.values())).binding
    require(
        all(
            r.binding == binding and any(w.compute for w in r.workers)
            for r in routes.values()
        ),
        "use one consistent CUDA layout and identify each compute worker",
    )
    return dict(
        binding=binding.model_dump(mode="json"),
        workers={
            str(k): [w.model_dump(mode="json") for w in r.workers]
            for k, r in routes.items()
        },
        tracer=profiles.PROFILER,
        cupti=profiles.CUPTI,
    )


def _parse(
    stream: BinaryIO,
    out: gzip.GzipFile,
    *,
    worker: cuda_events.Worker,
    attempt: str,
    start_ns: int,
    end_ns: int,
    binding: sta_devices.Binding,
) -> Document:
    """Stream native events with bounded memory even for thousands of iterations."""
    line = stream.readline(1024)
    out.write(line)
    require(
        line.split()
        == [
            b"start",
            b"1",
            attempt.encode(),
            str(worker.pid).encode(),
            str(worker.parent).encode(),
            str(worker.file_device).encode(),
            str(worker.inode).encode(),
        ],
        "unmatched GPU worker trace",
    )
    devices = {}
    counts: Counter[int] = Counter()
    elapsed: Counter[int] = Counter()
    examples: dict[int, list[str]] = {}
    allocations: Counter[int] = Counter()
    ended = False
    timing: dict[int, tuple[int, int]] = {}
    for row in stream:
        out.write(row)
        words = row.decode().split()
        require(words and not ended, "malformed CUDA stream")
        if words == ["end"]:
            ended = True
            continue
        if words[0] == "error":
            raise ValueError("incomplete CUDA trace: " + row.decode().strip())
        index = int(words[1])
        if words[0] == "device":
            require(len(words) == 3, "missing recorded device")
            devices[index] = words[2]
        elif words[0] == "memory":
            require(
                len(words) == 6
                and int(words[2]) == worker.pid
                and words[4] in ("1", "2"),
                "unmatched worker allocation",
            )
            if words[4] == "1":
                allocations[index] += int(words[5])
        elif words[0] == "kernel":
            require(len(words) >= 5, "incomplete kernel record")
            start, stop = map(int, words[2:4])
            duration = cuda_events._kernel_duration_ns(start, stop, start_ns, end_ns)
            counts[index] += 1
            elapsed[index] += duration
            first, last = timing.get(index, (start, stop))
            timing[index] = min(first, start), max(last, stop)
            sample = examples.setdefault(index, [])
            if len(sample) < 16 and words[4] not in sample:
                sample.append(words[4])
        else:
            raise ValueError(f"unrecognized CUDA activity {words[0]}")
    cards = {b.uuid[4:].replace("-", ""): i for i, b in enumerate(binding.boards)}
    report = []
    for index, count in counts.items():
        require(
            index in devices and devices[index] in cards and elapsed[index] > 0,
            "activity on an unassigned or unidentified GPU",
        )
        local = cards[devices[index]]
        report.append(
            dict(
                logical_index=local,
                uuid=binding.boards[local].uuid,
                profiler_index=index,
                kernels=count,
                kernel_ns=elapsed[index],
                start_ns=timing[index][0],
                end_ns=timing[index][1],
                allocated_bytes=allocations[index],
                example_kernels=examples[index],
            )
        )
    return dict(activity=report, flushed=ended)


def _coverage(binding: sta_devices.Binding, workers: list[Document]) -> None:
    useful = [
        {e["logical_index"] for e in worker["activity"]}
        for worker in workers
        if worker["compute"] and worker["activity"]
    ]
    require(
        set().union(*useful) == set(range(len(binding.boards))),
        "missing native kernels on an assigned GPU, CPU fallback is not supported",
    )
    # Serial/multithreaded RELION runs a single process, MPI one per follower.
    # Verify the multiset of assignments without guessing rank by PID order.
    if binding.ranks > 1:
        expected = Counter(frozenset(row) for row in binding.indices)
        measured = Counter(frozenset(group) for group in useful)
        require(
            expected == measured,
            "CUDA worker activity differs from assigned MPI follower groups",
        )


def _mpi_parent(worker: cuda_events.Worker, leader: int) -> cuda_events.Worker:
    """MPICH Hydra starts its proxy and each rank in separate sessions."""
    path, _ = sta_native.executable("hydra_pmi_proxy")
    info = path.stat()
    parent, _ = cuda_events.identity(worker.parent)
    require(
        parent.parent == leader
        and parent.file_device == info.st_dev
        and parent.inode == info.st_ino
        and parent.start_ticks <= worker.start_ticks,
        "GPU rank outside the owned MPI launcher",
    )
    return parent


class Capture:
    """Bind each native trace to a live owned executable and the physical devices."""

    def __init__(
        self, reservation: sta_reservation.Reservation, index: int, spec: Document
    ):
        self.group = reservation
        self.index = index
        self.work = reservation.work
        self.binding = reservation.binding
        self.targets = [Target.model_validate(t) for t in spec["workers"][str(index)]]
        self.folder = self.work / "sta-work" / ".activity" / str(index)
        self.leader: int | None = None
        self.workers: dict[int, cuda_events.Worker] = {}
        self.proxies: dict[int, cuda_events.Worker] = {}
        self.observed: set[int] = set()
        self.high: dict[str, int] = {}
        self.samples = 0
        self.next_nvml = 0.0

    def begin(self, argv: list[str]) -> dict[str, str]:
        self.folder.mkdir(parents=True, mode=0o700)
        self.baseline = self.group.before_launch()
        self.start = time.time_ns()
        env = dict(
            CUDA_VISIBLE_DEVICES=self.binding.visible,
            CUDA_INJECTION64_PATH=str(profiler()),
            CUDA_CACHE_DISABLE="1",
            WEDGE_TRACE_ATTEMPT=self.work.name,
            WEDGE_TRACE_DIR=str(self.folder),
            WEDGE_GPU_FD=",".join(map(str, self.group.descriptors)),
        )
        if argv[1:4] == ["-I", "-m", "wedgetomo.sta_warp_worker"]:
            # process_guard consumes WEDGE_GPU_FD. The provisioner needs
            # the inherited descriptor number to pass it on to WarpWorker2.
            (lease,) = self.group.descriptors
            env["WEDGE_WARP_GPU_FD"] = str(lease)
        return env

    def sample(self) -> None:
        if not self.leader:
            for event in process_guard.records(self.work):
                if event["event"] == "owned" and event["step"] == self.index:
                    self.leader = event["leader"]
        if self.leader:
            for p in self.folder.glob("*.cuda"):
                pid = int(p.stem)
                if pid in self.workers:
                    continue
                try:
                    with p.open("rb") as stream:
                        header = stream.readline(1024).split()
                    if len(header) < 7:
                        continue
                    require(
                        header[2] == self.work.name.encode() and int(header[3]) == pid,
                        "unexpected native worker trace",
                    )
                    identity, _ = cuda_events.identity(pid)
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if self.binding.ranks > 1:
                    proxy = _mpi_parent(identity, self.leader)
                    self.proxies[proxy.pid] = proxy
                else:
                    require(
                        identity.session == self.leader
                        or identity.parent == self.leader
                        or identity.parent in self.workers,
                        "GPU activity outside the native worker group",
                    )
                self.workers[pid] = identity
        now = time.monotonic()
        if now < self.next_nvml:
            return
        self.samples += 1
        self.next_nvml = now + 0.1
        for lease in self.group.leases:
            use = lease.monitor.sample()
            self.observe(lease.board.uuid, use)

    def observe(self, uuid: str, use: device.Usage) -> None:
        self.observed.update(use.processes)
        self.high[uuid] = max(self.high.get(uuid, 0), use.board_bytes)
        require(
            use.free_bytes >= 512 * MIB
            and use.available_host_bytes >= 1024 * MIB
            and use.memory_full_avg10 < 1.0,
            "insufficient workstation headroom during GPU processing",
        )

    def finish(self, guardian: int, leader: int) -> Document:
        now = time.time_ns()
        events = {
            row["event"]: row
            for row in process_guard.verify(self.work)
            if row["step"] == self.index
        }
        start, owned, end = events["starting"], events["owned"], events["verified"]
        require(
            self.start <= start["time_ns"] <= owned["time_ns"] <= end["time_ns"] <= now
            and start["guardian"] == guardian
            and start["device"] == self.binding.visible
            and self.leader == owned["leader"] == leader
            and end["exit"] == 0,
            "missing supervision of GPU command",
        )
        logs = []
        traces = sorted(self.folder.glob("*.cuda"))
        require(
            self.observed <= self.workers.keys() and self.samples and traces,
            "missing GPU worker identity or utilization",
        )
        for path in traces:
            pid = int(path.stem)
            worker = self.workers.get(pid)
            if worker is None:
                # A short-lived runtime query can finish between samples.
                # Never credit GPU activity without the live worker identity.
                with path.open("rb") as stream:
                    require(
                        not any(r.startswith(b"kernel ") for r in stream),
                        "worker exited before CUDA identity check",
                    )
                continue
            match = next(
                (
                    t
                    for t in self.targets
                    if t.inode == worker.inode and t.device == worker.file_device
                ),
                None,
            )
            if match is None:
                raise ValueError(
                    f"unexpected GPU worker for step {self.index}, PID {worker.pid}"
                )
            with (
                path.open("rb") as stream,
                gzip.GzipFile(
                    filename=str(path) + ".gz", mode="xb", compresslevel=1, mtime=0
                ) as out,
            ):
                record = _parse(
                    stream,
                    out,
                    worker=worker,
                    attempt=self.work.name,
                    start_ns=start["time_ns"],
                    end_ns=end["time_ns"],
                    binding=self.binding,
                )
            logs.append(
                dict(
                    name=match.name,
                    sha256=match.sha256,
                    compute=match.compute,
                    identity=asdict(worker),
                    **record,
                )
            )
        _coverage(self.binding, logs)
        return dict(
            format="wedge.sta-activity/1",
            step=self.index,
            leader=leader,
            guardian=guardian,
            workers=logs,
            mpi_proxies=[asdict(worker) for worker in self.proxies.values()],
            binding=self.binding.model_dump(mode="json"),
            wall_s=(end["time_ns"] - start["time_ns"]) * 1.0e-9,
            baseline_board_bytes=[u.board_bytes for u in self.baseline],
            peak_board_bytes=self.high,
            samples=self.samples,
            measurement="NVML board bytes including pre-existing allocations, 100 ms sampling and worker CUPTI activity",
        )
