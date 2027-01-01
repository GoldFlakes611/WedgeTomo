"""Measure a supervised native GPU step without sharing the project database."""

import os
import pwd
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from . import (
    cuda_events,
    device,
    gpu_lease,
    process_guard,
    profiles,
    relion_device,
    warp_device,
)
from .geometry import require
from .storage import Record, atomic, digest, encode


class Capture:
    """Observe NVML in the live runner and reconcile the independent CUPTI trace."""

    def __init__(
        self,
        lease: gpu_lease.Lease,
        index: int,
        profile: profiles.Profile,
        timeout_s: int,
    ):
        self.lease = lease
        self.profile = profile
        self.timeout_s = timeout_s
        self.work = lease.work
        self.step = index
        self.folder = process_guard.controls(self.work) / f"cuda-{index}"
        self.workers: dict[int, cuda_events.Worker] = {}
        self.samples: list[Record] = []
        self.elapsed = 0.0
        self.started = 0.0
        self.rss = 0
        self.leader: int | None = None
        self.supervisor: cuda_events.Worker | None = None
        self.paired = profile.key in profiles.WARP_GPU
        self.relion = profile.key in relion_device.PROFILES
        self.has_actor = self.paired or self.relion
        self.delegates = profile.key == warp_device.DELEGATED
        self.driver = device.driver_device()
        self.free_disk = 0
        self.before: device.Usage
        self.begin_ns = 0

    def after_staging(self, check: Callable[[], None]) -> None:
        """Let transient pressure from staging large movies settle before admission."""
        if not self.paired:
            return
        deadline = time.monotonic() + 60
        while device.host()[1] >= 1 and time.monotonic() < deadline:
            check()
            time.sleep(0.25)
        # begin() performs the normal, complete physical admission check.
        check()

    def begin(self, argv: list[str]) -> dict[str, str]:
        require(
            self.profile.hardware == profiles.GPU
            and profiles.runtime(self.profile).ready,
            "GPU software or device identity changed",
        )
        launcher = profiles.resolve(self.profile.binaries[0])
        cuda_events.artifacts(self.profile.key, self.step)
        if self.paired:
            self.worker_binary = profiles.WARP[2]
            worker = profiles.resolve(self.worker_binary)
            new_actor = self.profile.key in warp_device.PROFILES
            actor = Path(__file__).with_name(
                "warp_actor.py" if new_actor else "warp_driver.py"
            )
            expected = [
                sys.executable,
                "-I",
                str(actor.resolve()),
                str(launcher),
                str(worker),
            ]
            require(
                launcher
                and worker
                and (
                    argv == [*expected, "warp-run.json"]
                    if new_actor
                    else argv[:5] == expected
                ),
                "unexpected Warp supervisor or worker",
            )
        elif self.relion:
            actor = Path(__file__).with_name("relion_actor.py")
            workers = [b for b in self.profile.binaries if b.name == "AreTomo2"]
            require(
                launcher
                and self.profile.binaries[0].name == "relion_align_tiltseries"
                and len(workers) == 1
                and argv == [sys.executable, "-I", str(actor.resolve())],
                "unexpected RELION supervisor or worker",
            )
            self.worker_binary = workers[0]
        else:
            require(launcher and str(launcher) == argv[0], "unexpected GPU launcher")
            self.worker_binary = self.profile.binaries[-1]
        self.folder.mkdir(mode=0o700)
        self.free_disk = device.disk(self.work, self.lease.memory_mib)
        self.before = self.lease.before_launch()
        self.started = time.monotonic()
        self.begin_ns = time.time_ns()
        atomic(
            self.folder / "reservation",
            encode(
                dict(
                    device=self.lease.board.record(),
                    usage=self.before.record(),
                    profile=self.profile.key,
                    attempt=self.work.name,
                    free_disk_bytes=self.free_disk,
                )
            ),
        )
        env = {
            "HOME": pwd.getpwuid(os.geteuid()).pw_dir,
            "TMPDIR": str(self.work),
            "CUDA_VISIBLE_DEVICES": self.lease.board.uuid,
            "CUDA_CACHE_DISABLE": "1",
            "CUDA_INJECTION64_PATH": os.environ["WEDGE_GPU_PROFILER"],
            "WEDGE_TRACE_ATTEMPT": self.work.name,
            "WEDGE_TRACE_DIR": str(self.folder),
            "WEDGE_GPU_FD": str(self.lease.fd),
        }
        if self.profile.key in warp_device.PROFILES:
            # process_guard consumes WEDGE_GPU_FD and passes the open lease
            # to its actor. Forward that same descriptor only to WarpWorker2.
            env["WEDGE_WARP_GPU_FD"] = str(self.lease.fd)
        elif self.relion:
            env["WEDGE_RELION_GPU_FD"] = str(self.lease.fd)
        return env

    def sample(self) -> None:
        usage = self.lease.monitor.sample()
        require(len(self.samples) < 200000, "excessive GPU sampling duration")
        row = usage.record()
        rss = 0
        if not self.leader:
            for event in process_guard.records(self.work):
                if event["event"] == "owned" and event["step"] == self.step:
                    self.leader = int(event["leader"])
        targets = {self.leader} if self.leader else set()
        if self.has_actor:
            # The supervisor does not use CUDA. Discover each native PID
            # from its own stream and confirm it independently while live.
            targets = {int(path.stem) for path in self.folder.glob("*.cuda")}
            limit = 2 if self.delegates else 1
            require(len(targets) <= limit, "unexpected number of native GPU workers")
            if self.leader and self.supervisor is None:
                try:
                    self.supervisor = cuda_events.identity(self.leader)[0]
                except (FileNotFoundError, ProcessLookupError):
                    pass
            # NVML can see a context before its first CUPTI buffer is written.
            # finish() requires every PID ever observed to have its own proof.
            require(
                len(targets.union(usage.processes)) <= limit,
                "conflicting GPU process observations",
            )
        else:
            require(
                set(usage.processes) <= targets, "conflicting GPU process observations"
            )
        row.update(driver_pid=None, compute_rss_bytes=0)
        if self.delegates:
            row.update(delegated_driver_pid=None, delegated_compute_rss_bytes=0)
        for target in targets:
            try:
                active = cuda_events.driver_process(target, self.driver)
            except (FileNotFoundError, ProcessLookupError):
                active = None
            if not active:
                continue
            worker, resident = active
            child = self.paired and worker.parent != self.leader
            prefix = "delegated_" if child else ""
            require(
                self.workers.setdefault(target, worker) == worker
                and (not self.has_actor or worker.session == self.leader)
                and (not child or self.delegates and worker.parent in targets)
                and row[prefix + "driver_pid"] is None,
                "GPU PID or process session changed",
            )
            row[prefix + "driver_pid"] = target
            row[prefix + "compute_rss_bytes"] = resident
            rss += resident
        self.samples.append(row)
        self.rss = max(self.rss, rss)
        with (self.folder / "samples").open("a", encoding="ascii") as f:
            f.write(encode(row) + "\n")
        require(
            usage.available_host_bytes >= 512 * device.MIB
            and usage.free_bytes >= 256 * device.MIB,
            "unsafe host or device memory pressure",
        )
        require(
            rss <= self.lease.memory_mib * device.MIB,
            "GPU worker exceeded host memory reservation",
        )
        require(
            sum(x for x in usage.processes.values() if x is not None)
            <= self.lease.vram_mib * device.MIB,
            "GPU worker exceeded VRAM reservation",
        )

    def _archive(
        self,
        worker: cuda_events.Worker,
        parent: int,
        binary_item: profiles.Binary,
        trace_name: str,
        start: int,
        end: int,
        *,
        delegated: bool = False,
    ) -> tuple[Record, cuda_events.Evidence]:
        binary = profiles.resolve(binary_item)
        require(binary and digest(binary) == binary_item.sha256, "GPU worker changed")
        assert binary
        stat = binary.stat()
        require(
            (worker.session, worker.parent, worker.file_device, worker.inode)
            == (self.leader, parent, stat.st_dev, stat.st_ino),
            "wrong native worker or supervisor",
        )
        evidence = cuda_events.Evidence(
            self.work.name,
            self.lease.board.uuid,
            worker,
            start,
            end,
            self.lease.vram_mib,
        )
        pid = worker.pid
        target = self.work / trace_name
        measurements = cuda_events.archive(
            self.folder / f"{pid}.cuda", target, evidence
        )
        prefix = "delegated_" if delegated else ""
        in_use = sum(
            row[prefix + "driver_pid"] == pid
            and evidence.allocated_bytes(row["time_ns"]) > 0
            for row in self.samples
        )
        require(in_use > 0, "no worker observation during active CUDA allocation")
        table_count = sum(str(pid) in row["processes"] for row in self.samples)
        memory = [
            r["processes"][str(pid)]
            for r in self.samples
            if r["processes"].get(str(pid)) is not None
        ]
        return dict(
            native_worker=asdict(worker),
            live_samples_during_allocation=in_use,
            nvml_worker_samples=table_count,
            nvml_worker_state="observed" if table_count else "omitted",
            process_nvml_peak_bytes=max(memory, default=None),
            worker_peak_rss_bytes=max(
                r[prefix + "compute_rss_bytes"] for r in self.samples
            ),
            trace_sha256=digest(target),
            cuda=measurements,
        ), evidence

    def finish(self, guardian: int, leader: int) -> Record:
        self.elapsed = time.monotonic() - self.started
        end_ns = time.time_ns()
        step = {
            e["event"]: e
            for e in process_guard.verify(self.work)
            if e["step"] == self.step
        }
        start, owned, end = (step[name] for name in ("starting", "owned", "verified"))
        stamp = owned["time_ns"]
        require(
            self.begin_ns <= start["time_ns"] <= stamp <= end["time_ns"] <= end_ns
            and start["guardian"] == guardian
            and owned["leader"] == leader
            and start.get("device") == self.lease.board.uuid
            and not end["reason"]
            and end["exit"] == 0
            and end["empty"] is True,
            "unconfirmed GPU process or timing",
        )
        observed = {int(p) for r in self.samples for p in r["processes"]}
        _, trace_name = cuda_events.artifacts(self.profile.key, self.step)
        require(
            len(self.workers) == (2 if self.delegates else 1)
            and observed <= self.workers.keys()
            and self.leader == leader
            and self.rss > 0,
            "missing or conflicting GPU process observations",
        )
        require(
            set(self.folder.glob("*.cuda"))
            == {self.folder / f"{pid}.cuda" for pid in self.workers},
            "unexpected CUDA worker count or missing worker trace",
        )
        primary = [
            w
            for w in self.workers.values()
            if self.relion or w.parent == (leader if self.paired else guardian)
        ]
        require(len(primary) == 1, "expected a single primary GPU worker")
        worker = primary[0]
        extra: Record = {}
        parent = guardian
        if self.has_actor:
            supervisor = self.supervisor
            python = Path(sys.executable).stat()
            if not supervisor or (
                supervisor.pid,
                supervisor.session,
                supervisor.parent,
                supervisor.file_device,
                supervisor.inode,
            ) != (leader, leader, guardian, python.st_dev, python.st_ino):
                raise ValueError("missing live GPU supervisor identity")
            require(
                worker.pid not in (leader, guardian)
                and supervisor.start_ticks <= worker.start_ticks,
                "unexpected supervised GPU worker lifetime",
            )
            extra["supervisor"] = asdict(supervisor)
            parent = leader
            if self.relion:
                # The manager and its alias are CPU processes. Only the
                # alias's child is observed on the GPU, in the same session.
                parent = worker.parent
                relion_device.check_parent(parent, worker.pid, leader, guardian)
        else:
            require(worker.pid == leader, "unexpected native leader")
        main, evidence = self._archive(
            worker,
            parent,
            self.worker_binary,
            trace_name,
            stamp,
            end["time_ns"],
        )
        if self.delegates:
            child = next(w for w in self.workers.values() if w.pid != worker.pid)
            require(
                child.pid not in (leader, guardian)
                and child.start_ticks >= worker.start_ticks,
                "unexpected delegated worker lifetime",
            )
            extra["delegated"], nested = self._archive(
                child,
                worker.pid,
                profiles.ARETOMO[1],
                warp_device.delegated_trace_name(self.step),
                stamp,
                end["time_ns"],
                delegated=True,
            )
            cuda_events.joint_reservation(evidence, nested)
        require(
            os.path.samestat(self.driver, device.driver_device()),
            "GPU character device changed",
        )
        return dict(
            format="wedge.gpu/1",
            profile=self.profile.key,
            attempt=self.work.name,
            step=self.step,
            board=self.lease.board.record(),
            reservation=self.profile.demand(),
            driver_device=dict(
                name="dxg",
                major=os.major(self.driver.st_rdev),
                minor=os.minor(self.driver.st_rdev),
                inode=self.driver.st_ino,
            ),
            before=self.before.record(),
            free_disk_bytes=self.free_disk,
            capture_start_ns=self.begin_ns,
            capture_end_ns=end_ns,
            elapsed_s=self.elapsed,
            timeout_s=self.timeout_s,
            native_events=list(step.values()),
            samples=self.samples,
            board_peak_bytes=max(r["board_bytes"] for r in self.samples),
            min_available_host_bytes=min(
                r["available_host_bytes"] for r in self.samples
            ),
            **main,
            **extra,
        )
