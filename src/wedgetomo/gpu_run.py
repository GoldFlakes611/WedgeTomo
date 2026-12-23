"""Measure a supervised native GPU step without sharing the project database."""

import os
import pwd
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from . import cuda_events, device, gpu_lease, process_guard, profiles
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
        self.paired = profile.key in profiles.WARP_KEYS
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
            from . import warp_driver

            worker = profiles.resolve(profiles.WARP[2])
            require(
                launcher
                and worker
                and argv[:5]
                == [
                    sys.executable,
                    "-I",
                    str(Path(warp_driver.__file__).resolve()),
                    str(launcher),
                    str(worker),
                ],
                "unexpected Warp supervisor or worker",
            )
        else:
            require(launcher and str(launcher) == argv[0], "unexpected GPU launcher")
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
        return {
            "HOME": pwd.getpwuid(os.geteuid()).pw_dir,
            "TMPDIR": str(self.work),
            "CUDA_VISIBLE_DEVICES": self.lease.board.uuid,
            "CUDA_CACHE_DISABLE": "1",
            "CUDA_INJECTION64_PATH": os.environ["WEDGE_GPU_PROFILER"],
            "WEDGE_TRACE_ATTEMPT": self.work.name,
            "WEDGE_TRACE_DIR": str(self.folder),
            "WEDGE_GPU_FD": str(self.lease.fd),
        }

    def sample(self) -> None:
        usage = self.lease.monitor.sample()
        require(len(self.samples) < 200000, "excessive GPU sampling duration")
        row = usage.record()
        rss = 0
        if not self.leader:
            for event in process_guard.records(self.work):
                if event["event"] == "owned" and event["step"] == self.step:
                    self.leader = int(event["leader"])
        target = self.leader
        if self.paired:
            # WarpWorker2 is the only GPU child of the queue supervisor.
            # Its CUPTI stream supplies a PID for a separate live /proc check.
            traces = list(self.folder.glob("*.cuda"))
            require(len(traces) <= 1, "multiple native Warp workers")
            target = int(traces[0].stem) if traces else None
            if self.leader and self.supervisor is None:
                try:
                    self.supervisor = cuda_events.identity(self.leader)[0]
                except (FileNotFoundError, ProcessLookupError):
                    pass
        require(
            not usage.processes
            or set(usage.processes) == {target}
            or (self.paired and target is None and len(usage.processes) == 1),
            "conflicting GPU process observations",
        )
        row["driver_pid"] = None
        if target:
            try:
                active = cuda_events.driver_process(target, self.driver)
            except (FileNotFoundError, ProcessLookupError):
                active = None
            if active:
                worker, rss = active
                require(
                    self.workers.setdefault(target, worker) == worker
                    and (
                        not self.paired
                        or worker.session == worker.parent == self.leader
                    ),
                    "GPU PID or process session changed",
                )
                row["driver_pid"] = target
        row["compute_rss_bytes"] = rss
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
            all(
                x is None or x <= self.lease.vram_mib * device.MIB
                for x in usage.processes.values()
            ),
            "GPU worker exceeded VRAM reservation",
        )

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
            len(self.workers) == 1
            and observed <= self.workers.keys()
            and self.leader == leader
            and self.rss > 0,
            "missing or conflicting GPU process observations",
        )
        worker = next(iter(self.workers.values()))
        extra: Record = {}
        if self.paired:
            supervisor = self.supervisor
            python = Path(sys.executable).stat()
            if not supervisor or (
                supervisor.pid,
                supervisor.session,
                supervisor.parent,
                supervisor.file_device,
                supervisor.inode,
            ) != (leader, leader, guardian, python.st_dev, python.st_ino):
                raise ValueError("missing live Warp supervisor identity")
            require(
                worker.pid not in (leader, guardian)
                and supervisor.start_ticks <= worker.start_ticks,
                "unexpected Warp worker lifetime",
            )
            extra["supervisor"] = asdict(supervisor)
        else:
            require(worker.pid == leader, "unexpected native leader")
        item = self.profile.binaries[-1]
        binary = profiles.resolve(item)
        require(
            binary and digest(binary) == item.sha256,
            "GPU worker changed",
        )
        assert binary
        stat = binary.stat()
        require(
            (worker.session, worker.parent, worker.file_device, worker.inode)
            == (leader, leader if self.paired else guardian, stat.st_dev, stat.st_ino),
            "wrong native worker or supervisor",
        )
        pid = worker.pid
        trace = self.folder / f"{pid}.cuda"
        require(
            list(self.folder.glob("*.cuda")) == [trace], "unexpected CUDA worker count"
        )
        evidence = cuda_events.Evidence(
            self.work.name,
            self.lease.board.uuid,
            worker,
            owned["time_ns"],
            end["time_ns"],
            self.lease.vram_mib,
        )
        measurements = cuda_events.archive(trace, self.work / trace_name, evidence)
        in_use = sum(
            row["driver_pid"] == pid and evidence.allocated_bytes(row["time_ns"]) > 0
            for row in self.samples
        )
        require(in_use > 0, "no worker observation during active CUDA allocation")
        require(
            os.path.samestat(self.driver, device.driver_device()),
            "GPU character device changed",
        )
        table_count = sum(str(pid) in row["processes"] for row in self.samples)
        memory = [
            r["processes"][str(pid)]
            for r in self.samples
            if r["processes"].get(str(pid)) is not None
        ]
        return dict(
            format="wedge.gpu/1",
            profile=self.profile.key,
            attempt=self.work.name,
            step=self.step,
            board=self.lease.board.record(),
            reservation=self.profile.demand(),
            native_worker=asdict(worker),
            live_samples_during_allocation=in_use,
            driver_device=dict(
                name="dxg",
                major=os.major(self.driver.st_rdev),
                minor=os.minor(self.driver.st_rdev),
                inode=self.driver.st_ino,
            ),
            nvml_worker_samples=table_count,
            nvml_worker_state="observed" if table_count else "omitted",
            before=self.before.record(),
            free_disk_bytes=self.free_disk,
            capture_start_ns=self.begin_ns,
            capture_end_ns=end_ns,
            elapsed_s=self.elapsed,
            timeout_s=self.timeout_s,
            native_events=list(step.values()),
            samples=self.samples,
            board_peak_bytes=max(r["board_bytes"] for r in self.samples),
            process_nvml_peak_bytes=max(memory) if memory else None,
            worker_peak_rss_bytes=self.rss,
            min_available_host_bytes=min(
                r["available_host_bytes"] for r in self.samples
            ),
            trace_sha256=digest(self.work / trace_name),
            cuda=measurements,
            **extra,
        )
