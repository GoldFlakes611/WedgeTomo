"""Measure a supervised native GPU step without sharing the project database."""

import os
import pwd
import time
from dataclasses import asdict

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
        self.live: set[tuple[int, int]] = set()
        self.leader: int | None = None
        self.driver = device.driver_device()
        self.free_disk = 0
        self.before: device.Usage
        self.begin_ns = 0

    def begin(self, argv: list[str]) -> dict[str, str]:
        require(
            self.profile.hardware == profiles.GPU
            and profiles.runtime(self.profile).ready,
            "GPU software or device identity changed",
        )
        launcher = profiles.resolve(self.profile.binaries[0])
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
        require(
            not usage.processes or set(usage.processes) == {self.leader},
            "conflicting GPU process observations",
        )
        row["driver_pid"] = None
        if self.leader:
            try:
                active = cuda_events.driver_process(self.leader, self.driver)
            except (FileNotFoundError, ProcessLookupError):
                active = None
            if active:
                worker, rss = active
                require(
                    self.workers.setdefault(self.leader, worker) == worker,
                    "GPU PID or process session changed",
                )
                row["driver_pid"] = self.leader
                self.live.add((self.leader, usage.time_ns))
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
        require(self.profile.key == "imod.tilt-gpu", "unqualified GPU operation")
        require(
            observed <= {leader}
            and self.leader == leader
            and set(self.workers) == {leader}
            and self.rss > 0,
            "missing or conflicting GPU process observations",
        )
        worker = self.workers[leader]
        binary = profiles.resolve(self.profile.binaries[1])
        require(
            binary and digest(binary) == self.profile.binaries[1].sha256,
            "GPU worker changed",
        )
        assert binary
        stat = binary.stat()
        require(
            (worker.session, worker.parent, worker.file_device, worker.inode)
            == (leader, guardian, stat.st_dev, stat.st_ino),
            "wrong native worker or supervisor",
        )
        trace = self.folder / f"{leader}.cuda"
        require(
            list(self.folder.glob("*.cuda")) == [trace], "unexpected CUDA worker count"
        )
        evidence = cuda_events.Evidence(
            self.work.name,
            self.lease.board.uuid,
            worker,
            start["time_ns"],
            end["time_ns"],
            self.lease.vram_mib,
        )
        measurements = cuda_events.archive(
            trace, self.work / cuda_events.TRACE, evidence
        )
        in_use = sum(
            pid == leader
            and measurements["first_memory_ns"]
            <= stamp
            <= measurements["last_memory_ns"]
            for pid, stamp in self.live
        )
        require(in_use > 0, "no concurrent kernel device evidence")
        require(
            os.path.samestat(self.driver, device.driver_device()),
            "GPU character device changed",
        )
        table_count = sum(str(leader) in row["processes"] for row in self.samples)
        memory = [
            r["processes"][str(leader)]
            for r in self.samples
            if r["processes"].get(str(leader)) is not None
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
            trace_sha256=digest(self.work / cuda_events.TRACE),
            cuda=measurements,
        )
