"""Reconcile CUDA profiling activity with the supervised process and NVML samples."""

import gzip
import hashlib
import heapq
import os
import stat
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from struct import Struct
from typing import BinaryIO

from . import device, relion_device, warp_device
from .geometry import require
from .storage import Record, regular
from .tilt_layout import EDGE, FAST, FILTER

TRACE = "kernels.cuda.gz"
REPORT = "gpu.json"


def artifacts(profile: str, step: int) -> tuple[str, str]:
    if (profile, step) in warp_device.STEPS:
        stem = profile.replace(".", "-")
        if profile == "warp.tilt-ctf":
            stem += "-frames" if step == 1 else "-series"
        return f"{stem}-{REPORT}", f"{stem}-{TRACE}"
    if profile == "imod.tilt-gpu" and step == 1:
        return REPORT, TRACE
    if profile == "warp.reconstruct" and step == 1:
        return "ts-gpu.json", "ts-kernels.cuda.gz"
    if profile == "aretomo3.global" and step == 1:
        return "aretomo-gpu.json", "aretomo-kernels.cuda.gz"
    if step == 1 and profile in {
        "aretomo3.fit",
        "aretomo3.movies",
        "aretomo3.reconstruct",
        *relion_device.PROFILES,
    }:
        prefix = profile.replace(".", "-")
        return f"{prefix}-{REPORT}", f"{prefix}-{TRACE}"
    modes = {
        ("warp.motion", 1): "motion",
        ("warp.motion", 2): "dose",
        ("warp.ctf", 1): "ctf",
    }
    mode = modes.get((profile, step))
    if mode is None:
        raise ValueError("unknown GPU operation step")
    return f"warp-{mode}-{REPORT}", f"warp-{mode}-{TRACE}"


def warp_tomogram(details: Record, views: int) -> None:
    """Two CTF and two projector launches per tile in ReconstructFull."""
    symbols = details["symbols"]
    tiles = 8 * 8 * 2

    def count(prefix: str) -> int:
        return sum(n for name, n in symbols.items() if name.startswith(prefix))

    require(
        11 <= views <= 61
        and details["final_flush"] is True
        and count("_Z14vector_fft_r2cILj512E") == views
        and count("_Z14vector_fft_c2rILj512E") == views
        and count("_ZN4gtom28ExtractManyMultisourceKernel") == tiles
        and count("_ZN4gtom18ShiftFourierKernelILi2") == tiles
        and count("_ZN4gtom17CTFSimulateKernelILb0ELb0") == 2 * tiles
        and count("_ZN4gtom23Backproject3DtoNDKernelILj2") == 2 * tiles
        and count("_ZN4gtom18ShiftFourierKernelILi3") == tiles
        and count("_Z14vector_fft_c2rILj128E") == tiles,
        "missing Warp normalization, extraction, CTF, backprojection or inversion",
    )


def aretomo(details: Record, count: int) -> None:
    """Full and two parity branches, including the unsaved split volumes."""
    symbols = details["symbols"]
    require(
        11 <= count <= 61
        and details["final_flush"] is True
        and symbols.get("_Z13mGBackProjWbpPfS_PbS_") == 3 * 512
        and symbols.get("_Z10mGBackProjPfS_fiiS_", 0) >= 512 * (count - 1)
        and symbols.get("_Z9mGForProjPfiffS_", 0) >= 512 * (count - 1),
        "incomplete AreTomo3 projection matching or coupled CUDA reconstruction",
    )


def warp(details: Record, profile: str, count: int, frames: int) -> None:
    """Require operation-specific work per staged input, including skipped-fit controls."""
    symbols = details["symbols"]
    shifts = symbols.get("_Z21ShiftGetAverageKernelP6float2S0_S0_S0_jjjj", 0)
    differences = symbols.get("_Z18ShiftGetDiffKernelP6float2S0_S0_jjS0_Pf", 0)
    gradients = symbols.get("_Z18ShiftGetGradKernelP6float2S0_S0_jjS0_S0_", 0)
    warped = symbols.get("_ZN4gtom10WarpKernelEyPf4int2S1_yy", 0)
    dose = symbols.get(
        "_ZN4gtom17CTFSimulateKernelILb0ELb0EEEvPfP6float2S1_iPNS_13CTFParamsLeanE", 0
    )
    polar = symbols.get("_ZN4gtom19Cart2PolarFFTKernelILb0EEEvPyPf4int2S3_j", 0)
    rings = symbols.get(
        "_ZN4gtom34CTFRotationalAverageToTargetKernelIfEEvPT_P6float2PfS5_jjtttPNS_13CTFParamsLeanENS_7tfloat2ES8_S8_S8_S8_",
        0,
    )
    comparisons = symbols.get(
        "_Z22ScaleNormCorrSumKernelP6float2PfS1_S1_PN4gtom13CTFParamsLeanES1_j", 0
    )
    require(
        count > 0 and frames >= count and details["final_flush"] is True,
        "missing complete Warp CUDA activity",
    )
    if profile == "warp.motion":
        require(
            warped == dose == frames
            and min(shifts, differences, gradients) >= count
            and polar == rings == comparisons == 0,
            "missing motion fit or frame-level Warp GPU evidence",
        )
    else:
        require(
            profile == "warp.ctf"
            and polar == count == frames
            and rings == 3 * count
            and comparisons >= count
            and shifts == differences == gradients == warped == dose == 0,
            "missing per-projection CTF fit on the GPU",
        )


@dataclass(frozen=True)
class Worker:
    pid: int
    parent: int
    session: int
    start_ticks: int
    file_device: int
    inode: int


def identity(pid: int) -> tuple[Worker, int]:
    """Read process identity, executable and RSS within the same start tick."""
    path = Path("/proc") / str(pid)

    def stat() -> list[str]:
        return (path / "stat").read_text().rsplit(") ", 1)[-1].split()

    values = stat()
    require(len(values) > 21, "incomplete GPU process status")
    if values[0] in ("Z", "X"):
        # NVML may retain the final compute context through process exit.
        # A zombie no longer has /proc/PID/exe and cannot qualify a sample.
        raise ProcessLookupError("GPU process has exited")
    info = (path / "exe").stat()
    final = stat()
    require(
        values[1:4] == final[1:4]
        and values[19] == final[19]
        and os.path.samestat(info, (path / "exe").stat()),
        "GPU worker identity changed",
    )
    return Worker(
        pid, int(values[1]), int(values[3]), int(values[19]), info.st_dev, info.st_ino
    ), int(values[21]) * os.sysconf("SC_PAGE_SIZE")


def driver_process(pid: int, driver: os.stat_result) -> tuple[Worker, int] | None:
    """Observe the specific WSL GPU character device between identity samples."""
    try:
        return _observe(pid, driver)
    except PermissionError:
        # Linux can revoke access to /proc/PID/fd during exit. Recheck
        # liveness and still fail closed on a denied live observation.
        try:
            identity(pid)
        except (FileNotFoundError, ProcessLookupError):
            return None
        raise


def _observe(pid: int, driver: os.stat_result) -> tuple[Worker, int] | None:
    before, _ = identity(pid)
    for item in (Path("/proc") / str(pid) / "fd").iterdir():
        try:
            opened = item.stat()
        except FileNotFoundError:
            continue
        if not (
            stat.S_ISCHR(opened.st_mode)
            and opened.st_rdev == driver.st_rdev
            and os.path.samestat(opened, driver)
        ):
            continue
        after, resident = identity(pid)
        require(before == after, "GPU worker changed during kernel observation")
        return after, resident
    return None


def _kernel_duration_ns(start: int, stop: int, low: int, high: int) -> int:
    if stop <= start:
        raise ValueError(
            f"invalid CUDA kernel duration ({stop - start} ns). "
            "A complete device trace is required. Retry the job."
        )
    if start < low or stop > high:
        raise ValueError("kernel outside supervised time window")
    return stop - start


class KernelLog:
    """Store two nanosecond timestamps and an index into a bounded symbol table.

    A single AreTomo3 optical fit can issue millions of short kernels. Keep
    all launches, including repeated names and out-of-order activity buffers,
    without retaining Python strings and tuples for each one.
    """

    _row = Struct("=QQH")

    def __init__(self) -> None:
        self._events = bytearray()
        self._index: dict[str, int] = {}
        self._names: list[str] = []

    def append(self, start: int, stop: int, symbol: str) -> None:
        code = self._index.setdefault(symbol, len(self._names))
        if code == len(self._names):
            require(code < 8192, "too many distinct CUDA kernels")
            self._names.append(symbol)
        require(len(self) < 8_000_000, "too many CUDA kernel events")
        self._events.extend(self._row.pack(start, stop, code))

    def __len__(self) -> int:
        return len(self._events) // self._row.size

    def __iter__(self) -> Iterator[tuple[int, int, str]]:
        for start, stop, code in self._row.iter_unpack(self._events):
            yield start, stop, self._names[code]


@dataclass
class Evidence:
    attempt: str
    uuid: str
    worker: Worker
    low_ns: int
    high_ns: int
    vram_mib: int
    symbols: Counter[str] = field(default_factory=Counter)
    memory: list[tuple[int, int, int]] = field(default_factory=list)
    _balances: list[int] = field(default_factory=list, init=False)
    kernels: KernelLog = field(default_factory=KernelLog, init=False)
    devices: set[tuple[int, str]] = field(default_factory=set)
    first: int = 0
    last: int = 0
    kernel_ns: int = 0
    complete: bool = False

    def _event(self, words: list[str]) -> None:
        require(not self.complete and words, "unexpected event after profiler shutdown")
        if words == ["end"]:
            self.complete = True
        elif len(words) == 3 and words[0] == "device":
            self.devices.add((int(words[1]), words[2]))
        elif len(words) == 5 and words[:2] == ["kernel", "0"]:
            start, stop = int(words[2]), int(words[3])
            # The pinned CUPTI recorder emits at most 200 bytes per name.
            require(0 < len(words[4]) <= 200, "invalid CUDA kernel name length")
            elapsed = _kernel_duration_ns(start, stop, self.low_ns, self.high_ns)
            self.symbols[words[4]] += 1
            self.kernels.append(start, stop, words[4])
            self.first = min(self.first or start, start)
            self.last = max(self.last, stop)
            self.kernel_ns += elapsed
        elif len(words) == 6 and words[:2] == ["memory", "0"]:
            pid, t, operation, size = map(int, words[2:])
            require(
                0 < pid < 2**32
                and pid == self.worker.pid
                and self.low_ns <= t <= self.high_ns
                and operation in (1, 2)
                and size > 0
                and len(self.memory) < 1_000_000,
                "invalid CUDA memory event",
            )
            self.memory.append((t, operation, size))
        else:
            raise ValueError(
                "incomplete CUDA profiling, dropped records or unexpected device"
            )

    def allocated_bytes(self, time_ns: int) -> int:
        """Balance after all events at this timestamp, excluding freed memory."""
        i = bisect_right(self.memory, time_ns, key=lambda row: row[0])
        return self._balances[i - 1] if i else 0

    def _account(self) -> tuple[int, int]:
        # CUPTI activity buffers can arrive out of order. Charge allocations
        # before releases at equal timestamps for a conservative peak. The
        # profiler records sizes, not addresses, so pair by size and count.
        self.memory.sort()
        outstanding: Counter[int] = Counter()
        empty: list[int] = []
        live = peak = 0
        for t, operation, size in self.memory:
            if operation == 1:
                outstanding[size] += 1
                live += size
            else:
                require(outstanding[size] > 0, "unmatched CUDA device release")
                outstanding[size] -= 1
                live -= size
            require(live <= self.vram_mib * device.MIB, "exceeded VRAM reservation")
            peak = max(live, peak)
            self._balances.append(live)
            if not live:
                empty.append(t)
        require(peak > 0, "no observed CUDA device allocations")
        # Each kernel needs backing throughout [start, stop). Checking only
        # its endpoints misses an entire free/reallocate cycle in between.
        for start, stop, _ in self.kernels:
            i = bisect_right(empty, start)
            require(
                self.allocated_bytes(start) > 0
                and (i == len(empty) or empty[i] >= stop),
                "CUDA kernel outside active device allocations",
            )
        return peak, live

    def parse(
        self,
        source: BinaryIO | gzip.GzipFile,
        archive: BinaryIO | gzip.GzipFile | None,
        *,
        require_end: bool = True,
    ) -> Record:
        header = source.readline(512)
        w = self.worker
        require(
            header
            == f"start 1 {self.attempt} {w.pid} {w.parent} {w.file_device} {w.inode}\n".encode(
                "ascii"
            ),
            "CUDA trace does not belong to the leased worker",
        )
        checksum = hashlib.sha256(header)
        if archive is not None:
            archive.write(header)
        size = len(header)
        while line := source.readline(512):
            require(line.endswith(b"\n"), "incomplete CUDA event")
            checksum.update(line)
            size += len(line)
            require(size <= 2**30, "oversized CUDA activity stream")
            if archive is not None:
                archive.write(line)
            words = line[:-1].decode("ascii").split(" ")
            require(
                words and all(w.isprintable() and w for w in words),
                "invalid CUDA trace field",
            )
            if words[0] in {"kernel", "memory", "device"}:
                fields = words[1:] if words[0] == "memory" else words[1:-1]
                require(
                    all(
                        w.isdecimal() and str(int(w)) == w and int(w) < 2**64
                        for w in fields
                    ),
                    "invalid unsigned CUDA trace value",
                )
            self._event(words)
        require(self.complete or not require_end, "missing final CUDA activity flush")
        require(
            self.devices == {(0, self.uuid[4:].replace("-", ""))},
            "profiled GPU identity differs from assignment",
        )
        require(
            self.symbols and self.kernel_ns > 0,
            "no CUDA activity attributable to native operation",
        )
        peak, live = self._account()
        return dict(
            raw_sha256=checksum.hexdigest(),
            kernel_count=sum(self.symbols.values()),
            symbols=dict(self.symbols),
            first_kernel_ns=self.first,
            last_kernel_ns=self.last,
            kernel_duration_sum_ns=self.kernel_ns,
            device_allocation_peak_bytes=peak,
            memory_events=len(self.memory),
            first_memory_ns=self.memory[0][0],
            last_memory_ns=self.memory[-1][0],
            outstanding_at_last_event_bytes=live,
            final_flush=self.complete,
        )


def tilt(details: Record, height: int) -> None:
    symbols = details["symbols"]
    # IMOD 5.1.12 gpubp.cu:1196–1237 splits each slice into up to
    # two edge regions and one interior. Without an interior, a single
    # bounds-checked launch covers the whole slice.
    fast = symbols.get(FAST, 0)
    edge = symbols.get(EDGE, 0)
    bp = fast + edge
    filters = symbols.get(FILTER, 0)
    require(
        height > 0
        and (
            (fast == 0 and edge == height)
            or (fast == height and edge in (0, height, 2 * height))
        )
        and filters == height
        and details["outstanding_at_last_event_bytes"] == 0
        and details["first_memory_ns"] <= details["first_kernel_ns"]
        and details["last_kernel_ns"] <= details["last_memory_ns"],
        "missing direct CUDA filtering or backprojection evidence",
    )
    details.update(backprojection_calls=bp, filter_calls=filters)


def joint_reservation(primary: Evidence, child: Evidence) -> None:
    """Charge simultaneous worker and child allocations to the same lease."""
    require(
        (
            primary.attempt,
            primary.uuid,
            primary.low_ns,
            primary.high_ns,
            primary.vram_mib,
        )
        == (child.attempt, child.uuid, child.low_ns, child.high_ns, child.vram_mib)
        and primary.worker.pid == child.worker.parent
        and primary.worker.session == child.worker.session
        and primary.last <= child.first,
        "delegated CUDA work outside its Warp operation",
    )
    require(
        _joint_peak(primary.memory, child.memory) <= primary.vram_mib * device.MIB,
        "exceeded shared VRAM reservation",
    )


def _joint_peak(
    worker: list[tuple[int, int, int]], child: list[tuple[int, int, int]]
) -> int:
    peak = live = 0
    # Both streams are already sorted and balanced by Evidence._account.
    # Allocate before releasing at equal timestamps, as for a single stream.
    for _, operation, size in heapq.merge(worker, child):
        live += size if operation == 1 else -size
        peak = max(peak, live)
    return peak


def archive(
    path: Path, target: Path, evidence: Evidence, *, require_end: bool = True
) -> Record:
    require(
        regular(path) and path.stat().st_size <= 2**30,
        "missing, unsafe or oversized CUDA trace",
    )
    before = path.stat()
    with (
        path.open("rb") as inp,
        target.open("xb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=1, mtime=0
        ) as out,
    ):
        report = evidence.parse(inp, out, require_end=require_end)
    after = path.lstat()
    require(
        regular(path)
        and os.path.samestat(before, after)
        and (before.st_size, before.st_ctime_ns) == (after.st_size, after.st_ctime_ns),
        "CUDA trace changed during readback",
    )
    return report
