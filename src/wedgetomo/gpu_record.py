"""Portable readback of the evidence for a supervised local GPU reconstruction."""

import gzip
import hashlib
import json
import zlib
from pathlib import Path
from typing import BinaryIO, Literal

from pydantic import Field, NonNegativeInt, PositiveInt

from . import cuda_events, device, profiles, snapshot
from . import science as s
from .bundle import parse_json
from .geometry import require
from .measured import Record as Schema
from .measured import Sha
from .storage import Record


class Board(Schema):
    uuid: str
    name: str
    driver: str
    total_bytes: PositiveInt
    cuda_visible: str | None
    nvidia_visible: str | None
    physical_index: Literal[0]
    logical_index: Literal[0]


class Worker(Schema):
    pid: PositiveInt
    parent: PositiveInt
    session: PositiveInt
    start_ticks: PositiveInt
    file_device: PositiveInt
    inode: PositiveInt


class Endpoint(Schema):
    name: Literal["dxg"]
    major: PositiveInt
    minor: NonNegativeInt
    inode: PositiveInt


class Usage(Schema):
    time_ns: PositiveInt
    free_bytes: NonNegativeInt
    board_bytes: NonNegativeInt
    processes: dict[str, NonNegativeInt | None]
    available_host_bytes: NonNegativeInt
    memory_full_avg10: float = Field(ge=0, le=100)


class Sample(Usage):
    driver_pid: PositiveInt | None
    compute_rss_bytes: NonNegativeInt


class Report(Schema):
    format: Literal["wedge.gpu/1"]
    profile: Literal["imod.tilt-gpu"]
    attempt: s.Identity
    step: Literal[1]
    board: Board
    reservation: dict[str, NonNegativeInt]
    native_worker: Worker
    live_samples_during_allocation: PositiveInt
    driver_device: Endpoint
    nvml_worker_samples: NonNegativeInt
    nvml_worker_state: Literal["observed", "omitted"]
    before: Usage
    free_disk_bytes: PositiveInt
    elapsed_s: float = Field(gt=0)
    native_events: list[Record] = Field(min_length=3, max_length=3)
    samples: list[Sample] = Field(min_length=1, max_length=200000)
    board_peak_bytes: NonNegativeInt
    process_nvml_peak_bytes: NonNegativeInt | None
    worker_peak_rss_bytes: PositiveInt
    min_available_host_bytes: PositiveInt
    trace_sha256: Sha
    cuda: Record

    def timing(self) -> tuple[int, int]:
        a, b, c = self.native_events
        worker = self.native_worker
        require(
            [r.get("event") for r in self.native_events]
            == ["starting", "owned", "verified"]
            and all(
                r.get("attempt") == self.attempt
                and r.get("step") == 1
                and type(r.get("time_ns")) is int
                for r in self.native_events
            )
            and a.get("guardian") == worker.parent
            and a.get("device") == self.board.uuid
            and worker.parent != worker.pid
            and b.get("leader") == c.get("leader") == worker.pid == worker.session
            and c.get("empty") is True
            and c.get("reason") == ""
            and type(c.get("exit")) is int
            and c["exit"] == 0
            and self.before.time_ns <= a["time_ns"] <= b["time_ns"] < c["time_ns"]
            and c["time_ns"] - a["time_ns"] <= self.elapsed_s * 1e9 + 1_000_000,
            "GPU supervisor and worker records disagree",
        )
        return a["time_ns"], c["time_ns"]

    def observations(self, low: int, high: int) -> None:
        board = device.Device(**self.board.model_dump())
        board.validate(local=False)
        profile = profiles.get(self.profile)
        require(
            self.reservation == profile.demand()
            and self.free_disk_bytes >= (2 * profile.memory_mib + 1024) * device.MIB
            and self.before.free_bytes + self.before.board_bytes == board.total_bytes,
            "incorrect GPU reservation or capacity",
        )
        device.Usage(**self.before.model_dump()).admit(
            profile.memory_mib, profile.vram_mib
        )
        last = self.before.time_ns
        count = live = 0
        allocated: list[int] = []
        pid = self.native_worker.pid
        for row in self.samples:
            require(
                row.free_bytes + row.board_bytes == board.total_bytes
                and row.free_bytes >= 256 * device.MIB
                and row.available_host_bytes >= 512 * device.MIB
                and row.compute_rss_bytes <= profile.memory_mib * device.MIB
                and row.time_ns > last
                and row.driver_pid in (None, pid)
                and (row.driver_pid == pid) == (row.compute_rss_bytes > 0)
                and set(row.processes) <= {str(pid)},
                "conflicting GPU sample or memory accounting",
            )
            last = row.time_ns
            if row.driver_pid and low <= last <= high:
                live += 1
            if row.processes:
                count += 1
                if (size := row.processes[str(pid)]) is not None:
                    require(
                        size <= profile.vram_mib * device.MIB,
                        "excess recorded GPU memory",
                    )
                    allocated.append(size)
        require(
            live == self.live_samples_during_allocation
            and count == self.nvml_worker_samples
            and self.nvml_worker_state == ("observed" if count else "omitted")
            and self.process_nvml_peak_bytes == max(allocated, default=None)
            and self.board_peak_bytes == max(row.board_bytes for row in self.samples)
            and self.min_available_host_bytes
            == min(row.available_host_bytes for row in self.samples)
            and self.worker_peak_rss_bytes
            == max(row.compute_rss_bytes for row in self.samples),
            "missing worker or inconsistent GPU measurement totals",
        )


def summary(report: Record) -> Record:
    return {
        "uuid": report["board"]["uuid"],
        **{
            k: report[k] for k in ("elapsed_s", "board_peak_bytes", "nvml_worker_state")
        },
        **{
            k: report["cuda"][k]
            for k in (
                "kernel_count",
                "backprojection_calls",
                "filter_calls",
                "device_allocation_peak_bytes",
            )
        },
    }


def verify(raw: Record, trace: BinaryIO, height: int, attempt: str | None) -> None:
    """Reread the actual trace without opening a local GPU or the source database."""
    checksum = hashlib.sha256()
    while part := trace.read(1048576):
        checksum.update(part)
    r = Report.model_validate(raw)
    start, end = r.timing()
    require(
        (attempt is None or r.attempt == attempt)
        and checksum.hexdigest() == r.trace_sha256,
        "GPU trace or attempt differs from reported worker",
    )
    trace.seek(0)
    evidence = cuda_events.Evidence(
        r.attempt,
        r.board.uuid,
        cuda_events.Worker(**r.native_worker.model_dump()),
        start,
        end,
        profiles.get(r.profile).vram_mib,
    )
    try:
        with gzip.GzipFile(fileobj=trace, mode="rb") as source:
            events = evidence.parse(source, None)
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        raise ValueError("invalid compressed GPU trace") from exc
    cuda_events.tilt(events, height)
    require(
        json.dumps(events, sort_keys=True) == json.dumps(r.cuda, sort_keys=True),
        "GPU operation evidence disagrees with CUDA trace",
    )
    r.observations(events["first_memory_ns"], events["last_memory_ns"])


def check(root: Path, data: snapshot.Snapshot, present: set[str]) -> None:
    p = data.header.provenance
    operation = (*p.upstream, p.execution)[0].operation
    direct = operation == "imod.tilt-gpu"
    for member in data.members.values():
        if not member.volume or member.volume.producer != "tilt-gpu":
            continue
        files = member.resources()
        pair = (cuda_events.REPORT, cuda_events.TRACE)
        require(all(name in files for name in pair), "missing GPU evidence bindings")
        report, trace = (files[n] for n in pair)
        if not {report.path, trace.path} <= present:
            require(
                not any(a.path in present for a in member.assets),
                "partial GPU evidence cannot establish physical execution",
            )
            continue
        with snapshot.open_asset(root, report) as stream:
            raw = stream.read(snapshot.MAX_DOCS + 1)
        require(
            len(raw) <= snapshot.MAX_DOCS
            and hashlib.sha256(raw).hexdigest() == report.sha256,
            "invalid GPU record",
        )
        doc = parse_json(raw.decode("utf8"))
        attempt = (*p.transferred_from, p.source)[0].attempt if direct else None
        with snapshot.open_asset(root, trace) as stream:
            verify(doc, stream, member.volume.shape_xyz[1], attempt)
