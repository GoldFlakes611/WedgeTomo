"""Portable readback of the evidence for a supervised local GPU operation."""

import gzip
import hashlib
import json
import zlib
from pathlib import Path
from typing import BinaryIO, Literal

from pydantic import Field, NonNegativeInt, PositiveInt

from . import (
    cuda_events,
    device,
    native_profiles,
    profiles,
    relion_device,
    snapshot,
    warp_device,
)
from . import science as s
from .bundle import parse_json
from .geometry import require
from .measured import Record as Schema
from .measured import Sha
from .storage import Record
from .tilt_layout import Layout


class Board(Schema):
    uuid: str
    name: str
    driver: str
    total_bytes: PositiveInt
    cuda_visible: str | None
    nvidia_visible: str | None
    physical_index: int = Field(ge=0, le=0)
    logical_index: int = Field(ge=0, le=0)


class Worker(Schema):
    pid: int = Field(gt=0, lt=2**31)
    parent: int = Field(gt=0, lt=2**31)
    session: int = Field(gt=0, lt=2**31)
    start_ticks: int = Field(gt=0, lt=2**64)
    file_device: int = Field(gt=0, lt=2**64)
    inode: int = Field(gt=0, lt=2**64)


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
    # The qualified WSL reader multiplies whole resident pages by 4096. Use
    # the producer's page size, independent of the receiving host.
    compute_rss_bytes: int = Field(ge=0, multiple_of=4096)
    delegated_driver_pid: PositiveInt | None = None
    delegated_compute_rss_bytes: int = Field(default=0, ge=0, multiple_of=4096)


class Measurement(Schema):
    """One executable, one set of observations, one immutable profiler stream."""

    native_worker: Worker
    live_samples_during_allocation: PositiveInt
    nvml_worker_samples: NonNegativeInt
    nvml_worker_state: Literal["observed", "omitted"]
    process_nvml_peak_bytes: NonNegativeInt | None
    worker_peak_rss_bytes: PositiveInt
    trace_sha256: Sha
    cuda: Record


class Report(Measurement):
    format: Literal["wedge.gpu/1"]
    profile: Literal[
        "imod.tilt-gpu",
        "warp.motion",
        "warp.ctf",
        "aretomo3.global",
        "aretomo3.fit",
        "aretomo3.reconstruct",
        "aretomo3.movies",
        "relion.aretomo2",
        "relion.aretomo2-wbp",
        "warp.reconstruct",
        "warp.film",
        "warp.export",
        "warp.stack",
        "warp.level",
        "warp.tilt-ctf",
        "warp.etomo-patches",
        "warp.etomo-fiducials",
        "warp.aretomo3",
        "warp.tomogram",
    ]
    attempt: s.Identity
    step: int = Field(ge=1, le=2)
    board: Board
    reservation: dict[str, NonNegativeInt]
    supervisor: Worker | None = None
    delegated: Measurement | None = None
    driver_device: Endpoint
    before: Usage
    free_disk_bytes: PositiveInt
    capture_start_ns: PositiveInt
    capture_end_ns: PositiveInt
    timeout_s: int = Field(ge=1, le=3600)
    elapsed_s: float = Field(gt=0, le=3600)
    native_events: list[Record] = Field(min_length=3, max_length=3)
    samples: list[Sample] = Field(min_length=1, max_length=200000)
    board_peak_bytes: NonNegativeInt
    min_available_host_bytes: PositiveInt

    def timing(self) -> tuple[int, int]:
        a, b, c = self.native_events
        worker = self.native_worker
        cuda_events.artifacts(self.profile, self.step)
        leader = worker
        if self.profile in profiles.WARP_GPU or self.profile in relion_device.PROFILES:
            if not self.supervisor:
                raise ValueError("missing GPU supervisor")
            leader = self.supervisor
            require(
                leader.pid == worker.session
                and worker.pid not in (leader.pid, leader.parent)
                and leader.start_ticks <= worker.start_ticks,
                "GPU worker does not belong to the supervised process",
            )
            if self.profile in relion_device.PROFILES:
                relion_device.check_parent(
                    worker.parent, worker.pid, leader.pid, leader.parent
                )
            else:
                require(leader.pid == worker.parent, "unexpected Warp worker parent")
        else:
            require(self.supervisor is None, "unexpected intermediate GPU supervisor")
        require(
            (self.delegated is not None) == (self.profile == warp_device.DELEGATED),
            "missing or unexpected delegated GPU worker",
        )
        if self.delegated is not None:
            child = self.delegated.native_worker
            require(
                child.parent == worker.pid
                and child.session == worker.session
                and child.start_ticks >= worker.start_ticks
                and child.pid not in (worker.pid, leader.pid, leader.parent)
                and (child.file_device, child.inode)
                != (worker.file_device, worker.inode),
                "AreTomo3 is not the nested worker of this Warp operation",
            )
        # Compare the exact supervisor event schema before using any supplied
        # values. A JSON boolean must never stand for a PID, event step or exit.
        require(
            all(type(r.get("time_ns")) is int for r in self.native_events),
            "invalid supervisor clock",
        )
        common = dict(attempt=self.attempt, step=self.step)
        expected = [
            dict(
                **common,
                event="starting",
                time_ns=a["time_ns"],
                guardian=leader.parent,
                device=self.board.uuid,
            ),
            dict(**common, event="owned", time_ns=b["time_ns"], leader=leader.pid),
            dict(
                **common,
                event="verified",
                time_ns=c["time_ns"],
                leader=leader.pid,
                reason="",
                exit=0,
                empty=True,
            ),
        ]
        duration = (self.capture_end_ns - self.capture_start_ns) / 1e9
        require(
            json.dumps(expected, sort_keys=True)
            == json.dumps(self.native_events, sort_keys=True)
            and leader.parent != leader.pid == leader.session
            and self.before.time_ns
            <= self.capture_start_ns
            <= a["time_ns"]
            <= b["time_ns"]
            < c["time_ns"]
            <= self.capture_end_ns
            and self.elapsed_s <= self.timeout_s
            and self.capture_end_ns - self.before.time_ns <= self.timeout_s * 10**9
            and abs(duration - self.elapsed_s) <= 0.005 + 0.001 * self.elapsed_s,
            "GPU supervisor and worker records disagree",
        )
        return b["time_ns"], c["time_ns"]

    def observations(
        self,
        evidence: cuda_events.Evidence,
        delegated: cuda_events.Evidence | None = None,
    ) -> None:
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
        last = self.capture_start_ns
        owned, verified = (r["time_ns"] for r in self.native_events[1:])
        pid = self.native_worker.pid
        allowed = {str(pid)}
        if self.delegated is not None:
            allowed.add(str(self.delegated.native_worker.pid))
        for row in self.samples:
            require(
                row.free_bytes + row.board_bytes == board.total_bytes
                and row.free_bytes >= 256 * device.MIB
                and row.available_host_bytes >= 512 * device.MIB
                and row.compute_rss_bytes + row.delegated_compute_rss_bytes
                <= profile.memory_mib * device.MIB
                and last < row.time_ns <= self.capture_end_ns
                and (
                    not (row.driver_pid or row.delegated_driver_pid or row.processes)
                    or owned <= row.time_ns <= verified
                )
                and (
                    self.delegated is not None
                    or row.delegated_driver_pid is None
                    and not row.delegated_compute_rss_bytes
                )
                and set(row.processes) <= allowed,
                "conflicting GPU sample or memory accounting",
            )
            last = row.time_ns
            traced = evidence.allocated_bytes(last)
            if delegated is not None:
                traced += delegated.allocated_bytes(last)
            require(
                row.board_bytes >= traced,
                "GPU occupancy below concurrent CUDA allocations",
            )
            require(
                sum(x for x in row.processes.values() if x is not None)
                <= min(row.board_bytes, profile.vram_mib * device.MIB),
                "excess recorded GPU memory",
            )
        require(
            self.board_peak_bytes == max(row.board_bytes for row in self.samples)
            and self.min_available_host_bytes
            == min(row.available_host_bytes for row in self.samples),
            "inconsistent GPU measurement totals",
        )
        self._worker(self, evidence, child=False)
        if self.delegated is not None:
            if delegated is None:
                raise ValueError("missing delegated GPU evidence")
            self._worker(self.delegated, delegated, child=True)

    def _worker(
        self, measurement: Measurement, evidence: cuda_events.Evidence, *, child: bool
    ) -> None:
        count = live = rss = 0
        peak: int | None = None
        pid = measurement.native_worker.pid
        key = str(pid)
        for row in self.samples:
            target = row.delegated_driver_pid if child else row.driver_pid
            resident = (
                row.delegated_compute_rss_bytes if child else row.compute_rss_bytes
            )
            require(
                target in (None, pid) and (target == pid) == (resident > 0),
                "conflicting GPU driver sample",
            )
            rss = max(rss, resident)
            if target and evidence.allocated_bytes(row.time_ns):
                live += 1
            if key in row.processes:
                count += 1
                if (size := row.processes[key]) is not None:
                    peak = max(peak or 0, size)
        require(
            live == measurement.live_samples_during_allocation
            and count == measurement.nvml_worker_samples
            and measurement.nvml_worker_state == ("observed" if count else "omitted")
            and measurement.process_nvml_peak_bytes == peak
            and measurement.worker_peak_rss_bytes == rss,
            "missing worker or inconsistent GPU measurement totals",
        )


class Summary(Schema):
    uuid: str
    elapsed_s: float = Field(gt=0, le=3600)
    board_peak_bytes: int = Field(gt=0, le=device.QUALIFIED[2])
    nvml_worker_state: Literal["observed", "omitted"]
    kernel_count: int = Field(gt=0, le=8_000_000)
    device_allocation_peak_bytes: PositiveInt

    def limits(self, operation: str, timeout_s: int) -> None:
        require(
            device.UUID.fullmatch(self.uuid)
            and (operation in native_profiles.ARETOMO or self.kernel_count <= 1_000_000)
            and self.elapsed_s <= timeout_s
            and self.device_allocation_peak_bytes
            <= profiles.get(operation).vram_mib * device.MIB,
            "inconsistent GPU usage summary",
        )


class TiltSummary(Summary):
    backprojection_calls: PositiveInt
    filter_calls: PositiveInt

    def check(self, member: s.Member, timeout_s: int) -> None:
        from .projections import view_order

        if not member.volume:
            raise ValueError("missing GPU sampling grid")
        self.limits("imod.tilt-gpu", timeout_s)
        layout = Layout(
            *member.volume.shape_xyz, tuple(v.effective_deg for v in view_order(member))
        )
        layout.check_counts(
            self.kernel_count,
            self.filter_calls,
            self.backprojection_calls,
            self.device_allocation_peak_bytes,
        )


def summary(report: Record) -> Record:
    fields: tuple[str, ...] = ("kernel_count", "device_allocation_peak_bytes")
    if report["profile"] == "imod.tilt-gpu":
        fields += ("backprojection_calls", "filter_calls")
    return {
        "uuid": report["board"]["uuid"],
        **{
            k: report[k] for k in ("elapsed_s", "board_peak_bytes", "nvml_worker_state")
        },
        **{k: report["cuda"][k] for k in fields},
    }


def _read_trace(
    trace: BinaryIO, report: Report, measurement: Measurement, start: int, end: int
) -> tuple[cuda_events.Evidence, Record]:
    checksum = hashlib.sha256()
    while part := trace.read(1048576):
        checksum.update(part)
    require(
        checksum.hexdigest() == measurement.trace_sha256,
        "GPU trace or attempt differs from reported worker",
    )
    trace.seek(0)
    evidence = cuda_events.Evidence(
        report.attempt,
        report.board.uuid,
        cuda_events.Worker(**measurement.native_worker.model_dump()),
        start,
        end,
        profiles.get(report.profile).vram_mib,
    )
    try:
        with gzip.GzipFile(fileobj=trace, mode="rb") as source:
            events = evidence.parse(source, None)
    except (EOFError, gzip.BadGzipFile, zlib.error) as exc:
        raise ValueError("invalid compressed GPU trace") from exc
    return evidence, events


def _compare(events: Record, measured: Measurement) -> None:
    require(
        json.dumps(events, sort_keys=True) == json.dumps(measured.cuda, sort_keys=True),
        "GPU operation evidence disagrees with CUDA trace",
    )


def verify(
    raw: Record,
    trace: BinaryIO,
    height: int,
    attempt: str | None,
    *,
    timeout_s: int | None = None,
    profile: str = "imod.tilt-gpu",
    step: int = 1,
    frames: int | None = None,
    operation: warp_device.Operation | None = None,
    delegated_trace: BinaryIO | None = None,
    worker_pid: int | None = None,
) -> cuda_events.Evidence:
    """Reread the trace offline. For RELION supply the manager's AreTomo2 call PID."""
    r = Report.model_validate(raw)
    start, end = r.timing()
    require(
        (attempt is None or r.attempt == attempt)
        and r.profile == profile
        and r.step == step
        and (timeout_s is None or r.timeout_s == timeout_s),
        "GPU trace or attempt differs from reported worker",
    )
    require(
        (r.delegated is None) == (delegated_trace is None)
        and (operation is not None) == (profile in warp_device.PROFILES),
        "missing or unexpected GPU operation or child trace",
    )
    if profile in relion_device.PROFILES:
        require(
            type(worker_pid) is int and worker_pid == r.native_worker.pid,
            "RELION child call does not match the observed AreTomo2 worker",
        )
    else:
        require(worker_pid is None, "unexpected RELION child call")
    evidence, events = _read_trace(trace, r, r, start, end)
    child = child_events = None
    if r.delegated is not None and delegated_trace is not None:
        child, child_events = _read_trace(delegated_trace, r, r.delegated, start, end)
        _compare(child_events, r.delegated)
        cuda_events.joint_reservation(evidence, child)
    if operation is not None:
        warp_device.verify(events, profile, step, height, operation, child_events)
    elif profile in relion_device.PROFILES:
        require(events["final_flush"] is True, "missing AreTomo2 profiler flush")
        relion_device.check_counts(events["symbols"], height, profile=profile)
    elif profile in profiles.WARP_KEYS:
        if frames is None:
            raise ValueError("missing native frame count")
        cuda_events.warp(events, profile, height, frames)
    elif profile == "warp.reconstruct":
        cuda_events.warp_tomogram(events, height)
    elif profile == "aretomo3.global":
        cuda_events.aretomo(events, height)
    elif profile in native_profiles.ARETOMO:
        from . import aretomo_products

        aretomo_products.device(events, profile, height)
    else:
        cuda_events.tilt(events, height)
    _compare(events, r)
    r.observations(evidence, child)
    return evidence


def verify_tilt(
    raw: Record,
    trace: BinaryIO,
    layout: Layout,
    attempt: str | None,
    *,
    timeout_s: int | None,
) -> None:
    """Require both an attributed trace and the computation for this physical grid."""
    evidence = verify(raw, trace, layout.height, attempt, timeout_s=timeout_s)
    layout.check_trace(evidence.memory, evidence.kernels)


def check(root: Path, data: snapshot.Snapshot, present: set[str]) -> None:
    p = data.header.provenance
    execution = (*p.upstream, p.execution)[0]
    direct = execution.operation == "imod.tilt-gpu"
    timeout_s: int | None = None
    if direct:
        value = next(
            (v.value for v in execution.resources if v.name == "timeout_s"), None
        )
        if type(value) is not int:
            raise ValueError("missing reconstruction timeout")
        timeout_s = value
    for member in data.members.values():
        files = member.resources()
        gpu = member.volume and member.volume.producer == "tilt-gpu"
        if not (
            gpu or direct or cuda_events.REPORT in files or cuda_events.TRACE in files
        ):
            continue
        if not member.volume or not member.density or not gpu:
            raise ValueError("GPU evidence lacks matching physical producer")
        names = (cuda_events.REPORT, cuda_events.TRACE, "tilt.log")
        require(all(name in files for name in names), "missing GPU evidence bindings")
        report, trace, log = (files[n] for n in names)
        if not {report.path, trace.path, log.path} <= present:
            require(
                not any(a.path in present for a in member.assets),
                "partial GPU evidence cannot establish physical execution",
            )
            continue
        from . import tilt_control
        from .projections import Stack

        with snapshot.open_asset(root, log) as stream:
            text = stream.read(snapshot.MAX_DOCS + 1)
        require(
            len(text) <= snapshot.MAX_DOCS
            and hashlib.sha256(text).hexdigest() == log.sha256,
            "invalid GPU reconstruction log",
        )
        stack = Stack.from_member(member, aligned=True)
        angles = tuple(v.effective_deg for v in stack.views)
        with snapshot.open_asset(root, report) as stream:
            raw = stream.read(snapshot.MAX_DOCS + 1)
        require(
            len(raw) <= snapshot.MAX_DOCS
            and hashlib.sha256(raw).hexdigest() == report.sha256,
            "invalid GPU record",
        )
        doc = parse_json(raw.decode("utf8"))
        tilt_control.check_log(
            text.decode("utf8"),
            *member.volume.shape_xyz,
            gpu=True,
            angles=angles,
            pitch=stack.frame.angpix,
            extrema=(member.density.minimum, member.density.maximum),
            interval=Report.model_validate(doc).timing(),
        )
        attempt = (*p.transferred_from, p.source)[0].attempt if direct else None
        with snapshot.open_asset(root, trace) as stream:
            verify_tilt(
                doc,
                stream,
                Layout(*member.volume.shape_xyz, angles),
                attempt,
                timeout_s=timeout_s,
            )
