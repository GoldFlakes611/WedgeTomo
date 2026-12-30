"""Portable policy checks. Synthetic traces never qualify a physical device."""

import gzip
import hashlib
import io
from contextvars import Context
from dataclasses import asdict, replace

import pytest
from test_placement import plan, pool, request

from wedgetomo import (
    cuda_events,
    device,
    gpu_lease,
    gpu_record,
    local_queue,
    process_guard,
    profiles,
    tilt_control,
    tilt_layout,
)

UUID = "GPU-71234567-abcd-4345-88cc-123456789abc"
BOARD = device.Device(
    UUID, "NVIDIA GeForce RTX 2080", "610.88", 8192 * device.MIB, None, None
)
USAGE = device.Usage(
    100, 4096 * device.MIB, 4096 * device.MIB, {}, 4096 * device.MIB, 0.0
)
WORKER = cuda_events.Worker(11, 10, 11, 345, 77, 5)
ATTEMPT = "a" * 32
HEADER = f"start 1 {ATTEMPT} 11 10 77 5\n"
EVENTS = (
    f"device 0 {UUID[4:].replace('-', '')}\n"
    "memory 0 11 100 1 8192\n"
    "kernel 0 125 132 _Z9filterFFTPfS_iif\n"
    "kernel 0 137 154 _Z10bpNoXtTestPfiyiiiiiififfff\n"
    "memory 0 11 160 2 8192\n"
    "end\n"
)


def test_local_gpu_placement_is_bounded_and_not_simulated():
    body = request(engine="imod.tilt-gpu", memory_mib=1536)
    with pytest.raises(ValueError, match="local only"):
        plan(body)
    body["placement"] = dict(mode="array", eligible=pool())
    with pytest.raises(ValueError, match="local only"):
        plan(body)
    body["placement"] = dict(mode="local", budget=dict(cpus=8, memory_mib=8192, gpus=1))
    result = plan(body)
    assert result.concurrency_ceiling == 1 and result.per_task.gpus == 1
    assert not result.simulated_gpus
    for gpus in (0, 2):
        body["task"]["gpus"] = 1
        body["placement"]["budget"]["gpus"] = gpus
        with pytest.raises(ValueError, match="one physical"):
            plan(body)
        body["placement"]["budget"]["gpus"] = 1
        body["task"]["gpus"] = gpus
        with pytest.raises(ValueError, match="one GPU"):
            plan(body)
    body["task"].update(gpus=1, memory_mib=1535)
    with pytest.raises(ValueError, match="memory"):
        plan(body)
    with pytest.raises(ValueError):
        local_queue.Limits(gpus=2)
    assert local_queue.Limits().gpus == 0


@pytest.mark.parametrize(
    "mask", ["", "-1", "1", "0,1", "1,0", UUID[:-1], "GPU-deadbeef", "MIG-0", "0,0"]
)
def test_mask_must_identify_the_single_physical_device(mask):
    for field in ("cuda_visible", "nvidia_visible"):
        with pytest.raises(ValueError, match="visibility"):
            replace(BOARD, **{field: mask}).validate()


def test_device_identity_respects_parent_and_scheduler(monkeypatch):
    for key in ("SLURM_JOB_ID", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS"):
        monkeypatch.delenv(key, raising=False)
    for mask in (None, "0", UUID):
        replace(BOARD, cuda_visible=mask, nvidia_visible="all").validate()
    monkeypatch.setenv("SLURM_JOB_ID", "20")
    with pytest.raises(ValueError, match="outside Slurm"):
        BOARD.validate()


@pytest.mark.parametrize(
    "update",
    [
        {"free_bytes": 3072 * device.MIB - 1},
        {"available_host_bytes": 2560 * device.MIB - 1},
        {"memory_full_avg10": 1.0},
        {"processes": {21: None}},
    ],
)
def test_pressure_and_other_contexts_block_admission(update):
    USAGE.admit(1536, 2048)
    with pytest.raises(ValueError):
        replace(USAGE, **update).admit(1536, 2048)


@pytest.fixture
def monitored(monkeypatch, tmp_path):
    class Monitor:
        device = BOARD
        usage = USAGE

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def identity(self):
            return self.device

        def sample(self):
            if self.usage is None:
                raise OSError("telemetry lost")
            return self.usage

    monkeypatch.setattr(device, "Monitor", Monitor)
    monkeypatch.setattr(device, "disk", lambda *args: 4096 * device.MIB)
    monkeypatch.setattr(gpu_lease, "_home", lambda: tmp_path / "devices")
    return Monitor


def directory(tmp_path, name):
    work = tmp_path / name / ATTEMPT
    work.mkdir(mode=0o700, parents=True)
    work.with_suffix(".processes").mkdir(mode=0o700)
    return work


def test_lock_and_pending_claim_cross_projects(monitored, tmp_path, monkeypatch):
    a, b = directory(tmp_path, "a"), directory(tmp_path, "b")

    def separate():
        monkeypatch.setenv("WEDGE_HOME", str(tmp_path / "b" / "registry"))
        assert gpu_lease.readiness(1536, 2048).state == "busy"
        with (
            pytest.raises((BlockingIOError, gpu_lease.Busy)),
            gpu_lease.reserve(b, 1536, 2048),
        ):
            pytest.fail("double reservation")

    assert gpu_lease.readiness(1536, 2048).state == "available"
    assert not (tmp_path / "devices").exists()
    with gpu_lease.reserve(a, 1536, 2048) as lease:
        Context().run(separate)
        lease.start()
        Context().run(separate)
        assert gpu_lease.readiness(1536, 2048).state == "available"
    # This time the lease descriptor is gone, but the persistent claim remains.
    separate()
    with gpu_lease.reserve(b, 0, 0, recover=UUID) as wrong:
        with pytest.raises(ValueError, match="another attempt"):
            wrong.complete()
    with gpu_lease.reserve(a, 0, 0, recover=UUID) as owner:
        process_guard.event(a, 1, "starting", guardian=10, device=UUID)
        with pytest.raises(ValueError, match="termination unconfirmed"):
            owner.complete()
        process_guard.event(a, 1, "verified", empty=True)
        monitored.usage = None
        with pytest.raises(OSError):
            owner.complete()
        monitored.usage = USAGE
        owner.complete()
        gpu_lease.verify(a, UUID)
    with gpu_lease.reserve(b, 1536, 2048) as lease:
        lease.start()
        lease.complete()
        gpu_lease.verify(b, UUID)


def test_unobservable_and_occupied_are_distinct(monitored):
    monitored.usage = None
    assert gpu_lease.readiness(1536, 2048).state == "unavailable"
    monitored.usage = replace(USAGE, processes={44: None})
    assert gpu_lease.readiness(1536, 2048).state == "busy"
    assert profiles.runtime(profiles.get("wedge.coordinates")).ready


def read(text):
    trace = cuda_events.Evidence(ATTEMPT, UUID, WORKER, 90, 190, 1)
    destination = io.BytesIO()
    result = trace.parse(io.BytesIO(text.encode()), destination)
    assert destination.getvalue() == text.encode()
    cuda_events.tilt(result, 1)
    return result


def test_kernel_duration_distinguishes_clock_inversion_from_window_overrun():
    # L1T1 first attempt, in nanoseconds. Both timestamps were in the window.
    elapsed = cuda_events._kernel_duration_ns
    low, high = 1798592347865346708, 1798592670642481637
    with pytest.raises(ValueError, match="-1416 ns"):
        elapsed(1798592428555953322, 1798592428555951906, low, high)
    with pytest.raises(ValueError, match="duration"):
        elapsed(low, low, low, high)
    for start, stop in ((low - 1, low), (high, high + 1)):
        with pytest.raises(ValueError, match="outside supervised time window"):
            elapsed(start, stop, low, high)
    assert elapsed(low, high, low, high) == high - low


def test_compact_kernel_log_preserves_order_names_and_uint64_times():
    log = cuda_events.KernelLog()
    frames = [(2**63 + i, 2**63 + i + 1, f"sample{i % 7}") for i in range(127)]
    for frame in reversed(frames):
        log.append(*frame)
    assert len(log) == len(frames)
    assert list(log) == frames[::-1]
    assert list(log) == frames[::-1]  # replay after the first traversal


def test_operation_specific_trace():
    result = read(HEADER + EVENTS)
    assert result["device_allocation_peak_bytes"] == 8192
    assert result["kernel_count"] == 2 and result["kernel_duration_sum_ns"] == 24
    assert result["backprojection_calls"] == result["filter_calls"] == 1
    with pytest.raises(ValueError):
        cuda_events.tilt(result, 2)


def test_backprojection_counts_respect_native_slice_regions():
    fast = "_Z10bpNoXtFastPfiyiiiiififff"
    edge = "_Z10bpNoXtTestPfiyiiiiiififfff"
    result = read(HEADER + EVENTS)
    symbols = result["symbols"]
    symbols["_Z9filterFFTPfS_iif"] = 160
    for a, b in ((0, 160), (160, 0), (160, 160), (160, 320)):
        symbols[fast], symbols[edge] = a, b
        cuda_events.tilt(result, 160)
        assert result["backprojection_calls"] == a + b
    for a, b in ((0, 480), (320, 160), (1, 159), (0, 320)):
        symbols[fast], symbols[edge] = a, b
        with pytest.raises(ValueError, match="backprojection"):
            cuda_events.tilt(result, 160)


@pytest.mark.parametrize(
    "old,new",
    [
        (ATTEMPT, "b" * 32),
        (" 10 77 ", " 12 77 "),
        (" 77 5", " 77 6"),
        ("device 0", "device 1"),
        ("device 0 712", "device 0 912"),
        ("memory 0 11 100", "memory 0 22 100"),
        ("memory 0 11 100", "memory 0 11 141"),
        ("kernel 0 125", "kernel 1 125"),
        ("kernel 0 125", "kernel 0 0125"),
        ("kernel 0 125", "kernel 0  125"),
        ("kernel 0 125", "kernel 0 +125"),
        ("filterFFT", "x" * 201),
        ("kernel 0 137", "kernel 0 88"),
        (" 137 154 ", " 137 136 "),
        (" 137 154 ", " 137 191 "),
        ("bpNoXtTestPf", "bpNoXtTestPfake"),
        ("filterFFT", "otherKernel"),
        (" 1 8192", " 1 2097152"),
        (" 2 8192", " 2 1"),
        ("end\n", ""),
        ("end\n", "error dropped 1\nend\n"),
        ("end\n", "end\nend\n"),
        ("end\n", "end"),
    ],
)
def test_wrong_worker_trace_or_allocation_cannot_pass(old, new):
    with pytest.raises(ValueError):
        read((HEADER + EVENTS).replace(old, new))


def gapped(release, allocate):
    # Deliver the second allocation first, as can happen across CUPTI buffers.
    return EVENTS.replace(
        "end\n",
        f"memory 0 11 {allocate} 1 8192\nmemory 0 11 {release} 2 8192\nend\n",
    )


def test_cuda_activity_boundaries_and_out_of_order_buffers():
    events = gapped(132, 137)
    trace = cuda_events.Evidence(ATTEMPT, UUID, WORKER, 90, 190, 1)
    result = trace.parse(io.BytesIO((HEADER + events).encode()), None)
    cuda_events.tilt(result, 1)
    assert result["device_allocation_peak_bytes"] == 8192
    assert result["outstanding_at_last_event_bytes"] == 0
    for t in range(90, 191):
        assert trace.allocated_bytes(t) == (
            8192 if 100 <= t < 132 or 137 <= t < 160 else 0
        )
    # The balance never drops to zero during the overlap or a same-tick swap.
    for start in (126, 130):
        overlap = read(HEADER + gapped(130, start))
        assert overlap["device_allocation_peak_bytes"] == 16384


@pytest.mark.parametrize(
    "release,allocate",
    [(110, 159), (125, 126), (127, 128), (131, 133), (136, 138), (153, 154)],
)
def test_kernel_requires_allocation_for_its_entire_duration(release, allocate):
    with pytest.raises(ValueError, match="outside active device allocations"):
        read(HEADER + gapped(release, allocate))


def test_equal_total_bytes_cannot_hide_unmatched_cuda_releases():
    changed = EVENTS.replace("160 2 8192", "159 2 4096\nmemory 0 11 160 2 4096")
    with pytest.raises(ValueError, match="unmatched CUDA device release"):
        read(HEADER + changed)


def test_unreaped_descendant_retains_lease_until_verified(
    monitored, tmp_path, monkeypatch
):
    """A real supervised orphan keeps both locks while the controller goes away."""
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path

    from wedgetomo.storage import locked

    work = directory(tmp_path, "offline")
    # Exit the leader only once its child has installed a TERM handler.
    native = """
import os,pathlib,signal,time
marker=pathlib.Path("ready")
if os.fork()==0:
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    marker.write_text(str(os.getpid()))
    time.sleep(10)
    os._exit(0)
while not marker.exists():
    time.sleep(0.01)
"""
    with (
        locked(work.with_suffix(".lock"), create=True) as fd,
        gpu_lease.reserve(work, 1536, 2048) as lease,
    ):
        lease.start()
        supervisor = subprocess.Popen(
            [
                sys.executable,
                "-I",
                str(Path(process_guard.__file__).resolve()),
                "1",
                str(fd),
                str(time.monotonic() + 15),
                sys.executable,
                "-I",
                "-c",
                native,
            ],
            pass_fds=(fd, lease.fd),
            start_new_session=True,
            cwd=work,
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": UUID,
                "WEDGE_GPU_FD": str(lease.fd),
            },
        )
    with supervisor:
        until = time.monotonic() + 10
        while not any(r["event"] == "term" for r in process_guard.records(work)):
            assert time.monotonic() < until and supervisor.poll() is None
            time.sleep(0.015)
        assert (work / "ready").is_file()
        with (
            pytest.raises(BlockingIOError),
            locked(work.with_suffix(".lock"), blocking=False),
        ):
            pytest.fail("child dropped the attempt lease")
        with (
            pytest.raises(BlockingIOError),
            gpu_lease.reserve(work, 0, 0, recover=UUID),
        ):
            pytest.fail("child dropped the GPU reservation")
        assert supervisor.wait(timeout=12) == 0
    events = process_guard.verify(work)
    assert [r["event"] for r in events] == [
        "starting",
        "owned",
        "term",
        "kill",
        "verified",
    ]
    assert events[-1]["empty"] and events[-1]["reason"] == "lingering child"
    assert gpu_lease.readiness(1536, 2048).state == "busy"
    with gpu_lease.reserve(work, 0, 0, recover=UUID) as owner:
        with pytest.raises(gpu_lease.Busy, match="accounting"):
            owner.complete()
        monkeypatch.setattr(gpu_lease, "AFTER_KILL_S", 0)
        owner.complete()
        gpu_lease.verify(work, UUID)
    assert gpu_lease.readiness(1536, 2048).state == "available"


@pytest.mark.parametrize(
    "mutation",
    [
        dict(name="unqualified NVIDIA GPU"),
        dict(driver="unknown driver"),
        dict(total_bytes=4096 * device.MIB),
        dict(logical_index=False),
        dict(physical_index=0.0),
    ],
)
def test_unqualified_device_cannot_obtain_reservation(monitored, tmp_path, mutation):
    monitored.device = replace(BOARD, **mutation)
    ready = gpu_lease.readiness(1536, 2048)
    assert ready.state == "unavailable" and "unqualified GPU" in ready.reason
    with (
        pytest.raises(ValueError, match="unqualified GPU"),
        gpu_lease.reserve(directory(tmp_path, "unexpected"), 1536, 2048),
    ):
        pytest.fail("unqualified device obtained a lease")
    assert not (tmp_path / "devices").exists()
    with pytest.raises(ValueError, match="unqualified GPU"):
        monitored.device.validate(local=False)


@pytest.fixture
def captured():
    """A short synthetic capture for offline validation, with no driver access."""
    raw = (HEADER + EVENTS).encode("ascii")
    compressed = gzip.compress(raw)
    item = dict(attempt=ATTEMPT, step=1)
    row = dict(
        USAGE.record(),
        time_ns=130,
        driver_pid=11,
        compute_rss_bytes=4096,
        processes={"11": 8192},
    )
    report = dict(
        format="wedge.gpu/1",
        profile="imod.tilt-gpu",
        attempt=ATTEMPT,
        step=1,
        board=BOARD.record(),
        reservation=profiles.get("imod.tilt-gpu").demand(),
        native_worker=asdict(WORKER),
        live_samples_during_allocation=1,
        driver_device=dict(name="dxg", major=10, minor=123, inode=5432),
        nvml_worker_samples=1,
        nvml_worker_state="observed",
        before=replace(USAGE, time_ns=50).record(),
        free_disk_bytes=4096 * device.MIB,
        capture_start_ns=60,
        capture_end_ns=200,
        timeout_s=120,
        elapsed_s=1.4e-7,
        native_events=[
            dict(**item, event="starting", time_ns=70, guardian=10, device=UUID),
            dict(**item, event="owned", time_ns=90, leader=11),
            dict(
                **item,
                event="verified",
                time_ns=190,
                leader=11,
                reason="",
                exit=0,
                empty=True,
            ),
        ],
        samples=[row],
        board_peak_bytes=row["board_bytes"],
        process_nvml_peak_bytes=8192,
        worker_peak_rss_bytes=4096,
        min_available_host_bytes=row["available_host_bytes"],
        trace_sha256=hashlib.sha256(compressed).hexdigest(),
        cuda=read(HEADER + EVENTS),
    )

    def verify():
        gpu_record.verify(report, io.BytesIO(compressed), 1, ATTEMPT, timeout_s=120)

    verify()
    return report, verify


def test_imod_title_uses_utc_calendar_and_supervised_seconds():
    title = "TILT: Tomographic reconstruction 29-Feb-24 00:00:00"
    moment = 1709164800 * 10**9
    written = tilt_control.check_title(title, (moment + 1, moment + 999999999))
    assert len(written) == 80
    assert written[56:] == b"29-Feb-24  00:00:00     "
    assert tilt_control.check_title(title, (moment - 100, moment)) == written
    for span in ((moment + 10**9, moment + 2 * 10**9), (moment - 10**9, moment - 1)):
        with pytest.raises(ValueError, match="supervised"):
            tilt_control.check_title(title, span)
    for bad in ("29-Feb-23", "30-Feb-24", "29-Zzz-24", "29-FEB-24"):
        with pytest.raises(ValueError):
            tilt_control.check_title(title.replace("29-Feb-24", bad))


def test_capture_requires_native_integer_widths_and_page_counts(captured):
    doc, verify = captured
    doc["samples"][0]["compute_rss_bytes"] = doc["worker_peak_rss_bytes"] = 1
    with pytest.raises(ValueError):
        verify()
    with pytest.raises(ValueError):
        gpu_record.Worker(**(asdict(WORKER) | {"pid": 2**32 + 11}))


def test_live_sample_must_be_inside_positive_allocation(captured):
    doc, _ = captured
    events = HEADER + gapped(132, 137)
    compressed = gzip.compress(events.encode())
    doc.update(trace_sha256=hashlib.sha256(compressed).hexdigest(), cuda=read(events))

    def verify():
        gpu_record.verify(doc, io.BytesIO(compressed), 1, ATTEMPT)

    row = doc["samples"][0]
    for stamp in (100, 131, 137, 159):
        row["time_ns"] = stamp
        verify()
    for stamp in (99, 132, 134, 136, 160):
        row["time_ns"] = stamp
        with pytest.raises(ValueError, match="missing worker"):
            verify()
    doc["samples"] = [dict(row, time_ns=t) for t in (130, 134, 142)]
    doc.update(nvml_worker_samples=3, live_samples_during_allocation=2)
    verify()
    doc["live_samples_during_allocation"] = 3
    with pytest.raises(ValueError, match="missing worker"):
        verify()


@pytest.mark.parametrize(
    "key",
    [
        "driver",
        "elapsed",
        "overrun",
        "timeout",
        "early",
        "late",
        "exit",
        "step",
        "index",
        "unknown",
        "board",
        "allocation",
        "shortfall",
        "capture",
        "profile",
        "totals",
    ],
)
def test_import_refuses_conflicting_gpu_reports(captured, key):
    doc, verify = captured
    row = doc["samples"][0]
    if key == "driver":
        doc["board"]["driver"] = "unknown driver"
    elif key == "elapsed":
        doc["elapsed_s"] = 1.0
    elif key == "overrun":
        doc.update(elapsed_s=121.0, capture_end_ns=121_000_000_060)
    elif key == "timeout":
        doc["timeout_s"] = 240
    elif key in ("early", "late"):
        extra = dict(row, processes={}, time_ns=80 if key == "early" else 195)
        doc["samples"].insert(int(key == "late"), extra)
    elif key == "exit":
        doc["native_events"][-1]["exit"] = False
    elif key == "step":
        doc["native_events"][1]["step"] = True
    elif key == "index":
        doc["board"]["logical_index"] = False
    elif key == "unknown":
        doc["native_events"][0]["extra"] = 1
    elif key == "board":
        row.update(board_bytes=1, free_bytes=BOARD.total_bytes - 1)
        doc["board_peak_bytes"] = 1
    elif key == "allocation":
        row.update(board_bytes=0, free_bytes=BOARD.total_bytes, processes={"11": None})
        doc.update(board_peak_bytes=0, process_nvml_peak_bytes=None)
    elif key == "shortfall":
        row.update(board_bytes=8191, free_bytes=BOARD.total_bytes - 8191, processes={})
        doc.update(
            board_peak_bytes=8191,
            process_nvml_peak_bytes=None,
            nvml_worker_samples=0,
            nvml_worker_state="omitted",
        )
    elif key == "capture":
        doc["capture_end_ns"] = 180
    elif key == "profile":
        doc["reservation"]["gpus"] = True
    elif key == "totals":
        doc["cuda"]["filter_calls"] = True
    with pytest.raises(ValueError):
        verify()


def test_stop_followed_by_natural_exit_still_waits_for_clearance(
    tmp_path, monitored, monkeypatch
):
    work = directory(tmp_path, "race")
    waits = []
    with gpu_lease.reserve(work, 1536, 2048) as owner:
        owner.start()
        process_guard.event(work, 1, "starting", guardian=19, device=UUID)
        process_guard.event(work, 1, "owned", leader=21)
        process_guard.request_stop(work)
        process_guard.event(work, 1, "verified", leader=21, exit=0, empty=True)
        records = process_guard.verify(work)
        assert [r["event"] for r in records] == [
            "starting",
            "owned",
            "stop",
            "verified",
        ]
        now = records[-1]["time_ns"]
        monkeypatch.setattr(gpu_lease.time, "time_ns", lambda: now + 250_000_000)
        monkeypatch.setattr(gpu_lease.time, "sleep", waits.append)
        owner.complete()
    assert waits == [14.75, 0.05, 0.05]


def test_revoked_proc_access_requires_confirmed_exit(monkeypatch):
    def denied(*args):
        raise PermissionError("sample denied")

    def gone(pid):
        raise ProcessLookupError(pid)

    monkeypatch.setattr(cuda_events, "_observe", denied)
    monkeypatch.setattr(cuda_events, "identity", gone)
    assert cuda_events.driver_process(17, None) is None
    monkeypatch.setattr(cuda_events, "identity", lambda _: (object(), 1))
    with pytest.raises(PermissionError, match="sample denied"):
        cuda_events.driver_process(17, None)


@pytest.mark.parametrize(
    "shape,plane,total,regions",
    [
        ((32, 32, 32), 400, 15280, ("edge",)),
        ((74, 68, 22), 736, 57476, ("edge", "fast", "edge")),
        ((96, 64, 36), 912, 68912, ("edge", "fast", "edge")),
        ((160, 82, 2), 1424, 131344, ("fast", "edge")),
        ((2048, 32, 2), 16816, 624592, ("fast", "edge")),
    ],
)
def test_imod_native_layout_at_other_widths(shape, plane, total, regions):
    # Counts and regions from separate IMOD 5.1.12 raw worker observations.
    cfg = tilt_layout.Layout(
        *shape, (-57.5, -41.0, -31.3, -12.0, 0.0, 23.0, 39.5, 60.0)
    )
    assert cfg.plane == plane
    assert cfg.regions() == regions
    assert cfg.load == shape[1]
    assert cfg.floats == total


def test_p1_memory_and_serial_kernel_schedule():
    cfg = tilt_layout.Layout(160, 160, 64, tuple(range(-60, 61, 4)))
    counts = (960, 160, 480, 65536 + 2 * 22072 + 6811504)
    cfg.check_counts(*counts)
    for field in range(len(counts)):
        wrong = list(counts)
        wrong[field] += 1
        with pytest.raises(ValueError, match="projection geometry"):
            cfg.check_counts(*wrong)
    summary = dict(
        uuid=UUID,
        elapsed_s=0.5,
        board_peak_bytes=2 * device.MIB,
        nvml_worker_state="observed",
        kernel_count=960,
        filter_calls=160,
        backprojection_calls=480,
        device_allocation_peak_bytes=counts[-1],
    )
    gpu_record.TiltSummary(**summary)
    for bad in (
        dict(kernel_count=0),
        dict(board_peak_bytes=65536 * device.MIB),
        dict(elapsed_s=float("inf")),
    ):
        with pytest.raises(ValueError):
            gpu_record.TiltSummary(**(summary | bad))
    assert cfg.messages(True) == (
        "Allocated 3 MB for main arrays",
        "Allocated 0 MB for arrays (including 1 input planes) on the GPU",
        "Using GPU for backprojection",
        "---------------------------",
        "Total floats in main arrays 911470",
        "Radial weighting function 5518",
        "Output slice 10240",
        "160 Transposed projections 882880",
    )
    assert cfg.regions() == ("edge", "fast", "edge")
    fft = [
        "_Z15regular_fft_r2cILj176E3EPTIJLj11ELj16EEELj4ELj20EL9padding_t6EL9twiddle_t0EL20loadstore_modifier_t2EL8layout_t0Ejf21HostConfigPlaceholderEv18kernel_arguments_tIT7_E",
        tilt_layout.FILTER,
        "_Z15regular_fft_c2rILj176E3EPTIJLj11ELj16EEELj4ELj20EL9padding_t6EL9twiddle_t0EL20loadstore_modifier_t2EL8layout_t0Ejf21HostConfigPlaceholderEv18kernel_arguments_tIT7_E",
    ]
    bp = [tilt_layout.EDGE, tilt_layout.FAST, tilt_layout.EDGE]
    names = fft * 160 + bp * 160

    def times(symbols):
        return [(10 + 2 * i, 12 + 2 * i, symbol) for i, symbol in enumerate(symbols)]

    memory = [
        (1, 1, 65536),
        (2, 1, 22072),
        (3, 1, 22072),
        (4, 1, 6811504),
        (1940, 2, 65536),
        (1941, 2, 22072),
        (1942, 2, 22072),
        (1943, 2, 6811504),
    ]
    cfg.check_trace(memory, times(names)[::-1])
    for altered in (
        [(t, op, 1) for t, op, n in memory],
        [(t, op, n - 4) for t, op, n in memory],
        sorted(memory + [(5, 2, 22072), (15, 1, 22072)]),
        memory[:4] + [(1940, 2, 22072), (1941, 2, 65536)] + memory[6:],
        [(t, op, 131072 if n == 65536 else n) for t, op, n in memory],
        memory[:-1],
    ):
        with pytest.raises(ValueError, match="allocations"):
            cfg.check_trace(altered, times(names))
    for revised in (
        fft * 160 + [tilt_layout.FAST] * 160,
        (fft + bp) * 160,
        bp * 160 + fft * 160,
        fft * 160 + [tilt_layout.FAST, tilt_layout.EDGE, tilt_layout.EDGE] * 160,
        [s.replace("Lj176E", "Lj128E") for s in names],
        [s.replace("jf21", "jd21") for s in names],
        [s.replace("Lj11E", "Lj10E") for s in names],
        [s.split("3EPTI")[0] for s in names],
        [s + "extra" if "regular_fft" in s else s for s in names],
        [s.replace("r2c", "c2r") for s in names],
        names[1:],
    ):
        with pytest.raises(ValueError):
            cfg.check_trace(memory, times(revised))
    overlapping = times(names)
    overlapping[4] = (*overlapping[3][:2], overlapping[4][2])
    with pytest.raises(ValueError, match="concurrent"):
        cfg.check_trace(memory, overlapping)


def test_imod_packed_fft_order_and_factorization():
    cfg = tilt_layout.Layout(512, 48, 32, (-45.0, 0.0, 45.0))
    stages = [
        "_Z18regular_fft_factorILj2E3EPTIJLj2EEELj256ELj0EL9padding_t6EL9twiddle_t0EL20loadstore_modifier_t2EL8layout_t1Ejf21HostConfigPlaceholderEv18kernel_arguments_tIT7_E",
        "_Z18regular_fft_factorILj11E3EPTIJLj11EEELj64ELj0EL9padding_t14EL9twiddle_t0EL20loadstore_modifier_t2EL8layout_t1Ejf21HostConfigPlaceholderEv18kernel_arguments_tIT7_E",
        "_Z16prime_fft_factorILj13E3EPTIJLj2EEELj32ELj0ELj1EL9padding_t14EL9twiddle_t0EL20loadstore_modifier_t2EL8layout_t1EjfEv18kernel_arguments_tIT8_E",
    ]
    plan = [
        "_Z14kernel_wrapperIjXadL_Z19packR2C_kernel_implIjfEvR14RealComplex_stIT_ES2_EEEvS3_",
        *stages,
        "_Z18postprocess_kernelIfjL20loadstore_modifier_t2EEv19real_complex_args_tIT0_E",
        tilt_layout.FILTER,
        "_Z17preprocess_kernelIfjL20loadstore_modifier_t2EEv19real_complex_args_tIT0_E",
        *stages,
        "_Z14kernel_wrapperIjXadL_Z21repackC2C_kernel_implIjfEvR14RealComplex_stIT_ES2_EEEvS3_",
    ]
    names = plan * 48 + [tilt_layout.FAST, tilt_layout.EDGE] * 48
    memory = [
        (1, 1, 65536),
        (2, 1, 6888),
        (3, 1, 6888),
        (4, 1, 6811504),
        (5, 1, 6888),
        (6, 1, 6888),
        (1500, 2, 65536),
        (1501, 2, 6888),
        (1502, 2, 6888),
        (1503, 2, 6888),
        (1504, 2, 6888),
        (1505, 2, 6811504),
    ]
    kernels = [(10 + 2 * i, 11 + 2 * i, s) for i, s in enumerate(names)]
    cfg.check_trace(memory, kernels)
    changed = [(a, b, s.replace("Lj13E", "Lj7E")) for a, b, s in kernels]
    with pytest.raises(ValueError, match="transform sizes"):
        cfg.check_trace(memory, changed)
    for old, new in (("Ijf", "Ijd"), ("Ifj", "Idj"), ("Ejf", "Ejd"), ("IT8_E", "")):
        with pytest.raises(ValueError):
            cfg.check_trace(
                memory, [(a, b, s.replace(old, new)) for a, b, s in kernels]
            )


@pytest.mark.parametrize("position", [1, 2, 3])
def test_stop_during_clearance_discards_early_samples(
    tmp_path, monitored, monkeypatch, position
):
    import json

    work = directory(tmp_path, "during")
    with gpu_lease.reserve(work, 1536, 2048) as owner:
        owner.start()
        process_guard.event(work, 1, "starting", guardian=19, device=UUID)
        process_guard.event(work, 1, "owned", leader=21)
        process_guard.event(work, 1, "verified", leader=21, exit=0, empty=True)
        end = process_guard.verify(work)[-1]["time_ns"]
        now = end + 80_000_000
        count = 0

        def wait(seconds):
            nonlocal now
            now += round(seconds * 1e9)

        def sample():
            nonlocal count
            count += 1
            if count == position:
                process_guard.request_stop(work)
            return replace(USAGE, time_ns=now)

        monkeypatch.setattr(gpu_lease.time, "time_ns", lambda: now)
        monkeypatch.setattr(gpu_lease.time, "sleep", wait)
        monkeypatch.setattr(owner.monitor, "sample", sample)
        owner.complete()
        drain = json.loads((process_guard.controls(work) / "gpu-drain").read_bytes())
        assert drain["events"] == process_guard.verify(work)
        assert drain["events"][-1]["event"] == "stop"
        assert count == 6 and len(drain["clear"]) == 3
        assert drain["clear"][0]["time_ns"] - end >= 15_000_000_000
        gpu_lease.verify(work, UUID)


def test_cancel_after_gpu_clearance_keeps_final_event_record(tmp_path, monitored):
    import json

    work = directory(tmp_path, "after")
    with gpu_lease.reserve(work, 1536, 2048) as owner:
        owner.start()
        process_guard.event(work, 1, "starting", guardian=19, device=UUID)
        process_guard.event(work, 1, "owned", leader=21)
        process_guard.event(work, 1, "verified", leader=21, exit=0, empty=True)
        owner.complete()
        process_guard.request_stop(work)
        drain = json.loads((process_guard.controls(work) / "gpu-drain").read_bytes())
        assert drain["events"] == process_guard.verify(work)
        assert drain["events"][-1]["event"] == "verified"
        gpu_lease.verify(work, UUID)
