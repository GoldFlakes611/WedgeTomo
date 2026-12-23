"""Opt-in physical GPU controls. Never select a device implicitly in a CPU test run."""

import gzip
import hashlib
import json
import os
import re
import runpy
import time
from dataclasses import replace
from pathlib import Path

import mrcfile
import numpy as np
import pytest

from wedgetomo import (
    cuda_events,
    device,
    gpu_lease,
    gpu_record,
    gpu_run,
    intake,
    metadata,
    process_guard,
    requests,
    runner,
    services,
    storage,
    tilt_control,
    tilt_statistics,
    transfer,
)
from wedgetomo.execution import Execution

pytestmark = pytest.mark.skipif(
    os.environ.get("WEDGE_GPU_INTEGRATION") != "1",
    reason="requires the qualified local GPU, CUPTI and CPU calibration project",
)
ROOT = Path(__file__).resolve().parents[1]
PROFILE = "imod.tilt-gpu"


@pytest.fixture(autouse=True)
def headroom():
    wait_for_board()


def wait_for_board():
    # Do not start a calibration under pressure from CPU builds or prior work.
    deadline = time.monotonic() + 150
    while True:
        ready = gpu_lease.readiness(1536, 2048)
        if ready.state != "busy" or time.monotonic() >= deadline:
            break
        time.sleep(1)
    assert ready.state == "available", ready.reason


def source(project, path, kind):
    proof = Path(os.environ["WEDGE_GPU_PROOF"])
    app = runpy.run_path(str(ROOT / "scripts/stage4/intake_demo.py"))
    doc = app["projection_document"](path, proof, kind)
    file = app["save"](app["folder"](path, kind), kind, doc)
    result = intake.ingest(
        project, file, expected=intake.preview(project, file)["receipt"]
    )
    assert result["state"] == "succeeded", result
    return result["revision"]


def request(rid, key=PROFILE):
    return requests.Request(
        format="wedge.science-request/1",
        profile=key,
        inputs=[requests.Target(series="calibration", pins={"alignment": rid})],
        parameters={"thickness_px": 64},
        timeout_s=120,
    )


def admitted(project, q):
    p = services.preview(project, q)
    assert p.eligible == ["calibration"], (
        p.status,
        p.runtime.installation,
        p.runtime.device_detail,
    )
    return p


def run(project, q):
    return services.execute(project, q, expected=admitted(project, q).receipt)


def published(project, result):
    t = result.tasks[0]
    assert result.state == "succeeded" and result.publication, t.detail
    with storage.transaction(project, reading=True) as db:
        data = metadata.load(db, t.revision)
        file = metadata.location(
            project,
            db,
            storage.one(db, "SELECT * FROM publications WHERE revision=?", t.revision),
        )
    m = data.members["calibration"]
    return {a.role: project / a.path for a in m.assets}, file


@pytest.mark.parametrize("kind", ["resampled", "fitted"])
def test_same_selection_native_gpu_and_cpu_control(project, tmp_path, kind):
    rid = source(project, tmp_path, kind)
    cpu, _ = published(project, run(project, request(rid, "imod.tilt")))
    result = run(project, request(rid))
    paths, file = published(project, result)
    assert cpu["tilt-input.mrc"].read_bytes() == paths["tilt-input.mrc"].read_bytes()
    assert cpu["angles.tlt"].read_bytes() == paths["angles.tlt"].read_bytes()
    with (
        mrcfile.open(cpu["reconstruction.mrc"]) as c,
        mrcfile.open(paths["reconstruction.mrc"]) as x,
    ):
        assert x.data.shape == c.data.shape == (64, 160, 160)
        diff = (x.data.astype("<f8") - c.data) / abs(c.data).max()
        assert np.abs(diff).max() <= 0.001 and np.sqrt(np.mean(diff**2)) <= 0.0002
        truth = json.loads(
            (Path(os.environ["WEDGE_GPU_PROOF"]) / "input" / "bundle.json").read_bytes()
        )
        for u, v, w in truth["landmarks_A"]:
            i, j, k = (
                (np.array((u, v, w)) / 10 + np.array((79.5, 79.5, 31.5)))
                .round()
                .astype(int)
            )
            box = x.data[k - 2 : k + 3, j - 2 : j + 3, i - 2 : i + 3]
            assert np.unravel_index(box.argmin(), box.shape) == (2, 2, 2)
    report = json.loads(paths["gpu.json"].read_bytes())
    assert report["attempt"] == result.tasks[0].attempt
    worker = report["native_worker"]["pid"]
    assert report["live_samples_during_allocation"] > 0
    assert any(s["driver_pid"] == worker for s in report["samples"])
    assert report["driver_device"]["name"] == "dxg"
    rows = sum(str(worker) in s["processes"] for s in report["samples"])
    assert report["nvml_worker_samples"] == rows
    assert report["nvml_worker_state"] == ("observed" if rows else "omitted")
    assert report["board"]["logical_index"] == 0
    assert report["worker_peak_rss_bytes"] > 0
    assert report["before"]["free_bytes"] > 0 and report["min_available_host_bytes"] > 0
    raw = gzip.decompress(paths["kernels.cuda.gz"].read_bytes())
    assert int(raw.splitlines()[0].split()[3]) == worker
    assert raw.endswith(b"end\n") and b"error " not in raw
    assert raw.count(b"kernel ") == report["cuda"]["kernel_count"]
    assert raw.count(b"bpNoXt") == report["cuda"]["backprojection_calls"] >= 160
    assert raw.count(b"filterFFT") == 160
    assert hashlib.sha256(raw).hexdigest() == report["cuda"]["raw_sha256"]
    assert report["cuda"]["device_allocation_peak_bytes"] > 0
    assert storage.digest(paths["kernels.cuda.gz"]) == report["trace_sha256"]
    log = paths["tilt.log"].read_text()
    with paths["reconstruction.mrc"].open("rb") as xyz:
        observed = tilt_statistics.from_canonical(xyz, (160, 160, 64))
    with mrcfile.open(paths["tilt-input.mrc"]) as selected:
        source_stats = tuple(
            float(selected.header[k]) for k in ("dmin", "dmax", "dmean")
        )
    with mrcfile.open(paths["tilt-raw.mrc"]) as raw:
        assert observed == tuple(
            float(raw.header[k]) for k in ("dmin", "dmax", "dmean")
        )
    recovered = dict(
        gpu=True,
        angles=tuple(map(float, range(-60, 61, 4))),
        pitch=10,
        recovered=(source_stats, observed),
        extrema=observed[:2],
    )
    tilt_control.check_log(log, 160, 160, 64, **recovered)
    for change in (
        log.replace(f"{observed[0]:.5g}", "-9876.5"),
        log.replace(f"{source_stats[0]:.5g}", "-8765.4"),
        re.sub(r"use SCALE to add [^,]+,", "use SCALE to add 500000.000,", log),
    ):
        assert change != log
        with pytest.raises(ValueError):
            tilt_control.check_log(change, 160, 160, 64, **recovered)
    for old, new in (
        (
            "Using GPU",
            "MESSAGE: Use of the GPU was requested but a GPU will not be used\nUsing GPU",
        ),
        ("Using GPU", "No GPU is available\nUsing GPU"),
        ("Reconstruction of", "Switching to CPU\nReconstruction of"),
        ("-60.00", "+60.00"),
        ("Projection angles:", "Projection angles:\n-62.00"),
        ("160    160     31", "160    160     32"),
        ("160     64    160", "160     62    160"),
        ("Pixel size:        10", "Pixel size:        20"),
    ):
        assert old in log
        with pytest.raises(ValueError):
            tilt_control.check_log(
                log.replace(old, new),
                160,
                160,
                64,
                **recovered,
            )
    from copy import deepcopy

    for key in ("worker", "assignment", "total", "kernel", "time", "usage", "nvml"):
        changed = deepcopy(report)
        if key == "worker":
            changed["native_worker"]["start_ticks"] = 0
        if key == "assignment":
            changed["board"]["uuid"] = "GPU-00000000-aaaa-bbbb-cccc-000000000000"
        if key == "total":
            changed["board_peak_bytes"] += 1
        if key == "kernel":
            changed["cuda"]["kernel_count"] += 1
        if key == "time":
            changed["native_events"][2]["time_ns"] = 1
        if key == "usage":
            changed["live_samples_during_allocation"] += 1
        if key == "nvml":
            changed["nvml_worker_samples"] += 1
        with paths["kernels.cuda.gz"].open("rb") as stream, pytest.raises(ValueError):
            gpu_record.verify(changed, stream, 160, result.tasks[0].attempt)
    receiver = tmp_path / "import"
    storage.initialize(receiver, "GPU import")
    assert (
        transfer.ingest(receiver, file, assets=project, expected=storage.digest(file))[
            "state"
        ]
        == "succeeded"
    )


def test_device_admission_and_hidden_cpu(project, tmp_path, monkeypatch):
    rid = source(project, tmp_path, "resampled")
    q = request(rid)
    good = admitted(project, q)
    assert good.runtime.assignment and good.runtime.assignment["logical_index"] == 0
    # All cases in this block must refuse before attempting a native command.
    for issue in ("hidden", "wrong", "telemetry", "pressure", "vram", "profiler"):
        with monkeypatch.context() as patch:
            patch.setattr(
                Execution, "run", lambda *a, **kw: pytest.fail("unapproved launch")
            )
            if issue in ("hidden", "wrong"):
                patch.setenv(
                    "CUDA_VISIBLE_DEVICES",
                    "" if issue == "hidden" else "GPU-" + "0" * 36,
                )
            elif issue == "profiler":
                patch.setenv("WEDGE_GPU_PROFILER", str(tmp_path / "missing.so"))
            else:
                original = device.Monitor.sample

                def sample(nv, case=issue, original=original):
                    if case == "telemetry":
                        raise OSError("injected NVML outage")
                    actual = original(nv)
                    return (
                        replace(actual, free_bytes=1)
                        if case == "vram"
                        else replace(actual, memory_full_avg10=25.0)
                    )

                patch.setattr(device.Monitor, "sample", sample)
            p = services.preview(project, q)
            assert not p.eligible and p.runtime.device in ("busy", "unavailable")
            with pytest.raises(requests.Refused):
                services.execute(project, q, expected=good.receipt)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(
        device.Monitor, "__enter__", lambda *a: pytest.fail("CPU opened NVML")
    )
    published(project, run(project, request(rid, "imod.tilt")))


@pytest.mark.parametrize(
    "issue",
    [
        "cpu",
        "bad-input",
        "fallback-log",
        "gpu-denied",
        "gpu-allocation",
        "cpu-allocation",
        "no-device",
        "trace",
        "kernel-device",
        "memory",
        "loss",
    ],
)
def test_gpu_failures_leave_no_revision(project, tmp_path, monkeypatch, issue):
    rid = source(project, tmp_path, "resampled")
    q = request(rid)
    original_run = Execution.run
    original_sample = gpu_run.Capture.sample
    original_finish = gpu_run.Capture.finish
    observed = []

    def alter(ctx, stdin):
        if issue in ("cpu", "bad-input"):
            text = stdin.read_text().split("UseGPU")[0]
            if issue == "bad-input":
                text += "InvalidTiltOption 99\n"
            stdin.write_text(text)
            ctx.receipts[stdin.name] = ctx.seal(stdin.name)
        text = original_run(ctx, stdin)
        if issue == "fallback-log":
            text += "\nUsing CPU after failure\n"
        if issue in ("gpu-allocation", "cpu-allocation"):
            kind = "arrays" if issue == "gpu-allocation" else "main arrays"
            text, count = re.subn(
                rf"Allocated +\d+ MB for {kind}", f"Allocated 16384 MB for {kind}", text
            )
            assert count == 1
        if issue in ("gpu-denied", "no-device"):
            message = (
                "MESSAGE: Use of the GPU was requested but a GPU will not be used"
                if issue == "gpu-denied"
                else "No GPU is available"
            )
            assert "Using GPU for backprojection" in text
            text = text.replace(
                "Using GPU for backprojection",
                message + "\nUsing GPU for backprojection",
            )
        return text

    def late(capture, guardian, leader):
        if issue == "trace":
            trace = capture.folder / f"{leader}.cuda"
            trace.rename(trace.with_suffix(".withdrawn"))
        return original_finish(capture, guardian, leader)

    def interrupt(capture):
        original_sample(capture)
        if issue in ("loss", "memory") and capture.workers:
            # Intervene after profiled allocations (not during driver startup).
            # This exercises active CUDA failure, including a fresh board drain.
            if not any(
                b"\nmemory 0 " in path.read_bytes()
                for path in capture.folder.glob("*.cuda")
            ):
                return
            observed.extend(capture.workers)
            if issue == "loss":
                raise OSError("injected loss of GPU observations")
            with monkeypatch.context() as patch:
                normal = capture.lease.monitor.sample()
                patch.setattr(
                    capture.lease.monitor,
                    "sample",
                    lambda: replace(normal, free_bytes=1),
                )
                original_sample(capture)

    if issue == "kernel-device":
        monkeypatch.setattr(cuda_events, "driver_process", lambda *_: None)
    monkeypatch.setattr(Execution, "run", alter)
    monkeypatch.setattr(gpu_run.Capture, "finish", late)
    monkeypatch.setattr(gpu_run.Capture, "sample", interrupt)
    result = run(project, q)
    t = result.tasks[0]
    assert t.state == "failed" and not t.revision and not result.publication, t
    if issue in ("memory", "loss"):
        assert observed, t.detail
    assert {
        "memory": "memory pressure",
        "loss": "injected loss",
        "trace": "CUDA worker count",
        "cpu": "GPU process observations",
        "kernel-device": "GPU process observations",
        "bad-input": "exited",
        "fallback-log": "unexpected IMOD message after reconstruction",
        "gpu-denied": "unexpected IMOD mode",
        "gpu-allocation": "unexpected IMOD mode",
        "cpu-allocation": "unexpected IMOD mode",
        "no-device": "unexpected IMOD mode",
    }[issue] in t.detail, t.detail
    work = runner.directory(project, t.attempt)
    records = process_guard.verify(work)
    (end,) = (row for row in records if row["event"] == "verified")
    assert end["empty"]
    assert (process_guard.controls(work) / "gpu-clean").is_file()
    drain = json.loads((process_guard.controls(work) / "gpu-drain").read_bytes())
    assert drain["events"] == records
    if issue in ("memory", "loss"):
        assert drain["clear"][0]["time_ns"] - end["time_ns"] >= 15_000_000_000
    wait_for_board()


def test_observation_loss_at_cleanup_requires_owner_reconciliation(
    project, tmp_path, monkeypatch
):
    rid = source(project, tmp_path, "resampled")
    q = request(rid)
    plan = admitted(project, q)
    saved = services.execute(project, q, expected=plan.receipt, save=True)
    real = gpu_lease.Lease.complete

    def offline(lease):
        def down():
            raise OSError("test driver offline")

        with monkeypatch.context() as patch:
            patch.setattr(lease.monitor, "sample", down)
            real(lease)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(gpu_lease.Lease, "complete", offline)
            with pytest.raises(ValueError, match="GPU cleanup unconfirmed"):
                services.resume(project, saved.batch)
        t = services.status(project, saved.batch).tasks[0]
        assert t.state == "running" and not t.revision
        state = gpu_lease.readiness(1536, 2048)
        assert state.state == "busy" and "reconciliation" in state.reason
    finally:
        runner.reconcile(project, saved.tasks[0].job)
    assert services.status(project, saved.batch).tasks[0].state == "interrupted"
    again = services.retry(project, saved.batch, ["calibration"])
    assert again.state == "succeeded" and again.tasks[0].number == 2, again.tasks


def test_successful_nvml_query_omitting_pid_still_requires_physical_proof(
    project, tmp_path, monkeypatch
):
    rid = source(project, tmp_path, "resampled")
    real = device.Monitor.sample

    def omit(nv):
        return replace(real(nv), processes={})

    monkeypatch.setattr(device.Monitor, "sample", omit)
    paths, _ = published(project, run(project, request(rid)))
    report = json.loads(paths["gpu.json"].read_bytes())
    assert (
        report["nvml_worker_state"] == "omitted" and report["nvml_worker_samples"] == 0
    )
    assert report["live_samples_during_allocation"] > 0
    assert report["cuda"]["backprojection_calls"] >= 160
    assert report["process_nvml_peak_bytes"] is None
    assert all(not v["processes"] for v in report["samples"])
