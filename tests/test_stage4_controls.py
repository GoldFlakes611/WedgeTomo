"""Physical controls that keep job receipts and native evidence read-only."""

import gzip
import json
import os
import struct
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import test_gpu_integration as gpu
import test_tilt_job as tilt
from entry_fixtures import PITCH, mrc, sha

from wedgetomo import requests, services, storage, tilt_control, transfer
from wedgetomo.fields import Detector

physical = pytest.mark.skipif(
    os.getenv("WEDGE_GPU_INTEGRATION") != "1",
    reason="requires the qualified local GPU, CUPTI and CPU calibration project",
)


@tilt.native
def test_signed_outer_bead_and_native_grid(project, tmp_path):
    """A real CPU run and separate mathematical fixtures for common grid mistakes."""
    width, height, depth = 512, tilt.H, tilt.D
    angles = (-40.0, -20.0, 0.0, 20.0, 40.0)
    source = tmp_path / "in"
    center = (width - 1) / 2
    dx, y, dz = -218, 13, 9

    def outer_bead(item):
        theta = np.deg2rad(angles)[:, None, None]
        u = center + dx * np.cos(theta) + dz * np.sin(theta)
        row, col = np.ogrid[:height, :width]
        pixels = (2 + 8 * np.exp(-((col - u) ** 2 + (row - y) ** 2) / 8)).astype("<f4")
        item["file"] = mrc(source / "bead.mrc", pixels)
        item["xy"] = [width, height]
        item["views"] = item["views"][: len(angles)]
        item["planes"] = item["planes"][: len(angles)]
        for view, plane, angle, image in zip(
            item["views"], item["planes"], angles, pixels, strict=True
        ):
            view.update(tilt_deg=angle, exclusion=None)
            plane["sha256"] = sha(image.tobytes())

    rid = tilt.start(project, source, "resampled", outer_bead)
    _, member, _ = tilt.run(project, rid)
    files = {a.role: project / a.path for a in member.assets}
    with mrcfile.open(files[member.volume.asset]) as volume:
        z0, y0, x0 = np.unravel_index(volume.data.argmax(), volume.data.shape)
        assert abs(z0 - (depth - 1) / 2 - dz) <= 0.5
        assert y0 == y and abs(x0 - center - dx) <= 0.5
    frame = Detector(name="outer", xy=(width, height), angpix=PITCH)
    raw, stack = files["tilt-raw.mrc"], files["tilt-input.mrc"]
    report = tilt_control.sample(stack, raw, frame, depth, angles)
    assert report["samples"] == width * height * depth

    # Exercise the reader directly on detached copies. No job or receipt edits.
    with raw.open("rb") as stream:
        header = stream.read(1024)
    size = raw.stat().st_size
    tilt_control.layout(header, size, frame, depth)
    for offset, fmt, value in (
        (12, "i", 6),  # unsigned integer instead of float density
        (40, "f", 2 * width * PITCH),
        (68, "i", 3),
        (156, "I", 45),
        (176, "f", -15),
        (196, "f", 3),
        (220, "i", 0),
        (304, "i", 1),
    ):
        fixture = bytearray(header)
        struct.pack_into("<" + fmt, fixture, offset, value)
        with pytest.raises(ValueError, match="layout|pitch or origin"):
            tilt_control.layout(bytes(fixture), size, frame, depth)
    reflected = tmp_path / "reversed-depth.mrc"
    with mrcfile.open(raw) as original, reflected.open("xb") as dest:
        dest.write(header)
        # IMOD native storage has the negative depth along the middle axis.
        dest.write(original.data[:, ::-1, :].tobytes())
    with pytest.raises(ValueError, match="backprojection disagrees"):
        tilt_control.sample(stack, reflected, frame, depth, angles)
    with pytest.raises(ValueError, match="incomplete reconstruction"):
        tilt_control.check_log("", width, height, depth, angles=angles, pitch=PITCH)


@physical
@pytest.mark.parametrize("kind", ["fitted", "resampled"])
def test_observed_p1_pair_and_offline_import(project, tmp_path, kind, monkeypatch):
    """Compare a single immutable selection at 10 Å in both supported entry modes."""
    gpu.wait_for_board()
    rid = gpu.source(project, tmp_path, kind)
    cpu, _ = gpu.published(project, gpu.run(project, gpu.request(rid, "imod.tilt")))
    result = gpu.run(project, gpu.request(rid))
    files, publication = gpu.published(project, result)
    for name in ("tilt-input.mrc", "angles.tlt"):
        assert storage.digest(cpu[name]) == storage.digest(files[name])
    np.testing.assert_array_equal(
        np.loadtxt(files["angles.tlt"]), np.arange(-60, 61, 4)
    )
    proof = Path(os.environ["WEDGE_GPU_PROOF"])
    points = json.loads((proof / "input" / "bundle.json").read_bytes())["landmarks_A"]
    assert len(points) == 12
    with (
        mrcfile.open(cpu["reconstruction.mrc"]) as reference,
        mrcfile.open(files["reconstruction.mrc"]) as observed,
    ):
        assert observed.data.shape == reference.data.shape == (64, 160, 160)
        assert observed.voxel_size.tolist() == (10.0, 10.0, 10.0)
        residual = (observed.data.astype(float) - reference.data) / abs(
            reference.data
        ).max()
        peak = float(abs(residual).max())
        rms = float(np.sqrt(np.mean(residual**2)))
        assert peak <= 0.001 and rms <= 0.0002
        for point in points:
            center = (np.array(observed.data.shape[::-1]) - 1) / 2
            x, y, z = np.rint(center + np.array(point) / 10).astype(int)
            roi = observed.data[z - 2 : z + 3, y - 2 : y + 3, x - 2 : x + 3]
            assert np.unravel_index(roi.argmin(), roi.shape) == (2, 2, 2)

    report = json.loads(files["gpu.json"].read_bytes())
    pid = report["native_worker"]["pid"]
    assert result.tasks[0].attempt == report["attempt"]
    assert report["board"]["logical_index"] == 0
    assert report["live_samples_during_allocation"] > 0
    assert any(s["driver_pid"] == pid for s in report["samples"])
    assert report["cuda"]["device_allocation_peak_bytes"] > 0
    trace = gzip.decompress(files["kernels.cuda.gz"].read_bytes())
    assert int(trace.splitlines()[0].split()[3]) == pid
    assert trace.endswith(b"end\n") and b"error " not in trace
    assert trace.count(b"filterFFT") == 160
    assert trace.count(b"bpNoXt") == report["cuda"]["backprojection_calls"] >= 160
    assert trace.count(b"kernel ") == report["cuda"]["kernel_count"]
    print(kind, "peak", peak, "RMS", rms, "PID", pid, "CUDA", report["cuda"])
    receiver = tmp_path / "receiver"
    storage.initialize(receiver, "P1 offline inspection")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for key in ("WEDGE_TILT_LAUNCHER", "WEDGE_TILT_WORKER", "WEDGE_GPU_PROFILER"):
        monkeypatch.delenv(key, raising=False)
    copy = transfer.ingest(
        receiver, publication, assets=project, expected=storage.digest(publication)
    )
    assert copy["state"] == "succeeded"


@physical
def test_visibility_and_absent_profiler_refuse_stale_preview(
    project, tmp_path, monkeypatch
):
    gpu.wait_for_board()
    rid = gpu.source(project, tmp_path, "resampled")
    request = gpu.request(rid)
    preview = gpu.admitted(project, request)
    for key, value in (
        ("CUDA_VISIBLE_DEVICES", ""),
        ("CUDA_VISIBLE_DEVICES", "1"),
        ("WEDGE_GPU_PROFILER", str(tmp_path / "missing.so")),
    ):
        with monkeypatch.context() as env:
            env.setenv(key, value)
            blocked = services.preview(project, request)
            assert not blocked.eligible
            with pytest.raises(requests.Refused):
                services.execute(project, request, expected=preview.receipt)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    gpu.published(project, gpu.run(project, gpu.request(rid, "imod.tilt")))
