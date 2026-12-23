"""Offline controls for the scoped Warp movie and single-image CTF profiles."""

import json
import math
import runpy
import struct
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mrcfile
import numpy as np
import pytest

from wedgetomo import (
    gpu_run,
    intake,
    metadata,
    pixelio,
    profiles,
    requests,
    services,
    storage,
    warp_contract,
    warp_driver,
    warp_job,
    warp_products,
    warp_queue,
)
from wedgetomo import warp_native as native
from wedgetomo import warp_plan as plan
from wedgetomo import warp_replay as replay

ROOT = Path(__file__).resolve().parents[1]


def grid(doc, key, *values):
    item = ET.SubElement(
        doc,
        "Grid" + key,
        Width="1",
        Height="1",
        Depth=str(len(values)),
        MarginX="0",
        MarginY="0",
        MarginZ="0",
    )
    for i, value in enumerate(values):
        ET.SubElement(item, "Node", X="0", Y="0", Z=str(i), Value=str(value))
    return item


def focus_doc(difference=-0.5, angle=-59, phase=0.15):
    doc = ET.Element("Movie", CTFResolutionEstimate="6.3", MeanFrameMovement="0")
    group = ET.SubElement(doc, "CTF")
    for name, value in dict(
        Defocus=2.1,
        DefocusDelta=difference,
        DefocusAngle=angle,
        PhaseShift=phase,
        PixelSize=2,
        Voltage=300,
        Cs=2.7,
        Cc=2.7,
        Amplitude=0.07,
        PixelSizeDeltaPercent=0,
        PixelSizeAngle=0,
        Distortion="1, 0, 0, 1",
        Scale=1,
        BeamTilt="0,0",
        BeamTilt2="1,0,1",
        ZernikeCoeffsOdd="",
        ZernikeCoeffsEven="",
        Bfactor=0,
        BfactorDelta=0,
        BfactorAngle=0,
        Thickness=0,
    ).items():
        ET.SubElement(group, "Param", Name=name, Value=str(value))
    for key, value in dict(
        CTF=2.1, CTFPhase=phase, CTFDoming=0, CTFDefocusDelta=0, CTFDefocusAngle=0
    ).items():
        grid(doc, key, value)
    ET.SubElement(doc, "PS1D").text = ";".join(f"{i / 512}|{i**2}" for i in range(256))
    return doc


@pytest.mark.parametrize("difference,angle", [(0.5, 31), (-0.5, -59), (0.5, 211)])
def test_positive_underfocus_and_axial_equivalence(difference, angle):
    doc = focus_doc(difference, angle)
    task = plan.Run("ctf", (1024, 1024), 2.0, (), phase=True)
    fit, resolution = native.optics(doc, task)
    assert resolution == 6.3
    assert [fit.u_A, fit.v_A, fit.azimuth_deg, fit.phase_rad] == pytest.approx(
        [23500, 18500, 31, 0.15 * math.pi]
    )
    assert fit.gradient_A_per_A is None
    assert fit.evidence == "warp-ctf.zip"
    item = dict(
        Motion=None,
        Resolution=6.3,
        Defocus=2.1,
        Phase=0.15,
        AstigX=0.2347,
        AstigY=0.4415,
        Junk=None,
        Particles=None,
    )
    native.summary(doc, item, True)
    for field, bad in (
        ("Defocus", 21000),
        ("Phase", 0.15 * math.pi),
        ("AstigX", -0.2347),
        ("AstigY", -0.4415),
        ("Motion", 0),
    ):
        with pytest.raises(ValueError):
            native.summary(doc, {**item, field: bad}, True)


@pytest.mark.parametrize(
    "node,attr,value",
    [
        ("GridCTF/Node", "Value", "2.2"),
        ("GridCTFPhase/Node", "Value", "0"),
        ("GridCTF", "MarginY", "1"),
        ("GridCTFDoming/Node", "Value", "1"),
        ("GridCTFDefocusAngle/Node", "Value", "45"),
        ("CTF/Param[@Name='PixelSize']", "Value", "4"),
        ("CTF/Param[@Name='DefocusDelta']", "Value", "4.2"),
        ("CTF/Param[@Name='Voltage']", "Value", "200"),
        ("CTF/Param[@Name='Amplitude']", "Value", "0.1"),
        ("CTF/Param[@Name='PhaseShift']", "Value", "nan"),
        ("CTF/Param[@Name='BeamTilt']", "Value", "2,1"),
    ],
)
def test_unrepresentable_fit(node, attr, value):
    doc = focus_doc()
    doc.find(node).set(attr, value)
    with pytest.raises(ValueError):
        native.optics(doc, plan.Run("ctf", (1024, 1024), 2.0, (), phase=True))


def test_reject_unrequested_phase_and_empty_spectrum():
    task = plan.Run("ctf", (1024, 1024), 2.0, ())
    with pytest.raises(ValueError):
        native.optics(focus_doc(), task)
    doc = focus_doc(phase=0)
    doc.find("PS1D").text = ";".join(f"{i / 512}|1" for i in range(256))
    with pytest.raises(ValueError, match="spectrum"):
        native.optics(doc, task)


@pytest.mark.parametrize("bad", ["<!", "<Foo/>", "<Movie>", "<!DOCTYPE Movie><Movie/>"])
def test_only_native_movie_xml(bad):
    with pytest.raises(ValueError):
        native.xml(bad.encode(), "Movie")


@pytest.mark.parametrize("bad", [True, None, "", "1_000", "NaN", "inf", "-1e500"])
def test_only_finite_fields(bad):
    with pytest.raises(ValueError):
        native.number(bad)


def test_distinguish_text_options_and_json_types():
    native.expect({"Enabled": "False", "Window": "512"}, Enabled=False, Window=512)
    native.fields({"Enabled": False, "Window": 512}, Enabled=False, Window=512)
    for value in (0, "False", None):
        with pytest.raises(ValueError):
            native.fields({"Enabled": value}, Enabled=False)
    with pytest.raises(ValueError):
        native.fields({"Grid": {"X": True}}, Grid={"X": 1})
    with pytest.raises(ValueError):
        native.fields({"Window": "512"}, Window=512)
    duplicate = b'<Movie><Options><Param Name="a" Value="b" /><Param Name="a" Value="b" /></Options></Movie>'
    with pytest.raises(ValueError, match="duplicate"):
        native.options(native.xml(duplicate, "Movie"), "Options")


def test_natural_spline_and_motion_summary():
    # The cubic through [0, 4, 0] with zero end curvatures is 6t-2t³ on
    # [0,1], reflected on [1,2]. Use different slopes and local XY offsets.
    doc = ET.Element("Movie", MeanFrameMovement=str(math.hypot(2.75, 2)))
    grid(doc, "MovementX", 0, 4, 0)
    grid(doc, "MovementY", 4, 0, -4)
    grid(doc, "LocalMovementX", 0.5)
    grid(doc, "LocalMovementY", -0.25)
    values = {"x": [0.5, 3.25, 4.5, 3.25, 0.5], "y": [3.75, 1.75, -0.25, -2.25, -4.25]}
    raw = json.dumps({"0_0": values}).encode()
    result = native.movement(doc, raw, 5)
    assert result.path.knots_tyx == (5, 1, 1)
    assert np.array_equal(
        result.block.decode().reshape(5, 2), np.array(list(values.values())).T
    )
    for change in (
        {"x": [0.5, 2.5, 4.5, 2.5, 0.5]},
        {"y": values["y"][::-1]},
        {"x": [True] * 5},
    ):
        with pytest.raises(ValueError):
            native.movement(doc, json.dumps({"0_0": {**values, **change}}).encode(), 5)
    doc.set("MeanFrameMovement", "0")
    with pytest.raises(ValueError, match="early movement"):
        native.movement(doc, raw, 5)


def mrc_bytes(half):
    binary = bytearray(1024)
    struct.pack_into("<10i", binary, 0, 5, 3, 1, 12 if half else 2, 0, 0, 0, 5, 3, 1)
    struct.pack_into("<6f3i2f", binary, 40, 10, 6, 2, 90, 90, 90, 1, 2, 3, 0, 14)
    binary[208:216] = b"MAP DA\0\0"
    return binary + np.arange(15, dtype="<f2" if half else "<f4").tobytes()


@pytest.mark.parametrize("half", [False, True])
def test_native_raster_layout_and_half_extrema(half):
    raw = mrc_bytes(half)
    actual = native.raster(raw, (5, 3), 2.0, half=half)
    assert np.array_equal(actual, np.arange(15).reshape(3, 5))
    for offset, val in (
        (12, 1),
        (40, 0),
        (64, 2),
        (76, 1),
        (80, 13),
        (84, 1),
        (196, 2),
        (216, 2),
    ):
        changed = raw.copy()
        struct.pack_into("<f", changed, offset, val)
        with pytest.raises(ValueError):
            native.raster(changed, (5, 3), 2.0, half=half)
    with pytest.raises(ValueError):
        native.raster(raw[:-1], (5, 3), 2.0, half=half)
    struct.pack_into("<f", raw, 80, 14.001)
    if half:
        assert np.array_equal(native.raster(raw, (5, 3), 2.0, half=True), actual)
    else:
        with pytest.raises(ValueError):
            native.raster(raw, (5, 3), 2.0, half=False)


def test_odd_and_even_are_sums_not_independent_means():
    odd = np.arange(16, dtype="<f4").reshape(4, 4)
    even = odd[::-1].copy() * 2
    full = 7 * (odd + even)
    normalized, peak, rms = native.average(full, odd, even, 7)
    assert peak == rms == 0
    assert np.array_equal(normalized, odd + even)
    for wrong in (full / 7, full[::-1], full * 7):
        with pytest.raises(ValueError):
            native.average(wrong, odd, even, 7)


@pytest.mark.parametrize("weighted", [False, True])
def test_independent_motion_replay_matches_analytic_sinusoids(weighted):
    # Unequal pitches in frequency space expose using the column count twice.
    h, w, pitch = 144, 192, 2.25
    y, x = np.mgrid[:h, :w]
    frame = (11.0 + np.sin(2 * np.pi * (x * 19 / w + y * 11 / h))).astype("<f4")
    frames = [np.roll(frame, (dy, dx), (0, 1)) for dx, dy in ((2, -1), (0, 0), (-2, 1))]
    motion = pitch * np.array([[-2, 1], [0, 0], [2, -1]], dtype=float)
    dose = 30 if weighted else 0
    sums = replay.predict(frames, motion, pitch, dose)
    q2 = ((19 / w) ** 2 + (11 / h) ** 2) / pitch**2
    weights = np.exp(-0.75 * dose * (np.arange(3) + 0.5) * q2 / 3)
    region = np.s_[12:-12, 12:-12]
    for pixels, which in ((sums.odd, [1]), (sums.even, [0, 2])):
        expected = 11 * len(which) + (frame - 11) * weights[which].sum()
        replay.compare(pixels[region], expected[region])
    observed = sums.odd + sums.even
    if weighted:
        assert sums.check_dose(observed, sums.unweighted) == pytest.approx(1.0)
        common = (observed - sums.unweighted) * 0.4
        assert sums.check_dose(
            observed + common, sums.unweighted + common
        ) == pytest.approx(1.0)
        with pytest.raises(ValueError, match="dose effect"):
            sums.check_dose(sums.unweighted, sums.unweighted)
        with pytest.raises(ValueError, match="dose effect"):
            sums.check_dose(2 * observed - sums.unweighted, sums.unweighted)
    else:
        assert sums.check_dose(observed, observed) is None
    with pytest.raises(ValueError):
        replay.compare(observed[::-1], observed)
    with pytest.raises(ValueError):
        replay.predict(frames[:-1], motion, pitch, dose)


def test_detect_unweighted_low_contrast_even_when_global_tolerance_passes():
    y, x = np.mgrid[:512, :512]
    image = (100 + 2 * np.cos(2 * np.pi * (34 * x + 32 * y) / 512)).astype("<f4")
    sums = replay.predict([image] * 7, np.zeros((7, 2)), 4.0, 42.0)
    estimated = sums.odd + sums.even
    wrong = sums.unweighted.copy()
    wrong[0, 0] += 0.125
    replay.compare(wrong, estimated)
    with pytest.raises(ValueError, match="dose effect"):
        sums.check_dose(wrong, sums.unweighted)


@pytest.mark.parametrize(
    "mode,exposure,phase",
    [
        ("dose", "0", False),
        ("dose", "-42", False),
        ("motion", "42", False),
        ("ctf", "1", False),
        ("motion", "0", True),
        ("unknown", "0", False),
    ],
)
def test_reject_ambiguous_dose_or_phase(mode, exposure, phase):
    with pytest.raises(ValueError):
        warp_driver.commands(mode, "2.25", exposure, phase, "0.07", "5")


def test_commands_pin_positive_movie_dose_and_separate_fit():
    inputs, motion = warp_driver.commands("dose", "4.0", "42.0", False, "0.07", "5")
    assert inputs[inputs.index("--exposure") + 1] == "42.0"
    assert motion[0] == "fs_motion" and "--average_halves" in motion
    assert "--external_provisioner" in motion and "--fit_phase" not in motion
    _, ctf = warp_driver.commands("ctf", "2", "0", True, "0.1", "8")
    assert ctf[0] == "fs_ctf" and "--fit_phase" in ctf
    assert ctf[ctf.index("--defocus_max") + 1] == "8"
    assert ctf[ctf.index("--grid") + 1] == "1x1x1"
    with pytest.raises(ValueError):
        warp_driver.commands("ctf", "2", "0", False, "0.1", "20")


def test_typed_actions():
    call = {"Name": "GcCollect", "Content": []}
    assert warp_queue._actions([call], ["GcCollect"]) == [[]]
    for bad in (
        [call, call],
        [],
        [dict(call, Name="WaitAsyncTasks")],
        [dict(call, Content=["System.Boolean", True])],
    ):
        with pytest.raises(ValueError):
            warp_queue._actions(bad, ["GcCollect"])


def test_admission_wait_checks_stop_and_keeps_physical_admission(monkeypatch):
    cap = object.__new__(gpu_run.Capture)
    cap.paired = True
    waited = []
    remaining = iter([1.1, 1.0, 0.9])
    monkeypatch.setattr(gpu_run.device, "host", lambda: (7000, next(remaining)))
    monkeypatch.setattr(gpu_run.time, "sleep", waited.append)
    check = []
    cap.after_staging(lambda: check.append(1))
    assert waited == [0.25, 0.25] and len(check) == 3
    monkeypatch.setattr(gpu_run.device, "host", lambda: (7000, 2.0))

    def cancel():
        raise ValueError("stop")

    with pytest.raises(ValueError, match="stop"):
        cap.after_staging(cancel)
    cap.paired = False
    cap.after_staging(cancel)


def test_retire_only_verified_private_staging(tmp_path):
    task = plan.Run("motion", (8, 4), 3.0, ())
    name = "warp-motion/movies/v0000.mrc"
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    frames = np.arange(3 * 4 * 8, dtype="<f4").reshape(3, 4, 8)
    hashes = list(pixelio.write_stack(path, (8, 4), 3, 3.0, frames))
    ctx = SimpleNamespace(
        directory=tmp_path,
        receipts={},
        seal=lambda s: storage.digest(tmp_path / s),
        check=lambda: None,
    )
    with pytest.raises(ValueError, match="unexpected Warp staging"):
        warp_job._retire_staging(ctx, task, [hashes])
    ctx.receipts[name] = ctx.seal(name)
    with pytest.raises(ValueError, match="frames changed"):
        warp_job._retire_staging(ctx, task, [hashes[::-1]])
    assert path.is_file() and ctx.receipts
    warp_job._retire_staging(ctx, task, [hashes])
    assert not path.exists() and not ctx.receipts


def test_warp_measurements_are_bounded_without_a_native_archive():
    gpu = dict(
        uuid="GPU-71234567-abcd-4345-88cc-123456789abc",
        elapsed_s=1.2,
        board_peak_bytes=4 * 1024**3,
        nvml_worker_state="omitted",
        kernel_count=480,
        device_allocation_peak_bytes=1024**3,
    )
    view = SimpleNamespace(id="tilt", frames=SimpleNamespace(count=7))
    runs = tuple(
        plan.Run(name, (512, 512), 4.0, (view,)) for name in ("motion", "dose")
    )
    row = dict(id="tilt", parity_peak=0.001, parity_rms=0.0002)

    def check(**changes):
        normal = dict(gpu=gpu, views=[row])
        values = {"warp": {"motion": normal, "dose": normal | changes}}
        warp_contract.measurements(runs, values, 300)

    check()
    for change in (
        dict(kernel_count=5),
        dict(elapsed_s=301.0),
        dict(device_allocation_peak_bytes=5 * 1024**3),
        dict(uuid="GPU-21234567-abcd-4345-88cc-123456789abc"),
    ):
        with pytest.raises(ValueError):
            check(gpu=gpu | change)
    for change in (
        dict(id="other"),
        dict(parity_peak=0.0),
        dict(parity_rms=1.0e-10),
        dict(parity_peak=0.1),
        dict(parity_rms=float("nan")),
    ):
        with pytest.raises(ValueError):
            check(views=[row | change])
    ctf = plan.Run("ctf", (1024, 1024), 4.0, (view,))
    fit = dict(id="tilt", resolution_A=10.2)
    report = {"warp": {"ctf": dict(gpu=gpu, views=[fit])}}
    warp_contract.measurements((ctf,), report, 300)
    fit.update(resolution_A=7.9)
    with pytest.raises(ValueError, match="resolution"):
        warp_contract.measurements((ctf,), report, 300)


def test_demo_rechecks_only_transient_busy_before_execution(monkeypatch):
    demo = runpy.run_path(str(ROOT / "scripts/stage4/warp_demo.py"))
    clock = [0]
    monkeypatch.setitem(
        demo["ready_preview"].__globals__,
        "time",
        SimpleNamespace(
            monotonic=lambda: clock[0],
            sleep=lambda delay: clock.__setitem__(0, clock[0] + delay),
        ),
    )

    def report(device):
        return SimpleNamespace(
            runtime=SimpleNamespace(device=device, device_detail="reason")
        )

    busy, ready, unavailable = map(report, ("busy", "available", "unavailable"))
    samples = iter((busy, ready, unavailable))
    assert demo["ready_preview"](lambda: next(samples)) is ready
    assert clock[0] == 5
    assert demo["ready_preview"](lambda: next(samples)) is unavailable
    assert demo["ready_preview"](lambda: busy, wait_s=7) is busy
    assert clock[0] == 12


def test_motion_planning_and_staging_without_gpu(project, tmp_path, monkeypatch):
    demo = runpy.run_path(str(ROOT / "scripts/stage4/warp_demo.py"))
    source = demo["movie_input"](tmp_path / "movies")
    original = json.loads((source.parent / "expected.json").read_text())
    p = intake.preview(project, source)
    stored = intake.ingest(project, source, expected=p["receipt"])
    assert stored["state"] == "succeeded", stored
    with storage.transaction(project, reading=True) as db:
        member = metadata.load(db, stored["revision"]).members["motion"]
    params = profiles.Motion(dose_weight=True).model_dump()
    first, second = plan.runs(member, "warp.motion", params)
    assert first.frame_counts == (7, 7, 7) and first.exposure == "0"
    assert second.exposure == "42.0" and second.step == 2
    assert member.included == ("shifted", "static")
    assert [v.acquisition for v in second.views] == [3, 1, 2]
    assert [v.prior_e_A2 for v in second.views] == [84, 0, 42]
    for change in ({"gain": "none"}, {"binning": 2}):
        with pytest.raises(ValueError):
            plan.runs(member, "warp.motion", {**params, **change})
    changed = member.views[0].model_copy(update={"dose_e_A2": 23.0})
    with pytest.raises(ValueError, match="uniform"):
        plan.runs(
            member.model_copy(update={"views": (changed, *member.views[1:])}),
            "warp.motion",
            params,
        )
    assert (
        plan.workspace_bytes((first, second))
        > plan.workspace_bytes((first,))
        > 512 * 512 * 7 * 3 * 4
    )
    for key in ("WEDGE_WARP_TOOLS", "WEDGE_WARP_LAUNCHER", "WEDGE_WARP_WORKER"):
        monkeypatch.delenv(key, raising=False)
    req = requests.Request(
        format="wedge.science-request/1",
        profile="warp.motion",
        inputs=[requests.Target(series="motion", pins={"movies": stored["revision"]})],
        parameters=params,
    )
    preview = services.preview(project, req)
    assert not preview.eligible and preview.runtime.installation != "available"
    staged = warp_products.stage(project, member, first, tmp_path, lambda: None)
    for i, v in enumerate(first.views):
        assert staged[i] == original[v.id]["calibrated_sha256"]
        with mrcfile.open(tmp_path / first.folder / "movies" / f"v{i:04}.mrc") as f:
            assert f.data.shape == (7, 512, 512)
            assert f.voxel_size.x == 4
    monkeypatch.setattr(plan.shutil, "disk_usage", lambda root: SimpleNamespace(free=1))
    with pytest.raises(ValueError, match="publication require"):
        plan.check_workspace(project, (first, second))
