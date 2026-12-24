"""Portable numerical controls for the fixed global alignments and their consumers."""

import io
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from wedgetomo import (
    fit_plan,
    fit_tables,
    markerless,
    profiles,
    projections,
    relion_plan,
    science,
    tilt_job,
    ts_plan,
    ts_xml,
)
from wedgetomo.fields import Detector

# Includes two-sided tilt order, noncentral origin, asymmetric frame order and
# an absent fifth exposure. Chronological dose still includes that exposure.
RANKS = (11, 9, 7, 4, 2, 1, 3, 6, 8, 10, 12)
THETA = (-65, -53, -35, -19, -8, 0, 6, 16, 31, 51, 70)


def specimen(pitch=4.265, axis=-11.75):
    frame = Detector(name="raw", xy=(512, 512), angpix=pitch)
    rows = tuple(
        science.Exposure(
            id=f"view-{rank}",
            exposure=f"exposure-{rank}",
            acquisition=rank,
            tilt_order=i,
            section=i if i < 7 else i + 1,
            nominal_deg=t,
            effective_deg=t,
            exclusion=None,
            prior_e_A2=2.19 * (rank - 1),
            dose_e_A2=2.19,
        )
        for i, (t, rank) in enumerate(zip(THETA, RANKS, strict=True))
    )
    return markerless.Series(frame, axis, rows)


def ray_matrices():
    return np.array(
        [[[math.cos(t), 0, math.sin(t)], [0, 1, 0]] for t in np.deg2rad(THETA)]
    )


@pytest.mark.parametrize("axis", (-40.0, -13.0, 3.125, 40.0))
def test_translation_gauge_is_observation_invariant(axis):
    scene = specimen(axis=axis)
    scene.check(markerless.ARETOMO)
    poses = ray_matrices()
    measured = np.random.default_rng(347).normal(size=(len(THETA), 2)) * 3
    # Independent full three-column solution in pixels.
    center = np.linalg.lstsq(poses.reshape(-1, 3), measured.ravel(), rcond=None)[0]
    fit = markerless.center(scene.angles, tuple(map(tuple, measured)))
    np.testing.assert_allclose(fit.native_center_px, -center, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        fit.first((512, 512, 128), 4.265),
        -(center + [255.5, 255.5, 63.5]) * 4.265,
        atol=1e-10,
        rtol=0,
    )
    np.testing.assert_allclose(
        fit.shifts, measured - poses @ center, atol=1e-11, rtol=0
    )
    alpha = math.radians(axis)
    rot = np.array(
        [[math.cos(alpha), -math.sin(alpha)], [math.sin(alpha), math.cos(alpha)]]
    )
    rows = scene.exposures(scene.views, fit)
    for i, row in enumerate(rows):
        for point in np.array([[11.4, -55.1, -16.7], [-97, 3.1, 28], [20, -10, 0]]):
            xy = rot @ (poses[i] @ point - measured[i]) + 255.5
            aligned = poses[i] @ (point - center) + 255.5
            np.testing.assert_allclose(
                row.transform.forward(*xy), aligned, atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                row.transform.inverse(*aligned), xy, atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(
                np.array(row.projection_A).reshape(2, 4)
                @ np.r_[(point - center) * 4.265, 1],
                (aligned - 255.5) * 4.265,
                atol=1e-10,
                rtol=0,
            )


@pytest.mark.parametrize(
    "angles,shift",
    [
        ((0, 0, 0), 1),
        ((0, 0.2, -0.2), 1),
        ((-51, 0, 45), math.inf),
        ((-91, 0, 45), 1),
        ((-52, 0, 44), math.nan),
        ((-40, 0, 30), 1e6),
    ],
)
def test_unresolved_origin_and_invalid_translations(angles, shift):
    with pytest.raises(ValueError):
        markerless.center(angles, ((shift, 0.0),) * 3)


def test_global_fit_controls_keep_three_orders_separate():
    scene = specimen()
    scene.check(markerless.ARETOMO)
    tlt = fit_plan.controls(scene, markerless.ARETOMO)[fit_plan.TILT]
    a, ranks, dose = np.loadtxt(io.StringIO(tlt)).T
    np.testing.assert_array_equal(a, THETA)
    np.testing.assert_array_equal(ranks, [r - (r > 5) for r in RANKS])
    np.testing.assert_allclose(dose, 2.19, atol=1e-10, rtol=0)
    args = fit_plan.recipe(scene, markerless.ARETOMO)[0].argv
    for key, value in {
        "-Cmd": "1",
        "-Align": "1",
        "-OutImod": "1",
        "-DarkTol": "0",
        "-Wbp": "1",
        "-FlipVol": "1",
        "-CorrCTF": "0",
    }.items():
        assert args[args.index(key) + 1] == value
    i = args.index("-AtPatch")
    assert args[i + 1 : i + 3] == ("0", "0")
    fixed = fit_plan.controls(scene, markerless.PATCH)["fit.in"]
    assert "RotationAngle -11.75" in fixed and "RotOption 0" in fixed
    assert "MagReferenceView 6" in fixed and "UnbinnedPixelSize 0.4265" in fixed
    with pytest.raises(ValueError, match="acquisition"):
        scene2 = replace(
            scene,
            views=(
                scene.views[0].model_copy(update={"acquisition": 1}),
                *scene.views[1:],
            ),
        )
        scene2.check(markerless.ARETOMO)
    with pytest.raises(ValueError, match="signed tilts"):
        replace(scene, views=scene.views[::-1]).check(markerless.PATCH)


@pytest.mark.parametrize(
    "rows", [b"1 0 0 1 0 0\n", b"1 0 0 1 3\n" * 2, b"1 0 0 1 nan 2\n" * 2]
)
def test_missing_or_nonfinite_native_poses(rows):
    with pytest.raises(ValueError):
        fit_tables._xf(rows, 2)


def test_explicit_window_preserves_center_and_dark_signal():
    scene = specimen(axis=0)
    transform = scene.mappings(markerless.center(THETA, ((0, 0),) * len(THETA)))[
        scene.ids[0]
    ]
    indices = np.arange(512)
    image = (indices[:, None] * 0.5 - indices[None, :] + 381).astype("f4")
    image[281, 127] = -227
    after = projections.apodized_plane(image, transform)
    edge = np.minimum(32, np.minimum(indices, 511 - indices))
    taper = (1 - np.cos(np.pi * edge / 32)) / 2
    expected = (image.astype("f8") - image.mean(dtype=float)) * np.outer(
        taper, taper
    ) ** 2
    np.testing.assert_allclose(after, expected, atol=3.1e-5, rtol=1.5e-7)
    assert not after[[0, -1]].any() and not after[:, [0, -1]].any()
    assert np.unravel_index(np.argmin(after), after.shape) == (281, 127)
    assert image[281, 127] == -227


@pytest.mark.parametrize("pitch", [1.0, 2.0, 4.265, 4.5])
def test_relion_inactive_optics_and_half_sample_correction(pitch):
    s = specimen(pitch)
    run = relion_plan.Run(
        tilt_job.Parameters(s.frame, s.angles, 128),
        s.views,
        science.Optics(voltage_kV=300, cs_mm=2.7, amplitude_contrast=0.1),
    )
    run.check()
    assert "--no_weight" in run.argv
    for flag in ("--x0", "--y0", "--z0"):
        assert float(run.argv[run.argv.index(flag) + 1]) == 0.5
    hashes = tuple(f"{i:064x}" for i in range(len(s.ids)))
    led = json.loads(run.ledger(hashes))["views"]
    lines = [
        line.split()
        for line in run.controls()[relion_plan.VIEWS].splitlines()
        if ".mrc " in line
    ]
    for (name, *fields), v, item, h in zip(lines, s.views, led, hashes, strict=True):
        assert (
            name == item["file"]
            and v.id == item["id"]
            and item["aligned_plane_sha256"] == h
        )
        assert v.section == item["original_section"]
        np.testing.assert_allclose(
            list(map(float, fields)),
            [v.prior_e_A2, 0, 0, 0, 0, v.effective_deg, 0, -pitch / 2, -pitch / 2],
            atol=1e-10,
            rtol=0,
        )
    with pytest.raises(ValueError):
        replace(run, optics=science.Optics()).check()


@pytest.mark.parametrize("pitch,axis", [(2.0, -13.0), (4.0, 11.0), (4.265, -3.1)])
def test_warp_pose_and_optical_centers_in_original_detector(pitch, axis):
    s = specimen(pitch, axis)
    rng = np.random.default_rng(983)
    shifts = markerless.center(
        s.angles, tuple(map(tuple, rng.normal(size=(len(THETA), 2))))
    )
    rows = s.exposures(s.views, shifts)
    cfg = ts_plan.Series(s.frame, s.axis, "tif", rows)
    controls = cfg.controls()
    poses = np.loadtxt(io.BytesIO(controls[ts_plan.TABLE]))
    angles = np.loadtxt(io.BytesIO(controls[ts_plan.TILTS]))
    assert np.array_equal(angles, -np.array(THETA))
    listing = [
        row.split()
        for row in controls[ts_plan.STAR].decode().splitlines()
        if ".tif " in row
    ]
    model = science.Focus(
        u_A=23500,
        v_A=18500,
        azimuth_deg=30,
        phase_rad=0.15 * math.pi,
        gradient_A_per_A=None,
        evidence="optical",
    )
    for (name, t, a, prior), v, line, p in zip(
        listing, rows, poses, ray_matrices(), strict=True
    ):
        assert name == f"v{v.section:04}.tif" and float(prior) == pytest.approx(
            2.19 * (v.acquisition - 1)
        )
        assert float(t) == -v.effective_deg and float(a) == axis
        B, offset = line[:4].reshape(2, 2), line[4:]
        np.testing.assert_allclose(B.T @ B, np.eye(2), atol=2e-11, rtol=0)
        mean, delta, az, phase = ts_xml.optical_row(
            v.model_copy(update={"focus": model}), pitch
        )
        assert (delta, az, phase) == pytest.approx((0.5, 30, 0.15))
        for point in np.array(
            [[50.25, -45.125, -21.5], [-32.25, 90, 33.5], [21, 13, 0.0]]
        ):
            raw = B.T @ (p @ (point - 0.5) - offset) + 256
            np.testing.assert_allclose(
                raw, v.transform.inverse(*(p @ point + 255.5)), atol=1e-8, rtol=0
            )
            z_depth = np.array([-p[0, 2], 0, p[0, 0]])
            underfocus = mean * 1e4 + pitch * (z_depth @ (point - 0.5))
            assert underfocus == pytest.approx(
                21000 + pitch * (z_depth @ point), abs=1e-9
            )
    assert cfg.origin == pytest.approx(-np.array([255.5, 255.5, 63.5]) * pitch)


@pytest.mark.parametrize("path", ["relative/WarpTools", ""])
def test_unconfigured_or_relative_warp_tools_has_a_diagnostic(monkeypatch, path):
    monkeypatch.setenv("WEDGE_WARP_TOOLS", path)
    observed = profiles.runtime(profiles.get("warp.import"))
    targets = [f for f in observed.files if f.name == "WarpTools-target"]
    assert len(targets) == 1 and targets[0].state == ("unusable" if path else "missing")
    assert observed.installation != "available"


def test_relion_half_open_edges_and_centered_rays(tmp_path):
    from wedgetomo import pixelio, relion_rays

    # A different planar ramp per view, with nonzero DC and unequal widths
    # in the reconstruction plane. Compute the rays by scalar interpolation.
    width, height, depth = 36, 32, 10
    frame = Detector(name="centered", xy=(width, height), angpix=3.5)
    angles = (-57.0, -21.0, 0.0, 32.0, 62.0)
    cfg = tilt_job.Parameters(frame, angles, depth)
    y, x = np.mgrid[:height, :width]
    image = np.array(
        [(i + 1) * x + (4 - i) * y + 100 * (i + 1) for i in range(5)], dtype="<f4"
    )
    stack = tmp_path / "detector.mrc"
    pixelio.write_stack(stack, frame.xy, len(angles), frame.angpix, image)
    points = np.empty((depth, height, width), dtype="<f4")
    count = 0
    for z in range(depth):
        for u in range(width):
            contributors = []
            for i, t in enumerate(np.deg2rad(angles)):
                q = 17.5 + (u - 17.5) * np.cos(t) + (z - 4.5) * np.sin(t)
                if 0 <= q < width:
                    count += q > width - 1
                    contributors.append(
                        (i + 1) * (min(q, 35) - 17.5) + (4 - i) * (y[:, 0] - 15.5)
                    )
            points[z, :, u] = np.mean(contributors, axis=0)
    assert count > 0
    for label, data in (("map", points), ("reflected", points[::-1])):
        target = tmp_path / f"{label}.mrc"
        pixelio.write_stack(target, frame.xy, depth, frame.angpix, data, volume=True)
        with stack.open("rb") as f, target.open("rb") as g:
            if label == "map":
                result = relion_rays.predict(f, g, cfg, lambda: None)
                assert result["peak_error"] <= 2e-5
                assert result["samples"] == points.size
                assert 0 < result["min_views_per_ray"] < len(angles)
            else:
                with pytest.raises(ValueError, match="ray prediction"):
                    relion_rays.predict(f, g, cfg, lambda: None)


def test_earlier_import_keeps_its_own_poses_after_exclusions():
    """An archived input ledger can describe many more views than remain active."""
    import zipfile
    from types import SimpleNamespace

    from wedgetomo import ts_archive

    s = specimen()
    pose = markerless.center(s.angles, ((0, 0),) * len(s.angles))
    rows = s.exposures(s.views, pose)
    # Only the fields read by the numerical planner are required. No native
    # completion record or execution is supplied in this portable test.
    data = SimpleNamespace(
        views=tuple(
            SimpleNamespace(
                id=v.id,
                transform=v.transform,
                tilt_order=v.tilt_order,
                effective_deg=v.effective_deg,
                nominal_deg=v.nominal_deg,
                plane_sha256="0" * 64,
                frames=True,
                motion=True,
                image=f"{v.id}.mrc",
                prior_e_A2=v.prior_e_A2,
                dose_e_A2=v.dose_e_A2,
            )
            for v in rows
        ),
        fit=SimpleNamespace(
            method="4 by 4 patch tracking",
            diagnostics=fit_plan.DIAGNOSTICS,
            transforms=fit_plan.XF,
        ),
        stack="scene",
        frame=s.frame,
        axis_deg=s.axis,
        stack_ids=s.ids,
        resources=lambda: {
            "scene": SimpleNamespace(branch="unweighted"),
            fit_plan.MOTION: True,
        },
        applied=lambda _: set(),
        included=s.ids[5:],
    )
    sample = science.Sampling(angpix=4.265, origin="MDOC", evidence="measurement")
    data.acquisition = science.MovieAcquisition(
        detector_xy=s.frame.xy,
        sampling=sample,
        prepared=sample,
        binning=1,
        metadata="experiment",
        nominal_axis_deg=s.axis,
        encoding="tiff-lzw-u16",
        sampling_note="nominal tilt series",
        oriented_gain_sha256=None,
    )
    with zipfile.ZipFile(io.BytesIO(), "w") as archive:
        archive.writestr(
            ts_archive.INPUTS, json.dumps(dict(views=[dict(view=i) for i in s.ids]))
        )
        historical = ts_archive.import_series(archive, data, strict=False)
        assert historical.ids == s.ids and historical.extension == "tif"
        with pytest.raises(ValueError, match="both tilt signs"):
            ts_archive.import_series(archive, data, strict=True)
        data.included = s.ids
        assert ts_archive.import_series(archive, data, strict=True) == historical


@pytest.mark.parametrize(
    "size,pitch,window,phase,allowed",
    [
        (512, 4.0, 512, False, False),
        (512, 2.0, 256, False, True),
        (512, 4.0, 256, False, True),
        (512, 4.265, 256, False, False),
        (512, 4.0, 256, True, False),
        (1024, 4.0, 512, True, True),
    ],
)
def test_ctf_extraction_size_in_preview(size, pitch, window, phase, allowed):
    from types import SimpleNamespace

    from wedgetomo import warp_plan

    row = (
        specimen()
        .views[0]
        .model_copy(update={"plane_sha256": "0" * 64, "image": "average"})
    )
    m = SimpleNamespace(
        stage="views",
        frame=Detector(name="camera", xy=(size, size), angpix=pitch),
        included=(row.id,),
        views=(row,),
        resources=lambda: {"average": SimpleNamespace(branch="unweighted")},
        optics=science.Optics(voltage_kV=300, cs_mm=2.7, amplitude_contrast=0.07),
    )
    p = profiles.Ctf(window_px=window, fit_phase=phase).model_dump()
    if allowed:
        (run,) = warp_plan.runs(m, warp_plan.CTF, p)
        assert run.window == window and run.phase == phase
    else:
        with pytest.raises(ValueError, match="both sides at least 1024"):
            warp_plan.runs(m, warp_plan.CTF, p)


@pytest.mark.parametrize("pitch", [1.0, 2.0, 4.0, 4.265, 4.5])
def test_exact_imod_binary_patch_section_indices(pitch):
    import struct

    def single(value):
        return struct.unpack(">f", struct.pack(">f", value))[0]

    # Integer -> physical z -> model Z with a single-precision reciprocal.
    p = single(pitch)
    expected = [single(single(i * p) * single(1 / p)) for i in range(61)]
    labels = fit_tables._sections(61, p)
    np.testing.assert_array_equal(labels, expected)
    np.testing.assert_array_equal(np.rint(labels), np.arange(61))
    assert np.all(np.diff(labels) > 0)
    if pitch == 4.265:
        assert expected[48] > 48 and expected[47] == 47


def test_low_dose_patch_is_explicit_and_preserves_fixed_geometry():
    s = specimen()
    low = replace(s, low_dose=True)
    ordinary = fit_plan.recipe(s, markerless.PATCH)
    trial = fit_plan.recipe(low, markerless.PATCH)
    assert fit_plan.controls(s, markerless.PATCH) == fit_plan.controls(
        low, markerless.PATCH
    )
    assert profiles.Patch().correlation == "standard"
    for step, new in zip(ordinary, trial, strict=True):
        if step.argv[0] != "tiltxcorr":
            assert new == step
            continue
        assert "-shift" not in step.argv
        a = new.argv
        assert a[a.index("-shift") + 1] == ("16,16" if "-size" in a else "64,64")
        if "-size" in a:
            assert (
                a[a.index("-size") + 1] == "164,164"
                and step.argv[step.argv.index("-size") + 1] == "100,100"
            )
        for flag, v in (
            ("-rotation", "-11.75"),
            ("-sigma1", "0.006"),
            ("-radius2", "0.07"),
            ("-sigma2", "0.015"),
        ):
            assert a[a.index(flag) + 1] == v
    with pytest.raises(ValueError):
        profiles.Fit.model_validate(
            {"tilt_axis_deg": -11.75, "correlation": "low-dose"}
        )


@pytest.mark.parametrize("fault", ["missing", "truncated", "different-section"])
@pytest.mark.parametrize("channel", ["", "odd/", "even/"])
def test_global_fit_requires_full_and_both_parity_images(fault, channel):
    """A compacted tilt rank must never address a different detector exposure."""
    import struct
    import zipfile

    scene = specimen(pitch=4.0)
    row = scene.views[-1]
    row = row.model_copy(
        update={
            "frames": science.Frames(movie="exposure.mrc", count=6, uniform_e_A2=0.3),
            "image": f"warp-sum-{row.section:04}.mrc",
        }
    )
    cfg = replace(scene, views=(row,))
    # Independently encode a mode-12 test image so the reader must reach
    # the requested channel even if it is last in the stack.
    header = bytearray(1024)
    struct.pack_into("<10i", header, 0, 512, 512, 1, 12, 0, 0, 0, 512, 512, 1)
    struct.pack_into("<6f3i2f", header, 40, 2048, 2048, 4, 90, 90, 90, 1, 2, 3, 0, 511)
    header[208:216] = b"MAP DA\0\0"
    plane = header + np.arange(512, dtype="<f2").tobytes() * 512
    with zipfile.ZipFile(io.BytesIO(), "w") as archive:
        for prefix in ("", "odd/", "even/"):
            if prefix == channel and fault == "missing":
                continue
            index = row.section - int(
                prefix == channel and fault == "different-section"
            )
            raw = plane[:-2] if prefix == channel and fault == "truncated" else plane
            archive.writestr(f"proc/average/{prefix}v{index:04}.mrc", raw)
        with pytest.raises(ValueError, match="missing or incomplete matching"):
            next(fit_plan.partners(archive, cfg, lambda: None))


def test_unexpected_automatic_dark_view_is_not_a_valid_global_fit():
    scene = specimen()
    header = (
        f"# AreTomo Alignment\n# RawSize = 512 512 {len(scene.views)}\n"
        "# NumPatches = 0\n# AlphaOffset = 0.00\n# BetaOffset = 0.00\n"
        "# Thickness = 128\n# DarkFrame = 1 2 -53.00\n"
        "# SEC ROT GMAG TX TY SMEAN SFIT SCALE BASE TILT\n"
    )
    with pytest.raises(ValueError, match="dark views"):
        fit_tables.aretomo(scene, {"scene.aln": header.encode()})


def test_absolute_volume_control_detects_wrong_hand_and_missing_contrast():
    import runpy
    from pathlib import Path

    check = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/stage4/geometry_checks.py")
    )["positions"]
    origin = np.full(3, -39.5)
    points = np.array([[15, 13, 18], [33, 38, 52], [11, 49, 31], [61, 15, 57]])
    xyz = origin + points
    data = np.zeros((80, 80, 80), dtype="f4")
    assert not check(data, origin, xyz)["passed"]
    for x, y, z in points:
        data[z, y, x] = -5
    assert check(data, origin, xyz)["passed"]
    assert not check(data[::-1], origin, xyz)["passed"]
    assert not check(data[:, :, ::-1], origin, xyz)["passed"]
    assert not check(data, origin + [0, 0, 5], xyz)["passed"]


def test_geometry_demo_waits_only_on_busy_previews(tmp_path, monkeypatch):
    import runpy
    from pathlib import Path

    demo = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/stage4/geometry_demo.py")
    )["Demo"]
    calls = []
    waits = []

    def invoke(self, label, *args):
        calls.append((label, args[:2]))
        if label == "created":
            return {}
        state = "busy" if label == "motion-preview" else "available"
        return {"runtime": {"device": state, "device_detail": "pressure"}}

    monkeypatch.setattr(demo, "invoke", invoke)
    monkeypatch.setattr("time.sleep", waits.append)
    example = demo(tmp_path / "demo")
    _, result = example.prepare("motion", "warp.motion", {"a": "1" * 32})
    assert waits == [5]
    assert result["runtime"]["device"] == "available"
    assert calls[1:] == [
        ("motion-preview", ("science", "preview")),
        ("motion-preview-2", ("science", "preview")),
    ]
