"""Measured CPU contract tests with no private data or installed tools."""

import json
import runpy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from wedgetomo import (
    adapter_io,
    adapters,
    diagnostics,
    jobs,
    measured_readers,
    operations,
    patches,
    readers,
    storage,
    ts1,
)
from wedgetomo import measured_density as density
from wedgetomo.comparison import compare
from wedgetomo.execution import Execution, Product
from wedgetomo.measured import Series, Transform, read_series
from wedgetomo.recipes import Recipe, Resources


@pytest.fixture
def miniature(tmp_path):
    data = tmp_path / "files"
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/miniature.py"))[
        "generate"
    ](data)
    return data


def test_contracts_without_probing(monkeypatch):
    monkeypatch.delenv("IMOD_DIR", raising=False)
    monkeypatch.setenv("PATH", "")
    with patch("subprocess.run", side_effect=AssertionError):
        info = operations.compatibility(Path("/absent"), None, None)
        assert info["scope"] == "CPU only"
        assert info["paths"]["Other backends and GPU"] == "Unverified"
        assert len(info["measured"]) == 3
        align, imod, relion = info["measured"]
        assert align["executables"] == [
            "tiltxcorr",
            "xftoxg",
            "newstack",
            "imodchopconts",
            "model2point",
            "tiltalign",
            "xfproduct",
        ]
        assert align["inputs"] == [ts1.SERIES_PROFILE]
        assert align["parameters"]["patches_x"] * align["parameters"]["patches_y"] == 24
        assert (
            imod["inputs"]
            == relion["inputs"]
            == [ts1.ALIGNED_PROFILE, ts1.EXTERNAL_PROFILE]
        )
        for row in info["measured"]:
            assert row["cpu_only"] and row["status"] == "Conditional"
        for row in (imod, relion):
            assert row["parameters"] == dict(
                method=("weighted" if row is imod else "unweighted")
                + "-back-projection",
                ctf=False,
                dose_weight=False,
                thickness_px=78,
            )
    for adapter in adapters.ADAPTERS.values():
        with pytest.raises(ValueError, match="missing|set IMOD_DIR"):
            adapter.discover()


@pytest.mark.parametrize(
    "kind, params",
    [
        ("align", {"binning": 2}),
        ("align", {"method": "local"}),
        ("align", {"patch_size_px": 50}),
        ("align", {"geometry": "local"}),
        ("align", {"patches_y": 6}),
        ("align", {"patches_x": 4}),
        ("imod", {"method": "unweighted-back-projection"}),
        ("relion", {"method": "weighted-back-projection"}),
        ("imod", {"ctf": True}),
        ("relion", {"dose_weight": True}),
        ("relion", {"thickness_px": 64}),
        ("imod", {"gpu": True}),
        ("align", {"binning": True}),
        ("relion", {"ctf": "false"}),
    ],
)
def test_reject_parameters(kind, params):
    pins = {"series" if kind == "align" else "alignment": "1" * 32}
    with pytest.raises(ValueError):
        Recipe(kind="measured-" + kind, parameters=params, pins=pins)
    with pytest.raises(ValueError):
        Recipe(kind="measured-" + kind, pins={})
    with pytest.raises(ValueError):
        Recipe(kind="measured-" + kind, pins=pins, resources={"threads": 2})


@pytest.mark.parametrize("name", diagnostics.TRACKING)
def test_imod_tracking_discovery_rejects_other_versions(tmp_path, monkeypatch, name):
    monkeypatch.setenv("IMOD_DIR", str(tmp_path))
    (tmp_path / "bin").mkdir()
    (tmp_path / "VERSION").write_text("5.1.12\n")
    exe = tmp_path / "bin" / name
    for version in ("5.2.0", "5.1.12 build\\n" + name + " Version 5.0"):
        exe.write_text(
            f"#!/bin/sh\nprintf '{name} Version {version}\\nUsage: {name} flags\\n'\n"
        )
        exe.chmod(0o700)
        with pytest.raises(ValueError, match="version/help"):
            diagnostics.executable(name)
    (tmp_path / "VERSION").write_text("5.1.13\n")
    exe.unlink()
    with pytest.raises(ValueError, match="expected IMOD"):
        diagnostics.executable(name)


@pytest.mark.parametrize("issue", ["local", "duplicate", "hand", "scaling"])
def test_ambiguous_alignment(micro_path, issue):
    data = json.loads(micro_path.read_text())
    if issue == "local":
        data["fit"]["model"] = "local"
    elif issue == "duplicate":
        data["applied"].append("alignment")
    elif issue == "hand":
        data["coordinates"] = "left-handed-xyz-centered"
    else:
        data["views"][0]["transform"]["matrix"][0] += 0.005
    with pytest.raises(ValueError):
        Series.model_validate_json(json.dumps(data))


@pytest.fixture
def micro_path(miniature):
    return miniature / "aligned" / "series.json"


def test_unqualified_profiles_and_missing_ctf(project, miniature, micro_path):
    series = read_series(micro_path, storage.digest(micro_path))
    assert ts1.profile(series) is None
    with pytest.raises(ValueError, match="requires CTF"):
        measured_readers.star(series)

    def request(name, i, options=None, backend=None):
        c = operations.definition(
            project, name, [str(i)], {}, options or {}, Resources(), backend
        )
        return operations.submit(project, c)

    for source in (miniature / "prepared.json", micro_path):
        assert request("import", source)["state"] == "succeeded"
    before = jobs.status(project)
    with (
        patch.object(diagnostics, "executable", side_effect=AssertionError),
        patch.object(Execution, "run", side_effect=AssertionError),
    ):
        for op, i, match in (
            ("align", 1, "unqualified preparation"),
            ("align", 2, "double correction"),
            ("reconstruct", 1, "eligible"),
            ("reconstruct", 2, "unqualified alignment"),
        ):
            with pytest.raises(ValueError, match=match):
                request(op, i, backend="imod")
    assert jobs.status(project) == before
    assert request("extract-volume", 2, {"index": 0})["state"] == "succeeded"
    with pytest.raises(ValueError, match="measured reconstruction"):
        compare(project, "3", "3")


@pytest.mark.parametrize("t", ["0/   0 sec", "52/  52 sec", "2.10/2.10 min"])
def test_one_tomogram_progress(t):
    intro = """+ Reconstructing 1 tomograms:
 - TS_1
 + Using a real-space back-projection algorithm
 - applyWeight= 0
 - applyPreWeight= 0
 - FourierCrop= 0
 - applyCtf= 0
 - doWiener= 1 with SNR= 10
 + Reconstructing ...
"""
    art = '~~(,_,">'
    body = f"000/??? sec {art}     [oo]\x1b[30m ■ Backprojecting\n ■ Writing output\n\r {t} {'.' * 60}{art} yum!\n"
    text = intro + body
    readers.native_log("relion", text, [], measured=True)
    for old, new in (
        ("yum!", ""),
        (t, "1.00/2.00 min"),
        ("Backprojecting", ""),
        ("Writing output", ""),
        ("applyCtf= 0", "applyCtf= 1"),
        ("applyWeight= 0", "applyWeight= 0\napplyWeight= 1"),
        ("TS_1", "TS_11"),
        ("yum!", "yum!\nWriting output"),
        (t, "2/ 2 hours"),
    ):
        with pytest.raises(ValueError, match="incomplete RELION"):
            readers.native_log("relion", text.replace(old, new), [], measured=True)


def test_shift_composition_and_order(tmp_path):
    steps = np.zeros((41, 6))
    steps[:, 0] = steps[:, 3] = 1
    steps[-1, 4:] = [-2, 1]
    steps[1, 4:] = [2, -1]
    coarse = steps.copy()
    coarse[:, 4:] = np.cumsum(steps[:, 4:], axis=0)
    coarse[:, 4:] -= coarse[:, 4:].mean(axis=0)
    np.savetxt(tmp_path / "coarse.xg", coarse, fmt="%.3f")
    np.savetxt(tmp_path / "coarse.prexf", steps, fmt="%.3f")
    transforms, _ = patches.coarse_transforms(tmp_path)
    assert transforms[0].shift_px == (-1.902, 0.951)
    steps[40, 4:] *= -1
    np.savetxt(tmp_path / "coarse.prexf", steps)
    with pytest.raises(ValueError, match="inter-image"):
        patches.coarse_transforms(tmp_path)


def test_inverse_reslicing_and_wrong_direction():
    # In this rotation positive input X goes to positive output Y. With
    # (u,v)=(-y+2,x-3), the inverse sample is row 337-u, column v-7.
    y, x = np.mgrid[:324, :454]
    plane = (np.sin(x * 0.15) + np.cos(y * 0.07) + x * y / 100000).astype("f4")
    raw = np.broadcast_to(plane, (41, 324, 454))
    u, v = np.meshgrid(np.arange(348), np.arange(474))
    measured = plane[np.clip(337 - u, 0, 323), np.clip(v - 7, 0, 453)]
    measured[(337 - u < 0) | (337 - u >= 324) | (v - 7 < 0) | (v - 7 >= 454)] = 0
    aligned = np.broadcast_to(measured, (41, 474, 348))
    good = Transform(matrix=(0.0, -1.0, 1.0, 0.0), shift_px=(2.0, -3.0))
    result = patches.sample_check(raw, aligned, (good,) * 41)
    assert result["samples"] > 41 * 3000 and result["max_abs"] == 0
    assert result["stride"] == 1 and result["exterior"] > 0
    swapped = measured.copy()
    swapped[231, 176:178] = swapped[231, 176:178][::-1]
    with pytest.raises(ValueError, match="unexpected reslicing"):
        patches.sample_check(raw, np.broadcast_to(swapped, aligned.shape), (good,) * 41)
    for wrong in [
        Transform(matrix=(0.0, 1.0, -1.0, 0.0), shift_px=good.shift_px),
        Transform(matrix=good.matrix, shift_px=(2.5, -3.0)),
        Transform(matrix=good.matrix, shift_px=(2.0, -6.0)),
    ]:
        with pytest.raises(ValueError, match="unexpected reslicing"):
            patches.sample_check(raw, aligned, (good, wrong) + (good,) * 39)


def test_interval_weights_sample_and_ramp():
    angles = np.arange(41, dtype=float)
    assert np.array_equal(density._intervals(angles), np.ones(41))
    angles[1:] += 1
    weights = density._intervals(angles)
    assert weights[:4] == pytest.approx(np.array([7 / 4, 10 / 7, 9 / 8, 1]) * (40 / 41))
    with pytest.raises(ValueError, match="increasing"):
        density._intervals(-angles)
    line = np.array([[5.0, -5.0], [7.0, 12.0], [13.0, -7.0]])
    assert np.array_equal(
        density._sample(line, np.array([-0.1, 0.25, 1.5, 4.0])),
        [[5.0, -5.0], [5.5, -0.75], [10.0, 2.5], [13.0, -7.0]],
    )
    assert density._ramp(np.full((2, 348), 3.0)).ravel() == pytest.approx(
        [0.6] * 696, abs=1e-12
    )
    # Unit impulse away from the padded bridge. Compute the real Fourier sum
    # directly at an asymmetric set of columns, including both detector edges.
    pulse = np.zeros((1, 348))
    pulse[0, 111] = 1
    columns = np.array([0, 14, 111, 112, 237, 347])
    frequency = np.arange(-191, 193)
    slope = np.minimum(abs(frequency), 133.0)
    slope[frequency == 0] = 0.2
    slope *= np.exp(-0.5 * (np.maximum(abs(frequency) - 133, 0) / (384 * 0.035)) ** 2)
    expected = np.cos(np.outer(columns - 111, frequency) * np.pi / 192) @ slope / 384
    assert density._ramp(pulse)[0, columns] == pytest.approx(expected, abs=1e-11)


def test_measured_product_proof_and_inventory(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    (folder / "run.log").touch()
    plan = {"commands": [], "product": {"kind": "tomogram"}}
    ctx = Execution(tmp_path, "a" * 32, folder, 0, plan, 100)
    stage = adapter_io.Stage(ctx)
    stage.record("record.json", {"summary": 123})
    product = stage.complete("tomogram", {"summary": 123})
    adapter_io.verify_proof(ctx, product)
    with pytest.raises(ValueError, match="changed after validation"):
        adapter_io.verify_proof(
            ctx, Product("tomogram", {"summary": 456}, product.files)
        )
    with pytest.raises(ValueError, match="changed after validation"):
        ctx.captured.extend(b"extra")
        adapter_io.verify_proof(ctx, product)
    (folder / "surprise").touch()
    with pytest.raises(ValueError, match="unexpected"):
        stage.inventory()
    (folder / "surprise").unlink()
    (folder / "record.json").write_text("{}")
    with pytest.raises(ValueError, match="staged file changed"):
        stage.complete("tomogram", {})


def test_native_coarse_correlation_verifies_shifts_before_reuse(tmp_path):
    # Only one nonzero global shift, perpendicular correction is at most the
    # rounded file precision for this 0.02 pixel synthetic move.
    angle = np.linspace(-40.0, 40.0, 41)
    displacement = np.zeros((41, 2))
    displacement[9] = [0.02, 0.0]
    axis = np.deg2rad(-93.5)
    normal = np.array([np.cos(axis), np.sin(axis)])
    adjustment = -(displacement.mean(axis=0) @ normal) * np.outer(
        np.cos(np.deg2rad(angle)), normal
    )
    table = np.zeros((41, 6))
    table[:, [0, 3]] = 1
    table[1:, 4:] = np.diff(displacement + adjustment, axis=0)
    order = [*range(22, 42), *range(20, 0, -1)]
    log = (
        "".join(
            f"View {i}, shifts {displacement[i - 1, 0]:.2f} 0.00 peak 1.24\n"
            for i in order
        )
        + "PROGRAM EXECUTED TO END.\n"
    )
    np.savetxt(tmp_path / "coarse.prexf", table, fmt="%.3f")
    assert patches.correlation(tmp_path, angle, log)["max_abs_px"] < 0.00051
    table[9, 4] += 1.0
    np.savetxt(tmp_path / "coarse.prexf", table, fmt="%.3f")
    with pytest.raises(ValueError, match="inter-image shifts contradict"):
        patches.correlation(tmp_path, angle, log)
    with pytest.raises(ValueError, match="incomplete"):
        patches.correlation(tmp_path, angle, log.replace("View 40,", "View 39,"))


@pytest.mark.parametrize("target", ["angles.tlt", "written.mrc"])
def test_export_replacement_before_first_receipt(tmp_path, monkeypatch, target):
    stage = adapter_io.Stage(Execution(tmp_path, "a" * 32, tmp_path, 0, {}, 100))
    seal = Execution.seal

    def corrupt(ctx, name):
        assert name == target
        with (tmp_path / name).open("r+b") as file:
            file.seek(-1, 2)
            value = file.read(1)[0]
            file.seek(-1, 2)
            file.write(bytes([value ^ 1]))
        return seal(ctx, name)

    monkeypatch.setattr(Execution, "seal", corrupt)
    with pytest.raises(ValueError, match="changed (native control|canonical export)"):
        if target.endswith("mrc"):
            stage.image(target, np.arange(120, dtype=np.float32).reshape(4, 5, 6))
        else:
            stage.write(target, "-10.5000000\n")


def test_early_measured_solutions_are_read_only():
    from wedgetomo import catalog
    from wedgetomo.measured_comparison import _same_measurements

    raw = {"verified_by": catalog.INTAKE}
    assert catalog.current_input("measured-alignment", raw)
    for kind, extra in (
        ("measured-alignment", {"inherited_assets": {}}),
        ("selection", {"inherited_assets": {}}),
        ("tomogram", {"native_sha256": "a" * 64}),
    ):
        history = {**raw, **extra}
        assert not catalog.current_input(kind, history)
        assert not catalog.current_input(
            kind, {**history, "native_checks": "wedge.measured-processing/2"}
        )
        assert not catalog.current_input(
            kind, {**history, "native_checks": "wedge.measured-processing/1"}
        )
        assert catalog.current_input(
            kind, {**history, "native_checks": catalog.PROCESSING}
        )
    report = {"observations": 984, "points": [{"error": 0.05}]}
    assert _same_measurements(
        report, {"observations": 984, "points": [{"error": 0.05 + 1e-11}]}
    )
    assert not _same_measurements(
        report, {"observations": 984, "points": [{"error": 0.05 + 1e-7}]}
    )
    assert not _same_measurements(report, {"observations": 984, "points": []})
    assert not _same_measurements(
        report, {"observations": 984.0, "points": report["points"]}
    )


def test_versioned_relion_lookup_survives_removal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "./bin")
    name = diagnostics.RELION
    target = tmp_path / "versioned" / f"{name}-5.1.1"
    link = tmp_path / "bin" / name
    target.parent.mkdir()
    link.parent.mkdir()
    target.write_text(
        "#!/bin/sh\n"
        'test "$0" = "' + str(target) + '" || exit 9\n'
        "printf 'RELION version: 5.1.1\\nPrecision: BASE=double\\n'\n"
    )
    target.chmod(0o700)
    link.symlink_to(Path("..") / target.relative_to(tmp_path))
    info = diagnostics.executable(name)
    assert info["path"] == str(target)
    assert info["discovered_as"] == str(link)
    assert info["binary_sha256"] == info["sha256"] == storage.digest(target)
    link.unlink()
    target.unlink()
    assert diagnostics.recorded_program(name, info, "5.1.1")
    for key, invalid in (
        ("discovered_as", "/other/tool"),
        ("discovered_as", name),
        ("path", "../" + name),
        ("version", "5.1.2"),
        ("binary_sha256", "0" * 64),
        ("sha256", "z" * 64),
    ):
        assert not diagnostics.recorded_program(name, {**info, key: invalid}, "5.1.1")
    info.pop("discovered_as")
    assert not diagnostics.recorded_program(name, info, "5.1.1")


@pytest.mark.parametrize("layout", ["z-reversed", "fortran", "read-only", "swapped"])
def test_measured_export_hash_includes_exact_float_payload(tmp_path, layout):
    import hashlib
    import struct

    image = np.arange(120, dtype=np.float32).reshape(4, 5, 6) / 8 - 3
    image[1, 2, 3] = -0.0
    if layout == "z-reversed":
        image = image[::-1].transpose(0, 2, 1)
    elif layout == "fortran":
        image = np.asfortranarray(image)
    elif layout == "read-only":
        image.setflags(write=False)
    elif layout == "swapped":
        image = image.astype(">f4")
    payload = b"".join(struct.pack("<f", float(v)) for v in image.flat)
    stage = adapter_io.Stage(Execution(tmp_path, "a" * 32, tmp_path, 0, {}, 100))
    asset = stage.image("data.mrc", image)
    stored = (tmp_path / "data.mrc").read_bytes()
    assert stored[1024:] == payload
    assert asset.sha256 == hashlib.sha256(stored[:1024] + payload).hexdigest()
    assert b"".join(struct.pack("<f", float(v)) for v in image.flat) == payload


def test_normalized_angular_weights_on_irregular_steps():
    from fractions import Fraction

    steps = [1 + (j * 7) % 9 for j in range(40)]
    angles = np.cumsum([-100.0, *steps], dtype=np.float64)
    original = angles.copy()
    weights = density._intervals(angles)
    assert weights.dtype == np.float64 and weights.shape == (41,)
    expected = []
    for j in range(41):
        # Each interval is represented by its midpoint. Distances 1/2 and
        # 3/2 have inverse-distance weights 2 and 2/3 respectively.
        pairs = [
            (Fraction(2, abs(2 * j - 2 * k - 1)), step)
            for k, step in enumerate(steps)
            if abs(2 * j - 2 * k - 1) <= 3
        ]
        numerator = sum(weight * value for weight, value in pairs)
        mean = numerator / sum(weight for weight, _ in pairs)
        expected.append(float(mean * 40 / sum(steps)))
    np.testing.assert_array_max_ulp(weights, np.array(expected), maxulp=2)
    np.testing.assert_array_equal(angles, original)
