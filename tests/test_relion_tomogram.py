"""Reconstruction geometry, coupled corrections and calibrated slab output."""

import hashlib
import math
import struct

import entry_fixtures
import numpy as np
import pytest
from entry_fixtures import INCLUDED, PITCH, XY
from test_relion_geometry import case

from wedgetomo import intake, metadata, storage
from wedgetomo import relion_tomogram as api


def publish(path, project, *, split=True, error=None):
    file = case(path, split=split, error=error)
    job = intake.ingest(
        project, file, expected=intake.preview(project, file)["receipt"]
    )
    assert job["state"] == "succeeded"
    with storage.transaction(project, reading=True) as db:
        return metadata.load(db, job["revision"], "setB").members["setB"]


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ({}, ("3d-wiener", False, False)),
        ({"no_weight": True}, ("none", False, False)),
        ({"pre_weight": True}, ("2d-preweight", False, False)),
        ({"skip_wiener": True}, ("ctf-premultiply", True, False)),
        ({"no_weight": True, "ctf": True, "SNR": 6}, ("ctf-wiener", True, False)),
        ({"pre_weight": True, "ctf": True, "SNR": 5}, ("ctf-wiener", True, False)),
        ({"generate_split_tomograms": True}, ("3d-wiener", False, True)),
        ({"fourier": True, "binned_angpix": 8}, ("ctf-wiener", True, True)),
        (
            {"fourier": True, "binned_angpix": 8, "skip_fourier_wiener": True},
            ("ctf-premultiply", True, False),
        ),
    ],
)
def test_native_interactions(values, expected):
    chosen = api.Options(**values)
    assert (chosen.weighting, chosen.applies_ctf, chosen.needs_halves) == expected
    assert api.Options.model_validate_json(chosen.model_dump_json()) == chosen


@pytest.mark.parametrize(
    "values",
    [
        {"bin": 2, "binned_angpix": 8},
        {"bin": 0},
        {"bin": True},
        {"SNR": 0.0},
        {"SNR": float("nan")},
        {"SNR": 5, "no_weight": True},
        {"skip_wiener": True, "SNR": 20},
        {"pre_weight": True, "no_weight": True},
        {"td": 5},
        {"centre_proj": -1},
        {"thickness_proj": 4},
        {"x0": float("inf")},
        {"skip_fourier_wiener": True},
        {"ctf_intact_first_peak": True},
        {"lambda": 7},
        {"fourier": True, "binned_angpix": 8, "lambda": -1},
        {"fourier": True, "binned_angpix": 8, "skip_fourier_wiener": True, "lambda": 7},
        {"fourier": True},
        {"fourier": True, "binned_angpix": 8, "skip_fourier_wiener": True, "z0": 0.25},
        {
            "fourier": True,
            "binned_angpix": 8,
            "skip_fourier_wiener": True,
            "generate_split_tomograms": True,
        },
        {"bfactor_per_edose": 3.5},
        {"only_do_unfinished": True},
    ],
)
def test_unavailable_and_conflicting_settings(values):
    with pytest.raises(ValueError):
        api.Options(**values)


def test_slab_indices_scale_and_bounded_domain():
    p = api.Options(binned_angpix=8, do_proj=True, centre_proj=1, thickness_proj=4)
    assert p.shape((160, 160), 4, 21) == (80, 80, 32)
    assert p.slab(32) == (15, 19)
    assert api.Options(do_proj=True, thickness_proj=5, centre_proj=-1).slab(32) == (
        13,
        17,
    )
    assert api.Options(do_proj=True, thickness_proj=1, centre_proj=-16).slab(32) == (
        0,
        0,
    )
    with pytest.raises(ValueError, match="clipped"):
        p.slab(6)
    with pytest.raises(ValueError, match="2×"):
        p.shape((160, 160), 3, 21)
    with pytest.raises(ValueError, match="even"):
        p.shape((162, 160), 4, 21)
    with pytest.raises(ValueError, match="bounded"):
        api.Options().shape((1024, 1024), 4, 21)
    with pytest.raises(ValueError, match="bounded"):
        api.Options().shape((512, 512), 4, 129)
    with pytest.raises(ValueError, match="origins"):
        api.Options(y0=-80).shape((1592, 160), 4, 20)
    four = api.Options(fourier=True, binned_angpix=8, skip_fourier_wiener=True)
    assert four.shape((160, 160), 4, 21) == (80, 80, 32)
    with pytest.raises(ValueError, match="square"):
        four.shape((160, 144), 4, 21)
    with pytest.raises(ValueError, match="square"):
        four.shape((400, 400), 4, 21)


def test_inputs_including_missing_half(tmp_path, project):
    original = publish(tmp_path / "plain", project, split=False)
    with pytest.raises(ValueError, match="even and odd"):
        api.plan(project, original, api.KEY, {"generate_split_tomograms": True})
    with pytest.raises(ValueError, match="tilt offset"):
        api.plan(project, original, api.KEY, {"tiltangle_offset": -57.5})
    cfg = api.plan(
        project,
        original,
        api.KEY,
        {"d": 8, "no_weight": True, "ctf": True, "tiltangle_offset": 0.75},
    )
    assert len(cfg.sources) == 5 and not cfg.controls
    assert api._scale(cfg.calibration.views[1], cfg.options) == pytest.approx(
        math.cos(math.radians(-31.75))
    )
    assert "--tn" in cfg.command.arguments and "setB" in cfg.command.arguments
    assert "--ctf" in cfg.command.arguments and "--no_weight" in cfg.command.arguments
    assert tuple(v.view_id for v in cfg.calibration.views) == tuple(INCLUDED)
    assert cfg.options.weighting == "ctf-wiener"


@pytest.mark.parametrize("phase", ["missing phase", "zero phase"])
def test_ctf_requires_explicit_phase_even_for_zero(
    tmp_path, project, phase, monkeypatch
):
    monkeypatch.setattr(entry_fixtures, "XY", (12, 12))
    member = publish(tmp_path / "halves", project, error=phase)
    plain = api.plan(project, member, api.KEY, {})
    assert not plain.options.applies_ctf
    for opt in (
        {"ctf": True},
        {"skip_wiener": True},
        {"fourier": True, "binned_angpix": PITCH, "d": 8},
    ):
        if phase == "missing phase":
            with pytest.raises(ValueError, match="explicit phase"):
                api.plan(project, member, api.KEY, opt)
        else:
            plan = api.plan(project, member, api.KEY, opt)
            assert all(v.phase_deg == 0 for v in plan.calibration.views)


@pytest.mark.parametrize("value", [0, 7])
def test_fourier_wiener_uses_halves_and_explicit_lambda(
    tmp_path, project, monkeypatch, value
):
    monkeypatch.setattr(entry_fixtures, "XY", (12, 12))
    member = publish(tmp_path / "halves", project)
    opt = {"fourier": True, "binned_angpix": PITCH, "d": 8, "lambda": value}
    plan = api.plan(project, member, api.KEY, opt)
    p = plan.options
    assert p.regularisation == value and p.needs_halves and p.divides
    assert api.Options.model_validate_json(p.model_dump_json()) == p
    assert len(plan.sources) == 8 and not any(
        k.startswith("full/") for k in plan.sources
    )
    args = plan.command.arguments
    assert float(args[args.index("--lambda") + 1]) == value
    assert "--fourier" in args and "--skip_fourier_wiener" not in args
    target = api._targets(plan.calibration, p)
    assert target == [("out/tomograms/rec_setB.mrc", "both", False)]


def test_split_input_and_reconstruction_order(tmp_path, project):
    member = publish(tmp_path / "halves", project)
    params = {
        "d": 8,
        "generate_split_tomograms": True,
        "optimisation_set": True,
        "do_proj": True,
        "thickness_proj": 2,
    }
    cfg = api.plan(project, member, api.KEY, params)
    assert len(cfg.inputs) == 11 and len(cfg.sources) == 8
    assert set(cfg.controls) == {"optimisation.star"}
    assert "--i" in cfg.command.arguments and "--t" not in cfg.command.arguments
    assert not any(k.startswith("full/") for k in cfg.sources)
    targets = api._targets(cfg.calibration, cfg.options)
    assert [(s, slab) for _, s, slab in targets] == [
        ("even", False),
        ("even", True),
        ("odd", False),
        ("odd", True),
    ]
    assert targets[-1][0] == "out/projections/rec_setB_half2.mrc"
    kept, scratch = api.space(member, api.KEY, params)
    raw = 4 * math.prod(XY)
    assert kept >= 2 * (2 * 1024 + raw * 9)
    assert scratch >= kept + 6 * (raw + 1024)


def write_map(path, voxels):
    z, y, x = voxels.shape
    header = bytearray(1024)
    struct.pack_into("<10i", header, 0, x, y, z, 2, 0, 0, 0, x, y, z)
    struct.pack_into(
        "<6f3i",
        header,
        40,
        x * PITCH,
        y * PITCH,
        z * PITCH if z > 1 else 1,
        90,
        90,
        90,
        1,
        2,
        3,
    )
    struct.pack_into(
        "<3f", header, 76, voxels.min(), voxels.max(), voxels.mean(dtype=float)
    )
    struct.pack_into("<i", header, 88, int(z > 1))
    header[208:216] = b"MAP DA\0\0"
    struct.pack_into("<f", header, 216, voxels.std(dtype=float))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + voxels.astype("<f4").tobytes())


def test_reader_and_original_failures(tmp_path, project):
    member = publish(tmp_path / "source", project)
    params = {
        "d": 8,
        "x0": 0.5,
        "y0": 0.5,
        "z0": 0.5,
        "no_weight": True,
        "do_proj": True,
        "thickness_proj": 2,
    }
    cfg = api.plan(project, member, api.KEY, params)
    log = """+ Reconstructing 1 tomograms:
- setB
Using a real-space back-projection algorithm
- applyWeight= 0
- applyPreWeight= 0
- FourierCrop= 0
- applyCtf= 0
doWiener= 1 with SNR= 10
Also making 2D projections
yum!
"""
    vol = tmp_path / "out/tomograms/rec_setB.mrc"
    proj = tmp_path / "out/projections/rec_setB.mrc"
    a = np.arange(8 * math.prod(XY), dtype=np.float32).reshape((8, *XY[::-1]))
    write_map(vol, a)
    write_map(proj, a[3:6].sum(axis=0, keepdims=True))
    r = cfg.read(tmp_path, log)
    assert r.algorithm == "real-space" and r.weighting == "none" and r.dc_removed
    assert r.input_origin_px == (0.5, 0.5, 0.5) and r.slab_z_inclusive == (3, 5)
    assert (
        r.products[0].pixel_sha256
        == hashlib.sha256(a.astype("<f4").tobytes()).hexdigest()
    )
    assert r.products[1].shape_xyz == (*XY, 1) and r.products[1].pitch_A == PITCH
    assert api.Result.model_validate_json(r.model_dump_json()) == r
    for text in (
        log.replace("yum!", ""),
        log.replace("setB", "setA"),
        log.replace("applyCtf= 0", "applyCtf= 1"),
    ):
        with pytest.raises(ValueError):
            cfg.read(tmp_path, text)
    write_map(proj, a[4:7].sum(axis=0, keepdims=True))
    with pytest.raises(ValueError, match="inclusive"):
        cfg.read(tmp_path, log)
    write_map(proj, a[3:6].sum(axis=0, keepdims=True))
    raw = vol.read_bytes()
    for offset, value in ((40, XY[0] * PITCH * 2), (216, 0.0)):
        modified = bytearray(raw)
        struct.pack_into("<f", modified, offset, value)
        vol.write_bytes(modified)
        with pytest.raises(ValueError, match="sampling|statistics"):
            cfg.read(tmp_path, log)
    vol.write_bytes(raw[:-4])
    with pytest.raises(ValueError, match="incomplete"):
        cfg.read(tmp_path, log)


def test_fourier_uses_unrounded_values_for_slab():
    # Double voxels and a float accumulator. The saved MRC rounds each voxel first.
    a = np.random.default_rng(640121).normal(size=(3, 11, 13))
    exact = np.zeros(a.shape[1:], dtype=np.float32)
    interval = api._Slab((13, 11, 8), True)
    single = api._Slab((13, 11, 8), False)
    for plane in a:
        exact = (exact + plane).astype(np.float32)
        interval.add(plane.astype(np.float32))
        single.add(plane.astype(np.float32))
    assert interval.matches(exact) and not single.matches(exact)
    assert single.matches(a.astype(np.float32).sum(axis=0))
    assert not interval.matches(exact[:, ::-1])
    assert not interval.matches(exact + a[1].astype(np.float32))
