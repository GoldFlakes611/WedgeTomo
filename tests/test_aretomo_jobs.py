"""Project-native AreTomo3 staging, input contracts and portable controls."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from entry_fixtures import PITCH, asset, mrc, sha, write
from test_intake import publish
from test_native_jobs import query, specimen

from wedgetomo import aretomo_jobs as at
from wedgetomo import aretomo_products as products
from wedgetomo import (
    job_workspace,
    metadata,
    native_profiles,
    profiles,
    requests,
    services,
    storage,
)


@pytest.mark.parametrize(
    "model,bad",
    [
        (at.Fit, {"patches": [1, 2]}),
        (at.Fit, {"correct_ctf": 1}),
        (at.Movies, {"correct_ctf": "yes"}),
        (at.Reconstruct, {"correct_ctf": [1, 15]}),
        (at.Fit, {"patches": [4, 5]}),
        (at.Fit, {"patches": [-1, -1]}),
        (at.Fit, {"patches": [0, 3]}),
        (at.Fit, {"dark_tolerance": 0.0}),
        (at.Fit, {"dark_tolerance": 1.0}),
        (at.Fit, {"thickness_px": 129}),
        (at.Fit, {"iterations": 3}),
        (at.Fit, {"projections_per_update": 2}),
        (at.Fit, {"recon_range_deg": [-40, 40]}),
        (at.Reconstruct, {"patches": [0, 0]}),
        (at.Reconstruct, {"algorithm": "SART", "iterations": 0}),
        (at.Reconstruct, {"algorithm": "SART", "recon_range_deg": [20, 20]}),
        (at.Reconstruct, {"algorithm": "SART", "recon_range_deg": [-100, 30]}),
        (at.Movies, {"motion_tolerance_px": -0.2}),
        (at.Movies, {"frame_reference": 0}),
        (at.Movies, {"split_volumes": False}),
        (at.Movies, {"kV": 0}),
    ],
)
def test_invalid_native_job_settings(model, bad):
    with pytest.raises(ValueError):
        model.model_validate(bad)


def test_native_modes_and_controls():
    for key in native_profiles.ARETOMO:
        profile = profiles.get(key)
        assert profile.coupled and profile.vram_mib > 0
        assert profile.producer == "AreTomo3"
        assert profile.demand()["gpus"] == 1
        names = native_profiles.roles(key)
        assert len(set(names)) == 4
        assert all(n.startswith(key.replace(".", "-")) for n in names)
        params = profile.parameters({})
        assert params["split_volumes"] == (key == at.MOVIES)
        assert "correction is off" in at.explanation(key, params)
        chosen = profile.parameters({"correct_ctf": True})
        assert chosen["correct_ctf"] and not params["correct_ctf"]
        disclosure = at.explanation(key, chosen)
        assert "low-pass" in disclosure and "15" in disclosure
        assert "attenuates fine detail" in disclosure
    p = at.Reconstruct(algorithm="SART", recon_range_deg=[-52, 52])
    note = at.explanation(at.RECONSTRUCT, p.model_dump(mode="json"))
    assert "iterative updates only" in note and "correction is off" in note
    assert "reuses" in note
    assert len(note) <= 400
    assert at.Fit(patches=[2, 4]).patches == [2, 4]
    assert at.Fit().patches == [0, 0]


@pytest.mark.parametrize(
    "depth,expected", [(100, 100), (128, 100), (202, 100), (204, 102), (256, 128)]
)
def test_preview_explains_binned_depth(depth, expected):
    args = at.Movies(
        binning=2,
        thickness_px=depth,
        algorithm="SART",
        recon_range_deg=[-50, 50],
        correct_ctf=True,
    )
    assert args.depth_px == expected
    info = at.explanation(at.MOVIES, args.model_dump(mode="json"))
    assert f"{expected} slices" in info and len(info) < 400
    assert at.Fit(binning=1, thickness_px=depth).depth_px == depth


@pytest.mark.parametrize("enabled", [False, True])
def test_reconstruction_session_checks_actual_lowpass(tmp_path, enabled):
    cfg = SimpleNamespace(
        options=at.Reconstruct(correct_ctf=enabled),
        cmd=2,
        voltage=300,
        cs_mm=2.7,
        amplitude=0.07,
        geometry=SimpleNamespace(pitch_A=4, axis_deg=11),
    )
    folder = tmp_path / "out"
    folder.mkdir()
    session = folder / "AreTomo3_Session.json"
    values = {
        "Cmd": 2,
        "Gpu": [0],
        "Serial": 0,
        "Resume": 0,
        "kV": 300,
        "Cs": 2.7,
        "AmpContrast": 0.07,
        "PixSize": 4,
        "SplitSum": 0,
        "Wbp": 1,
        "AtBin": [1, 0, 0],
        "VolZ": 128,
        "FlipVol": 1,
        "CorrCTF": [int(enabled), 15],
        "TiltAxis": [11, -1],
        "TiltCor": [0, 0],
    }
    data = {
        "software": {"name": "AreTomo3", "version": "version 2.2.2, build"},
        "parameters": values,
    }
    session.write_text(json.dumps(data))
    assert products._session(tmp_path, cfg) == (15 if enabled else None)
    for mismatch in ([int(not enabled), 15], [int(enabled), 25], [int(enabled)]):
        values["CorrCTF"] = mismatch
        session.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="session does not match"):
            products._session(tmp_path, cfg)


def test_no_substitution_for_missing_warp_partners(project, tmp_path):
    revision, m = specimen(project, tmp_path)
    for key in (at.FIT, at.RECONSTRUCT):
        with pytest.raises(ValueError):
            at.plan(project, m, key, {})
        view = services.preview(project, query(key, revision))
        assert not view.eligible
        assert view.status == "unsupported"


def test_original_movie_order_and_lossless_private_rows(project, tmp_path, monkeypatch):
    tf = pytest.importorskip("tifffile")
    pytest.importorskip("imagecodecs")
    folder = tmp_path / "original"
    folder.mkdir()
    y, x = np.indices((512, 512))
    gain = (0.8 + y * 0.0005 + x * 0.0002).astype("<f4")
    reference = dict(
        file=mrc(folder / "gain.mrc", gain),
        operation="multiply",
        transpose=False,
        flip_x=False,
        flip_y=False,
        oriented_sha256=sha(gain.tobytes()),
    )
    views, movies = [], []
    angles = (0, -4, 4, -8, 8, -12, 12, -16, 16, -20, 20)
    images = {}
    for i, angle in enumerate(angles):
        name = f"v{i:02d}"
        views.append(
            dict(
                id=name,
                acquisition=i + 1,
                section=i,
                tilt_deg=angle,
                exposure_e_A2=0.75,
                prior_e_A2=i * 0.75,
                exclusion=None,
            )
        )
        cube = np.stack([31 * y + 2 * x + i + j for j in range(3)]).astype("<u2")
        path = folder / (name + ".tif")
        tf.imwrite(
            path,
            cube,
            photometric="minisblack",
            compression="lzw",
            predictor=True,
            metadata=None,
            rowsperstrip=64,
        )
        images[name] = cube
        movies.append(dict(view=name, file=asset(path), frames=3, uniform_e_A2=0.25))
    source = dict(
        kind="movies",
        encoding="tiff-lzw-u16",
        xy=[512, 512],
        pitch_A=PITCH,
        sampling_note="Known synthetic pitch",
        axis_deg=12.0,
        views=views,
        movies=movies,
        gain=reference,
        optics=dict(voltage_kV=200.0, cs_mm=2.7, amplitude_contrast=0.08),
    )
    revision = publish(
        project,
        write(folder, dict(format="wedge.intake/1", series="setB", source=source)),
    )
    with storage.transaction(project, reading=True) as db:
        m = metadata.load(db, revision, "setB").members["setB"]
    with pytest.raises(ValueError, match="consecutive movies"):
        at.plan(project, m, at.MOVIES, {})
    with pytest.raises(ValueError, match="insufficient tilts"):
        at.plan(
            project,
            m,
            at.MOVIES,
            {"frame_reference": 2, "algorithm": "SART", "recon_range_deg": [0.1, 0.5]},
        )
    cfg = at.plan(project, m, at.MOVIES, {"frame_reference": 2})
    assert cfg.geometry.ranks(1) == (10, 8, 6, 4, 2, 1, 3, 5, 7, 9, 11)
    assert [u.acquisition for u in cfg.movies] == list(cfg.geometry.ranks(1))
    args = cfg.steps[0].argv
    assert args[args.index("-kV") + 1] == "200"
    assert args[args.index("-SplitSum") + 1] == "1"
    assert args[args.index("-FmDose") + 1] == "0.25"
    assert args[args.index("-FmRef") + 1] == "2"
    assert "out/movie_EVN_Vol.mrc" in cfg.steps[0].outputs
    work = tmp_path / "private"
    work.mkdir()
    target = SimpleNamespace(
        directory=work, root=project, expected={}, check=lambda: None
    )
    (work / "input").mkdir()
    name = "input/m02.tif"
    at.private_tiff(target, name, cfg.sources[name], 3)
    assert target.expected[name] == storage.digest(work / name)
    assert np.array_equal(tf.imread(work / name)[:, ::-1], images["v01"])
    assert np.array_equal(tf.imread(folder / "v01.tif"), images["v01"])
    assert cfg.controls["input/movie.mdoc"].index("TiltAngle = 0.0") < cfg.controls[
        "input/movie.mdoc"
    ].index("TiltAngle = -4.0")
    monkeypatch.delenv("WEDGE_AT_WORKER", raising=False)
    view = services.preview(project, query(at.MOVIES, revision, frame_reference=2))
    assert "relative shifts" in view.summary
    options = {"frame_reference": 2, "correct_ctf": True}
    alternate = query(at.MOVIES, revision, **options)
    requested = services.preview(project, alternate)
    assert at.CORRECTION_NOTE in requested.summary
    assert requested.effective["correct_ctf"] is True
    flags = at.plan(project, m, at.MOVIES, options).steps[0].argv
    assert flags[flags.index("-kV") + 1] == "200"
    assert flags[flags.index("-CorrCTF") + 1] == "1"
    assert flags[flags.index("-CorrCTF") + 2].startswith("-")


@pytest.mark.parametrize(
    "marker", [b"pT\xb2\x1f", b"\x80I\xbe\n", b"\xa0\x13\x15\x1a", b"N42", b"movie"]
)
def test_log_cleanup_and_portable_label(tmp_path, marker):
    d = tmp_path / "work"
    d.mkdir()
    info = d.stat()
    names = set(job_workspace.ARETOMO_AUXILIARY)
    names.add("input/movie.mdoc" if marker == b"movie" else "input/scene.mrc")
    plan = {
        "work_owner": {"work": {"device": info.st_dev, "inode": info.st_ino}},
        "working_files": sorted(names),
    }
    prefix = os.fsdecode(marker)
    log = d / "out" / (prefix + "_Log")
    log.mkdir(parents=True)
    neighbor = d / "out/lab_Log/lab_AT_GL.csv"
    neighbor.parent.mkdir()
    neighbor.write_bytes(b"unrelated")
    for suffix in ["MC_GL", "AT_GL", "AT_LT", "MC_LO"]:
        p = log / (prefix + "_" + suffix + ".csv")
        p.touch()
        assert products.log_key(str(p.relative_to(d))) == "logs/" + suffix + ".csv"
    job_workspace.retire(d, plan)
    assert not log.exists()
    assert neighbor.read_bytes() == b"unrelated"


def test_native_fitting_timeout_preserves_operator_cap():
    for key, expected in (
        (at.FIT, 1800),
        (at.MOVIES, 1800),
        (at.RECONSTRUCT, 120),
        ("aretomo3.global", 120),
    ):
        request = query(key, "a" * 32)
        assert request.timeout_s == expected
        raw = request.model_dump(mode="json")
        assert requests.Request.model_validate({**raw, "timeout_s": 45}).timeout_s == 45
        with pytest.raises(ValueError):
            requests.Request.model_validate({**raw, "timeout_s": 0})
