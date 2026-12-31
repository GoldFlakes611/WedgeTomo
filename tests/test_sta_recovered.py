"""Consume measured Stage 6 geometry and image records from a relocated project."""

import json
import os
import shutil

import mrcfile
import numpy as np
import pytest
from test_reconstruction_metadata import (
    DOSES,
    ORDER,
    PRIOR,
    SERIES,
    TILTS,
    run_tomogram,
    synthetic,
)
from test_sta_pytom import run

from wedgetomo import (
    intake,
    recovery,
    sta_assets,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_particles,
    sta_pixels,
    sta_pytom,
    sta_recovered,
    storage,
)


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_STA_PYTOM_CONTROL") != "1",
    reason="physical GPU and pinned PyTom, RELION",
)
def test_reopened_consumers(tmp_path):
    source = synthetic(tmp_path / "raw")
    before = tmp_path / "before"
    storage.initialize(before, "recovery")
    original = intake.ingest(
        before, source, expected=intake.preview(before, source)["receipt"]
    )
    r = run_tomogram(before, original["revision"])
    root = tmp_path / "moved"
    before.rename(root)
    shutil.rmtree(source.parent)
    rev = r.publication
    spec = sta_recovered.Source(convention="end")
    data = recovery.inspect(root, rev, SERIES)
    print("archive", data.archive, "volume", data.volume.asset)
    print("input", next(v for v in data.inputs.values() if v.kind == "view"))
    views = run(
        root, sta_jobs.request("relion-views", SERIES, {"reconstruction": rev}, spec)
    )
    tree = sta_files.tree(root, views)
    raw = [f for f in tree.files.values() if f.kind == "view"]
    assert len(raw) == 8 and all(f.revision != views for f in raw)
    pins = {"reconstruction": rev}
    z, y, x = np.mgrid[-8:9, -8:9, -8:9]
    r2 = x**2 + y**2 + z**2
    for role, pixels in [("template", -np.exp(-r2 / 5)), ("mask", r2 <= 49)]:
        path = tmp_path / f"{role}.mrc"
        with mrcfile.new(path) as f:
            f.set_data(pixels.astype("f4"))
            f.voxel_size = 4.0
        asset = sta_assets.Import(
            path=str(path),
            sha256=storage.digest(path),
            registration=sta_assets.Registration(
                role=role,
                source="known geometry",
                frame=SERIES,
                hand="positive",
                origin="centered",
                evidence="analytic phantom",
            ),
        )
        pins[role] = run(root, sta_jobs.request("map-import", SERIES, {}, asset))
    match = sta_pytom.Match(
        devices=sta_devices.Request(layout=((0,),), vram_mib=3072),
        population="blobs",
        reconstruction=spec,
        diameter_A=40.0,
        count=12,
        cutoff=0.0,
        angles_zxz_rad=((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    )
    with pytest.raises(ValueError, match="competing"):
        sta_jobs.preview(
            root,
            sta_jobs.request(
                "pytom-pick",
                SERIES,
                pins,
                match.model_copy(update={"tilt_range_deg": (-40, 40)}),
            ),
        )
    picked = run(
        root, sta_jobs.request("pytom-pick", SERIES, pins, match, timeout_s=240)
    )
    tree = sta_files.tree(root, picked)

    def read(name):
        return tree.files[name].locate(root, name).read_text()

    info = json.loads(read("PyTom/target_job.json"))
    ts = info["ts_metadata"]
    print("native job", ts)
    ids = [k for k in ORDER if k != 4]
    expected = [TILTS[ORDER.index(k)] + 0.25 for k in ids]
    assert np.allclose(ts["tilt_angles"], expected, rtol=1e-6)
    assert np.allclose(
        ts["dose_accumulation"], [PRIOR[k - 1] + DOSES[k - 1] for k in ids], rtol=1e-6
    )
    assert ts["defocus_handedness"] == -1 and ts["per_tilt_weighting"]
    for lens, k in zip(ts["ctf_data"], ids, strict=True):
        assert lens["defocus"] == pytest.approx((14200 + 100 * k) * 1e-10, abs=1e-12)
        assert lens["voltage"] == pytest.approx(300000)
        assert lens["phase_shift_deg"] == pytest.approx(15.0)
    observed = sta_particles.load(root, picked)
    for row in observed.rows.values():
        item = observed.sources[row.centre_from]
        xyz = 4 * np.array(item.observation.coordinates) - [126, 126, 62]
        assert np.allclose(row.xyz_A, xyz, atol=1e-6)
        assert not np.allclose(row.xyz_A, xyz - 2)
    spec = sta_pixels.Extract(
        representation="relion-stack2d", box=16, crop=12, binning=1.0, min_frames=2
    )
    final = run(
        root,
        sta_jobs.request(
            "relion-extract", SERIES, {"particles": picked, "series": views}, spec
        ),
    )
    results = sta_particles.load(root, final)
    print(len(results.rows), "extracted from", len(observed.rows))
    assert results.rows and results.rows.keys() <= observed.rows.keys()
    for uid, item in results.rows.items():
        assert item.image and item.xyz_A == pytest.approx(
            observed.rows[uid].xyz_A, abs=1e-4
        )
