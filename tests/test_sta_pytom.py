"""Known voxels and orientation in an independently generated matching volume."""

import math
import os

import mrcfile
import numpy as np
import pytest
from test_sta_extraction import create, extract, selected

from wedgetomo import (
    particles,
    selections,
    sta_assets,
    sta_devices,
    sta_jobs,
    sta_particles,
    sta_pixels,
    sta_pytom,
    storage,
)


def particle_maps():
    z, y, x = np.mgrid[-10:11, -10:11, -10:11]

    def motif(turn):
        delta = np.zeros(x.shape)
        for a, b, c, w, r in [
            (0, 0, 0, 1, 1.3),
            (4, 2, -1, 0.86, 1.25),
            (-2, -3, 3, 0.75, 1.42),
        ]:
            if turn == 1:
                a, b = -b, a
            if turn == 2:
                a, b, c = -b, -c, a
            delta += w * np.exp(
                -((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2) / (2 * r**2)
            )
        return delta

    template = motif(0)
    volume = np.random.default_rng(11).normal(0, 0.008, (64, 96, 96))
    for a, b, c, turn in [(29, 58, 36, 0), (61, 32, 26, 1), (58, 63, 41, 2)]:
        volume[c - 10 : c + 11, b - 10 : b + 11, a - 10 : a + 11] += motif(turn)
    return dict(volume=volume, template=template, mask=x**2 + y**2 + z**2 <= 9**2)


def run(root, job):
    result = sta_jobs.submit(root, job)
    if result["state"] != "succeeded":
        with storage.transaction(root, reading=True) as db:
            print(
                storage.one(
                    db, "SELECT content FROM logs WHERE attempt=?", result["attempt"]
                )[0][-4600:]
            )
    assert result["state"] == "succeeded", result["detail"]
    return result["revision"]


def request(tmp, root, **change):
    pins = {}
    for role, data in particle_maps().items():
        path = tmp / f"{role}.mrc"
        with mrcfile.new(path) as f:
            f.set_data(data.astype("<f4"))
            f.voxel_size = 3
        spec = sta_assets.Import(
            path=str(path),
            sha256=storage.digest(path),
            registration=sta_assets.Registration(
                role=role,
                source="simulated",
                frame="A",
                origin="centered",
                hand="positive",
                evidence="XYZ asymmetric landmark fixture",
            ),
        )
        pins[role] = run(root, sta_jobs.request("map-import", "A", {}, spec))
    opts = dict(
        devices=sta_devices.Request(layout=((0,),), vram_mib=3072),
        population="unit",
        tilt_range_deg=(-89.0, 89.0),
        diameter_A=42.0,
        count=3,
        cutoff=0.65,
        angles_zxz_rad=(
            (0.0, 0.0, 0.0),
            (math.pi / 2, 0.0, 0.0),
            (0.0, math.pi / 2, 0.0),
            (math.pi / 2, math.pi / 2, 0.0),
        ),
    )
    return sta_jobs.request(
        "pytom-pick", "A", pins, sta_pytom.Match(**{**opts, **change}), timeout_s=240
    )


def test_out_of_field_pick_range(tmp_path):
    root = tmp_path / "project"
    storage.initialize(root, "picks")
    job = request(tmp_path, root, tilt_range_deg=(30.0, 20.0))
    with pytest.raises(ValueError, match="tilt limits"):
        sta_jobs.preview(root, job)
    job = job.model_copy(update={"pins": {"volume": job.pins["volume"]}})
    with pytest.raises(ValueError, match="pin a tomogram"):
        sta_jobs.preview(root, job)


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_STA_PYTOM_CONTROL") != "1",
    reason="physical GPU and pinned PyTom environment",
)
def test_pytom_known_picks_and_relion(tmp_path):
    root = tmp_path / "project"
    storage.initialize(root, "picks")
    job = request(tmp_path, root)
    picks = run(root, job)
    snapshot = sta_particles.load(root, picks)
    expected = [(-57, 30, 12), (30, 45, 27), (39, -48, -18)]
    truth = [
        np.eye(3),
        np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]),
        np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    ]
    obs = sorted(snapshot.rows.values(), key=lambda r: r.xyz_A)
    print([(r.xyz_A, r.pose, r.id) for r in obs])
    assert len(obs) == 3
    for particle, pos, R in zip(obs, expected, truth, strict=True):
        assert particle.xyz_A == pos
        original = snapshot.sources[particle.centre_from].observation
        assert (
            original.template
            and original.score.value >= 0.65
            and original.score.definition == "PyTom LCCmax"
        )
        print("peak", original.coordinates, original.score, particle.pose.matrix())
        assert np.max(abs(particle.pose.matrix() - R)) < 2e-5
    assert np.max(abs(obs[-1].pose.matrix() - truth[-1].T)) > 1.0
    source = tmp_path / "source"
    source.mkdir()
    create(source, tilted_motifs=True)
    parent = run(root, selected(source))
    manual = particles.Picks(
        population="unit",
        frames={"A": next(iter(snapshot.sources.values())).frame},
        observations=(
            particles.Observation(
                source="hand",
                frame="A",
                row=0,
                native_id="B",
                units="centered-A",
                coordinates=(40.0, -48.0, -18.0),
            ),
        ),
    )
    more = run(
        root,
        sta_jobs.request("observations", "A", {"volume": job.pins["volume"]}, manual),
    )
    merge = selections.Edit(
        reason="one angstrom inclusive", distance_A=1.0, precedence=(picks, "hand")
    )
    united = run(
        root, sta_jobs.request("select", "A", {"native": picks, "manual": more}, merge)
    )
    joined = sta_particles.load(root, united)
    assert len(joined.rows) == 3 and len(joined.rows[obs[2].id].observations) == 2
    edit = selections.Edit(
        reason="separate landmarks",
        ids=(obs[2].id, obs[1].id, obs[0].id),
        halves={obs[1].id: 1, obs[0].id: 2, obs[2].id: 1},
    )
    subset = run(root, sta_jobs.request("select", "A", {"picks": united}, edit))
    settings = sta_pixels.Extract(
        representation="relion-stack2d", box=32, crop=24, binning=1.0, min_frames=2
    )
    revision = run(root, extract(parent, settings, subset))
    final = sta_particles.load(root, revision)
    assert set(final.rows) == set(snapshot.rows)
    for r, R in zip(obs, truth, strict=True):
        new = final.rows[r.id]
        assert np.linalg.norm(np.subtract(new.position(), r.xyz_A)) < 1e-4
        assert np.max(abs(new.pose.matrix() - R)) < 2e-5
        assert new.image and new.half == edit.halves[r.id]
        assert new.observations == joined.rows[r.id].observations
        assert snapshot.sources[r.centre_from] == final.sources[new.centre_from]
