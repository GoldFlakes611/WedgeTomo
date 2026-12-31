"""Independent physical pose residuals at nonzero origins and local axes."""

import math

import numpy as np
import pytest
from test_sta_average import PITCH, matrix, observation, rz
from test_sta_extraction import native, submit
from test_sta_refine import case, new, same

from wedgetomo import particles, selections, sta_jobs, sta_particles


def rotation_error(a, b):
    return math.degrees(math.acos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))


def errors(root, rev):
    result = []
    rows = sta_particles.load(root, rev)
    for uid, particle in rows.rows.items():
        i = int(rows.sources[particle.centre_from].observation.native_id.split("/p")[1])
        xyz, ang, local, _ = observation(i)
        target = matrix(local) @ matrix(ang)
        pose = particle.pose
        basis = matrix(pose.subtomogram_deg)
        rotation = basis @ matrix(pose.angles_deg)
        shift = basis @ np.asarray(pose.origin_A)

        residual = np.asarray(particle.xyz_A) - PITCH * xyz

        res = [
            rotation_error(target, rotation),
            np.linalg.norm(residual - shift) / PITCH,
            rotation_error(target, rotation @ rz(90)),
            np.linalg.norm(residual + shift) / PITCH,
        ]
        print(uid, i, "deg,offset,wrong-deg,negated-shift", *res)
        result.append(res)
    print("median", np.median(result, axis=0), "max", np.max(result, axis=0))
    return np.median(result, axis=0)


@native
@pytest.mark.integration
@pytest.mark.parametrize("defer", [False, True])
def test_local_search_recovery(tmp_path, defer):
    root, data, reference = case(tmp_path, dont_apply_offsets=defer)
    poses = {}
    for i, (uid, row) in enumerate(sta_particles.load(root, data).rows.items()):
        a, b, c = row.pose.angles_deg
        sign = [1 if i & (1 << k) else -1 for k in range(4)]
        x, y, z = row.pose.origin_A
        poses[uid] = particles.Pose(
            subtomogram_deg=row.pose.subtomogram_deg,
            angles_deg=(a, b, c + 15 * sign[0]),
            origin_A=(x + 4.8 * sign[1], y + 4.0 * sign[2], z + 2.5 * sign[3]),
        )
    edit = selections.Edit(
        poses=poses, reason="Perturb the initial poses for a local search"
    )
    seeds = submit(root, sta_jobs.request("select", "A", {"source": data}, edit))
    initial = errors(root, seeds)
    assert initial[0] > 12 and initial[1] > 1.5
    plan = new(
        data,
        reference,
        mode="auto",
        pins={"particles": seeds},
        iterations=3,
        options=dict(ini_high=16, sigma_ang=8.0, offset_range=3.0, offset_step=1.5),
    )
    fitted = submit(root, plan)
    same(root, data, fitted)
    final = errors(root, fitted)
    assert final[0] <= 12 and final[1] <= 1.5 and final[2] > 12
    if defer:
        assert final[3] > final[1] + 0.5
