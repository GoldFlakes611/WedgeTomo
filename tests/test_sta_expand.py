"""Native symmetry copies, shared images and a focused classification."""

from collections import Counter

import numpy as np
import pytest
from test_sta_average import matrix, observation
from test_sta_extraction import native, preview, submit
from test_sta_refine import case, mask, new, same

from wedgetomo import (
    relion_star,
    sta_assets,
    sta_expand,
    sta_jobs,
    sta_observations,
    sta_particles,
    sta_relion,
)


def check_orbit(before, after, children):
    assert len(after) == len(children) == 2 * len(before)
    assert not before.keys() & after.keys()
    assert Counter(v.parent for v in children.values()) == Counter(
        dict.fromkeys(before, 2)
    )
    error = 0
    for i, (key, original) in enumerate(before.items()):
        _, angles, local, _ = observation(i)
        rotation = matrix(local) @ matrix(angles)
        rows = [after[uid] for uid, copy in children.items() if copy.parent == key]
        assert len({v.operator for v in rows}) == 2
        for row in rows:
            assert (row.image, row.observations, row.half, row.root) == (
                original.image,
                original.observations,
                original.half,
                original.root,
            )
            assert np.linalg.norm(np.array(row.position()) - original.position()) < 1e-6
        for target in (rotation, rotation @ np.diag([-1, -1, 1])):
            error = max(
                error, min(np.max(abs(row.pose.matrix() - target)) for row in rows)
            )
    print("C2 orbit maximum matrix element error", error)
    assert error <= 1e-6


@native
@pytest.mark.integration
def test_expand_classify(tmp_path):
    root, data, ref = case(tmp_path, dont_apply_offsets=True)
    original = sta_particles.load(root, data).rows
    first = sta_jobs.request(
        "relion-expand", "A", {"data": data}, sta_expand.Expand(symmetry="C2")
    )
    template = preview(root, first)
    assert template["settings"]["sym"] == "C2"
    revision = submit(root, first)
    results = sta_relion.load(root, revision)
    before = sta_relion.load(root, data)
    assert results.reuse["incremental_image_bytes"] == 0
    expanded = sta_particles.load(root, revision).rows
    copies = results.particles.selection.copies
    check_orbit(original, expanded, copies)
    name = results.particle_file
    table = relion_star.read(results.tree.need(name).locate(root, name, verify=True))
    assert table["general"] == [before.general] and len(table["particles"]) == 48
    assert len({row["TomoParticleName"] for row in table["particles"]}) == 48
    for uid, row in expanded.items():
        parent = copies[uid].parent
        entry = results.entries[uid]
        assert entry.names() == before.entries[parent].names()
        assert entry.native_id == results.native_ids[uid]
        assert entry.row["RandomSubset"] == str(row.half)
    # The native command preserves the parent's particle name on both copies.
    output = results.provenance["settings"]["o"]
    expanded_raw = relion_star.read(
        results.tree.need(output).locate(root, output, verify=True)
    )["particles"]
    batch = sta_observations.select(root, {"data": data})
    replaced = [row.copy() for row in expanded_raw]
    replaced[1] = replaced[0].copy()
    with pytest.raises(ValueError, match="operator"):
        sta_expand.orbits(batch, replaced, 2)
    replaced = [row.copy() for row in expanded_raw]
    replaced[0]["RandomSubset"] = str(3 - int(replaced[0]["RandomSubset"]))
    with pytest.raises(ValueError, match="half"):
        sta_expand.orbits(batch, replaced, 2)
    bound = mask(root)
    plan = new(revision, ref, pins={"mask": bound})
    check = preview(root, plan)
    assert check["halves"] == {"1": 24, "2": 24}
    second = submit(root, plan)
    result = same(root, revision, second, fixed=True)
    opt = result.provenance["effective"]["optimiser"]
    assert result.tree.need(opt["SolventMaskName"]) == sta_assets.load(root, bound).file
    assert result.reuse["shared_bytes"] == results.reuse["shared_bytes"]
    assert len(result.provenance["effective"]["models"][0]["classes"]) == 2
    assert sta_particles.load(root, data).rows == original


def test_group_counts():
    assert [
        sta_expand.Expand(symmetry=g).size for g in ("C6", "D5", "T", "O", "I2")
    ] == [6, 10, 12, 24, 60]
    with pytest.raises(ValueError, match="point group"):
        sta_expand.Expand(symmetry="C1")
