"""Native initial models, classification, refinement and restart tests."""

import numpy as np
import pytest
from test_sta_average import FEATURES, project, save
from test_sta_extraction import extract, native, preview, submit

from wedgetomo import (
    sta_assets,
    sta_average,
    sta_jobs,
    sta_particles,
    sta_pixels,
    sta_refine,
    sta_relion,
    storage,
)


def registered(root, path, role="reference", **extra):
    reg = sta_assets.Registration(
        role=role,
        source="asymmetric phantom",
        frame="unit",
        origin="centered",
        hand="positive",
        evidence="XYZ reference grid centred on sample 16",
        **extra,
    )
    spec = sta_assets.Import(
        path=str(path), sha256=storage.digest(path), registration=reg, retain=True
    )
    return submit(root, sta_jobs.request("map-import", "A", {}, spec))


def case(tmp, rep="relion-stack2d", **options):
    source, root, original = project(tmp)
    spec = sta_pixels.Extract(
        representation=rep, box=48, crop=32, binning=1.0, min_frames=7, options=options
    )
    data = submit(root, extract(original, spec))
    reference = registered(root, source / "target.mrc")
    return root, data, reference


def new(
    data, reference=None, *, mode="classification", pins=None, options=None, **changes
):
    values = dict(
        pad=1, random_seed=741, zero_mask=True, flatten_solvent=True, tau2_fudge=4
    )
    if reference:
        values["ini_high"] = 24
    if mode == "classification":
        values.update(skip_align=True)
    if mode == "initial":
        values.update(
            auto_sampling=True,
            grad_ini_subset=12,
            grad_fin_subset=16,
            grad_write_iter=6,
        )
    if mode != "classification":
        values.update(oversampling=1, healpix_order=1, offset_range=2, offset_step=2)
    if mode == "auto":
        values.update(healpix_order=2, auto_local_healpix_order=2, sigma_ang=5)
    settings = dict(
        mode=mode,
        diameter_A=100.0,
        symmetry="C1",
        iterations=6 if mode == "initial" else 2,
        ranks=3 if mode == "auto" else 1,
        classes=2 if mode == "classification" else 1,
        options={**values, **(options or {})},
    )
    spec = sta_refine.Refine(**{**settings, **changes})
    links = dict(data=data, **(pins or {}))
    if reference:
        links["reference"] = reference
    return sta_jobs.request("relion-refine", "A", links, spec, timeout_s=240)


def restart(rev, iterations=3, **extra):
    spec = sta_refine.Restart(iterations=iterations, **extra)
    return sta_jobs.request(
        "relion-continue", "A", {"checkpoint": rev}, spec, timeout_s=240
    )


def same(root, data, other, *, fixed=False):
    before = sta_particles.load(root, data)
    after = sta_particles.load(root, other)
    assert before.rows.keys() == after.rows.keys()
    for uid, row in after.rows.items():
        src = before.rows[uid]
        assert (row.root, row.half, row.image) == (src.root, src.half, src.image)
        assert row.class_id is not None
        assert np.max(abs(np.asarray(row.xyz_A) - src.xyz_A)) < 0.001
        if fixed:
            assert np.max(abs(row.pose.matrix() - src.pose.matrix())) < 1e-5
            assert np.linalg.norm(np.asarray(row.position()) - src.position()) < 0.001
    result = sta_relion.load(root, other)
    assert result.reuse["incremental_image_bytes"] == 0 and result.reuse[
        "shared"
    ] == len(after.rows)
    assert not any(
        f.revision == other and f.kind in {"image", "weights"}
        for f in result.tree.files.values()
    )
    print(
        result.provenance["half_counts"],
        result.provenance["class_counts"],
        result.reuse,
    )
    return result


def mask(root):
    z, y, x = np.mgrid[-16:16, -16:16, -16:16]
    dx, dy, dz, *_ = FEATURES[0]
    pixels = (x - dx) ** 2 + (y - dy) ** 2 + (z - dz) ** 2 < 4**2
    file = root.parent / "mask.mrc"
    save(file, pixels)
    return registered(root, file, "mask")


@native
@pytest.mark.integration
def test_masked_restart(tmp_path):
    root, data, ref = case(tmp_path)
    bound = mask(root)
    plan = new(data, ref, pins={"mask": bound})
    first_view = tmp_path / "native/tilt0.mrc"
    held = first_view.rename(first_view.with_suffix(".held"))
    with pytest.raises(ValueError, match="missing view tilt0.mrc"):
        preview(root, plan)
    held.rename(first_view)
    # Only the first detector header is needed for extracted stacks.
    (tmp_path / "native/tilt8.mrc").unlink()
    template = preview(root, plan)
    assert template["assets"]["mask"]["revision"] == bound
    first = submit(root, plan)
    state = same(root, data, first, fixed=True)
    effective = state.provenance["effective"]
    assert effective["optimiser"]["DoSkipAlign"] == "1"
    mask_name = effective["optimiser"]["SolventMaskName"]
    assert state.tree.need(mask_name) == sta_assets.load(root, bound).file
    assert len(effective["models"][0]["classes"]) == 2
    with pytest.raises(ValueError, match="mismatched checkpoint"):
        preview(root, restart(first, checkpoint="old/run_it002_optimiser.star"))
    with pytest.raises(ValueError, match="no complete refinement checkpoint"):
        preview(root, restart(data))
    moved = tmp_path / "moved"
    root.rename(moved)
    second = submit(moved, restart(first))
    output = same(moved, data, second, fixed=True)
    assert output.provenance["continued"] == state.provenance["checkpoint"]["path"]
    assert output.provenance["effective"]["optimiser"]["CurrentIteration"] == "3"
    assert output.tree.need(mask_name) == state.tree.need(mask_name)


@native
@pytest.mark.integration
@pytest.mark.parametrize("rep", ["relion-stack2d", "relion-pseudo3d"])
def test_initial(tmp_path, rep):
    root, data, _ = case(tmp_path, rep)
    final = submit(
        root,
        new(
            data,
            mode="initial",
            symmetry="C2",
            align={"box_size": 24, "nr_uniform": 12, "select_largest_class": True},
        ),
    )
    result = same(root, data, final)
    initial = sta_assets.load(root, final, name=result.provenance["aligned_initial"])
    assert (
        initial.grid().angpix == 4.0 and initial.registration.applied_symmetry == "C2"
    )
    assert result.provenance["pose_symmetry"] == "C1"
    assert result.provenance["effective"]["optimiser"]["DoGradientRefine"] == "1"
    assert (
        len(
            [
                name
                for name in result.provenance["checkpoint"]["dependencies"]
                if "moment" in name
            ]
        )
        == 3
    )


@native
@pytest.mark.integration
def test_split_join(tmp_path):
    root, data, ref = case(tmp_path)
    first = submit(root, new(data, ref, mode="auto"))
    split = same(root, data, first)
    assert split.provenance["restartable"] and len(split.maps) == 2
    assert len(split.provenance["effective"]["models"]) == 2
    assert (
        split.curves
        and split.curves[0].half1 == sta_average.pair(split.maps)[0].file.sha256
    )
    moved = tmp_path / "moved"
    root.rename(moved)
    with pytest.raises(ValueError, match="rank count"):
        preview(moved, restart(first, force_converge=True))
    second = submit(moved, restart(first, force_converge=True, ranks=3))
    final = same(moved, data, second)
    one, two = sta_average.pair(final.maps)
    assert len(final.maps) == 3 and all(
        m.name.endswith("_unfil.mrc") for m in (one, two)
    )
    assert final.curves[0].half2 == two.file.sha256
    assert not final.provenance["restartable"]
    reference = next(n for n in final.maps if n.endswith("_class001.mrc"))
    classify = new(second, names={"reference": reference}, options={"ini_high": 24})
    selected = preview(moved, classify)
    assert selected["assets"]["reference"]["revision"] == second
    assert (
        selected["assets"]["reference"]["sha256"] == final.maps[reference].file.sha256
    )
    with pytest.raises(ValueError, match="joined optimiser"):
        preview(moved, restart(second, 4))


@native
@pytest.mark.integration
def test_gradient_unassigned_rows_keep_poses_not_old_classes(tmp_path):
    from wedgetomo import selections, sta_observations

    root, data, _ = case(tmp_path)
    prior = sta_particles.load(root, data)
    edit = selections.Edit(
        labels=dict.fromkeys(prior.rows, 5), reason="Class 5 in the preceding job"
    )
    labeled = submit(root, sta_jobs.request("select", "A", {"source": data}, edit))
    plan = new(
        data,
        mode="initial",
        iterations=4,
        pins={"particles": labeled},
        options=dict(
            grad_ini_subset=3, grad_fin_subset=3, grad_write_iter=4, oversampling=0
        ),
    )
    rev = submit(root, plan)
    result = sta_relion.load(root, rev)
    final = sta_particles.load(root, rev)
    unassigned = set(result.provenance["unassigned"])
    assert 12 <= len(unassigned) < 24
    assert final.rows.keys() == prior.rows.keys()
    for uid, row in final.rows.items():
        assert row.image == prior.rows[uid].image and row.half == prior.rows[uid].half
        if uid in unassigned:
            assert row.class_id is None and row.pose == prior.rows[uid].pose
            assert result.entries[uid].row["ClassNumber"] == "0"
        else:
            assert row.class_id == 1
    assert all(
        row.class_id == 5 for row in sta_particles.load(root, labeled).rows.values()
    )
    with pytest.raises(ValueError, match="invalid class assignment"):
        sta_observations.result_rows(
            sta_observations.select(root, {"data": data}),
            [e.row for e in result.entries.values()],
            1,
        )
