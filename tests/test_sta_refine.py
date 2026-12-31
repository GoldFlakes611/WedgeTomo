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
    file = effective["optimiser"]["OrientSamplingStarFile"]
    sampling = state.tree.need(file).locate(moved, file, verify=True)
    held = sampling.rename(tmp_path / "temporarily offline.star")
    try:
        with pytest.raises(ValueError, match="missing .*sampling.*restore"):
            preview(moved, restart(first))
        # A fresh classification uses the observation set independently.
        assert preview(moved, plan)["reuse"]["shared"] == 24
    finally:
        held.rename(sampling)
    second = submit(moved, restart(first))
    output = same(moved, data, second, fixed=True)
    assert output.provenance["continued"] == state.provenance["checkpoint"]["path"]
    assert output.provenance["effective"]["optimiser"]["CurrentIteration"] == "3"
    assert output.tree.need(mask_name) == state.tree.need(mask_name)


@native
@pytest.mark.integration
def test_manual_sampling_continuation(tmp_path):
    root, data, ref = case(tmp_path)
    job = new(
        data,
        ref,
        options=dict(
            skip_align=False,
            healpix_order=1,
            sigma_ang=11.0,
            oversampling=0,
            offset_range=1.0,
            offset_step=1.0,
            norm=True,
            scale=True,
        ),
    )
    assert preview(root, job)["native_overrides"].keys() == {"norm", "scale"}
    initial = submit(root, job)
    first = same(root, data, initial)
    settings = first.provenance["effective"]
    assert settings["sampling"]["HealpixOrder"] == "1"
    assert float(settings["sampling"]["OffsetRange"]) == 4
    assert settings["optimiser"]["DoCorrectNorm"] == "0"
    assert settings["optimiser"]["DoCorrectScale"] == "0"
    new_grid = dict(healpix_order=2, offset_range=1.5, offset_step=0.75)
    final = submit(root, restart(initial, options=new_grid))
    second = same(root, data, final)
    updated = second.provenance["effective"]["sampling"]
    print("manual sampling", settings["sampling"], updated)
    assert updated["HealpixOrder"] == "2"
    assert float(updated["OffsetRange"]) == 6
    assert float(updated["OffsetStep"]) == 3
    assert sta_relion.load(root, initial).provenance["effective"] == settings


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
    with pytest.raises(ValueError, match="manual sampling"):
        preview(moved, restart(first, options={"offset_step": 1.25}, ranks=3))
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


@pytest.mark.parametrize("spa", [True, False])
@pytest.mark.parametrize("assigned", [True, False])
def test_warp_pose_edit_on_fixed_pixels(spa, assigned):
    from wedgetomo import maps, selections, sta_files
    from wedgetomo import particles as p
    from wedgetomo import sta_observations as o

    uid = "a" * 32
    labels = dict(
        ParticleName=uid,
        TomoParticleName=uid,
        RandomSubset="1",
        ClassNumber="1" if assigned else "0",
    )
    original = p.Particle(
        id=uid,
        root=uid,
        observations=(uid,),
        centre_from=uid,
        pose_from=uid,
        specimen="core",
        population="core",
        series="S",
        xyz_A=(20.0, 40.0, 60.0),
        half=1,
        pose=p.Pose(
            subtomogram_deg=(90.0, 0.0, 0.0),
            angles_deg=(0.0, 90.0, 0.0),
            origin_A=(3.0, 5.0, 7.0),
        ),
    )
    edited = original.model_copy(
        update={"pose": original.pose.model_copy(update={"origin_A": (1.0, 2.0, 4.0)})}
    )
    assert original.position() == (15.0, 43.0, 53.0)
    row = o._warp_row(labels, edited, spa, original.position())
    if not spa:
        assert sta_relion.coordinates(row) == ((15.0, 43.0, 53.0), "centered-A")
    pose = sta_relion.pose(row)
    assert pose.origin_A == (-3.0, 2.0, -3.0)
    assert np.allclose(pose.matrix() @ [1, 2, 3], [2, 3, 1], atol=1e-8, rtol=0)
    data = sta_relion.Dataset(
        tree=sta_files.Tree(files={}),
        origin="WarpTools ts_export_particles",
        representation="warp-volume3d" if spa else "warp-stack2d",
    )
    batch = o.Batch(
        data,
        "b" * 32,
        selections.Resolved("core", {uid: edited}, {}),
        "c" * 32,
        maps.Grid(shape_xyz=(64, 64, 64), angpix=4.0),
        {},
        [],
        {uid: row},
        None if spa else b"virtual",
        {uid: original.position()},
    )
    _, changes = o.result_rows(batch, [row], 1, gradient=not assigned)
    update = changes[uid]
    assert update.class_id == (1 if assigned else "unassigned")
    assert update.xyz_A == original.position()
    assert update.pose.position(update.xyz_A) == (18.0, 41.0, 56.0)
    assert np.allclose(update.pose.matrix() @ [1, 2, 3], [2, 3, 1], atol=1e-8, rtol=0)


@native
@pytest.mark.integration
def test_pseudo_volume_has_a_fixed_local_frame(tmp_path):
    from wedgetomo import particles as p
    from wedgetomo import selections

    root, data, ref = case(tmp_path, "relion-pseudo3d")
    uid = next(iter(sta_particles.load(root, data).rows))
    edit = selections.Edit(
        poses={uid: p.Pose(subtomogram_deg=(0.0, 90.0, 0.0))},
        reason="Change baked local frame",
    )
    changed = submit(root, sta_jobs.request("select", "A", {"particles": data}, edit))
    with pytest.raises(ValueError, match="changed local frame"):
        preview(root, new(data, ref, pins={"particles": changed}))
