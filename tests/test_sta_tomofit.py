"""Matched RELION detector corrections, fitted motion and new extraction."""

import mrcfile
import numpy as np
import pytest
from test_sta_average import agreement, average, direct, project, save
from test_sta_extraction import extract, native, preview, submit
from test_sta_postprocess import mask_map, options
from test_sta_refine import new, registered

from wedgetomo import (
    relion_star,
    sta_assets,
    sta_average,
    sta_files,
    sta_jobs,
    sta_native,
    sta_particles,
    sta_pixels,
    sta_relion,
    sta_tomofit,
    sta_update,
)

CTF = {
    "do_defocus": True,
    "do_reg_defocus": True,
    "lambda": 0.1,
    "d0": -3000.0,
    "d1": 3000.0,
    "do_scale": True,
    "per_frame_scale": True,
}
MOTION = {"r": 5, "motion": True, "s_vel": 0.2, "s_div": 5000.0, "it": 12}


def job(recon, post, mask, *, polish=False, box=48, extra=None):
    params = sta_tomofit.Fit(
        box=box, options={**(MOTION if polish else CTF), **(extra or {})}
    )
    return sta_jobs.request(
        "relion-polish" if polish else "relion-ctf-refine",
        "A",
        dict(average=recon, post=post, mask=mask),
        params,
        timeout_s=180,
    )


def process(root, recon, mask):
    spec = sta_jobs.request(
        "relion-postprocess", "A", dict(halves=recon, mask=mask), options()
    )
    return submit(root, spec)


def check_against_control(tmp, root, rev, average_id, post, mask, polish=False):
    source = sta_relion.load(root, average_id)
    out = sta_relion.load(root, rev)
    sta_files.export(root, average_id, tmp)
    fsc = sta_relion.load(root, post).provenance["fsc"]
    sta_files.export(root, post, tmp / "Post", [fsc])
    sta_files.export(root, mask, tmp / "Mask")
    one, two = sta_average.pair(source.maps)
    tool = "tomo_align" if polish else "tomo_refine_ctf"
    opts = (
        "--r 5 --motion --s_vel 0.2 --s_div 5000 --it 12"
        if polish
        else "--do_defocus --do_reg_defocus --lambda 0.1 --d0 -3000 --d1 3000 --do_scale --per_frame_scale"
    )
    env = sta_native.relion(sta_native.command(tool), delegates=("gs",)).env
    direct(
        tmp,
        tool,
        "--i",
        source.optimisation_set,
        "--ref1",
        one.name,
        "--ref2",
        two.name,
        "--fsc",
        "Post/" + fsc,
        "--mask",
        "Mask/map.mrc",
        "--b",
        "48",
        "--j",
        "1",
        "--o",
        "Direct/",
        *opts.split(),
        environ=env,
    )
    expected = relion_star.read(tmp / "Direct/tomograms.star")["global"][0]
    table = relion_star.read(tmp / expected["TomoTiltSeriesStarFile"])["A"]
    actual = sta_relion.series_source(root, rev).geometry["A"]
    assert actual.global_row["TomoHand"] == expected["TomoHand"]
    assert [float(row["MicrographPreExposure"]) for row in actual.views] == [
        16,
        12,
        8,
        4,
        0,
        2,
        6,
        10,
        14,
    ]
    assert [v["MicrographName"] for v in actual.views] == [
        f"tilt{i}.mrc" for i in range(9)
    ]
    for k in (*sta_update.ANGLES, *sta_update.TRANSLATION, *sta_update.FOCUS):
        bound = (
            1e-5
            if k == "CtfScalefactor"
            else 1e-4
            if k in sta_update.ANGLES + ("DefocusAngle",)
            else 0.001
        )
        error = max(
            abs(float(g[k]) - float(h[k]))
            for g, h in zip(table, actual.views, strict=True)
        )
        print(tool, k, "largest native difference", error)
        assert error <= bound
    if polish:
        control = sta_pixels.tracks(tmp / "Direct/motion.star")
        points = sta_pixels.tracks(
            out.tree.need(out.motion).locate(root, out.motion, verify=True)
        )
        assert points.keys() == control.keys() == set(out.native_ids.values())
        diff = []
        for k, rows in points.items():
            assert len(rows) == 9 and sta_pixels.shift(rows[4]) == (0.0, 0.0, 0.0)
            diff.extend(
                np.linalg.norm(np.subtract(sta_pixels.shift(v), sta_pixels.shift(w)))
                for v, w in zip(rows, control[k], strict=True)
            )
        print("trajectory max XYZ error Å", max(diff))
        assert max(diff) <= 0.001
        particles = relion_star.read(tmp / "Direct/particles.star")["particles"]
        names = {v["TomoParticleName"]: v for v in particles}
        group = sta_particles.load(root, rev)
        for k, row in group.rows.items():
            expected = names[out.native_ids[k]]
            xyz, _ = sta_relion.coordinates(expected)
            assert np.linalg.norm(np.subtract(row.position(), xyz)) <= 0.001
            assert row.pose.origin_A == (0.0, 0.0, 0.0)
        # Truncate one trajectory in the disposable native control.
        track = tmp / "Direct/motion.star"
        last = track.read_text().rstrip().splitlines()
        track.write_text("\n".join(last[:-1]) + "\n")
        other = tmp / "incomplete"
        sta_files.export(root, rev, other)
        (other / out.motion).write_bytes(track.read_bytes())
        from test_sta_extraction import selected

        with pytest.raises(ValueError, match="trajectory|trajectories"):
            failed = sta_jobs.submit(root, selected(other, out.optimisation_set))
            if failed["state"] == "failed":
                raise ValueError(failed["detail"])
            preview(root, average(failed["revision"]))


def compare_map(root, rev):
    data = sta_relion.load(root, rev)
    chosen = data.maps[data.provenance["reference"]]
    agreement(mrcfile.read(chosen.file.locate(root, chosen.name, verify=True)))


@native
@pytest.mark.integration
def test_detector_fit_polish_and_regeneration(tmp_path):
    source, root, origin = project(tmp_path)
    extraction = sta_pixels.Extract(
        binning=1.0,
        representation="relion-stack2d",
        box=48,
        crop=32,
        min_frames=7,
        options={"dont_apply_offsets": True},
    )
    images = submit(root, extract(origin, extraction))
    before = sta_particles.load(root, images).rows
    first = submit(root, average(images))
    _, tight = mask_map(root, source, "unit")
    z, y, x = np.mgrid[-16:16, -16:16, -16:16]
    broad = source / "align.mrc"
    save(broad, np.clip((15 - np.sqrt(x * x + y * y + z * z)) / 3, 0, 1))
    mask = registered(root, broad, "soft-mask")
    fsc = process(root, first, tight)
    with pytest.raises(ValueError, match="smaller"):
        preview(root, job(first, fsc, mask, box=24))
    with pytest.raises(ValueError, match="frequency"):
        preview(root, job(first, fsc, mask, extra={"kmin": 5.0}))
    wrong = source / "wrong.mrc"
    save(wrong, mrcfile.read(broad), pitch=3.0)
    with pytest.raises(ValueError, match="sampling"):
        preview(root, job(first, fsc, registered(root, wrong, "soft-mask")))
    request = job(first, fsc, mask)
    template = preview(root, request)
    assert template["half_counts"] == {"1": 12, "2": 12}
    assert template["mask"] == sta_assets.load(root, mask).file.sha256
    corrected = submit(root, request)
    check_against_control(tmp_path / "direct-ctf", root, corrected, first, fsc, mask)
    a = sta_relion.load(root, corrected)
    assert a.provenance["geometry"]["A"]["max_abs_defocus_change_A"] > 0
    assert not a.motion
    assert all(not v.image for v in sta_particles.load(root, corrected).rows.values())
    assert preview(root, extract(corrected, extraction))["reuse"]["write"] == 24
    second = submit(root, average(corrected))
    compare_map(root, second)
    with pytest.raises(ValueError, match="same reconstruction"):
        preview(root, job(second, fsc, mask, polish=True))
    post = process(root, second, tight)
    spec = job(second, post, mask, polish=True)
    prior = preview(root, spec)["motion_prior"]["A"]
    assert prior["velocity_px_per_frame"] == 0.1
    assert prior["divergence_px"] == 2500.0
    absolute = job(second, post, mask, polish=True, extra={"abs_params": True})
    assert preview(root, absolute)["motion_prior"]["A"]["divergence_px"] == 1250.0
    with pytest.raises(ValueError, match="outside the executable profile"):
        preview(root, job(second, post, mask, polish=True, extra={"aniso": True}))
    fitted = submit(root, spec)
    check_against_control(
        tmp_path / "direct-motion", root, fitted, second, post, mask, True
    )
    b = sta_relion.load(root, fitted)
    assert b.provenance["motion"]["samples"] == 24 * 9
    assert b.provenance["motion"]["max_shift_A"] > 0
    assert b.provenance["geometry"]["A"]["max_abs_shift_change_A"] > 0
    assert b.history[:-1] == a.history
    assert sta_particles.load(root, images).rows == before
    reference = registered(root, source / "target.mrc")
    with pytest.raises(ValueError, match="match the extracted observation"):
        preview(root, new(images, reference, pins={"particles": fitted}))
    third = submit(root, average(fitted))
    compare_map(root, third)
    redo = extract(fitted, extraction)
    why = preview(root, redo)["reuse"]
    assert why["write"] == 24 and why["shared"] == 0
    print("renewal", next(iter(why["reason"].values())))
    renewed = submit(root, redo)
    after = sta_particles.load(root, renewed).rows
    assert before.keys() == after.keys()
    assert all(
        v.image.revision == renewed and v.half == before[k].half
        for k, v in after.items()
    )
    assert preview(root, redo)["reuse"]["write"] == 0
    assert preview(root, extract(origin, extraction))["reuse"]["write"] == 0


def test_invalid_detector_fit_options():
    for values, polish in (
        (dict(do_defocus=True, d0=1.0, d1=-3.0), False),
        (dict(do_scale=True, per_frame_scale=True, per_tomogram_scale=True), False),
        (dict(shift_only=True, motion=True), True),
        (dict(s_vel=0.3), True),
        (dict(r=0), True),
    ):
        with pytest.raises(ValueError):
            sta_tomofit.Fit(box=48, options=values).arguments(polish)
