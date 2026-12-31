"""Acquisition controls for WedgeTomo's pinned RELION SerialEM route."""

import os
import shutil

import mrcfile
import numpy as np
import pytest

from wedgetomo import (
    projects,
    relion_motion,
    relion_star,
    sta_files,
    sta_jobs,
    sta_movies,
    storage,
)


def acquisition(tmp_path, *, large=False, blank=False):
    source = tmp_path / "raw"
    source.mkdir()

    def link(path):
        return sta_movies.Input(path=str(path), sha256=storage.digest(path))

    movies = []
    text = (
        "PixelSpacing = 8.0\nImageFile = TS_1.mrc\nImageSize = 32 32\nDataMode = 1\n\n"
    )
    for k, number in enumerate([1, 2, 0, 3] if blank else [1, 2, 0]):
        path = source / f"TS_1_{number:03d}.mrc"
        with mrcfile.new(path) as out:
            rng = np.random.default_rng(k)
            shape = (1088, 1024) if large else (64, 64)
            sample = rng.normal(0, 1, (4, *shape))
            if large:
                sample += rng.normal(0, 2, shape)
            if blank and number == 1:
                sample[1::2] = 0
            out.set_data(sample.astype("f4"))
            out.voxel_size = 0.675 if large else 2.0
        movies.append(link(path))
        text += (
            f"[ZValue = {k}]\nTiltAngle = {3 - k * 3}\n"
            f"SubFramePath = C:\\Data\\{path.name}\n"
            f"NumSubFrames = 4\nDateTime = 30-Nov-15  15:00:0{number}\n"
            "StagePosition = 1.5 -2.7\nTargetDefocus = -2.0\nExposureDose = 0\n\n"
        )
    doc = source / "TS_1.mrc.mdoc"
    doc.write_text(text)
    return sta_movies.Acquisition(
        mdoc=link(doc),
        movies=tuple(movies),
        calibration=sta_movies.Calibration(
            pitch_A=0.675 if large else 2.0,
            axis_deg=85.0,
            dose_e_A2=3.0,
            voltage_kV=300.0,
            spherical_aberration_mm=2.7,
            amplitude_contrast=0.1,
            defocus_hand=-1,
            evidence="known detector",
        ),
    )


def test_date_not_angle_and_missing_input(tmp_path):
    data = acquisition(tmp_path)
    ledger = sta_movies.read(data, "TS_1")
    assert ledger.grid_xy == (64, 64)
    assert [x.section for x in ledger.exposures] == [2, 0, 1]
    assert [x.prior_e_A2 for x in ledger.exposures] == [0, 3, 6]
    with pytest.raises(ValueError, match="series disagree"):
        sta_movies.read(data, "TS_2")
    with pytest.raises(ValueError, match="missing or duplicate"):
        sta_movies.read(data.model_copy(update={"movies": data.movies[1:]}), "TS_1")
    movie = data.movies[0].source()
    movie.write_bytes(movie.read_bytes()[:-1])
    with pytest.raises(ValueError, match="truncated"):
        sta_movies.read(data, "TS_1")


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_INTEGRATION") != "1", reason="pinned Python SerialEM importer"
)
def test_registered_external_and_managed_inputs(tmp_path):
    inputs = acquisition(tmp_path)
    root = tmp_path / "project"
    storage.initialize(root, "example")
    recipe = sta_jobs.request("relion-import", "TS_1", {}, inputs)
    result = sta_jobs.submit(root, recipe)
    assert result["state"] == "succeeded", result["detail"]
    published = result["revision"]
    original = sta_jobs.inspect(root, published)
    assert original.result["history"] == ["import"]
    assert len(projects.inspect(root)["external"]) == 4
    moved = tmp_path / "moved"
    shutil.move(root, moved)
    tree = sta_files.tree(moved, published)
    paths = tree.inputs(moved, verify=True)
    assert len(paths) == 6 and len([f for f in tree.files.values() if f.external]) == 4
    assert paths["Import/tilt_series.star"].is_relative_to(moved)
    dest = tmp_path / "user"
    sta_files.export(moved, published, dest)
    with pytest.raises(FileExistsError):
        sta_files.export(moved, published, dest)
    for name, ref in tree.files.items():
        assert storage.digest(dest / name) == ref.sha256
        assert not (dest / name).is_symlink()
    series = relion_star.read(dest / "Import/tilt_series/TS_1.star")["TS_1"]
    assert [float(q["MicrographPreExposure"]) for q in series] == [0, 3, 6]
    assert [float(q["TomoNominalStageTiltAngle"]) for q in series] == [-3, 3, 0]
    movie = inputs.movies[0].source()
    movie.unlink()
    assert sta_jobs.inspect(moved, published) == original
    assert tree.preview(moved, ["Import/tilt_series.star"]) == []
    assert "missing movie" in tree.preview(moved)[0]
    table = tmp_path / "tables"
    sta_files.export(moved, published, table, ["Import/tilt_series.star"])
    assert (table / "Import/tilt_series.star").read_bytes() == (
        dest / "Import/tilt_series.star"
    ).read_bytes()
    with pytest.raises(ValueError, match="missing movie"):
        sta_files.export(moved, published, tmp_path / "another")
    motion = sta_jobs.request(
        "relion-motion",
        "TS_1",
        {"series": published},
        relion_motion.Options(bin_factor=2, even_odd_split=True),
    )
    assert (
        "missing movie"
        in sta_jobs.preview(moved, motion)["product"]["metadata"]["preview"]["blocked"][
            0
        ]
    )
    with pytest.raises(ValueError, match="missing movie"):
        sta_jobs.plan(moved, motion)


def test_frequency_crop_does_not_change_image_pitch():
    assert relion_motion.spectrum_pitch(3710, 1.35) == pytest.approx(5008.5 / 3578)
    assert relion_motion.spectrum_pitch(512, 1.35) == pytest.approx(691.2 / 494)
    assert relion_motion.spectrum_pitch(512, 2.0) == 2.0


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_INTEGRATION") != "1", reason="real movie correction"
)
@pytest.mark.parametrize("blank", [False, True])
def test_motion_spectrum_ctf_chain(tmp_path, blank):
    from wedgetomo import sta_preparation as prep

    root = tmp_path / "project"
    storage.initialize(root, "estimates")

    def perform(name, params, previous=None):
        recipe = sta_jobs.request(
            name, "TS_1", {"series": previous} if previous else {}, params
        )
        result = sta_jobs.submit(root, recipe)
        assert result["state"] == "succeeded", result["detail"]
        return result["revision"]

    imported = perform("relion-import", acquisition(tmp_path, large=True, blank=blank))
    cfg = relion_motion.Options(
        bin_factor=2, even_odd_split=True, grouping_for_ps=2, ps_size=256
    )
    corrected = perform("relion-motion", cfg, imported)
    state = sta_jobs.inspect(root, corrected).result
    assert state["pitch_A"] == 1.35
    assert state["parameters"]["spectrum_A"] == pytest.approx(691.2 / 494)
    with pytest.raises(ValueError, match="applied steps"):
        sta_jobs.preview(
            root, sta_jobs.request("relion-motion", "TS_1", {"series": corrected}, cfg)
        )
    fitted = perform("relion-ctf", prep.Ctf(Box=256), corrected)
    if blank:
        key = "frames/TS_1_001.mrc"
        # RELION splits by zero-based frame index. Frames 1 and 3 were blank.
        assert state["quality"][key]["flat_products"] == ["odd"]
        with pytest.raises(ValueError, match="empty motion products"):
            sta_jobs.preview(
                root,
                sta_jobs.request(
                    "tilt-selection",
                    "TS_1",
                    {"series": fitted},
                    prep.Review(reason="all", excluded={}),
                ),
            )
        reviewed = perform(
            "tilt-selection",
            prep.Review(reason="inspect splits", excluded={key: "flat odd split"}),
            fitted,
        )
        data = sta_jobs.inspect(root, reviewed).result
        assert [r["prior_e_A2"] for r in data["acquisition"]["exposures"]] == [
            0,
            3,
            6,
            9,
        ]
        assert data["excluded"] == {key: "flat odd split"}
        return
    removed = "frames/TS_1_000.mrc"
    select = sta_jobs.request(
        "tilt-selection",
        "TS_1",
        {"series": fitted},
        prep.Review(reason="small control", excluded={removed: "test"}),
    )
    with pytest.raises(ValueError, match="three or more"):
        sta_jobs.preview(root, select)
    selected = perform(
        "tilt-selection",
        prep.Review(reason="retain simulated views", excluded={}),
        fitted,
    )
    result = sta_jobs.inspect(root, selected).result
    assert result["history"][-3:] == ["motion", "ctf-estimate", "selection"]
    assert len(result["quality"]) == 3
    from wedgetomo import sta_sampling

    recipe = sta_sampling.Sampling(reason="limit native stack footprint")
    derivative = perform("relion-sample", recipe, selected)
    resized = sta_jobs.inspect(root, derivative).result
    assert resized["pitch_A"] == 2.7
    assert resized["history"][-1] == "detector-bin2"
    assert resized["next_operations"] == ["relion-align"]
    assert resized["tree"]["files"].items() >= result["tree"]["files"].items()
    assert sum(n.startswith("Sampled/frames/") for n in resized["tree"]["files"]) == 9
    with pytest.raises(ValueError, match="applied steps"):
        sta_jobs.preview(
            root,
            sta_jobs.request("relion-sample", "TS_1", {"series": derivative}, recipe),
        )


def test_flat_split_is_review_only(tmp_path):
    from wedgetomo import relion_movie

    name = "empty_EVN.mrc"
    with mrcfile.new(tmp_path / name) as image:
        image.set_data(np.zeros((16, 12), dtype="f4"))
        image.voxel_size = 1.35
    _, flat = relion_movie.inspect_image(tmp_path, name, (12, 16), 1.35)
    assert flat
    with pytest.raises(ValueError, match="flat RELION image"):
        relion_movie.image(tmp_path, name, (12, 16), 1.35)
    with mrcfile.open(tmp_path / name, mode="r+") as image:
        image.data[0, 0] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        relion_movie.inspect_image(tmp_path, name, (12, 16), 1.35)
