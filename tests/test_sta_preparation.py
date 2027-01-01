"""Independent angular, shift, pitch and display checks."""

from pathlib import Path

import mrcfile
import numpy as np
import pytest
from PIL import Image

from wedgetomo import sta_assets, sta_jobs, sta_views, storage
from wedgetomo import sta_preparation as prep


def test_centered_detector_inverse_and_pitch():
    # u=y+4, v=-x+2, so x=-v+2 and y=u-4. 1.5 A/px.
    row = dict(
        TomoNominalStageTiltAngle="-41.506",
        TomoYTilt="-40.5",
        TomoZRot="90",
        TomoXShiftAngst="3",
        TomoYShiftAngst="-6",
    )

    def discrepancy(**change):
        return prep._projection(
            {**row, **change}, "0 1 -1 0 4 2", -41.51, -39.3, 1.2, 1.5, (320, 512)
        )

    assert discrepancy() < 1e-10
    assert discrepancy(TomoYShiftAngst="6") == pytest.approx(8)
    with pytest.raises(ValueError, match="identity"):
        discrepancy(TomoNominalStageTiltAngle="41.506")
    with pytest.raises(ValueError, match="inclination"):
        discrepancy(TomoYTilt="-38.1")


def test_output_pitch_in_angstroms():
    recipe = prep.Reconstruction(width=4000, height=4000, depth=2000, pitch_A=10.0)
    assert recipe.shape(1.35) == (540, 540, 270)
    assert recipe.shape(1.379) == (552, 552, 275)
    with pytest.raises(ValueError, match="coarser"):
        recipe.shape(12.0)


def test_inspect_slice_layout_and_exclusive_output(tmp_path: Path):
    project = tmp_path / "project"
    storage.initialize(project, "view")
    path = tmp_path / "test.mrc"
    data = np.zeros((30, 48, 64), dtype=np.float32)
    data[6, 17, 38] = 4
    data[5, 24, 32] = 2
    with mrcfile.new(path) as f:
        f.set_data(data)
        f.voxel_size = 2.5
    spec = sta_assets.Import(
        path=str(path),
        sha256=storage.digest(path),
        registration=sta_assets.Registration(
            role="volume", source="phantom", evidence="test landmarks"
        ),
    )
    reply = sta_jobs.submit(project, sta_jobs.request("map-import", "test", {}, spec))
    assert reply["state"] == "succeeded", reply
    rev = reply["revision"]
    name = sta_assets.load(project, rev).name
    dest = tmp_path / "view.png"
    result = sta_views.render(
        project, rev, dest, names=[name], z=[6, 22], thickness=3, tile=64
    )
    assert result["panels"][0]["pitch_A"] == [2.5, 2.5, 2.5]
    assert result["panels"][1]["top_left"] == [64, 8]
    with Image.open(dest) as img:
        a = np.asarray(img)
        assert a[25, 38, 0] >= 254 and 126 <= a[32, 32, 0] <= 128
        assert not a[8:56, 64:, 0].any()
    with pytest.raises(FileExistsError):
        sta_views.render(project, rev, dest, names=[name])
    with pytest.raises(ValueError, match="outside"):
        sta_views.render(project, rev, tmp_path / "bad", names=[name], z=[30])
    assert not (tmp_path / "bad").exists()


def test_fiducial_settings_exclude_ignored_patch_thickness():
    assert prep.Fiducials(diameter_nm=10.0).prealignment_bin == 8
    with pytest.raises(ValueError, match="thickness_nm"):
        prep.Fiducials.model_validate(dict(diameter_nm=10.0, thickness_nm=150.0))


def test_stream_fiducial_stack_in_nominal_order(tmp_path):
    from hashlib import sha256

    frames = []
    data = {}
    for i, tilt in enumerate((22, -16, 0)):
        name = f"view{i}.mrc"
        image = np.arange(24, dtype="f4").reshape(4, 6) + i * 100
        with mrcfile.new(tmp_path / name) as f:
            f.set_data(image)
            f.voxel_size = 1.35
        frames.append(dict(MicrographName=name, TomoNominalStageTiltAngle=str(tilt)))
        data[name] = image
    folder = tmp_path / "batch"
    hashes = prep._stack_fiducials(
        tmp_path,
        folder,
        "test",
        frames,
        (6, 4),
        1.35,
        85.0,
        prep.Fiducials(diameter_nm=10.0),
        lambda: None,
    )
    assert (folder / "test.rawtlt").read_text().splitlines() == ["-16", "0", "22"]
    assert list(hashes) == ["view1.mrc", "view2.mrc", "view0.mrc"]
    with mrcfile.open(folder / "test.mrc") as m:
        assert m.data.shape == (3, 4, 6)
        assert float(m.voxel_size.x) == pytest.approx(1.35, abs=1e-6)
        for a, name in zip(m.data, hashes, strict=True):
            np.testing.assert_array_equal(a, data[name])
            assert sha256(a.tobytes()).hexdigest() == hashes[name]
    directive = (folder / "batchDirective.adoc").read_text()
    assert (
        "newstack.BinByFactor = 8" in directive and "copyarg.pixel = 0.135" in directive
    )
    with pytest.raises(ValueError, match="ambiguous"):
        prep._stack_fiducials(
            tmp_path,
            folder,
            "test",
            frames + frames[:1],
            (6, 4),
            1.35,
            85.0,
            prep.Fiducials(diameter_nm=10.0),
            lambda: None,
        )


@pytest.mark.parametrize("w,h", [(32, 44), (34, 46), (34, 44), (32, 46)])
def test_reduced_detector_sampling_preserves_center_and_removes_aliases(w, h):
    from wedgetomo import sta_sampling

    a, b = w - w % 4, h - h % 4
    y, x = np.mgrid[:h, :w]
    x, y = x - w // 2, y - h // 2

    def analytic(dx, dy):
        return (
            1.75
            + np.sin(2 * np.pi * (3 * dx / a + 2 * dy / b))
            + 0.35 * np.cos(2 * np.pi * (dx / a - 5 * dy / b))
        )

    raw = (
        analytic(x, y)
        + 0.4 * np.cos(2 * np.pi * x / 4)
        + 0.85 * np.sin(2 * np.pi * (a // 4 + 2) * x / a)
        + 0.7 * np.cos(2 * np.pi * (b // 4) * y / b)
        + 0.3 * np.sin(2 * np.pi * (b // 4 + 1) * y / b)
    )
    if w % 4:
        raw[:, [0, -1]] = 128
    if h % 4:
        raw[[0, -1], :] = -80
    reduced = sta_sampling.lower_resolution(raw.astype("f4"))
    assert reduced.dtype == np.float32 and reduced.shape == (b // 2, a // 2)
    vv, uu = np.mgrid[: b // 2, : a // 2]
    u, v = 2 * uu - a // 2, 2 * vv - b // 2
    expected = analytic(u, v)
    error = np.max(np.abs(reduced - expected))
    shift = np.max(abs(reduced - analytic(u + 1, v)))
    alias = np.max(abs(expected - raw[v + h // 2, u + w // 2]))
    print(
        "input grid",
        w,
        h,
        "max sample error",
        error,
        "offset",
        shift,
        "unfiltered",
        alias,
    )
    assert error <= 2e-5 < min(shift, alias)
    assert abs(reduced[b // 4, a // 4] - 2.10) < 2e-5
    with pytest.raises(ValueError, match="even"):
        sta_sampling.lower_resolution(raw[1:, :].astype("f4"))
