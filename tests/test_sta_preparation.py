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
    assert prep.Fiducials(diameter_nm=10.0).model_dump() == {"diameter_nm": 10.0}
    with pytest.raises(ValueError, match="thickness_nm"):
        prep.Fiducials.model_validate(dict(diameter_nm=10.0, thickness_nm=150.0))
