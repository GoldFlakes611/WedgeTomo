"""Native sphere sampling on an asymmetric landmark with a known radius."""

import os
import subprocess

import numpy as np
import pytest

from wedgetomo import (
    particles,
    relion_star,
    sta_denoise,
    sta_devices,
    sta_native,
    sta_spheres,
    storage,
)


def specimen():
    frame = particles.Frame.relion(
        "sample", "2" * 32, "vesicles", (128, 128, 128), 2.0, evidence="phantom"
    )
    subset = sta_spheres.Decision(
        display="sample.mrc",
        sha256="d" * 64,
        population="proteins",
        reason="manual shell",
        spacing_A=12.0,
        spheres=(
            sta_spheres.Sphere(
                id="one", center_xyz=(31.0, 33.0, 29.0), radius_px=12.0, half=2
            ),
        ),
    )
    return frame, subset


def test_sphere_convention():
    frame, decision = specimen()
    (shell,) = sta_spheres.geometry(decision, frame, 4.0, (64, 64, 64))
    assert (
        shell.center_A == (-2.0, 6.0, -10.0)
        and shell.radius_A == 48
        and shell.count == 206
    )
    with pytest.raises(ValueError, match="outside"):
        sta_spheres.geometry(decision, frame, 4.0, (32, 32, 32))


def test_bounded_training_config():
    board = sta_devices.Board(
        index=1,
        uuid="GPU-f67c847c-9134-4cbf-aa28-d962c7c2be2f",
        name="test",
        total_mib=8192,
        driver="test",
    )
    request = sta_devices.Request(layout=((1,),))
    binding = sta_devices.resolve(request, (board,))
    cfg = sta_denoise.Train(
        number_training_subvolumes=64,
        subvolume_sidelength=64,
        epochs=5,
        steps_per_epoch=24,
        batch_size=1,
        depth=2,
        devices=request,
    )
    data, training = sta_denoise.settings(cfg, "even.mrc", "odd.mrc", binding)
    assert (data["odd"], data["even"]) == (["odd.mrc"], ["even.mrc"])
    assert data["patch_shape"] == [64] * 3 and data["num_slices"] == 64
    assert data["n_normalization_samples"] == 6
    assert training["batch_size"] == 1 and training["gpu_id"] == [0]
    assert training["epochs"] * training["steps_per_epoch"] == 120


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_INTEGRATION") != "1",
    reason="pinned RELION and morphosamplers",
)
def test_native_fibonacci_normals(tmp_path):
    # An independent native control, no project inputs or WedgeTomo outputs.
    data = tmp_path / "global.star"
    data.write_text("""data_global

loop_
_rlnTomoName #1
_rlnTomoSizeX #2
_rlnTomoSizeY #3
_rlnTomoSizeZ #4
_rlnTomoTiltSeriesPixelSize #5
_rlnTomoTomogramBinning #6
sample 128 128 128 2 2
""")
    (tmp_path / "sample_spheres.star").write_text("""data_spheres

loop_
_rlnTomoName #1
_rlnCoordinateX #2
_rlnCoordinateY #3
_rlnCoordinateZ #4
_rlnSphereRadius #5
sample 31 33 29 12
""")
    executable, _ = sta_native.executable("relion_python_tomo_get_particle_poses")
    python, _ = sta_native.executable("python")
    command = [
        executable,
        "spheres",
        "--tilt-series-star-file",
        "global.star",
        "--annotations-directory",
        ".",
        "--output-directory",
        ".",
        "--spacing-angstroms",
        "12",
    ]
    subprocess.run(
        command,
        cwd=tmp_path,
        env=dict(
            os.environ,
            PATH=str(python.parent) + ":/usr/bin:/bin",
            PYTHONPATH=os.environ["WEDGE_RELION_SRC"],
            CUDA_VISIBLE_DEVICES="",
            HOME=str(tmp_path),
        ),
        check=True,
    )
    frame, decision = specimen()
    product = tmp_path / "particles.star"
    rows = relion_star.read(product)["particles"]
    assert len(rows) == 206
    points = np.array(
        [
            [float(row["CenteredCoordinate" + k + "Angst"]) for k in "XYZ"]
            for row in rows
        ]
    )
    expected_z = -10 + 48 * (1 - 2 * (np.arange(206) + 0.36) / (205 + 0.72))
    np.testing.assert_allclose(points[:, 2], expected_z, atol=0.001, rtol=0)
    shells = sta_spheres.geometry(decision, frame, 4.0, (64, 64, 64))
    picks, abs_error, normal = sta_spheres.check(
        rows, shells, frame, "proteins", "sampling", storage.digest(product)
    )
    print(
        "206 native poses, maximum absolute radius error A",
        abs_error,
        "normal vector discrepancy",
        normal,
    )
    assert abs_error <= 0.001 and normal <= 5.0e-6
    assert all(obs.half == 2 for obs in picks.picks.observations)
    rows[0]["AngleTilt"] = "0"
    with pytest.raises(ValueError, match="radial pose"):
        sta_spheres.check(
            rows, shells, frame, "proteins", "sampling", storage.digest(product)
        )
