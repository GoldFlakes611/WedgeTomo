"""Independent analytic projection controls for RELION STA."""

import math
import os
import subprocess
from pathlib import Path

import mrcfile
import numpy as np
import pytest
from test_sta_extraction import compare, native, preview, selected, submit, table

from wedgetomo import (
    sta_assets,
    sta_average,
    sta_jobs,
    sta_particles,
    sta_relion,
    storage,
)

FEATURES = (
    (5.75, 2, -1.5, 1, 1.48),
    (-3.3, 6.1, 3.8, 0.68, 1.86),
    (-3.5, -4.6, -4, 0.78, 1.27),
    (2.8, -5, 4.25, 0.47, 1.62),
    (-1, 1.5, -6.2, 0.33, 1.1),
)
PITCH = 4.0
SIZE = 32


def ry(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def matrix(angles):
    rot, tilt, psi = angles
    return rz(-psi) @ ry(-tilt) @ rz(-rot)


def markers():
    z, y, x = np.mgrid[-16:16, -16:16, -16:16]
    target = np.zeros_like(x, dtype=float)
    for dx, dy, dz, m, s in FEATURES:
        target += m * np.exp(
            -((x - dx) ** 2 + (y - dy) ** 2 + (z - dz) ** 2) / (2 * s * s)
        )
    return target, x * x + y * y + z * z <= 13**2


def signed_ctf(depth, focus, dose):
    f = np.fft.fftfreq(96, d=PITCH)
    q2 = f[:, None] ** 2 + f[None, :] ** 2
    d0 = np.full_like(q2, np.inf)
    d0[q2 > 0] = 0.245 * q2[q2 > 0] ** (-1.665 / 2) + 2.81
    lam = 12.2643247 / math.sqrt(300000 * (1 + 0.978466e-6 * 300000))
    gamma = (
        -math.pi * lam * (focus - depth * PITCH) * q2
        + 0.5 * math.pi * 2.7e7 * lam**3 * q2**2
        - math.asin(0.1)
    )
    return -np.sin(gamma) * np.exp(-0.5 * dose / d0)


def save(path, data, pitch=PITCH):
    with mrcfile.new(path) as f:
        f.set_data(data.astype("<f4"))
        f.voxel_size = pitch
        f.header.label[:] = b""
        f.header.nlabl = 0


def observation(i):
    center = np.array(
        [-240 + 96 * (i % 6), -120 + 80 * (i // 6), (7 * i) % 11 - 5], dtype=float
    )
    angles = (
        (137.508 * i) % 360 - 180,
        math.degrees(math.acos(1 - 2 * (i + 0.5) / 24)),
        (53 * i) % 360 - 180,
    )
    local = (10, 21, -8) if i % 3 == 0 else (0, 0, 0)
    shift = (2 * (-1) ** i, -1.0, 1.6)
    return center, angles, local, shift


def tilt_fixture(folder):
    folder.mkdir()
    group = dict(
        OpticsGroupName="group1",
        OpticsGroup=1,
        Voltage=300,
        SphericalAberration=2.7,
        AmplitudeContrast=0.1,
        TomoTiltSeriesPixelSize=PITCH,
    )
    (folder / "global.star").write_text(
        table(
            "global",
            [
                dict(
                    TomoName="A",
                    TomoTiltSeriesStarFile="views.star",
                    TomoSizeX=640,
                    TomoSizeY=384,
                    TomoSizeZ=96,
                    TomoTomogramBinning=1,
                    TomoHand=-1,
                    TomoImportFractionalDose=2,
                    **group,
                )
            ],
        )
    )
    rng = np.random.default_rng(77103)
    yy, xx = np.mgrid[-48:48, -48:48]
    frames = []
    for i, a in enumerate(range(-60, 61, 15)):
        name = f"tilt{i}.mrc"
        d = (16, 12, 8, 4, 0, 2, 6, 10, 14)[i]
        focus = 13600 + 100 * d
        camera = ry(a)
        image = rng.normal(0, 0.02, (384, 640))
        for j in range(24):
            center, angles, local, _ = observation(j)
            orient = camera @ matrix(local) @ matrix(angles)
            cx, cy, depth = camera @ center
            x, y = round(cx), round(cy)
            patch = np.zeros_like(xx, dtype=float)
            for dx, dy, dz, m, s in FEATURES:
                nx, ny, _ = orient @ (dx, dy, dz)
                patch += (
                    math.sqrt(2 * math.pi)
                    * s
                    * m
                    * np.exp(
                        -((xx + x - cx - nx) ** 2 + (yy + y - cy - ny) ** 2)
                        / (2 * s * s)
                    )
                )
            filtered = np.fft.ifft2(
                np.fft.fft2(patch) * signed_ctf(depth, focus, d)
            ).real
            image[y + 192 - 48 : y + 192 + 48, x + 320 - 48 : x + 320 + 48] -= filtered
        save(folder / name, image)
        frames.append(
            dict(
                MicrographName=name,
                MicrographPreExposure=d,
                TomoNominalStageTiltAngle=a,
                TomoNominalTiltAxisAngle=0,
                TomoNominalDefocus=-focus / 10000,
                DefocusU=focus,
                DefocusV=focus,
                DefocusAngle=0,
                PhaseShift=0,
                TomoXTilt=0,
                TomoYTilt=a,
                TomoZRot=0,
                TomoXShiftAngst=0,
                TomoYShiftAngst=0,
                OpticsGroup=1,
            )
        )
    (folder / "views.star").write_text(table("A", frames))
    rows = []
    for i in range(24):
        center, angles, local, shift = observation(i)
        xyz = center * PITCH + matrix(local) @ shift
        row = dict(
            TomoName="A",
            TomoParticleName=f"A/p{i}",
            OpticsGroup=1,
            RandomSubset=1 + i % 2,
        )
        for key, values, suffix in (
            ("CenteredCoordinate", xyz, "Angst"),
            ("Origin", shift, "Angst"),
            ("Angle", angles, ""),
            ("TomoSubtomogram", local, ""),
        ):
            for label, val in zip(
                "XYZ" if suffix else ("Rot", "Tilt", "Psi"), values, strict=True
            ):
                row[key + label + suffix] = val
        rows.append(row)
    (folder / "particles.star").write_text(
        "data_general\n\n_rlnTomoSubTomosAre2DStacks 0\n\n"
        + table("optics", [group])
        + table("particles", rows)
    )
    (folder / "set.star").write_text(
        "data_\n\n_rlnTomoParticlesFile particles.star\n_rlnTomoTomogramsFile global.star\n\n"
    )
    save(folder / "target.mrc", markers()[0])


def project(temp):
    source = temp / "native"
    tilt_fixture(source)
    root = temp / "project"
    storage.initialize(root, "chiral")
    origin = submit(root, selected(source))
    return source, root, origin


def direct(source, program, *args, timeout=180, environ=None):
    cmd = [str(Path(os.environ["WEDGE_STA_RELION"]) / ("relion_" + program)), *args]
    env = dict(os.environ, LD_LIBRARY_PATH=os.environ["WEDGE_STA_RELION_LIB"])
    env.update(environ or {})
    env["HOME"] = str(source)
    print(cmd, flush=True)
    subprocess.run(cmd, env=env, cwd=source, check=True, timeout=timeout)


def average(origin):
    spec = sta_average.Average(
        box=48, crop=32, symmetry="C1", options={"taper": 3.0, "SNR": 0.0}
    )
    return sta_jobs.request("relion-average", "A", {"series": origin}, spec)


def test_synthetic_coordinates(tmp_path):
    source, root, original = project(tmp_path)
    poses = sta_particles.load(root, original)
    assert sta_average.halves(poses) == {"1": 12, "2": 12}
    for i, row in enumerate(poses.rows.values()):
        center, angles, local, shift = observation(i)
        assert np.max(abs(np.array(row.position()) - center * PITCH)) < 1e-8
        assert np.max(abs(row.pose.matrix() - matrix(local) @ matrix(angles))) < 1e-10
        assert row.half == 1 + i % 2
    ids = list(poses.rows)
    row = poses.rows[ids[0]]
    duplicate = row.model_copy(
        update={
            "id": ids[1],
            "root": ids[1],
            "half": 2,
            "observations": poses.rows[ids[1]].observations,
        }
    )
    poses.rows[ids[1]] = duplicate
    with pytest.raises(ValueError, match="duplicate particle"):
        sta_average.halves(poses)


def test_reconstruction_memory():
    with pytest.raises(ValueError, match="accumulation memory"):
        sta_average.Average(box=512, crop=128, symmetry="C1", accumulation_gib=1)


def agreement(pixels):
    target, inside = markers()
    mirrored = np.roll(target[:, :, ::-1], 1, axis=2)
    good = np.corrcoef(target[inside], pixels[inside])[0, 1]
    wrong = np.corrcoef(mirrored[inside], pixels[inside])[0, 1]
    index = np.unravel_index(np.argmax(pixels), pixels.shape)
    peak = np.array(index[::-1]) - 16
    distance = np.linalg.norm(peak - np.array(FEATURES[0][:3]))
    print(
        "XYZ peak",
        peak,
        "displacement",
        distance,
        "correlation",
        good,
        "reflected",
        wrong,
    )
    assert good >= 0.65 and good - wrong >= 0.1 and distance <= 1.5


@native
@pytest.mark.integration
def test_reconstruct_particle(tmp_path):
    source, root, origin = project(tmp_path)
    recipe = average(origin)
    plan = preview(root, recipe)
    assert plan["counts"] == {"1": 12, "2": 12}
    assert plan["pitch_A"] == 4
    result = submit(root, recipe)
    direct(
        source,
        "tomo_reconstruct_particle",
        "--i",
        "set.star",
        "--o",
        "direct/",
        "--j",
        "1",
        "--j_in",
        "1",
        "--j_out",
        "1",
        "--mem",
        "1",
        "--b",
        "48",
        "--crop",
        "32",
        "--sym",
        "C1",
        "--taper",
        "3",
        "--SNR",
        "0",
    )
    moved = tmp_path / "moved"
    root.rename(moved)
    data = sta_relion.load(moved, result)
    assert (
        sta_particles.load(moved, result).rows == sta_particles.load(moved, origin).rows
    )
    assert len(data.maps) == 3
    first, second = sta_average.pair(data.maps)
    assert first.registration.half == 1 and second.registration.half == 2
    for name, asset in data.maps.items():
        assert sta_assets.load(moved, result, name=name) == asset
        path = asset.file.locate(moved, name)
        compare(path, source / "direct" / Path(name).name)
        with mrcfile.open(path) as image:
            agreement(image.data)
            with pytest.raises(AssertionError):
                agreement(np.roll(image.data[:, :, ::-1], 1, axis=2))
