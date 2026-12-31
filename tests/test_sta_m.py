"""Independent M transfer checks on labelled off-axis particles and tilt images."""

import math

import numpy as np
import pytest
from test_sta_average import matrix

from wedgetomo import particles as p
from wedgetomo import selections, sta_devices
from wedgetomo import sta_m_native as mn
from wedgetomo import sta_m_tables as mt
from wedgetomo import warp_geometry as geom


def example():
    frame = p.Frame.relion(
        "series_A", "1" * 32, "sample", (80, 96, 64), 1.25, evidence="synthetic XYZ"
    )
    picks = p.Picks(
        population="test",
        frames={"base": frame},
        observations=tuple(
            p.Observation(
                source="fixture",
                row=i,
                native_id=f"row-{i}",
                frame="base",
                coordinates=point,
                units="centered-A",
                pose=p.Pose(
                    subtomogram_deg=(90.0, 0.0, 0.0),
                    angles_deg=(0.0, 90.0, 0.0),
                    origin_A=(1.5, -2.0, 0.5),
                ),
                half=i + 1,
            )
            for i, point in enumerate([(8.0, -4.0, 7.0), (-3.0, 6.0, -5.0)])
        ),
    )
    return frame, selections.resolve("a" * 32, selections.Population(picks=picks), {})


def mfile(path, changes=None, *, samples=1):
    frame, data = example()
    uid, second = data.rows
    rows = []
    for key, xyz, half in [
        (uid, (60.0, 57.5, 46.5), 1),
        (second, (49.0, 67.5, 34.5), 2),
    ]:
        rec = {}
        for i in range(1, samples + 1):
            for name, x in zip(("X", "Y", "Z"), xyz, strict=True):
                rec[f"wrpCoordinate{name}{i}"] = x
            for name, x in zip(("Rot", "Tilt", "Psi"), (0, 90, 90), strict=True):
                rec[f"wrpAngle{name}{i}"] = x
        rec.update(
            wrpRandomSubset=half,
            wrpSourceName="series_A.tomostar",
            wrpSourceHash="_id-12",
            wedgeParticleId=key,
        )
        rows.append(rec)
    columns = list(rows[0])
    if changes:
        rows[0].update(changes)
    path.write_text(
        "\ndata_\n\nloop_\n"
        + "".join(f"_{k} #{i}\n" for i, k in enumerate(columns, 1))
        + "".join(
            " ".join(str(row[k]) for k in columns) + "\n" for row in reversed(rows)
        )
    )
    return frame, data


@pytest.mark.parametrize("inverted", [False, True])
def test_landmarks_projection_and_half_identity(tmp_path, inverted):
    path = tmp_path / "particles.star"
    frame, group = mfile(path)
    uid, second = group.rows
    # Local axes act on a shift of (1.5, -2, .5) as (-2, -1.5, .5).
    # The two noncommuting right-angle rotations cycle x -> z, y -> x, z -> y.
    basis = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)
    centered = np.array([10.0, -2.5, 6.5])
    bridge = tmp_path / "translated.star"
    bridge.write_bytes(mt.bridge(frame, group))
    first, other = mt.table(bridge)
    assert first["wedgeParticleId"] == uid and other["wedgeParticleId"] == second
    assert first["rlnRandomSubset"] == "1" and other["rlnRandomSubset"] == "2"
    assert not any("Origin" in k for k in first)
    raw = [float(first[f"rlnCoordinate{k}"]) for k in "XYZ"]
    np.testing.assert_allclose(raw, [48, 46, 37.2], rtol=0, atol=1e-9)
    euler = [float(first[f"rlnAngle{k}"]) for k in ("Rot", "Tilt", "Psi")]
    np.testing.assert_allclose(matrix(euler), basis, rtol=0, atol=1e-9)
    parsed = mt.read_particles(path, "_id-12", frame, group, 1, stationary=True)
    assert tuple(parsed) == (second, uid)
    recovered = mt.delta(frame, parsed[uid][0])
    assert recovered.image == "invalidated" and recovered.pose.origin_A is None
    np.testing.assert_allclose(recovered.xyz_A, centered, rtol=0, atol=1e-9)
    model = geom.Geometry(
        pitch_A=1.25,
        level_deg=(0.0, 0.0),
        inverted=inverted,
        rows=tuple(
            geom.Row(
                source=geom.Binding(
                    id=str(i),
                    name=f"view{i}",
                    source_section=i,
                    acquisition=1 - i,
                    nominal_deg=ang,
                    axis_deg=0.0,
                    prior_e_A2=2.0 * (1 - i),
                    dose_e_A2=2.0,
                    plane_sha256=str(i) * 64,
                ),
                tilt_deg=ang,
                axis_deg=0.0,
                offset_A=(1.0, -2.0),
                enabled=True,
                mean_um=2.0,
                split_um=0.2,
                azimuth_deg=17.0,
                phase_pi=0.0,
            )
            for i, ang in enumerate([-30.0, 30.0])
        ),
    )
    points = np.array([[0, 0, 0], [3, 0, 0], [0, -5, 0], [0, 0, 7]], float)
    for i, sign in enumerate([-1, 1]):
        observed = []
        for x, y, z in points:
            physical = recovered.xyz_A + matrix(recovered.pose.angles_deg) @ np.array(
                [x, y, z]
            )
            result = model.project(str(i), tuple(physical))
            u, v, w = 10 + y, -2.5 + z, 6.5 + x
            cosine = math.sqrt(3) / 2
            depth = (sign * 0.5 * u + cosine * w) * (-1 if inverted else 1)
            np.testing.assert_allclose(
                result.detector_A,
                [cosine * u - sign * 0.5 * w + 1, v - 2],
                rtol=0,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                result.defocus_uv_A, [21000 + depth, 19000 + depth], rtol=0, atol=1e-5
            )
            observed.append(
                [*result.detector_A, result.depth_A * (-1 if inverted else 1)]
            )
        # Recover geometric depth separately from the optical sign.
        assert np.linalg.det(np.subtract(observed[1:], observed[0])) == pytest.approx(
            -105, abs=1e-5
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"wrpCoordinateX1": 60.625},
        {"wrpCoordinateY1": 59},
        {"wrpCoordinateZ1": 33.5},
        {"wrpAnglePsi1": -90},
        {"wrpRandomSubset": 2},
        {"wrpSourceHash": "_wrong"},
        {"wrpSourceName": "different.tomostar"},
        {"wrpCoordinateZ1": "NaN"},
        {"wedgeParticleId": "0" * 32},
    ],
)
def test_unregistered_physical_changes(tmp_path, changes):
    path = tmp_path / "particles.star"
    frame, group = mfile(path, changes)
    with pytest.raises(ValueError):
        mt.read_particles(path, "_id-12", frame, group, 1, stationary=True)


def test_truncated_and_duplicate(tmp_path):
    path = tmp_path / "particles.star"
    frame, group = mfile(path)
    first, second = group.rows
    bad = path.read_text().replace(first, second)
    for payload in [bad, bad[:-45]]:
        path.write_text(payload)
        with pytest.raises(ValueError):
            mt.read_particles(path, "_id-12", frame, group, 1, stationary=False)


def test_temporal_records_do_not_collapse(tmp_path):
    path = tmp_path / "particles.star"
    frame, group = mfile(
        path, {"wrpCoordinateY2": 58.5, "wrpAngleTilt2": 92}, samples=2
    )
    with pytest.raises(ValueError, match="fields"):
        mt.read_particles(path, "_id-12", frame, group, 1, stationary=False)
    with pytest.raises(ValueError, match="changed"):
        mt.read_particles(path, "_id-12", frame, group, 2, stationary=True)
    track = mt.read_particles(path, "_id-12", frame, group, 2, stationary=False)[
        next(iter(group.rows))
    ]
    assert [v.xyz_A[1] for v in track] == [57.5, 58.5]
    assert [v.angles_deg[1] for v in track] == [90, 92]


def test_invalid_refinement_requests():
    gpu = sta_devices.Request()
    for options in [
        dict(iterations=0, particles=True),
        dict(exhaustive=True),
        dict(image_warp=(3, 0)),
        dict(first_iteration_fraction=0.001),
        dict(ctf_batch=0),
    ]:
        with pytest.raises(ValueError):
            mn.Refine(devices=gpu, **options)
