"""Independent physical landmarks and half-set controls for the STA record."""

import math

import numpy as np
import pytest

from wedgetomo import particles as p

revision = "d" * 32


def frame():
    return p.Frame(
        series="TS1",
        reconstruction=revision,
        specimen="session-A",
        grid_crs=(40, 36, 28),
        axes_crs=(2, -1, 3),
        pitch_crs_A=(2, 3, 4),
        origin_A=(54, -40, -56),
        evidence="registered by landmarks",
    )


def test_registered_center_and_half_pixel():
    f = frame()
    for crs in ((7.25, 11, 24.75), (31, 12.5, 0.25), (1, 34, 9)):
        c, r, s = crs
        expected = np.array([54 - 3 * r, 2 * c - 40, 4 * s - 56])
        xyz = f.centered(crs, "voxel")
        assert np.max(abs(expected - xyz)) < 1e-10
        assert np.max(abs(f.voxel(xyz) - np.asarray(crs))) < 1e-10
        fractional = (c / 40, r / 36, s / 28)
        assert np.max(abs(expected - f.centered(fractional, "fraction"))) < 1e-10
        assert (
            np.linalg.norm(
                expected
                - f.model_copy(update={"axes_crs": (2, 1, 3)}).centered(crs, "voxel")
            )
            > 0.5
        )
    g = p.Frame.relion(
        "TS1", revision, "session-A", (45, 40, 31), 2.5, evidence="tilt geometry"
    )
    expected = np.array([-38.75, -20.0, 7.5])
    assert np.max(abs(expected - g.centered((7, 12, 18.5), "voxel"))) < 1e-10
    assert np.linalg.norm(expected - g.centered((7.5, 12.5, 19), "voxel")) > 0.5
    with pytest.raises(ValueError, match="distinct spatial axes"):
        p.Frame.model_validate({**f.model_dump(), "axes_crs": (1, 2, 2)})


def _turn(axis, deg):
    axis = np.eye(3)[axis]
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = math.radians(deg)
    return np.eye(3) + math.sin(a) * cross + (1 - math.cos(a)) * cross @ cross


def test_pose_order_and_shifts():
    # Independently rotate each Cartesian basis in local then specimen coordinates.
    local = _turn(2, 39) @ _turn(1, -71) @ _turn(2, -17)
    part = _turn(2, -8) @ _turn(1, -77) @ _turn(2, 50)
    pose = p.Pose(
        subtomogram_deg=(17, 71, -39), angles_deg=(-50, 77, 8), origin_A=(3, -7, 2)
    )
    a = pose.matrix()
    assert np.max(abs(a - local @ part)) < 1e-10
    assert np.linalg.norm(a - part @ local) > 0.05 and np.linalg.norm(a - a.T) > 0.05
    assert abs(np.linalg.det(a) - 1) < 1e-10
    xyz = (10, 18, -21)
    applied = pose.position(xyz)
    assert np.linalg.norm(xyz - local @ np.array([3, -7, 2]) - applied) < 1e-10
    assert np.linalg.norm(xyz + local @ np.array([3, -7, 2]) - applied) > 0.5
    assert np.linalg.norm(np.array(applied) - pose.position(applied)) > 0.5
    print(
        "rotation max",
        np.max(abs(a - local @ part)),
        "shift max Å",
        np.max(abs(xyz - local @ np.array([3, -7, 2]) - applied)),
    )


def test_id_join_halves_and_witnesses():
    o = p.Observation(
        source="picker-a",
        row=7,
        native_id="007",
        frame="lab",
        half=1,
        coordinates=(10, 20, 15),
        units="voxel",
    )
    q = p.Observation(
        source="picker-b",
        row=0,
        native_id="007",
        frame="lab",
        half=2,
        coordinates=(2, 7, 19),
        units="voxel",
        template="c" * 32,
        score=p.Score(value=0.5, definition="correlation"),
        native={"extra": "n"},
    )
    picks = p.Picks(
        population="particles", frames={"lab": frame()}, observations=(o, q)
    )
    u, v = p.from_picks(p.Picks.model_validate_json(picks.model_dump_json()))
    assert u.pose is None and u.id != v.id and u.observations != v.observations
    halves = p.halves((u, v), required=True)
    assert (v, u) == p.from_picks(picks.model_copy(update={"observations": (q, o)}))
    assert p.halves((v, u), halves) == halves
    copy = u.model_copy(update={"id": "0" * 32, "operator": "C2/1"})
    assert len(p.halves((v, u, copy), halves)) == 3
    with pytest.raises(ValueError, match="conflicting half-sets"):
        p.halves((u, copy.model_copy(update={"half": 2})))
    with pytest.raises(ValueError, match="changed half-set"):
        p.halves((v.model_copy(update={"half": 1}),), halves)
    with pytest.raises(ValueError, match="conflicting half-sets"):
        p.halves(
            (
                v,
                u.model_copy(
                    update={"observations": (*u.observations, *v.observations)}
                ),
            )
        )
    with pytest.raises(ValueError, match="missing half-set"):
        p.halves((u.model_copy(update={"half": None}),), required=True)
    sel = p.Selection(
        population="particles",
        parents=(revision,),
        ids=(v.id,),
        inherited={v.id: revision},
        excluded=(p.Exclusion(id=u.id, reason="filter"),),
        reason="small selection",
    )
    assert p.Selection.model_validate_json(sel.model_dump_json()) == sel
    with pytest.raises(ValueError, match="contradictory"):
        p.Selection.model_validate({**sel.model_dump(), "ids": (u.id, v.id)})
