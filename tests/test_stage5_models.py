"""Independent physical tests for the versioned analytical inputs."""

import math

import numpy as np
import pytest

from wedgetomo import models as m
from wedgetomo.fields import Block
from wedgetomo.interpolation import Axis


def close(actual, expected, atol=1e-10):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def axis(*values):
    return Axis(
        knots=values,
        domain=(values[0], values[-1]),
        basis="linear" if len(values) > 1 else "constant",
    )


@pytest.fixture
def spatial():
    # Explicit coefficients. Evaluate independent analytical basis functions in tests.
    x = (-18.0, -4.0, 1.0, 19.0)
    y = (-12.0, -8.0, 14.0)
    t = (0.0, 0.25, 1.0)
    tt, yy, xx = np.meshgrid(t, y, x, indexing="ij")
    dx = 0.1 * xx * yy - tt * 0.4 + 0.17 * yy
    dy = xx * tt - (xx - yy) * 0.25 + 0.41
    uv = np.stack((dx + 11500, dy + 12900), axis=-1)
    f = Block.pack(np.stack((dx, dy), axis=-1), ("time", "y", "x", "xy"), "Å")
    d = Block.pack(uv, ("time", "y", "x", "UV"), "Å")
    a = m.Grid(
        block=f.spec.id,
        components="xy",
        time=axis(*t),
        time_unit="normalized",
        x_A=axis(*x),
        y_A=axis(*y),
    )
    b = m.Grid(
        block=d.spec.id,
        components="UV",
        time=axis(*t),
        time_unit="normalized",
        x_A=axis(*x),
        y_A=axis(*y),
    )
    return {f.spec.id: f, d.spec.id: d}, a, b


def test_motion_and_optics_at_nodes_and_inside(spatial):
    blocks, a, b = spatial
    trajectory = m.Motion(global_grid=a, direction="subtract-from-raw")
    focus = m.Defocus(surface=b, azimuth_deg=24.0, phase_rad=0.12)
    for t in (0.0, 0.125, 0.25, 0.6875, 1.0):
        for x in (-18.0, 1.75, 6.0, 19.0):
            for y in (-12.0, -1.0, 13.0, 14.0):
                # Multilinear polynomials are exact on any rectilinear grid.
                u = y * (x / 10 + 0.17) - 0.4 * t
                v = x * (t - 0.25) + 0.25 * y + 0.41
                disp = trajectory.displacement(blocks, (x, y), t)
                close(disp, (-u, -v))
                for deg, expected in (
                    (24.0, 11500 + u),
                    (114.0, 12900 + v),
                    (69.0, 12200 + 0.5 * (u + v)),
                ):
                    close(focus.directional_A(blocks, (x, y), t, deg), expected)
    assert np.linalg.norm(np.array(disp) - (u, v)) > 1.0
    for xy, t in (((19.001, 0.0), 0.5), ((3.0, 14.1), 0.75), ((4.0, 4.0), 1.00001)):
        with pytest.raises(ValueError, match="domain"):
            a.at(blocks, xy, t)
    for axes, unit in (
        (("time", "y", "x", "xy"), "nm"),
        (("time", "x", "y", "xy"), "Å"),
    ):
        bad = Block.pack(blocks[a.block].decode(), axes, unit)
        with pytest.raises(ValueError, match="grid shape"):
            a.model_copy(update={"block": bad.spec.id}).at(
                {bad.spec.id: bad}, (0.0, 0.0), 0.5
            )
    with pytest.raises(ValueError, match="U and V"):
        m.Defocus(surface=a, azimuth_deg=1.0)


def test_local_and_global_motion_are_composed(spatial):
    blocks, a, _ = spatial
    coeff = Block.pack(np.array([[[[2.0, -1.0]]]]), ("time", "y", "x", "xy"), "Å")
    blocks[coeff.spec.id] = coeff
    s = Axis(knots=(0.0,), domain=(-25.0, 25.0), basis="constant")
    local = m.Grid(
        block=coeff.spec.id,
        components="xy",
        time=axis(0),
        time_unit="static",
        y_A=s,
        x_A=s,
    )
    motion = m.Motion(global_grid=a, local_grid=local, direction="add-to-raw")
    close(motion.displacement(blocks, (0.0, 0.0), 1.0), (1.6, -0.59))
    with pytest.raises(ValueError, match="local motion"):
        m.Motion(
            global_grid=a,
            local_grid=local.model_copy(update={"time_unit": "s"}),
            direction="add-to-raw",
        )


def test_affine_anisotropic_patch_composition_and_inverse():
    source = m.Plane(frame="raw", xy=(15, 12), principal_A=(2.0, 4.0), angle_deg=45.0)
    target = m.Plane(
        frame="aligned", xy=(16, 11), principal_A=(0.5, 2.0), angle_deg=0.0
    )
    # Pitch tensor [[3,-1],[-1,3]]. Raw (10,3.5) is displacement (3,-2).
    close(source.physical((10.0, 3.5)), (11.0, -9.0))
    close(source.index((11.0, -9.0)), (10.0, 3.5))
    affine = m.Alignment(
        source=source,
        target=target,
        matrix=(0.0, -1.0, 1.0, 0.25),
        pivot_A=(1.0, -1.0),
        offset_A=(2.0, -3.0),
    )
    # M @ (10,-8)=(8,8); then pivot and offset give (11,4) Å.
    q = affine.forward({}, (10.0, 3.5))
    close(q, (29.5, 7.0))
    close(affine.inverse(q), (10.0, 3.5))
    assert math.dist(q, (29.5, 8.0)) > 0.5
    for uv in ((0.0, 0.0), (7.0, 5.5), (14.0, 11.0), (1.125, 7.25)):
        close(affine.inverse(affine.forward({}, uv)), uv)
    bad = affine.model_dump()
    bad.update(matrix=(1.0, 2.0, 2.0, 4.0))
    with pytest.raises(ValueError, match="singular"):
        m.Alignment.model_validate(bad)
    coeff = Block.pack(
        np.asarray(
            [[0.1, 1], [0.5, 0.2], [0.0, -2], [0.3, 0], [0.7, 0.25], [0.25, -0.4]]
        ),
        ("term", "xy"),
        "Å",
    )
    patch = m.Patch(
        coefficients=coeff.spec.id,
        origin_A=(1.0, 1.0),
        scale_A=(5.0, 10.0),
        x_domain_A=(-14.0, 11.0),
        y_domain_A=(-9.0, 21.0),
    )
    local = affine.model_copy(update={"residual": patch})
    # Source field index (2,-1), delta=(.1+1+1.2-1.4+.25,1+.4+2-.5-.4).
    actual = local.forward({coeff.spec.id: coeff}, (10.0, 3.5))
    close(actual, (29.5 + 2 * 1.15, 7.0 + 2.5 / 2))
    with pytest.raises(ValueError, match="domain"):
        local.forward({coeff.spec.id: coeff}, (10.001, 3.5))
    with pytest.raises(ValueError, match="no inverse"):
        local.inverse(actual)
    for wrong in (
        (29.5, 7.0),  # global-only
        (29.5 - 2 * 1.15, 7.0 - 2.5 / 2),  # wrong sign
        (29.5 + 1.15, 7.0 + 2.5),  # Å added as pixels
        (29.5 - 2 * 2.5, 7.0 + (1.15 + 2.5 * 0.25) / 2),  # residual before affine
    ):
        assert math.dist(actual, wrong) > 1.0


def test_signed_refined_tilt_and_axis():
    tilt = m.Tilt(
        nominal_deg=-18.0,
        refined_deg=30.0,
        axis_deg=90.0,
        roll_deg=-90.0,
        offset_A=(0.5, -1.0),
    )
    for z in (-20.0, 0.0, 20.0):
        # 90 degree axis places y along the compressed direction, final -90
        # roll undoes frame rotation. Depth adds to the first component.
        actual = tilt.project((3.0, 7.0, z))
        close(actual, (7 * math.sqrt(3) / 2 + z / 2 + 0.5, -4.0))
        assert (
            math.dist(actual, (7 * math.cos(30) + z * math.sin(30) + 0.5, -4.0)) > 0.01
        )
        if z:
            assert abs(actual[0] - (7 * math.sqrt(3) / 2 - z / 2 + 0.5)) > 19.0
    with pytest.raises(ValueError):
        tilt.project((float("inf"), 0.0, 0.0))


def test_radial_weights_and_rejection_mask():
    f = Block.pack(np.array([1.0, 0.75, 0.25]), ("frequency",), "fraction")
    curve = m.Weight(
        frequency_inv_A=axis(0.0, 0.125, 0.5),
        values=f.spec.id,
        state="estimated",
        branch="raw",
    )
    for freq, expected in ((0.0, 1.0), (0.125, 0.75), (0.3125, 0.5), (0.5, 0.25)):
        close(curve.at({f.spec.id: f}, freq), expected, 1e-12)
    with pytest.raises(ValueError, match="domain"):
        curve.at({f.spec.id: f}, 0.51)
    tracks = Block.pack(
        np.array([[0.0, 1.0, 1.0, 3.0], [0.0, 0.0, 4.0, 7.0], [1.0, 1.0, 2.0, -4.0]]),
        ("observation", "column"),
        "index,index,px,px",
    )
    for values, reasons, valid in (
        ([0, 1, 0], ((1, "large residual"),), True),
        ([0, 1, 0], ((2, "wrong view"),), False),
        ([0, 2, 0], ((1, "bad flag"),), False),
        ([0, 1], ((1, "too short"),), False),
        ([0, 1, 0], (), False),
    ):
        flags = Block.pack(np.array(values, dtype="u1"), ("observation",), "rejected")
        blocks = {b.spec.id: b for b in (tracks, flags)}
        mask = m.RejectionMask(
            observations=tracks.spec.id, flags=flags.spec.id, reasons=reasons
        )
        if valid:
            mask.check(blocks)
            close(blocks[mask.observations].decode()[1], [0.0, 0.0, 4.0, 7.0])
        else:
            with pytest.raises(ValueError):
                mask.check(blocks)
