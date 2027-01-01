"""Portable Warp model evaluation controls with hand-calculated asymmetric rays."""

import hashlib
import math

import numpy as np
import pytest

from wedgetomo import warp_evaluation as we
from wedgetomo import warp_geometry as wg
from wedgetomo.backend_settings import Settings

POINTS = ((0.0, 0.0, 0.0), (4.0, -2.0, 6.0))


def settings(**values):
    return Settings(
        format="wedge.native-settings/1",
        package="WarpTools",
        tool="ts_eval_model",
        build="2.0.0dev41",
        parameters={"settings": "tilt.settings", "output": "out", **values},
    )


def request():
    return we.plan(settings(input_star="pts.star"), input_star=we.centered_star(POINTS))


def geometry(*, optics=True, inverted=False):
    rows = []
    for i, (tilt, axis, offset) in enumerate(
        [(0, 0, (1.25, -0.5)), (-50, 37, (0, 0)), (30, 90, (-3, 2))]
    ):
        source = wg.Binding(
            id=f"view-{i}",
            name=f"exposure-{i}.mrc",
            source_section=9 - i,
            acquisition=(2, 0, 1)[i],
            nominal_deg=tilt,
            axis_deg=axis,
            prior_e_A2=3 * i,
            dose_e_A2=3,
            plane_sha256=str(i) * 64,
        )
        rows.append(
            wg.Row(
                source=source,
                tilt_deg=tilt,
                axis_deg=axis,
                offset_A=offset,
                enabled=i != 1,
                mean_um=2 if optics else None,
                split_um=0.2 if optics else None,
                azimuth_deg=23 if optics else None,
                phase_pi=0.25 if optics else None,
            )
        )
    return wg.Geometry(pitch_A=2, level_deg=(0, 0), inverted=inverted, rows=tuple(rows))


def table(*, optics=True, inverted=False, euler="0 30 -90"):
    # Rz(90) Ry(-30) sends (4,-2,6) to (2,2sqrt(3)−3,2+3sqrt(3)).
    def focus(z):
        depth = -z if inverted else z
        if optics:
            return f"{21000 + depth:.4f} {19000 + depth:.4f} 23"
        return f"{depth:.4f} {depth:.4f} 0"

    phase = "45.00" if optics else "0.00"
    return f"""# Warp projection measurements
data_points
loop_
_centeredCoordinateXAngst #1
_centeredCoordinateYAngst #2
_centeredCoordinateZAngst #3
0 0 0
4 -2 6

data_tilts
loop_
_tiltID #1
_imageName #2
_voltage #3
_cs #4
_phaseShift #5
1 exposure-0.mrc 300.00 2.7000 {phase}
2 exposure-2.mrc 300.00 2.7000 {phase}

data_mappings
loop_
_pointID #1
_tiltID #2
_centeredCoordinateXAngst #3
_centeredCoordinateYAngst #4
_angleRot #5
_angleTilt #6
_anglePsi #7
_defocusU #8
_defocusV #9
_defocusAngle #10
1 1 1.25 -0.5 0 0 0 {focus(0)}
1 2 -3 2 {euler} {focus(0)}
2 1 5.25 -2.5 0 0 0 {focus(6)}
2 2 -1 2.4641 {euler} {focus(2 + 3 * math.sqrt(3))}
""".encode()


@pytest.mark.parametrize("optics", [False, True])
@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("euler", ["0 30 -90", "180 -30 90"])
def test_native_rows_gradients_and_compact_ids(optics, inverted, euler):
    model = geometry(optics=optics, inverted=inverted)
    raw = table(optics=optics, inverted=inverted, euler=euler)
    report = we.read(request(), model, raw, voltage_kV=300, cs_mm=2.7)
    assert we.Report.model_validate_json(report.model_dump_json()) == report
    assert report.output_sha256 == hashlib.sha256(raw).hexdigest()
    assert report.requested_A == report.observed_A == POINTS
    assert report.focus_reference == ("per_tilt_model" if optics else "depth_only")
    assert [(t.tilt_id, t.source_id, t.row_index) for t in report.tilts] == [
        (1, "view-0", 0),
        (2, "view-2", 2),
    ]
    tilt = report.tilts[-1]
    assert tilt.mean_reference == ("nonzero" if optics else "absent")
    assert report.geometry.rows[tilt.row_index].source.source_section == 7
    assert (tilt.voltage_kV, tilt.cs_mm) == (300.0, 2.7)
    assert tilt.phase_deg == tilt.expected_phase_deg == (45 if optics else 0)
    assert np.allclose(
        tilt.detector_gradient, [(0, -1, 0), (math.sqrt(3) / 2, 0, -0.5)], atol=1e-14
    )
    sign = -1 if inverted else 1
    assert tilt.depth_gradient == pytest.approx(
        (sign * 0.5, 0, sign * math.sqrt(3) / 2)
    )
    last = report.mappings[-1]
    assert (last.point_id, last.tilt_id) == (2, 2)
    assert last.detector_A == (-1, 2.4641)
    depth = sign * (2 + 3 * math.sqrt(3))
    assert last.expected_depth_A == pytest.approx(depth)
    assert last.expected_defocus_uv_A == pytest.approx(
        (21000 + depth, 19000 + depth) if optics else (depth, depth)
    )
    assert last.euler_deg == tuple(map(float, euler.split()))
    assert report.peak.matrix < 1e-14 and report.peak.detector_px < 1e-6
    assert report.peak.focus_A < 5e-5


def test_explicit_zero_grid_is_distinct_from_missing_optics():
    blank = geometry(optics=False)
    probe = blank.model_copy(
        update={
            "rows": tuple(
                r.model_copy(
                    update=dict(mean_um=0, split_um=0, azimuth_deg=0, phase_pi=0)
                )
                for r in blank.rows
            )
        }
    )
    report = we.read(request(), probe, table(optics=False))
    assert report.focus_reference == "per_tilt_model"
    assert all(t.mean_reference == "zero" for t in report.tilts)
    assert report.mappings == we.read(request(), blank, table(optics=False)).mappings


def test_level_rotation_sign_and_rotated_angle_order():
    # Rx(90) = Rz(-90) Ry(90) Rz(90). Equivalent Euler tuples may change branch.
    expected = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    assert np.allclose(we.euler_matrix((-90, -90, 90)), expected, atol=1e-14)
    assert np.allclose(wg.camera(-10, 0, (90, 10)), expected, atol=1e-14)


def test_grid_is_centered_in_physical_units_and_x_is_fastest():
    grid = we.plan(settings(grid_dims=[5, 3, 3], grid_extent=[1280, 1024, 320]))
    assert grid.input_star_sha256 is None and grid.explicit_A is None
    assert grid.count == 45
    assert grid.point(1) == (-640, -512, -160)
    assert grid.point(2) == (-320, -512, -160)
    assert grid.point(6) == (-640, 0, -160)
    assert grid.point(23) == (0, 0, 0)
    assert grid.point(45) == (640, 512, 160)
    with pytest.raises(ValueError, match="point ID"):
        grid.point(0)
    singleton = we.plan(settings(grid_dims=[1, 1, 1], grid_extent=[0, 0, 0]))
    assert singleton.point(1) == (0, 0, 0)
    raw = table().replace(b"4 -2 6\n", b"").split(b"2 1 5.25")[0]
    report = we.read(singleton, geometry(), raw)
    assert report.observed_A == ((0, 0, 0),)
    assert report.reference_voltage_kV is report.reference_cs_mm is None


@pytest.mark.parametrize(
    "dims,extent", [([5, 3, 3], [511, 1024, 320]), ([5, 3, 1], [1280, 1024, 320])]
)
def test_integer_truncation_requires_explicit_points(dims, extent):
    with pytest.raises(ValueError, match="input_star"):
        we.plan(settings(grid_dims=dims, grid_extent=extent))
    desired = tuple((-255.5 + 127.75 * i, 0.0, 0.0) for i in range(5))
    raw = we.centered_star(desired)
    planned = we.plan(settings(input_star="pts.star"), input_star=raw)
    assert planned.input_star_sha256 == hashlib.sha256(raw).hexdigest()
    assert planned.explicit_A == desired and planned.point(5) == (255.5, 0, 0)
    assert we.Plan.model_validate_json(planned.model_dump_json()) == planned


def test_explicit_input_requires_ordered_coordinates_and_precise_values():
    raw = b"""data_coordinates
loop_
_tomoCenteredCoordinateZAngst #1
_index #2
_tomoCenteredCoordinateYAngst #3
_tomoCenteredCoordinateXAngst #4
0 17 0 0
6 8 -2 4
"""
    star = settings(input_star="input.star")
    assert we.plan(star, input_star=raw).explicit_A == POINTS
    with pytest.raises(ValueError, match="precision"):
        we.centered_star([(16777217, 0, 0)])
    with pytest.raises(ValueError, match="precision"):
        we.plan(settings(grid_extent=[16777217, 0, 0], grid_dims=[2, 1, 1]))
    with pytest.raises(ValueError, match="input STAR"):
        we.plan(star)
    with pytest.raises(ValueError, match="input STAR"):
        we.plan(settings(grid_dims=[2, 1, 1], grid_extent=[10, 0, 0]), input_star=raw)
    with pytest.raises(ValueError, match="at least one"):
        we.centered_star([])
    for bad in (
        raw.replace(b"#2", b"#1"),
        raw.replace(b"6 8", b"NaN 8"),
        raw + raw,
        raw.replace(b"CoordinateZ", b"CoordinateX"),
        raw.replace(b"6 8", b"6"),
    ):
        with pytest.raises(ValueError):
            we.plan(star, input_star=bad)


@pytest.mark.parametrize(
    "before,after,match",
    [
        (b"4 -2 6", b"4 -2 -6", "centered positions"),
        (b"2 exposure-2", b"3 exposure-2", "compact tilt"),
        (b"2 exposure-2", b"2 exposure-1", "image name"),
        (b"2 1 5.25", b"2 2 5.25", "mapping order"),
        (b"2 2 -1 2.4641", b"2 2 -1 2.4662", "detector_px"),
        (b"0 30 -90", b"90 -30 0", "matrix"),
        (b"21006.0000", b"21006.0210", "focus_A"),
        (b"19006.0000", b"19005.9790", "focus_A"),
        (b" 23\n", b" 23.0003\n", "axis_deg"),
        (b"45.00", b"0.25", "phase_deg"),
        (b"300.00", b"200.00", "calibration"),
        (b"2.7000", b"2.6000", "calibration"),
        (b"2.4641", b"NaN", "numeric"),
        (b"_angleRot", b"_anglePsi", "ambiguous"),
        (b"_angleRot #5", b"_angleRot #6", "ordinal"),
        (b"data_mappings", b"data_other", "incomplete"),
    ],
)
def test_incompatible_observations(before, after, match):
    with pytest.raises(ValueError, match=match):
        we.read(request(), geometry(), table().replace(before, after, 1))


def test_missing_rows_calibration_and_wrong_optical_hand():
    with pytest.raises(ValueError, match="mappings"):
        we.read(request(), geometry(), table().split(b"2 2 -1")[0])
    with pytest.raises(ValueError, match="active tilts"):
        we.read(
            request(),
            geometry(),
            table().replace(b"2 exposure-2.mrc 300.00 2.7000 45.00\n", b""),
        )
    with pytest.raises(ValueError, match="voltage mismatch"):
        we.read(request(), geometry(), table(), voltage_kV=200)
    with pytest.raises(ValueError, match="Cs mismatch"):
        we.read(request(), geometry(), table(), cs_mm=1.4)
    with pytest.raises(ValueError, match="focus_A"):
        we.read(request(), geometry(inverted=True), table())


@pytest.mark.parametrize(
    "field", ["MovementX", "AngleY", "VolumeWarpZ", "Magnification"]
)
def test_nonrigid_source_refused_before_evaluation(field):
    source = geometry().rows[0].source
    correction = "1,0,0,1.05" if field == "Magnification" else "1,0,0,1"
    xml = f"""<TiltSeries AreAnglesInverted="False" LevelAngleX="0" LevelAngleY="0"
 MagnificationCorrection="{correction}">
 <MoviePath>{source.name}</MoviePath><Angles>0</Angles><AxisAngle>0</AxisAngle>
 <AxisOffsetX>0</AxisOffsetX><AxisOffsetY>0</AxisOffsetY><Dose>0</Dose>
 <UseTilt>True</UseTilt><FOVFraction>1</FOVFraction>"""

    def model_grid(key, value):
        volume = key.startswith("Volume")
        size = 'Duration="1"' if volume else 'MarginX="0" MarginY="0" MarginZ="0"'
        w = ' W="0"' if volume else ""
        return f'<Grid{key} Width="1" Height="1" Depth="1" {size}><Node X="0" Y="0" Z="0"{w} Value="{value}"/></Grid{key}>'

    names = (
        "MovementX",
        "MovementY",
        "AngleX",
        "AngleY",
        "AngleZ",
        "VolumeWarpX",
        "VolumeWarpY",
        "VolumeWarpZ",
        "CTF",
        "CTFDefocusDelta",
        "CTFDefocusAngle",
        "CTFPhase",
    )
    rigid = "".join(model_grid(key, 0) for key in names)
    if field != "Magnification":
        assert wg.read((xml + rigid + "</TiltSeries>").encode(), (source,), 2).active
    other = "".join(model_grid(key, 0.2 if key == field else 0) for key in names)
    with pytest.raises(ValueError, match="magnification|movement|non-rigid"):
        wg.read((xml + other + "</TiltSeries>").encode(), (source,), 2)
