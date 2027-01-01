"""Rigid Warp coordinates and alignment files, with independent physical oracles."""

import cmath
import math
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from test_warp import grid

from wedgetomo import warp_geometry as wg
from wedgetomo import warp_series

PITCH = 4.0
TILTS = (0.0, 0.0, 60.0, -53.75)
AXES = (0.0, 0.0, 0.0, -23.25)
OFFSETS = ((0.0, 0.0), (1000.0, 0.0), (510.75, 0.0), (-1372.25, 295.625))
LEVEL = (2.5, -4.0)
MINIMUM = 0.5049
# The source has gaps. Rank, compact index and original section are distinct.
SOURCES = tuple(
    wg.Binding(
        id=f"view{sec}",
        source_section=sec,
        name=f"v{i:04d}.mrc",
        nominal_deg=TILTS[i],
        axis_deg=11.0,
        acquisition=rank,
        prior_e_A2=2.5 * rank,
        dose_e_A2=2.5,
        plane_sha256=str(i) * 64,
    )
    for i, (sec, rank) in enumerate(((0, 5), (2, 0), (3, 2), (7, 3)))
)


def document(*, optics=False, inverted=False, fov=None):
    level = LEVEL if fov is None else (0.0, 0.0)
    doc = ET.Element(
        "TiltSeries",
        AreAnglesInverted=str(inverted),
        MagnificationCorrection="1, 0, 0, 1",
        LevelAngleX=str(level[0]),
        LevelAngleY=str(level[1]),
    )
    for k, values in {
        "MoviePath": [s.name for s in SOURCES],
        "Angles": TILTS,
        "AxisAngle": AXES,
        "AxisOffsetX": [p[0] for p in OFFSETS],
        "AxisOffsetY": [p[1] for p in OFFSETS],
        "Dose": (12.5, 0, 5, 7.5),
        "UseTilt": (True, False, True, True)
        if fov is None
        else (True, True, True, False),
        "FOVFraction": (1,) if fov is None else fov,
    }.items():
        ET.SubElement(doc, k).text = "\n".join(map(str, values))
    for key in ("MovementX", "MovementY", "AngleX", "AngleY", "AngleZ"):
        grid(doc, key, 0)
    for key in "XYZ":
        warp = ET.SubElement(
            doc, "GridVolumeWarp" + key, Width="1", Height="1", Depth="1", Duration="1"
        )
        ET.SubElement(warp, "Node", X="0", Y="0", Z="0", W="0", Value="0")
    for key, values in {
        "CTF": (1.85, 2.1, 2.25, 2.45),
        "CTFDefocusDelta": (0.4, 0.5, 0.5, -0.3),
        "CTFDefocusAngle": (15.0, 16.0, 17.0, 18.0),
        "CTFPhase": (0.1, 0.11, 0.12, 0.13),
    }.items():
        grid(doc, key, *(values if optics else (0,)))
    return doc


def optical_rotation(vector, tilt, axis):
    """Three active rotations in oriented coordinate planes, right handed."""

    def turn(a, b, angle):
        pair = complex(a, b) * cmath.rect(1.0, math.radians(angle))
        return pair.real, pair.imag

    x, y, z = vector
    y, z = turn(y, z, 2.5)
    z, x = turn(z, x, 4.0 - tilt)
    x, y = turn(x, y, axis)
    return np.array([x, y, z])


@pytest.mark.parametrize(
    ("tilt", "axis"),
    [(-90.0, 27.5), (-53.75, -23.25), (0.0, 0.0), (60.0, 0.0), (90.0, -180.0)],
)
def test_camera_columns_and_rotation_order(tilt, axis):
    basis = np.eye(3)
    reference = np.column_stack([optical_rotation(v, tilt, axis) for v in basis])
    matrix = wg.camera(tilt, axis, LEVEL)
    np.testing.assert_allclose(matrix, reference, rtol=0, atol=1e-10)
    assert np.linalg.det(matrix) == pytest.approx(1.0, abs=1e-10)
    assert np.max(abs(reference - matrix.T)) > 0.01


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("sample_centers", [False, True])
def test_signed_positions_depth_and_optics_after_reload(inverted, sample_centers):
    doc = document(optics=True, inverted=inverted)
    original = wg.read(ET.tostring(doc), SOURCES, PITCH, optics=True)
    model = wg.Geometry.model_validate_json(original.model_dump_json())
    assert model == original
    assert tuple(r.source for r in model.rows) == SOURCES
    assert tuple(r.source.id for r in model.active) == ("view0", "view3", "view7")
    assert model.level_deg == LEVEL and model.inverted == inverted
    assert [r.azimuth_deg for r in model.rows] == [15.0, 16.0, 17.0, 18.0]
    assert [r.phase_pi for r in model.rows] == [0.1, 0.11, 0.12, 0.13]

    # Start with absolute voxel indices. Warp uses half the physical size,
    # while centered samples use half the span of the first and last indices.
    shape = np.array([512.0, 512.0, 205.0])
    origin = (shape - 1) / 2 if sample_centers else shape / 2
    for i, mean_A, half_split_A in ((2, 22500.0, 2500.0), (3, 24500.0, -1500.0)):
        for index in ((82.25, 390.125, 127.25), (319.625, 120.75, 56.125)):
            source = (index - origin) * 4
            ray = optical_rotation((index - shape / 2) * 4, TILTS[i], AXES[i])
            absolute_xy = (ray[:2] + OFFSETS[i]) / 4 + 256
            expected_xy = (absolute_xy - origin[:2]) * 4
            depth = -ray[2] if inverted else ray[2]
            result = model.project(
                SOURCES[i].id, tuple(source), sample_centers=sample_centers
            )
            np.testing.assert_allclose(
                result.detector_A, expected_xy, atol=1e-10, rtol=0
            )
            assert result.depth_A == pytest.approx(depth, abs=1e-10)
            expected_uv = (mean_A + depth + half_split_A, mean_A + depth - half_split_A)
            assert result.defocus_uv_A == pytest.approx(expected_uv, abs=1e-10)
            if sample_centers:
                wrong = optical_rotation(source, TILTS[i], AXES[i])[:2] + OFFSETS[i]
                assert np.linalg.norm(wrong - expected_xy) > 0.1


def test_absent_models_stay_unknown_and_disabled_rows_stay_inactive():
    model = wg.read(ET.tostring(document()), SOURCES, PITCH)
    assert all(r.fov is None and r.mean_um is None for r in model.rows)
    assert model.project("view0", (1.0, 2.0, 3.0)).defocus_uv_A is None
    for uid in ("view2", "view1"):
        with pytest.raises(ValueError, match="unknown or disabled"):
            model.project(uid, (1.0, 2.0, 3.0))
    with pytest.raises(ValueError, match="finite"):
        model.project("view0", (1.0, 2.0, math.nan))
    with pytest.raises(ValueError, match="grid"):
        wg.read(ET.tostring(document(optics=True)), SOURCES, PITCH)
    nonzero = document()
    nonzero.find("GridCTF/Node").set("Value", "2.25")
    with pytest.raises(ValueError, match="optical model"):
        wg.read(ET.tostring(nonzero), SOURCES, PITCH)
    with pytest.raises(ValueError, match="grid"):
        wg.read(ET.tostring(document()), SOURCES, PITCH, optics=True)


@pytest.mark.parametrize("field", ["id", "acquisition", "source_section"])
def test_duplicate_identity(field):
    repeated = SOURCES[1].model_copy(update={field: getattr(SOURCES[0], field)})
    with pytest.raises(ValueError, match="ambiguous"):
        wg.read(ET.tostring(document()), (SOURCES[0], repeated, *SOURCES[2:]), PITCH)


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("MoviePath", ["v0000.mrc", "v0002.mrc", "v0001.mrc", "v0003.mrc"]),
        ("Dose", [7.5, 0, 2.5, 5]),
        ("UseTilt", [True, True, False]),
        ("UseTilt", [True, True, "unknown", False]),
        ("Angles", [0.0, 60.0, -53.75]),
        ("AxisAngle", [*AXES, 11.0]),
        ("AxisOffsetY", [0, 0, 0]),
        ("FOVFraction", [0.99, 0.9]),
        ("FOVFraction", [1.0, 0.8, 1.01, 0.9]),
    ],
)
def test_wrong_order_lost_prior_and_incomplete_rows(field, values):
    doc = document()
    doc.find(field).text = "\n".join(map(str, values))
    with pytest.raises(ValueError):
        wg.read(ET.tostring(doc), SOURCES, PITCH)


@pytest.mark.parametrize("node", ["GridMovementY", "GridAngleZ", "GridVolumeWarpX"])
def test_rigid_read_refuses_unmodeled_motion(node):
    doc = document()
    doc.find(node + "/Node").set("Value", "0.5")
    with pytest.raises(ValueError):
        wg.read(ET.tostring(doc), SOURCES, PITCH)


def visible(i, z=-0.5):
    """Count accepted probes in absolute Å on the 100² lattice."""
    theta = math.radians(TILTS[i])
    rotate = cmath.rect(1.0, math.radians(AXES[i]))
    center = complex(1024.0, 1024.0) + complex(*OFFSETS[i])
    count = 0
    for j in range(100):
        x = (2048 * j / 99 - 1024) * math.cos(theta) - z * math.sin(theta)
        for k in range(100):
            y = 2048 * k / 99 - 1024
            p = complex(x, y) * rotate + center
            count += int(0 <= p.real <= 2047 and 0 <= p.imag <= 2047)
    return count / 10000


@pytest.fixture(scope="module")
def fractions():
    fov = tuple(visible(i) for i in range(4))
    assert fov[:3] == (0.9801, 0.5049, 0.9801)
    # At +60° and +510.75 Å the last column crosses 2047 Å only
    # when evaluated at the correct, signed displacement from center.
    assert visible(2, z=0) == 0.99
    assert 0 < fov[3] < MINIMUM
    return fov


def native_pair(pitch):
    # A landmark at the known detector offset must be centered by the
    # rigid XF. Rotate it back, then cancel its displacement in binned pixels.
    lines = []
    for angle, offset in zip(AXES, OFFSETS, strict=True):
        rot = cmath.rect(1.0, math.radians(-angle))
        translation = -rot * complex(*offset) / pitch
        row = (
            rot.real,
            -rot.imag,
            rot.imag,
            rot.real,
            translation.real,
            translation.imag,
        )
        lines.append(" ".join(f"{value:.9f}" for value in row))
    return ("\n".join(lines) + "\n\n").encode(), b"0\n0\n60\n-53.75\n"


def test_native_rounding_within_serialized_precision(fractions):
    doc = document(fov=fractions)
    doc.find("AxisOffsetY").text = "0\n0\n0\n295.6254"
    doc.find("AxisAngle").text = "0\n0\n0\n-23.24996"
    doc.find("Dose").text = "12.5\n0\n5.00004\n7.5"
    model = wg.read(ET.tostring(doc), SOURCES, PITCH)
    wg.check_import(model, *native_pair(8.0), alignment_pitch_A=8.0, min_fov=MINIMUM)


@pytest.mark.parametrize("pitch", [4.0, 8.0])
def test_multirow_xf_with_trailing_blank_line_and_inclusive_fov(
    tmp_path, fractions, pitch
):
    # Warp–AreTomo3 emits the empty trailing line, separate from a data row.
    xf, tlt = native_pair(pitch)
    assert xf.endswith(b"\n\n")
    base = tmp_path / "S4"
    base.with_suffix(".xf").write_bytes(xf)
    base.with_suffix(".tlt").write_bytes(tlt)
    doc = document(fov=fractions)
    model = wg.read(ET.tostring(doc), SOURCES, PITCH)
    assert model.rows[1].fov == MINIMUM and model.rows[1].enabled
    assert model.rows[3].fov == fractions[3] and not model.rows[3].enabled
    warp_series.check_coverage(model, pitch, MINIMUM, base)

    # Plausible reported fractions still select the same three views.
    # The physical coverage check must catch the wrong depth.
    incorrect = (*fractions[:2], visible(2, z=0), fractions[3])
    wrong = wg.read(ET.tostring(document(fov=incorrect)), SOURCES, PITCH)
    with pytest.raises(ValueError, match="field of view"):
        warp_series.check_coverage(wrong, pitch, MINIMUM, base)


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("AxisAngle", [0.0, 0.0, 0.0, 23.25]),
        ("AxisAngle", [0.0, 0.0, 0.0, -23.25006]),
        ("AxisOffsetX", [0.0, 1000.0, 510.75, 1372.25]),
        ("AxisOffsetY", [0.0, 0.0, 0.0, 295.626]),
        ("Angles", [0.0, 0.0, -60.0, -53.75]),
        ("UseTilt", [True, False, True, False]),
        ("FOVFraction", [1]),
    ],
)
def test_import_rejects_unmatched_xml_including_disabled_rows(
    fractions, column, values
):
    doc = document(fov=fractions)
    doc.find(column).text = "\n".join(map(str, values))
    model = wg.read(ET.tostring(doc), SOURCES, PITCH)
    with pytest.raises(ValueError, match="transform|rejection"):
        wg.check_import(
            model, *native_pair(8.0), alignment_pitch_A=8.0, min_fov=MINIMUM
        )


@pytest.mark.parametrize(
    "case",
    [
        "short-xf",
        "extra-xf",
        "short-tlt",
        "extra-tlt",
        "zero-tlt",
        "swapped-xf",
        "swapped-tlt",
        "reflection",
        "scale",
        "shear",
        "wrong-pitch",
    ],
)
def test_unusable_transform_or_tilt_rows(fractions, case):
    model = wg.read(ET.tostring(document(fov=fractions)), SOURCES, PITCH)
    xf, tlt = native_pair(8.0)
    matrices = xf.strip().splitlines()
    tilts = tlt.strip().splitlines()
    if case == "short-xf":
        matrices.pop()
    elif case == "extra-xf":
        matrices.append(matrices[0])
    elif case == "short-tlt":
        tilts.pop()
    elif case == "extra-tlt":
        tilts.append(b"45")
    elif case == "zero-tlt":
        tilts = [b"0"] * 4
    elif case == "swapped-xf":
        matrices[0], matrices[1] = matrices[1], matrices[0]
    elif case == "swapped-tlt":
        tilts[2], tilts[3] = tilts[3], tilts[2]
    elif case == "reflection":
        matrices[0] = b"1 0 0 -1 0 0"
    elif case == "scale":
        matrices[0] = b"1.01 0 0 1.01 0 0"
    elif case == "shear":
        matrices[0] = b"1 0.03 0 1 0 0"
    pitch = 4.0 if case == "wrong-pitch" else 8.0
    with pytest.raises(ValueError):
        wg.check_import(
            model,
            b"\n".join(matrices),
            b"\n".join(tilts),
            alignment_pitch_A=pitch,
            min_fov=MINIMUM,
        )
