"""Physical RELION projection coordinates from original native tables."""

import math

import numpy as np
import pytest
from entry_fixtures import INCLUDED, PITCH, XY, asset, document, mrc, projection, write

from wedgetomo import intake, metadata, relion_geometry, relion_star, storage


def case(root, *, split=True, error=None):
    doc = document(root, "views")
    doc["format"] = "wedge.intake/2"
    src = doc["source"]
    src["optics"]["defocus_hand"] = "positive"
    src["optics"]["specimen_hand"] = "negative"
    doc["native"] = {
        "profile": relion_geometry.PROFILE,
        "views": INCLUDED,
        "files": [],
    }
    files = doc["native"]["files"]
    header = {
        "TomoName": "setB",
        "TomoTiltSeriesStarFile": "views.star",
        "OpticsGroupName": "series1",
        "OpticsGroup": 3,
        "Voltage": 300,
        "SphericalAberration": 2.7,
        "AmplitudeContrast": 0.08,
        "TomoHand": 1,
        "TomoTiltSeriesPixelSize": PITCH,
    }
    rows = []
    for d in ("full", "even", "odd"):
        (root / d).mkdir()
    for i, (item, rec) in enumerate(zip(src["images"], src["views"], strict=True)):
        name = item["file"]["path"]
        (root / name).rename(root / "full" / name)
        item["file"]["path"] = "full/" + name
        if rec["exclusion"]:
            continue
        row = dict(
            MicrographName=item["file"]["path"],
            OpticsGroup=3,
            MicrographPreExposure=rec["prior_e_A2"],
            TomoNominalStageTiltAngle=rec["tilt_deg"],
            TomoNominalTiltAxisAngle=0,
            TomoXTilt=8,
            TomoYTilt=rec["tilt_deg"] - 0.5,
            TomoZRot=12,
            TomoXShiftAngst=2.75,
            TomoYShiftAngst=-0.625,
            DefocusU=23500 + i,
            DefocusV=18500 + i,
            DefocusAngle=-31,
            PhaseShift=19,
        )
        if split:
            for part, weight in (("even", 0.25), ("odd", 0.75)):
                path = part + "/" + name
                source = (
                    (i + 1) % 4 if error == "swapped half" and part == "even" else i
                )
                values = projection(source) * weight
                if error == "wrong sum" and part == "odd":
                    values[-1, -1] += 0.25
                value = mrc(root / path, values)
                if error == "truncated" and part == "even":
                    (root / path).write_bytes((root / path).read_bytes()[:-4])
                    value = asset(root / path)
                files.append({**value, "path": path})
                row["MicrographName" + part.title()] = path
        rows.append(row)
    if error == "lost dose":
        rows[0]["MicrographPreExposure"] -= 1
    if error == "order":
        rows.reverse()
    if error == "group":
        rows[1]["OpticsGroup"] = 4
    if error == "pitch":
        header["TomoTiltSeriesPixelSize"] = 2 * PITCH
    if error == "missing phase":
        for row in rows:
            del row["PhaseShift"]
    if error == "zero phase":
        for row in rows:
            row["PhaseShift"] = 0
    if error == "tilt":
        rows[1]["TomoNominalStageTiltAngle"] *= -1
    if error == "hand":
        header["TomoHand"] = -1
    if error == "unknown":
        del src["optics"]["defocus_hand"]
    if error == "partial":
        for row in rows:
            del row["MicrographNameOdd"]
    if error in ("deformation", "damping"):
        for row in rows:
            row[
                "TomoDeformationGridSizeX" if error == "deformation" else "CtfBfactor"
            ] = 5
    if error == "duplicate":
        rows[1]["MicrographName"] = rows[0]["MicrographName"]
    for filename, block, data in [
        ("global.star", "global", [header]),
        ("views.star", "setB", rows),
    ]:
        (root / filename).write_bytes(relion_star.encode(block, data))
        files.append(asset(root / filename))
    return write(root, doc)


@pytest.mark.parametrize("split", [True, False])
def test_coordinate_roundtrip(tmp_path, project, split):
    file = case(tmp_path / "source", split=split)
    report = intake.inspect(file)
    assert report.status == "verified", report.issues
    assert report.selected == INCLUDED and report.estimated == ("ctf",)
    assert report.views[2].focus is None
    assert report.views[1].focus.phase_rad == pytest.approx(math.radians(19))
    assert report.views[1].focus.azimuth_deg == 149
    job = intake.ingest(
        project, file, expected=intake.preview(project, file)["receipt"]
    )
    assert job["state"] == "succeeded", job
    with storage.transaction(project, reading=True) as db:
        data = metadata.load(db, job["revision"], "setB")
    member = data.members["setB"]
    source = relion_geometry.attached(project, member).series
    assert source.halves is split and source.group_id == 3
    assert [v.acquisition for v in source.views] == [3, 1, 4]
    assert [v.pre_exposure_e_A2 for v in source.views] == [2.25, 0, 3.75]
    assert source.defocus_hand == 1
    # Independent homogeneous mapping. The physical Y tilt is nominal −0.5°.
    a, b, c = np.deg2rad([8, -32.5 + 0.75, 12])
    ca, cb, cc = np.cos([a, b, c])
    sa, sb, sc = np.sin([a, b, c])
    matrix = np.array(
        [
            [cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
            [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
        ]
    )
    point = (-4.5, 0.25, 3.125)
    expect = (matrix @ point + [2.75, -0.625]) / PITCH + np.array(XY) // 2
    assert source.detector_px(1, point, tilt_offset_deg=0.75) == pytest.approx(
        expect, abs=1e-12
    )
    assert not np.allclose(source.detector_px(1, point), expect)
    assert not np.allclose(source.detector_px(1, (*point[:2], -point[2])), expect)
    destination = tmp_path / "export"
    intake.export_native(data, project, destination)
    assert intake.inspect(destination / "intake.json") == report


@pytest.mark.parametrize(
    "error",
    [
        "lost dose",
        "order",
        "group",
        "pitch",
        "tilt",
        "hand",
        "unknown",
        "partial",
        "deformation",
        "damping",
        "duplicate",
        "swapped half",
        "wrong sum",
        "truncated",
    ],
)
def test_inconsistent_originals(tmp_path, error):
    file = case(tmp_path, error=error)
    report = intake.inspect(file)
    assert report.status == "contradictory", report
    if error in ("swapped half", "wrong sum"):
        assert "do not sum" in report.issues[0]
