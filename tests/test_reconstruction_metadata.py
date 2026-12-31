"""Coordinates, dose and treatment are indexed independently of projection order."""

import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import mrcfile
import numpy as np
import pytest

from wedgetomo import (
    consumer_metadata,
    inspection,
    intake,
    metadata,
    projects,
    recovery,
    relion_star,
    requests,
    science,
    services,
    sta_jobs,
    storage,
)

# Source order is tilt order. The omitted, fourth exposure irradiates every
# subsequent one. Neither "middle image" nor "previous row" is a time key.
ORDER = (8, 6, 4, 2, 1, 3, 5, 7, 9)
TILTS = (-48, -36, -24, -12, 0, 12, 24, 36, 48)
SERIES = "tiltA"
DOSES = (1.25, 1.5, 2, 3.75, 1, 2.5, 1.75, 2.25, 1.125)
PRIOR = (0.5, 1.75, 3.25, 5.25, 9, 10, 12.5, 14.25, 16.5)


def exposure(i, k):
    return science.Exposure(
        id=f"px{k}",
        exposure=f"event{k}",
        acquisition=k,
        section=i,
        tilt_order=i,
        nominal_deg=TILTS[i],
        effective_deg=TILTS[i] + 0.25,
        exclusion="occluded" if k == 4 else None,
        prior_e_A2=PRIOR[k - 1],
        dose_e_A2=DOSES[k - 1],
    )


def test_dose_ledger_and_missing_anchors():
    rows = tuple(exposure(i, k) for i, k in enumerate(ORDER))
    anchored = tuple(
        v.model_copy(update={"prior_e_A2": None}) if v.acquisition != 1 else v
        for v in rows
    )
    for how, expected in (("start", 9), ("midpoint", 9.5), ("end", 10)):
        measured = recovery.chronology(anchored, how)
        assert measured == recovery.chronology(rows, how)
        assert measured["px5"] == (9, expected)
        assert measured["px5"][1] != expected - DOSES[3]
    end = recovery.chronology(anchored, "end")
    assert end["px9"] == (16.5, 17.625)
    assert end["px1"] == (0.5, 1.75)
    missing = tuple(v for v in anchored if v.acquisition != 4)
    assert recovery.chronology(missing, "end")["px5"] == (None, None)
    absent = tuple(
        v.model_copy(update={"dose_e_A2": None}) if v.acquisition == 4 else v
        for v in anchored
    )
    assert recovery.chronology(absent, "midpoint")["px4"] == (5.25, None)
    assert recovery.chronology(absent, "end")["px5"] == (None, None)
    with pytest.raises(ValueError, match="convention"):
        recovery.chronology(rows, "unknown")


def synthetic(folder: Path, rich=False):
    (folder / "full").mkdir(parents=True)

    def asset(name):
        return {"path": name, "sha256": storage.digest(folder / name)}

    rows, images, ledger, ids = [], [], [], []
    yy, xx = np.indices((64, 64))
    centers = [(-13, -7, 4, 5), (10, -12, -6, 3), (9, 16, 7, 9), (-8, 10, -6, 6)]
    for section, k in enumerate(ORDER):
        uid = f"px{k}"
        nominal = TILTS[section]
        angle = nominal + 0.25
        ax = math.radians(1.5 if rich else 0)
        ay, az = map(math.radians, (angle, 13))
        dx, dy = (k - 5) * 0.25, (k % 3 - 1) * 1.25
        im = 0.1 * xx - 0.05 * yy + 50
        for x, y, z, amplitude in centers:
            yp = math.cos(ax) * y - math.sin(ax) * z
            xp = math.cos(ay) * x + math.sin(ay) * (math.sin(ax) * y + math.cos(ax) * z)
            u = 32 + math.cos(az) * xp - math.sin(az) * yp + dx / 4
            v = 32 + math.sin(az) * xp + math.cos(az) * yp + dy / 4
            im = im - amplitude * np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / 5)
        im = im.astype("<f4")
        path = f"full/{uid}.mrc"
        with mrcfile.new(folder / path) as f:
            f.set_data(im)
            f.voxel_size = 4
            f.header.label[:] = b""
            f.header.nlabl = 0
        images.append(
            dict(
                view=uid,
                file=asset(path),
                plane_sha256=hashlib.sha256(im.tobytes()).hexdigest(),
            )
        )
        ledger.append(
            dict(
                id=uid,
                section=section,
                acquisition=k,
                tilt_deg=nominal,
                prior_e_A2=PRIOR[k - 1],
                exposure_e_A2=DOSES[k - 1],
                exclusion="occluded" if k == 4 else None,
            )
        )
        if k == 4:
            continue
        ids.append(uid)
        rows.append(
            dict(
                MicrographName=path,
                MicrographPreExposure=PRIOR[k - 1],
                TomoNominalStageTiltAngle=nominal,
                TomoNominalTiltAxisAngle=13,
                TomoNominalDefocus=-2.25,
                DefocusU=14200 + 100 * k,
                DefocusV=(13800 if rich else 14200) + 100 * k,
                DefocusAngle=k * 10,
                PhaseShift=15 + k if rich else 15,
                TomoXTilt=1.5 if rich else 0,
                TomoYTilt=angle,
                TomoZRot=13,
                TomoXShiftAngst=dx,
                TomoYShiftAngst=dy,
            )
        )
    head = dict(
        TomoName=SERIES,
        TomoTiltSeriesStarFile="views.star",
        Voltage=300,
        SphericalAberration=2.7,
        AmplitudeContrast=0.07,
        TomoHand=-1,
        OpticsGroupName="scope1",
        TomoTiltSeriesPixelSize=4,
    )
    (folder / "global.star").write_bytes(relion_star.encode("global", [head]))
    (folder / "views.star").write_bytes(relion_star.encode(SERIES, rows))
    manifest = dict(
        format="wedge.intake/2",
        series=SERIES,
        source=dict(
            kind="views",
            encoding="mrc2014-f32",
            xy=[64, 64],
            pitch_A=4,
            axis_deg=13,
            preparation="Unweighted simulated detector images",
            sampling_note="Synthetic 4 Å raster",
            gain_applied=False,
            state="motion-corrected-unweighted-no-ctf",
            images=images,
            optics=dict(
                voltage_kV=300,
                cs_mm=2.7,
                amplitude_contrast=0.07,
                specimen_hand="positive",
                defocus_hand="negative",
            ),
            views=ledger,
        ),
        native=dict(
            profile="relion-projections-5.1.1-e7823d2",
            files=[asset("global.star"), asset("views.star")],
            views=ids,
        ),
    )
    (folder / "source.json").write_text(json.dumps(manifest))
    return folder / "source.json"


def run_tomogram(root, parent, *, ctf=False):
    request = requests.Request.model_validate(
        dict(
            format="wedge.science-request/1",
            profile="relion.tomogram",
            inputs=[dict(series=SERIES, pins=dict(series=parent))],
            parameters=dict(d=32, x0=0.5, y0=0.5, z0=0.5, no_weight=True, ctf=ctf),
        )
    )
    preview = services.preview(root, request)
    assert preview.eligible == [SERIES], preview.model_dump()
    result = services.execute(root, request, expected=preview.receipt)
    if not result.publication:
        print(result.model_dump_json())
        if result.tasks[0].attempt:
            print(services.logs(root, result.batch, SERIES, result.tasks[0].number))
    assert result.publication, result.tasks[0].detail
    return result


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_INTEGRATION") != "1", reason="pinned RELION CPU required"
)
@pytest.mark.parametrize("rich", [False, True])
def test_native_reopen_without_producer(tmp_path, rich):
    source = synthetic(tmp_path / "source", rich)
    project = tmp_path / "project"
    storage.initialize(project, "example")
    intake_result = intake.ingest(
        project, source, expected=intake.preview(project, source)["receipt"]
    )
    assert intake_result["state"] == "succeeded", intake_result
    r = run_tomogram(project, intake_result["revision"])
    c = run_tomogram(project, intake_result["revision"], ctf=True)
    assert projects.inspect(project)["schema"] == 12
    data = inspection.reconstruction(project, r.publication, SERIES)
    assert data.basis == "project" and data.input_revision == intake_result["revision"]
    assert (data.source.revision, data.origin.revision) == (
        r.publication,
        r.tasks[0].revision,
    )
    assert (
        inspection.reconstruction(project, r.tasks[0].revision, SERIES).volume
        == data.volume
    )
    assert metadata.migrate(project, preview=True, sta=True)["to"] == 12
    # Remove only this test's inputs and native reports from a disposable COPY.
    moved = tmp_path / "reopened"
    shutil.copytree(project, moved)
    shutil.rmtree(tmp_path / "source")
    shutil.rmtree(moved / "objects")
    (moved / "objects").mkdir()
    check = inspection.reconstruction(moved, r.publication, SERIES)
    assert check == data
    assert check.volume.origin_A == (-126, -126, -62) and check.volume.axes_crs == (
        1,
        2,
        3,
    )
    assert check.volume.voxel_A == (4, 4, 4) and check.volume.shape_xyz == (64, 64, 32)
    assert (
        check.optics.specimen_hand == "positive"
        and check.optics.defocus_hand == "negative"
    )
    assert check.ctf.state == check.dose_weighting.state == "absent"
    assert any(t.state == "estimated" and t.operation == "ctf" for t in check.history)
    assert len(check.views) == 9 and not check.views[2].contributes
    assert check.views[2].exposure.exclusion == "occluded"
    assert check.views[2].cumulative_e_A2 == 9
    corrected = inspection.reconstruction(moved, c.publication, SERIES)
    assert (
        corrected.ctf.model == "ctf-wiener"
        and corrected.ctf.settings["first_peak_intact"]
    )
    assert corrected.sha256 != check.sha256
    with pytest.raises(ValueError, match="pytom.*CTF"):
        consumer_metadata.generate(corrected, "pytom")
    with pytest.raises(ValueError, match="branch"):
        inspection.reconstruction(moved, r.publication, SERIES, branch="even")
    expected = [k for k in ORDER if k != 4]
    assert [v.exposure.id for v in check.contributors()] == [f"px{k}" for k in expected]
    out = consumer_metadata.generate(check, "relion")
    results = tmp_path / "star"
    out.write(results)
    with pytest.raises(FileExistsError):
        out.write(results)
    global_row = relion_star.read(results / "global.star")["global"][0]
    assert global_row["TomoHand"] == "-1"
    for field, x in (
        ("AmplitudeContrast", 0.07),
        ("Voltage", 300),
        ("SphericalAberration", 2.7),
        ("TomoSizeZ", 32),
    ):
        assert float(global_row[field]) == x
    rows = relion_star.read(results / "views.star")[SERIES]
    max_error = 0.0
    for row, k, view in zip(rows, expected, check.contributors(), strict=True):
        assert row["MicrographName"] == f"full/px{k}.mrc"
        assert out.images[row["MicrographName"]].role == view.exposure.image
        assert float(row["MicrographPreExposure"]) == PRIOR[k - 1]
        assert float(row["DefocusU"]) == 14200 + 100 * k
        assert float(row["DefocusV"]) == (13800 if rich else 14200) + 100 * k
        assert float(row["DefocusAngle"]) == 10 * k
        assert abs(float(row["PhaseShift"]) - (15 + k if rich else 15)) < 1e-9
        assert float(row["TomoNominalDefocus"]) == -2.25
        assert view.exposure.reported_defocus_A is None
        assert (
            abs(view.focus.phase_rad - (15 + k if rich else 15) * math.pi / 180) < 1e-9
        )
        assert (
            view.effective_deg
            == float(row["TomoYTilt"])
            == TILTS[ORDER.index(k)] + 0.25
        )
        a, b, c0 = np.deg2rad([1.5 if rich else 0, view.effective_deg, 13])
        ca, cb, cc = np.cos([a, b, c0])
        sa, sb, sc = np.sin([a, b, c0])
        matrix = (
            np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
            @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
            @ np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        )
        point = (-52.0, -28.0, 16.0)
        shift = np.array([(k - 5) * 0.25, (k % 3 - 1) * 1.25])
        detector = (matrix @ point)[:2] + shift
        recovered = np.array(view.projection.project_A(point))
        max_error = max(max_error, float(np.max(abs(recovered - detector) / 4)))
        assert (
            np.linalg.norm(
                recovered - (matrix @ [point[0], point[1], -point[2]])[:2] - shift
            )
            > 0.01
        )
        if k != 5:
            assert np.linalg.norm(recovered - detector + 2 * shift) > 0.01
    assert max_error < 1e-8
    print(
        "native",
        r.tasks[0].revision,
        check.sha256,
        corrected.sha256,
        "max error px",
        max_error,
    )
    args = [
        "wedge",
        "metadata",
        "reconstruction",
        str(moved),
        "--series",
        SERIES,
        "--revision",
        r.publication,
    ]
    assert json.loads(subprocess.check_output(args)) == check.model_dump(mode="json")
    if rich:
        with pytest.raises(ValueError, match="astigmatism"):
            consumer_metadata.generate(check, "pytom")
        return
    picked = consumer_metadata.generate(check, "pytom")
    assert json.loads(
        subprocess.check_output([*args, "--consumer", "pytom"])
    ) == picked.model_dump(mode="json")
    assert "--tomogram-ctf-model" not in picked.arguments
    assert picked.arguments[picked.arguments.index("--defocus-handedness") + 1] == "-1"
    assert (
        abs(float(picked.arguments[picked.arguments.index("--phase-shift") + 1]) - 15)
        < 1e-9
    )
    for name, correct in (
        ("views.tlt", [TILTS[ORDER.index(k)] + 0.25 for k in expected]),
        ("dose.txt", [PRIOR[k - 1] + DOSES[k - 1] for k in expected]),
        ("focus.txt", [(14200 + 100 * k) / 10000 for k in expected]),
    ):
        values = np.array([float(x) for x in picked.files[name].splitlines()])
        assert np.max(abs(values - correct)) < 1e-9
        assert not np.allclose(values, correct[::-1])
    last = check.views[-1]
    missing = last.model_copy(
        update={"focus": last.focus.model_copy(update={"phase_rad": None})}
    )
    for job in ("pytom", "relion"):
        with pytest.raises(ValueError, match=f"{job}.*px9.*phase_rad"):
            consumer_metadata.generate(
                check.model_copy(update={"views": (*check.views[:-1], missing)}), job
            )
    flip = recovery.Applied(
        state="applied", model="phase-flip", evidence="fixture handoff"
    )
    assert consumer_metadata.generate(
        check.model_copy(update={"ctf": flip}), "pytom"
    ).arguments[-2:] == ("--tomogram-ctf-model", "phase-flip")
    with pytest.raises(ValueError, match="cannot replace recorded ctf"):
        recovery.correct(check, recovery.Correction(reason="mismatch", ctf=flip))
    with pytest.raises(ValueError, match="unknown correction views"):
        recovery.correct(
            check,
            recovery.Correction(
                reason="wrong id",
                views={"px0": recovery.ViewCorrection(focus=last.focus)},
            ),
        )
    changes = recovery.Correction(
        reason="recalibrated one fit",
        views={
            "px9": recovery.ViewCorrection(
                focus=last.focus.model_copy(
                    update={"u_A": 15200.0, "v_A": 15200.0, "evidence": "new fit"}
                )
            )
        },
    )
    recipe = sta_jobs.request(
        "correct-reconstruction", SERIES, {"previous": r.publication}, changes
    )
    config = tmp_path / "correction.json"
    config.write_text(recipe.model_dump_json())
    cli = ["wedge", "sta"]
    preview = json.loads(subprocess.check_output([*cli, "preview", project, config]))
    assert preview == sta_jobs.preview(project, recipe)
    result = sta_jobs.submit(project, recipe)
    assert result["state"] == "succeeded", result
    revision = result["revision"]
    amended = inspection.reconstruction(
        project, revision, SERIES, convention="midpoint"
    )
    assert amended.amendments == (changes.reason,)
    assert amended.source.revision == revision and amended.origin == check.origin
    assert amended.views[-1].cumulative_e_A2 == 16.5 + 1.125 / 2
    assert (
        consumer_metadata.generate(amended, "pytom").files["focus.txt"].splitlines()[-1]
        == "1.52"
    )
    assert inspection.reconstruction(project, r.publication, SERIES) == data
    assert json.loads(
        subprocess.check_output(
            [*cli, "inspect", project, revision, "--series", SERIES]
        )
    ) == sta_jobs.inspect(project, revision, SERIES).model_dump(mode="json")
