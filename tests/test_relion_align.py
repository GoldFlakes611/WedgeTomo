"""Small synthetic RELION and IMOD records. No installed backend is assumed."""

import hashlib
import json
import math

import mrcfile
import numpy as np
import pytest

from wedgetomo import (
    entry,
    intake_pixels,
    intake_records,
    relion_etomo,
    relion_star,
    science,
)
from wedgetomo import relion_align as api

# A 10 px bead at 4 Å. Quantization of this example's signed C++ acos
# exceeds the full-field 0.001 px bound, although the probes near center pass.
XF = (0.9816286, 0.1908048, -0.1908048, 0.9816286, -2.002, -0.616)
PARAMS = {
    api.PATCH: dict(patch_size_nm=24, patch_overlap_percent=20, thickness_nm=25.6),
    api.PY_PATCH: dict(patch_size_nm=24, patch_overlap_percent=20),
    api.FID: dict(fiducial_diameter_nm=4, fiducial_template="bin2"),
    api.PY_FID: dict(fiducial_diameter_nm=4),
}


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def source(*, axis=11, hand="positive", theta=(-24, 0, 0, 24), pitch_A=4.0):
    views = []
    images = []
    for i, acquired in enumerate((4, 2, 1, 3)):
        name = f"a{i}"
        views.append(
            dict(
                id=name,
                acquisition=acquired,
                section=i,
                tilt_deg=theta[i],
                exposure_e_A2=2.0,
                prior_e_A2=(acquired - 1) * 2.0,
                exclusion="retake" if i == 1 else None,
            )
        )
        data = np.full((512, 512), i + 1, dtype="<f4")
        images.append(
            dict(
                view=name,
                file=dict(path=f"src/{name}.mrc", sha256=sha(name)),
                plane_sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    src = dict(
        kind="views",
        encoding="mrc2014-f32",
        xy=[512, 512],
        pitch_A=pitch_A,
        axis_deg=axis,
        sampling_note="simulation",
        state="motion-corrected-unweighted-no-ctf",
        preparation="unweighted test frames",
        gain_applied=False,
        optics=dict(
            voltage_kV=300.0, cs_mm=2.7, amplitude_contrast=0.07, defocus_hand=hand
        ),
        views=views,
        images=images,
    )
    doc = entry.Request.model_validate_json(
        json.dumps(dict(format="wedge.intake/1", series="synthetic", source=src))
    )
    asset = science.Resource(
        role="intake.json",
        kind="metadata",
        path="intake.json",
        sha256=sha("calibration"),
    )
    return intake_records.regular(
        doc, (asset, *intake_pixels.files(doc).values()), None
    )


@pytest.mark.parametrize(
    "pitch, requested_nm, py_px, cpp_px",
    [
        (4.0, 24.0, 30, 30),
        (4.0, 24.6, 30, 31),
        # 244.7 Å rounds down to 244. The resulting 59 unbinned pixels
        # produce 29 binned pixels. A single conversion would yield 30.
        (4.07, 24.47, 29, 30),
    ],
)
def test_patch_conversion_before_binning(tmp_path, pitch, requested_nm, py_px, cpp_px):
    m = source(pitch_A=pitch)
    for key, expected in ((api.PY_PATCH, py_px), (api.PATCH, cpp_px)):
        settings = dict(
            PARAMS[key], patch_size_nm=requested_nm, patch_overlap_percent=0
        )
        job = api.plan(tmp_path, m, key, settings)
        assert isinstance(job, api.Plan)
        assert job.settings.binned_patch_px == expected
        assert job.settings.overlap_percent == 0


def synthetic(root, key, *, wrong=""):
    m = source()
    job = api.plan(root, m, key, PARAMS[key])
    py = key in (api.PY_FID, api.PY_PATCH)
    patch = key in (api.PATCH, api.PY_PATCH)
    directory = root / "out/external/S4"
    directory.mkdir(parents=True)
    directive = "directive.adoc" if py else "out/external/S4/batchDirective.adoc"
    args = [
        "-DirectiveFile",
        directive,
        "-CurrentLocation",
        "out/external/S4",
        "-RootName",
        "S4",
        "-EndingStep",
        "5" if wrong == "step" else "6",
    ]
    trace = [
        dict(program="batchruntomo", arguments=args, exit=1 if wrong == "exit" else 0)
    ]
    if not py:
        trace.append(dict(program="gs", arguments=[], exit=0))
        (root / "out/logfile.pdf").write_text("sample")
    (root / "trace.json").write_text(json.dumps(trace))
    text = (
        "setupset.copyarg.userawtlt = 1\nsetupset.copyarg.rotation = 11\nsetupset.copyarg.pixel = 0.4\n"
        "comparam.prenewst.newstack.BinByFactor = 2\n"
        f"runtime.Fiducials.any.trackingMethod = {int(patch)}\n"
    )
    tracker = "PixelSize = 0.4\nImagesAreBinned = 2\nRotationAngle = 11\nTiltFile = S4.rawtlt\n"
    if patch:
        size = "SizeOfPatchesXandY = 30,30\nOverlapOfPatchesXandY = 0.2,0.2\n"
        tracker += size + "*** End of entries ***\n 9 patches will be tracked\n"
        text += "".join(
            "comparam.xcorr_pt.tiltxcorr." + line + "\n" for line in size.splitlines()
        )
        text += "comparam.tilt.tilt.THICKNESS = 256\n"
    else:
        text += "setupset.copyarg.gold = 4.0\n"
        tracker += "BeadDiameter = 10\n*** End of entries ***\nWARNING: BEADTRACK - Using positions from centroid centering\n"
    (root / "etomo.adoc").write_text(
        text.replace("pixel = 0.4", "pixel = 4") if wrong == "directive" else text
    )
    (directory / ("xcorr_pt.log" if patch else "track.log")).write_text(
        tracker + "SUCCESSFULLY COMPLETED\nCHUNK DONE\n"
    )
    (directory / "prenewst.log").write_text(
        "BinByFactor = 2\n*** End of entries ***\nSUCCESSFULLY COMPLETED\nCHUNK DONE\n"
    )
    (directory / "log.txt").write_text(
        "ABORT SET: missing alignlog\nBatch run finished; failures occurred for 1 datasets"
        if wrong == "abort"
        else "Completed dataset S4 through step 6\nBatch run finished; no failures occurred\n"
    )
    (directory / "align.log").write_text("""UnbinnedPixelSize = 0.4
ImagesAreBinned = 2
RotationAngle = 11
AngleOffset = -2.12
LocalAlignments = 0
MagOption = 0
XStretchOption = 0
SkewOption = 0
TiltOption = 0
*** End of entries ***
 3 views, 1 geometric variables, 1 3-D points, 3 projection points
 Residual error mean and sd: 0.08 0.0 nm
 Global leave-out error (3 pts): 0.125 nm
SUCCESSFULLY COMPLETED
""")
    (directory / "S4.resid").write_text(
        " 3 residuals\n"
        + "".join(
            f"5 6 {j} 0.1 0.0\n"
            for j in ((0, 1, 1) if wrong == "residuals" else (0, 1, 2))
        )
    )
    for name in ("S4.fid", "S4.edf"):
        (directory / name).write_text("sample")
    (directory / "S4.rawtlt").write_text(
        "0\n-24\n24\n" if wrong == "rawtlt" else "-24\n0\n24\n"
    )
    (directory / "S4.xf").write_text(
        (" ".join(map(str, XF)) + "\n") * (2 if wrong == "short" else 3)
    )
    (directory / "S4.xtilt").write_text(
        "0\n0.01\n0\n" if wrong == "xtilt" else "0\n" * 3
    )
    (directory / "S4.tlt").write_text("-26.12\n-2.12\n21.88\n")
    pixels = np.stack([np.full((512, 512), i, dtype="<f4") for i in (1, 3, 4)])
    mrcfile.write(
        directory / "S4.mrc",
        pixels[::-1] if wrong == "stack" else pixels,
        voxel_size=0 if py else 1,
    )
    path = "out/tilt_series/S4.star" if py else "out/out/original_views.star"
    global_row = dict(
        TomoName="S4",
        TomoTiltSeriesStarFile=path,
        Voltage=300,
        SphericalAberration=2.7,
        AmplitudeContrast=0.07,
        MicrographOriginalPixelSize=4,
        OpticsGroupName="WRONG" if wrong == "optics" else "WC",
        TomoHand=1,
        TomoTiltSeriesPixelSize=4,
        TomoImportFractionalDose=2,
        EtomoDirectiveFile="out/external/S4/S4.edf",
    )
    if not py:
        global_row.update(
            IMODResidualErrorMean=0.08,
            IMODResidualErrorStddev=0.0,
            IMODLeaveOutError=0.125,
        )
    (root / api.OUT).write_bytes(relion_star.encode("global", [global_row]))
    rows = []
    for i, t, prior in ((0, -24, 6), (2, 0, 0), (3, 24, 4)):
        angle = 10.999749 if py else 10.999576
        rows.append(
            dict(
                TomoNominalStageTiltAngle=t,
                TomoNominalTiltAxisAngle=11,
                MicrographPreExposure=prior,
                MicrographName=f"full/a{i}.mrc",
                TomoXTilt=0,
                TomoYTilt=t,
                TomoZRot=angle,
                TomoXShiftAngst=7.39073,
                TomoYShiftAngst=3.946693,
            )
        )
    if wrong == "dose":
        rows[2]["MicrographPreExposure"] = 2
    if wrong == "axis":
        rows[0]["TomoZRot"] *= -1
    if wrong == "units":
        rows[1]["TomoXShiftAngst"] /= 4
    if wrong == "image":
        rows[2]["MicrographName"] = "full/a1.mrc"
    if wrong == "tilt":
        rows[2]["TomoYTilt"] *= -1
    if wrong == "rows":
        rows.reverse()
    f = root / path
    f.parent.mkdir()
    f.write_bytes(relion_star.encode("S4", rows))
    return job


@pytest.mark.parametrize("key", PARAMS)
def test_reloaded_imod_coordinates_and_qualification(tmp_path, key):
    job = synthetic(tmp_path, key)
    data = relion_star.parse(job.controls["original_views.star"])["S4"]
    assert [r["MicrographName"] for r in data] == [
        "full/a2.mrc",
        "full/a3.mrc",
        "full/a0.mrc",
    ]
    assert "full/a1.mrc" not in job.sources and len(job.inputs) == 3
    assert (job.controls.get("fiducials2.adoc") == relion_etomo.TEMPLATE) == (
        key == api.FID
    )
    keep, scratch = api.space(source(), key, PARAMS[key])
    assert scratch > keep >= 3 * 512**2 * 4
    result = job.read(tmp_path, "")
    report = api.Result.model_validate_json(result.model_dump_json())
    assert result == report and report.view_ids == ("a0", "a2", "a3")
    model = report.model
    assert [v.acquisition for v in model.views] == [4, 1, 3]
    assert model.ledger.exposures[1].prior_e_A2 == 2.0
    assert model.etomo.views[2].residuals.mean_nm == pytest.approx(0.08)
    assert model.etomo.angle_offset_deg == -2.12
    assert model.etomo.leave_out_nm == 0.125
    assert model.etomo.patches == (9 if key in (api.PATCH, api.PY_PATCH) else None)
    assert model.etomo.used_centroid == (key in (api.FID, api.PY_FID))
    xyz = (24.0, -31.0, 87.0)
    expected = []
    for i, t in enumerate((-24, 0, 24)):
        y = math.radians(t)
        v = np.array([xyz[0] * math.cos(y) + xyz[2] * math.sin(y), xyz[1]]) / 4
        pos = (
            np.linalg.solve(np.array(XF[:4]).reshape(2, 2), v - np.array(XF[4:]))
            + 255.5
        )
        assert model.detector_px(i, xyz) == pytest.approx(pos, abs=1e-10, rel=0.0)
        expected.append(pos)
    assert model.star_limit_px == 0.001
    if key in (api.PATCH, api.FID):
        assert (
            model.star_max_field_error_px > 0.001
            and model.star_status == "diagnostic-only"
        )
        with pytest.raises(ValueError, match="diagnostic only"):
            model.star_px(2, xyz)
    else:
        assert (
            model.star_max_field_error_px < 0.001
            and model.star_status == "within-0.001-px"
        )
        assert model.star_px(2, xyz) == pytest.approx(
            expected[2] + 0.5, abs=0.001, rel=0.0
        )
    assert math.dist(expected[0], expected[2]) > 10.0


@pytest.mark.parametrize(
    "problem",
    (
        "step",
        "exit",
        "directive",
        "abort",
        "residuals",
        "short",
        "xtilt",
        "rawtlt",
        "stack",
        "optics",
        "dose",
        "axis",
        "units",
        "image",
        "tilt",
        "rows",
    ),
)
def test_wrong_or_partial_delivery(tmp_path, problem):
    job = synthetic(tmp_path, api.FID, wrong=problem)
    with pytest.raises(ValueError):
        job.read(tmp_path, "")


def test_batch_summary_without_step_six_is_incomplete(tmp_path):
    job = synthetic(tmp_path, api.PATCH)
    (tmp_path / api.FOLDER / "log.txt").write_text(
        "Reached step 5\n"
        "ERROR: restrictalign - Could not find weighted leave-out error in Tiltalign output with robust fitting\n"
        "Batch run finished; no failures occurred\n"
    )
    with pytest.raises(ValueError, match="stopped before step 6"):
        job.read(tmp_path, "")


def test_native_weighted_error_when_relion_exports_zero(tmp_path):
    job = synthetic(tmp_path, api.PATCH)
    path = tmp_path / api.FOLDER / "align.log"
    path.write_text(
        path.read_text().replace(
            " Global leave-out error (3 pts): 0.125 nm",
            " Global non-robust leave-out error (3 pts): 1.589 nm  weighted 0.565 nm\n"
            " Global     robust leave-out error (3 pts): 1.591 nm  weighted 0.567 nm",
        )
    )
    summary = tmp_path / api.OUT
    rows = relion_star.parse(summary.read_bytes())["global"]
    rows[0]["IMODLeaveOutError"] = "0.000000"
    summary.write_bytes(relion_star.encode("global", rows))
    result = job.read(tmp_path, "")
    fit = api.Result.model_validate_json(result.model_dump_json()).model.etomo
    assert fit.leave_out_nm == 1.591
    assert fit.leave_out_weighted_nm == 0.567
    assert fit.leave_out_star_nm == 0.0


def test_incompatible_selection_and_modes(tmp_path):
    for key, p in (
        (api.PATCH, PARAMS[api.PY_PATCH]),
        (api.PY_PATCH, PARAMS[api.PATCH]),
        (api.FID, PARAMS[api.PY_FID]),
        (api.PY_FID, PARAMS[api.FID]),
        (api.PATCH, {**PARAMS[api.PATCH], "patch_overlap_percent": 100}),
    ):
        with pytest.raises(ValueError):
            api.plan(tmp_path, source(), key, p)
    with pytest.raises(ValueError, match="distinct"):
        api.plan(tmp_path, source(theta=(0, 0, 0, 24)), api.FID, PARAMS[api.FID])
    with pytest.raises(ValueError, match="hand"):
        api.plan(tmp_path, source(hand="unknown"), api.FID, PARAMS[api.FID])
