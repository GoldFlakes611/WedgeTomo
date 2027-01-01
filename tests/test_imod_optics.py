"""Portable qualification of IMOD optical control files and readback boundaries."""

from pathlib import Path

import numpy as np
import pytest

from wedgetomo import imod_optics as optics
from wedgetomo import pixelio

XY = (512, 512)
TILTS = (-4.0, -2.0, 0.0, 2.0, 4.0)
FLAT = (0.0,) * 5
FOCUS = [2570.0] * 5
ASTIG = dict(
    defocus_nm=FOCUS,
    defocus2_nm=[2110.0] * 5,
    astigmatism_deg=[29.0] * 5,
    phase_deg=[17.0] * 5,
)


@pytest.mark.parametrize(
    ("tool", "settings", "angles", "outputs"),
    [
        (
            "alignframes",
            dict(
                movie_id="raw01",
                gain=True,
                raw_shifts=True,
                pairwise_frames=-1,
                halves=True,
            ),
            (1.0,) * 8,
            ("sum.mrc", "source.xf", "raw.txt", "sum_even.mrc", "sum_odd.mrc"),
        ),
        (
            "ctfplotter",
            dict(
                expected_defocus_nm=2120,
                ps_resolution=201,
                fit_frequency_per_px=[0.05, 0.195],
            ),
            TILTS,
            ("fit.defocus", "ctfplotter.info"),
        ),
        ("ctfphaseflip", ASTIG, FLAT, ("flipped.mrc",)),
        (
            "mtffilter",
            dict(
                dose_e_A2=[2.0, 1.75, 2.25, 3.5, 3.0],
                prior_e_A2=[7.5, 2.25, 0.0, 4.0, 9.5],
            ),
            FLAT,
            ("weighted.mrc",),
        ),
    ],
)
def test_json_plan_round_trip(tool, settings, angles, outputs):
    p = optics.Options.model_validate({"operation": tool, **settings})
    copy = optics.Options.model_validate(p.model_dump(mode="json"))
    (step,), files = optics.plan(XY, 2.0, angles, 0.0, copy)
    assert optics.plan(XY, 2.0, angles, 0.0, p) == ((step,), files)
    assert step.argv == (tool, "-StandardInput")
    assert (
        step.stdin == tool + ".in"
        and step.log == tool + ".log"
        and step.outputs == outputs
    )
    stdin = files[step.stdin]
    assert "PixelSize 0.2\n" in stdin and "UseGPU" not in stdin
    assert "source.mrc\n" in stdin and stdin.endswith("EndInput\n")
    if tool == "alignframes":
        assert "raw01" not in stdin
        assert "GainReferenceFile gain.mrc\n" in stdin
    if tool == "ctfplotter":
        assert list(map(float, files["angles.tlt"].split())) == list(angles)
        assert "FrequencyRangeToFit 0.05,0.195\n" in stdin
    if tool == "ctfphaseflip":
        assert files["optics.defocus"].splitlines() == [
            "5 0 0.0 0.0 0.0 3",
            "1 5 0.0 0.0 2570.0 2110.0 29.0 17.0",
        ]
    if tool == "mtffilter":
        assert "TypeOfDoseFile 2\n" in stdin
        assert files["exposure.txt"].splitlines() == [
            "7.5 2.0",
            "2.25 1.75",
            "0.0 2.25",
            "4.0 3.5",
            "9.5 3.0",
        ]


@pytest.mark.parametrize(
    ("tool", "settings"),
    [
        ("alignframes", dict(gain=1)),
        ("alignframes", dict(usage=True)),
        ("alignframes", dict(movie_id="Movie\nUseGPU 1")),
        ("alignframes", dict(gain_rotation_flip=4)),
        ("alignframes", dict(group_size=4)),
        ("alignframes", dict(frame_range=[3, 9])),
        ("alignframes", dict(frame_range=[2, 4], fixed_total_dose_e_A2=12)),
        ("alignframes", dict(frame_doses_e_A2=[2.0, 3.0])),
        ("alignframes", dict(fixed_total_dose_e_A2=4.0, frame_doses_e_A2=[1.0] * 5)),
        ("alignframes", dict(normalize_dose=True)),
        ("alignframes", dict(sum_binning=3)),
        ("alignframes", dict(initial_dose_e_A2=2.0)),
        ("ctfplotter", {}),
        (
            "ctfplotter",
            dict(expected_defocus_nm=2000.0, scan_defocus_nm=[1900.0, 2100.0]),
        ),
        ("ctfplotter", dict(expected_defocus_nm=2000.0, movie_id="frames")),
        ("ctfplotter", dict(expected_defocus_nm=2000.0, ps_resolution=100)),
        ("ctfplotter", dict(expected_defocus_nm=2000.0, tile_size=514)),
        (
            "ctfplotter",
            dict(expected_defocus_nm=2000.0, fit_frequency_per_px=[0.1, 0.12]),
        ),
        ("ctfplotter", dict(expected_defocus_nm=2000.0, views_to_skip=[1, 2, 3, 4, 5])),
        ("ctfplotter", dict(scan_defocus_nm=[1800, 1700])),
        ("ctfplotter", dict(expected_defocus_nm=2000, tune_fitting=True)),
        (
            "ctfplotter",
            dict(scan_defocus_nm=[1800, 2600], use_expected=True, tune_fitting=True),
        ),
        ("ctfphaseflip", dict(defocus_nm=[2000])),
        ("ctfphaseflip", dict(defocus_nm=FOCUS, astigmatism_deg=[55.0] * 5)),
        ("ctfphaseflip", dict(defocus_nm=FOCUS, phase_deg=[-2.0] * 5)),
        ("ctfphaseflip", dict(**ASTIG, phase_shift_deg=2)),
        ("ctfphaseflip", dict(**ASTIG, unbinned_pitch_A=3)),
        ("ctfphaseflip", dict(**ASTIG, transforms=[-1, 0, 0, 1, 0, 0] * 5)),
        ("ctfphaseflip", dict(**ASTIG, interpolation_width_px=0)),
        ("ctfphaseflip", dict(**ASTIG, view_range=[2, 6])),
        ("ctfphaseflip", dict(defocus_nm=[2200, 2200, 2300, 2300, 2450])),
        ("mtffilter", dict(dose_e_A2=[1.0] * 5, prior_e_A2=[0.0] * 5)),
        ("mtffilter", dict(dose_e_A2=[1.0] * 5, prior_e_A2=[0.0, 1.0, 2.0, 3.0])),
        (
            "mtffilter",
            dict(
                dose_e_A2=[1.0] * 5,
                prior_e_A2=[0.0, 1.0, 2.0, 3.0, 4.0],
                initial_dose_e_A2=2.0,
            ),
        ),
        ("mtffilter", dict(fixed_image_dose_e_A2=2.0, bidirectional_views=5)),
        ("mtffilter", dict(fixed_image_dose_e_A2=2.0, low_pass=[0.25, 0.025])),
        ("mtffilter", dict(fixed_image_dose_e_A2=2.0, voltage_kv=150)),
        (
            "mtffilter",
            dict(fixed_image_dose_e_A2=2.0, critical_dose_factors=[0.0, -1.0, 3.0]),
        ),
        ("mtffilter", dict(low_pass=[0.5])),
        ("mtffilter", dict(high_pass_sigma=0.0)),
        ("mtffilter", dict(high_pass_sigma=0.0000001)),
        ("mtffilter", dict(low_pass=[0.25, 0.0000001])),
        ("mtffilter", dict(high_pass_sigma=float("inf"))),
    ],
)
def test_refuse_ambiguous_or_inapplicable_settings(tool, settings):
    with pytest.raises(ValueError):
        params = optics.Options.model_validate({"operation": tool, **settings})
        optics.plan(XY, 2.0, FLAT, 0.0, params)


def test_logical_angular_selection_and_model_application():
    p = optics.Options(
        operation="ctfphaseflip",
        defocus_nm=FOCUS,
        view_range=[2, 4],
        invert_angles=True,
        unbinned_pitch_A=1,
        transforms=[1, 0, 0, 1, 5, -3] * 5,
    )
    (step,), files = optics.plan(XY, 2.0, TILTS, 0.0, p)
    assert step.argv[0] == "ctfphaseflip"
    assert "StartingEndingViews 2,4" in files[step.stdin]
    assert "UnbinnedPixelSize 0.1" in files[step.stdin]
    assert "TransformFile alignment.xf" in files[step.stdin]
    assert list(map(float, files["angles.tlt"].split())) == list(TILTS)
    assert files["optics.defocus"].splitlines()[0] == "1 1 4.0 4.0 2570.0 2"
    with pytest.raises(ValueError, match="vertical"):
        optics.plan(XY, 2.0, TILTS, 2.0, p)


def test_preflight_preserves_movie_binding_and_refuses_missing_gain(tmp_path: Path):
    xy = (64, 96)
    plane = np.arange(64 * 96, dtype="<f4").reshape(xy[::-1])
    pixelio.write_stack(tmp_path / "source.mrc", xy, 5, 2.0, (plane,) * 5)
    p = optics.Options(
        operation="alignframes", movie_id="v1", gain=True, gain_rotation_flip=1
    )
    with pytest.raises(FileNotFoundError):
        optics.preflight(tmp_path, xy, 2.0, FLAT, 0.0, p)
    pixelio.write_stack(
        tmp_path / "gain.mrc", xy[::-1], 1, 2.0, (np.ones_like(plane.T),)
    )
    optics.preflight(tmp_path, xy, 2.0, FLAT, 0.0, p)
    with pytest.raises(ValueError, match="sampling"):
        optics.preflight(tmp_path, xy, 2.5, FLAT, 0.0, p)
    with pytest.raises(ValueError):
        optics.preflight(tmp_path, xy, 2.0, FLAT[:-1], 0.0, p)
    with pytest.raises(ValueError, match="one tilt"):
        optics.preflight(tmp_path, xy, 2.0, TILTS, 0.0, p)


def test_read_refuses_changed_controls_before_processing_products(tmp_path: Path):
    p = optics.Options(operation="mtffilter", fixed_image_dose_e_A2=2.0)
    args = (XY, 2.0, FLAT, 0.0, p)
    (_,), files = optics.plan(*args)
    (tmp_path / "mtffilter.in").write_text(
        files["mtffilter.in"].replace("Dose 2.", "Dose 3.")
    )
    with pytest.raises(ValueError, match="changed native control"):
        optics.read(tmp_path, *args)


def test_frame_exposure_count_and_flat_json():
    p = optics.Options.model_validate(
        dict(
            operation="alignframes",
            gain=True,
            frame_doses_e_A2=[0.75] * 4 + [1.0] * 4,
            unweighted_sum=True,
            voltage_kv=200,
        )
    )
    (step,), files = optics.plan(XY, 2.0, (0.0,) * 8, 0.0, p)
    assert "unweighted.mrc" in step.outputs
    assert "DebugOutput 1" in files[step.stdin]
    assert (
        "FixedFrameDoses 0.75,1,0.75,1,0.75,1,0.75,1,1.0,1,1.0,1,1.0,1,1.0,1"
        in files[step.stdin]
    )


@pytest.mark.parametrize(
    "settings",
    [
        dict(low_pass=[0.2, 0.04], high_pass_sigma=0.02),
        dict(low_pass=[10.0, 0.04], frequency_units=2),
        dict(low_pass=[1.0, 5.0], frequency_units=3),
        dict(low_pass=[0.1, 0.02], frequency_units=-4),
        dict(high_pass_sigma=-0.04),
        dict(fixed_image_dose_e_A2=2000.0),
        dict(dose_e_A2=[5.0], prior_e_A2=[2000.0]),
    ],
)
def test_refuses_filters_whose_radial_table_ends_before_x_nyquist(settings):
    p = optics.Options.model_validate(dict(operation="mtffilter", **settings))
    with pytest.raises(ValueError, match="X Nyquist"):
        optics.plan(XY, 2.0, (0.0,), 0.0, p)


@pytest.mark.parametrize(
    "settings",
    [
        dict(low_pass=[0.25, 0.06], high_pass_sigma=0.02),
        dict(low_pass=[8.0, 0.06], frequency_units=2),
        dict(low_pass=[0.8, 10.0 / 3.0], frequency_units=3),
        dict(low_pass=[0.125, 0.03], frequency_units=-4),
        dict(high_pass_sigma=-0.125),
        dict(fixed_image_dose_e_A2=12.5),
    ],
)
def test_supports_tables_extending_through_x_nyquist(settings):
    p = optics.Options.model_validate(dict(operation="mtffilter", **settings))
    (step,), _ = optics.plan(XY, 2.0, (0.0,), 0.0, p)
    assert step.outputs == ("weighted.mrc",)


def test_tuned_sampling_and_native_fallback(tmp_path: Path):
    p = optics.Options(
        operation="ctfplotter",
        scan_defocus_nm=[1900.0, 2600.0],
        tune_fitting=True,
        ps_resolution=201,
        tile_size=64,
    )
    args = ((64, 64), 2.0, (0.0,), 0.0, p)
    (step,), files = optics.plan(*args)
    assert "TuneFittingAndSampling 1" in files[step.stdin]
    for name, content in files.items():
        (tmp_path / name).write_text(content)
    log = tmp_path / step.log
    log.write_text("WARNING: Defocus value far off, falling back to settings\n")
    with pytest.raises(ValueError, match="falling back"):
        optics.read(tmp_path, *args)
    plane = np.arange(64 * 64, dtype="<f4").reshape((64, 64))
    pixelio.write_stack(tmp_path / "source.mrc", (64, 64), 1, 2.0, (plane,))
    log.write_text(
        "Fit error=0.19 def=2.30\n"
        "Final settings from tuning: fitting to 0.461/pixel,  cropping to 0.201 nm, PS resolution 269\n"
    )
    (tmp_path / "fit.defocus").write_text("1 1 0.00 0.00 2300 2\n")
    info = tmp_path / "ctfplotter.info"
    info.write_text(
        "TileSize = 64\nPsResolution = 269\nPixelToCrop = 0.201\n"
        "FittingStart = 0.152985\nFittingEnd = 0.921642\n"
    )
    report = optics.read(tmp_path, *args)
    assert optics.Report.model_validate_json(report.model_dump_json()) == report
    assert report.parameters.ps_resolution == 201
    observed = {m.name: m.value for m in report.qc}
    assert observed["fit_points"] == 269
    assert observed["fit_high"] == pytest.approx(0.460821)
    info.write_text(info.read_text().replace("0.201", "0.310"))
    with pytest.raises(ValueError, match="inconsistent"):
        optics.read(tmp_path, *args)


def test_fitted_views_are_not_inferred_from_native_row_order(tmp_path: Path):
    p = optics.Options(
        operation="ctfplotter",
        expected_defocus_nm=2120.0,
        invert_angles=True,
        views_to_skip=[3],
        search_phase=True,
    )
    (tmp_path / "ctfplotter.info").write_text("TileSize = 256\nPsResolution = 101\n")
    table = tmp_path / "fit.defocus"
    table.write_text(
        "4 0 0 0 0 3\n"
        "5 5 -4.00 -4.00 2305 -1.5\n"
        "4 4 -2.00 -2.00 2304 -2.5\n"
        "2 2  2.00  2.00 2302 -3.5\n"
        "1 1  4.00  4.00 2301 -4.5\n"
    )
    rows = optics._fitted(tmp_path, "Fit error=0.24", p, TILTS, [])
    assert [r.view for r in rows] == [1, 2, 4, 5]
    assert [r.angle_deg for r in rows] == [4, 2, -2, -4]
    assert [r.phase_deg for r in rows] == [-4.5, -3.5, -2.5, -1.5]
    table.write_text(table.read_text().replace("-4.00", "4.00"))
    with pytest.raises(ValueError, match="sign"):
        optics._fitted(tmp_path, "Fit error=0.24", p, TILTS, [])


def test_applied_tilts_and_optics_are_checked_before_reporting_phase_flip():
    p = optics.Options(
        operation="ctfphaseflip",
        defocus_nm=[2300.0, 2330.0],
        interpolation_width_px=-16,
        invert_angles=True,
    )
    log = (
        "volt=300 Kv, interpolationWidth=16 pixels, defocusTol=50 nm\n"
        "pixelSize=0.200000 nm, cs=2.700000 mm, ampContrast=0.070000\n"
        "defocus[0] = 2.300000 microns\ndefocus[1] = 2.330000 microns\n"
        "Slice 1, tilt angle is 2.00 degrees.\nstripPixelNum=512 interPixelNum=16\n"
        "Axis of constant Z: 86.90\n"
        "Slice 2, tilt angle is -2.00 degrees.\nstripPixelNum=512 interPixelNum=16\n"
        "Axis of constant Z: 86.90\n"
    )
    args = (p, 2.0, (-2.0, 2.0), -3.1)
    rows = optics._phase_model(log, *args, [])
    assert [r.angle_deg for r in rows] == [2.0, -2.0]
    for original, wrong in [
        ("86.90", "93.10"),
        ("-2.00", "2.00"),
        ("0.200000", "2.000000"),
    ]:
        with pytest.raises(ValueError, match="native"):
            optics._phase_model(log.replace(original, wrong), *args, [])


def test_motion_report_matches_all_rounded_frame_exposures():
    doses = tuple(
        optics.Dose(view=i + 1, prior_e_A2=3.0 + i, dose_e_A2=1.0) for i in range(13)
    )
    log = (
        "Prior dose 3.000   total dose 13.000  frame doses:\n"
        + " 1.000" * 12
        + "\n 1.000\n"
    )
    qc: list[optics.Metric] = []
    optics._motion_doses(log, doses, qc)
    assert qc[0].value == 13 and qc[0].source == "alignframes.log"
    with pytest.raises(ValueError, match="differ"):
        optics._motion_doses(log.replace("\n 1.000\n", "\n 1.750\n"), doses, [])
