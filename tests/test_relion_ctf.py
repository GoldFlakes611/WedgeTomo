"""CTFFIND 4.1.14 prompts, signed spectra and RELION tilt-series units."""

import math

import pytest
from test_relion_movie import member

from wedgetomo import processing, relion_star
from wedgetomo import relion_ctf as ctf
from wedgetomo import relion_movie as film


def test_signed_angle_uses_the_manager_writer_precision():
    assert ctf.star_value(-0.197748) == -0.19775
    assert ctf.star_value(0.197748) == 0.197748
    assert ctf.star_value(-0.0003126789) == -0.000312679
    with pytest.raises(ValueError, match="DefocusAngle"):
        film.check({"DefocusAngle": "-0.19774"}, DefocusAngle=ctf.star_value(-0.197748))


@pytest.mark.parametrize(
    "params",
    [
        {"Box": 321},
        {"ResMin": 5},
        {"ResMin": 50.001},
        {"ResMin": 100},
        {"dFMin": 50000},
        {"ResMax": 0},
        {"FStep": 0},
        {"ice_min": 0.28},
        {"ctfWin": 128},
        {"phase_min": 0},
        {"do_phaseshift": True, "phase_step": 200},
        {"tilt_search": True},
        {"do_phaseshift": True, "tilt_search": True},
        {"nominal_defocus_um": [-2.0]},
        {"nominal_view_ids": ["unpaired"]},
        {"nominal_view_ids": ["same", "same"], "nominal_defocus_um": [-2.0, -2.5]},
        {"nominal_view_ids": ["one"], "nominal_defocus_um": [-2.0, -2.5]},
        {"nominal_view_ids": ["one"], "nominal_defocus_um": [2.0]},
        {"localsearch_nominal_defocus": 1000.0},
        {"only_do_unfinished": True},
        {"ctffind_exe": "unspecified"},
        {"use_given_ps": True},
        {"use_noDW": True},
    ],
)
def test_reject_incompatible_settings(params):
    with pytest.raises(ValueError):
        ctf.Options.model_validate(params)


def test_plan_joins_nominal_priors_by_id(tmp_path):
    src = member(tmp_path, "views")
    params = dict(
        Box=128,
        ResMax=5,
        ctfWin=160,
        nominal_view_ids=["plus", "center", "minus"],
        nominal_defocus_um=[-2.5, -1.8, -2.1],
        localsearch_nominal_defocus=5000.0,
        do_phaseshift=True,
        phase_max=70.0,
        phase_step=5.0,
    )
    p = ctf.plan(tmp_path, src, ctf.KEY, params)
    rows = relion_star.parse(p.controls["views.star"])["WT"]
    assert [float(row["TomoNominalDefocus"]) for row in rows] == [-2.1, -2.5, -1.8]
    assert p.command.program == "relion_run_ctffind"
    args = p.command.arguments
    assert args[args.index("--ctffind_exe") + 1] == "ctffind"
    assert "--is_ctffind4" in args and "--tilt_search" not in args
    assert float(args[args.index("--ResMin") + 1]) == 30.0
    assert set(p.sources) == {
        "images/v0000.mrc",
        "images/v0001.mrc",
        "images/v0003.mrc",
    }
    assert set(p.inputs) == {"intake.json", *(r.role for r in p.sources.values())}
    effective = p.options.model_dump(mode="json")
    assert ctf.Options.model_validate(effective) == p.options
    assert {s.name for s in processing._values(effective)} == set(effective)
    retained, scratch = ctf.space(src, ctf.KEY, params)
    assert (
        scratch
        >= retained + sum(r.size for r in p.sources.values()) + 1024 + 4 * 160 * 160
    )
    global_plan = ctf.plan(tmp_path, src, ctf.KEY, dict(Box=128))
    assert b"TomoNominalDefocus" not in global_plan.controls["views.star"]
    assert global_plan.options.margin_A == 0.0
    for extra in (
        dict(nominal_view_ids=["plus", "minus", "excluded"]),
        dict(ResMax=3.0),
        dict(ctfWin=220),
        dict(FStep=15000),
    ):
        with pytest.raises(ValueError):
            ctf.plan(tmp_path, src, ctf.KEY, {**params, **extra})


def view(prior=0.0):
    return film.View(
        id="view",
        section=0,
        acquisition=1,
        tilt_deg=-7.0,
        prior_e_A2=prior,
        dose_e_A2=2.0,
        nominal_defocus_um=-2.1,
    )


def test_search_units_caps_and_partial_native_bounds():
    opts = dict(
        dFMin=15000.0,
        dFMax=24000.0,
        ResMax=5.0,
        exp_factor_dose=60.0,
        localsearch_nominal_defocus=7500.0,
        nominal_view_ids=["view"],
        nominal_defocus_um=[-2.1],
    )
    effective = ctf.search(view(18.0), ctf.Options.model_validate(opts))
    assert (effective.min_defocus_A, effective.max_defocus_A) == (15000.0, 28500.0)
    assert effective.max_resolution_A == pytest.approx(6.749294038)
    assert not effective.resolution_capped
    clipped = ctf.search(
        view(18.0), ctf.Options.model_validate({**opts, "exp_factor_dose": 2.0})
    )
    assert clipped.max_resolution_A == 27.0 and clipped.resolution_capped
    fixed = ctf.search(view(18.0), ctf.Options(exp_factor_dose=0.0))
    assert (fixed.min_defocus_A, fixed.max_defocus_A, fixed.max_resolution_A) == (
        10000.0,
        50000.0,
        7.0,
    )


def dialogue(phase):
    p = ctf.Options(
        ResMax=5.0,
        do_phaseshift=phase,
        nominal_view_ids=("view",),
        nominal_defocus_um=(-2.1,),
    )
    c = film.Calibration(
        xy=(1024, 1024),
        pitch_A=2.0,
        axis_deg=13.0,
        voltage_kV=300.0,
        cs_mm=2.7,
        amplitude_contrast=0.07,
        views=(view(),),
    )
    stem = "ctf/images/v0000"
    lines = [
        ("Input image file name", stem + ".mrc"),
        ("Output diagnostic image file name", stem + ".ctf"),
        ("Pixel size", "2"),
        ("Acceleration voltage", "300"),
        ("Spherical aberration", "2.7"),
        ("Amplitude contrast", "0.07"),
        ("Size of amplitude spectrum to compute", "512"),
        ("Minimum resolution", "30"),
        ("Maximum resolution", "5"),
        ("Minimum defocus", "11000"),
        ("Maximum defocus", "31000"),
        ("Defocus search step", "250"),
        ("Do you know what astigmatism is present?", "no"),
        ("Slower, more exhaustive search?", "yes"),
        ("Use a restraint on astigmatism?", "yes"),
        ("Expected (tolerated) astigmatism", "0"),
        ("Find additional phase shift?", "yes" if phase else "no"),
    ]
    if phase:
        lines.extend(
            [
                ("Minimum phase shift (rad)", "0"),
                ("Maximum phase shift (rad)", "3.14159"),
                ("Phase shift search step", "0.174533"),
            ]
        )
    lines.append(("Do you want to set expert options?", "no"))
    log = (
        "Version : 4.1.14\nMode : Scripted\n\n"
        + "".join(f"{label} : {value}\n" for label, value in lines)
        + "File name: v0000.mrc\n"
    )
    manager = "".join(value + "\n" for _, value in lines) + "no\n"
    script = f"#!/usr/bin/env /bin/sh\nenv LC_ALL=C ctffind > {stem}_ctffind4.log << EOF\n{manager}EOF\nexit 0\n"
    return dict(
        stem=stem,
        c=c,
        p=p,
        s=ctf.search(view(), p),
        script=script,
        manager=manager,
        worker=manager,
        log=log,
    )


@pytest.mark.parametrize("phase", [True, False])
def test_all_scripted_answers_match_unchanged_worker_stream(phase):
    args = dialogue(phase)
    assert len(args["manager"].splitlines()) == (22 if phase else 19)
    assert ctf._dialogue(**args) == "ctf/images/v0000.mrc"
    for name, changed in (
        ("worker", args["worker"] + "no\n"),
        ("script", args["script"].replace("31000", "51000")),
        ("log", args["log"].replace("4.1.14", "5.0.2")),
        ("log", args["log"].replace("expert options? : no", "expert options? : yes")),
        ("log", args["log"].replace("Pixel size : 2", "Pixel size : 1")),
        ("log", args["log"].replace("File name:", "")),
    ):
        with pytest.raises(ValueError):
            ctf._dialogue(**{**args, name: changed})
    if phase:
        with pytest.raises(ValueError, match="phase"):
            ctf._dialogue(**{**args, "log": args["log"].replace("3.14159", "180")})


def test_resumed_worker_borrowing_another_tilts_bounds():
    record = dialogue(False)
    record["s"] = ctf.search(view(15.0), record["p"])
    with pytest.raises(ValueError, match="Maximum resolution"):
        ctf._dialogue(**record)


SOURCE = "ctf/images/v0000.mrc"
HEADER = f"""# Output from CTFFind version 4.1.14, numerical control
# Input file: {SOURCE} ; Number of micrographs: 1
# Pixel size: 2
# Box size: 512
"""


def test_astigmatism_handed_coordinates_and_infinite_diagnostic_limit():
    text = (
        HEADER
        + "# Columns: index U V azimuth phase cc limit\n1 23500 18500 31 0.471239 0.79 inf\n"
    )
    fit = ctf._fit(text, SOURCE, True)
    assert fit.directional_A(31) == 23500 and fit.directional_A(121) == 18500
    assert fit.directional_A(211) == pytest.approx(23500)
    assert fit.directional_A(-31) == pytest.approx(19602.01774)
    assert math.degrees(fit.phase_rad) == pytest.approx(27, abs=0.00001)
    assert fit.resolution_A is None
    assert fit == ctf.Fit.model_validate_json(fit.model_dump_json())
    for bad in (
        text + text,
        text.replace("1 23500", "2 23500"),
        text.replace("18500", "nan"),
        text.replace(SOURCE, "unknown.mrc"),
        text.replace(" inf", ""),
    ):
        with pytest.raises(ValueError):
            ctf._fit(bad, SOURCE, True)
    with pytest.raises(ValueError, match="phase"):
        ctf._fit(text, SOURCE, False)


def test_optional_worker_diagnostics_keep_their_own_sampling_and_units():
    log = "Pixel size for fitting          : 1.400 Angstroms\nCTF aliasing apparent from      : 3.1 Angstroms\n"
    assert ctf._diagnostics(log) == (1.4, 3.1)
    assert ctf._diagnostics("Thon rings with good fit up to  : 2.8 Angstroms\n") == (
        None,
        None,
    )


def test_radial_density_is_inclusive_and_requires_an_upper_bracket():
    curves = (
        HEADER
        + "# 6 lines per micrograph:\n0 .18 .2 .21 .23 .25\n8 -.5 .75 -1 3 8\n"
        + "1 2 3 4 5 6\n" * 4
    )
    value, count, span = ctf._band(
        curves, SOURCE, ctf.Options(ice_min=0.18, ice_max=0.21)
    )
    assert value == 2.25 and count == 3 and span == pytest.approx((0.18, 0.21))
    for lower in (0.2, 0.25):
        assert ctf._band(curves, SOURCE, ctf.Options(ice_min=lower)) == (0.0, 0, None)
    for bad in (
        curves.replace(".21", ".2"),
        curves.replace(".75", "nan"),
        curves.replace(SOURCE, "absent.mrc"),
        curves.rsplit("\n", 2)[0],
    ):
        with pytest.raises(ValueError):
            ctf._band(bad, SOURCE, ctf.Options())
