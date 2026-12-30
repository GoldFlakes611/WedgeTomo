"""Offline RELION command contracts. No third-party worker or data required."""

import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest

from wedgetomo import backend_catalog, backend_command, backend_settings, cli
from wedgetomo import relion_options as rel

OWN = {"i": "movies.star", "use_own": True}
CTF = {"i": "images.star", "is_ctffind4": True}
AT = {"i": "tilts.star", "aretomo2": True}
VOLUME = {"t": "series.star", "o": "out/", "w": 160, "h": 160, "d": 64}
PY_ALIGN = {"tilt-series-star-file": "tilts.star", "output-directory": "fit/"}
SERIALEM = {
    "mdoc-file-pattern": "data/TS*.mdoc",
    "tilt-image-movie-pattern": "data/TS */*.mrc",
    "output-directory": "import/",
    "nominal-tilt-axis-angle": -13.5,
    "nominal-pixel-size": 4,
    "voltage": 300,
    "spherical-aberration": 2.7,
    "amplitude-contrast": 0.07,
    "optics-group-name": "optics1",
}


def settings(tool: str, **parameters: Any) -> backend_settings.Settings:
    return backend_settings.Settings(
        format="wedge.native-settings/1",
        package="RELION",
        build="5.1.1 e7823d2",
        tool=tool,
        parameters=parameters,
    )


def render(tool: str, **parameters: Any) -> rel.Invocation:
    return rel.compile(settings(tool, **parameters))


def test_partial_runs_and_known_worker_resolution_are_explicit() -> None:
    for tool, options in ((rel.MOTION, OWN), (rel.CTF, CTF)):
        assert "resume_warning" in render(tool, **options, do_at_most=1).derived
        assert (
            "resume_warning" in render(tool, **options, only_do_unfinished=True).derived
        )
        assert "resume_warning" not in render(tool, **options).derived
    native = render(rel.CTF, **CTF)
    assert "resolution_warning" in native.derived and "--ResMin" not in native.argv
    assert "resolution_warning" not in render(rel.CTF, **CTF, ResMin=50).derived
    assert "resolution_warning" in render(rel.CTF, **CTF, ResMin=50.001).derived


def test_every_stable_field_has_an_explicit_non_default_route() -> None:
    # Transport fixtures only. Simultaneous switches here demonstrate delivery
    # to the manager, with its inactive values reported independently.
    profiles: list[tuple[str, dict[str, Any]]] = [
        (
            rel.MOTION,
            dict(
                **OWN,
                o="motion/",
                j=2,
                max_io_threads=1,
                only_do_unfinished=True,
                do_at_most=3,
                first_frame_sum=2,
                last_frame_sum=7,
                group_frames=2,
                gainref="gain.mrc",
                gain_flip=1,
                gain_rot=2,
                defect_file="bad.txt",
                skip_logfile=True,
                skip_defect=True,
                bfactor=125,
                max_iter=6,
                ccf_downsample=0.5,
                bin_factor=2,
                early_binning=True,
                patch_x=3,
                patch_y=4,
                voltage=300,
                angpix=4,
                dose_weighting=True,
                dose_per_frame=0.25,
                dose_motionstats_cutoff=2.5,
                preexposure=0.5,
                even_odd_split=True,
                save_noDW=True,
                grouping_for_ps=2,
                ps_size=128,
                float16=True,
            ),
        ),
        (
            rel.MOTION,
            dict(
                **OWN,
                bin_factor=2,
                no_early_binning=True,
                eer_grouping=2,
                eer_upsampling=2,
            ),
        ),
        (
            rel.MOTION,
            dict(
                i="movies.star",
                use_motioncor2=True,
                motioncor2_exe="MotionCor2",
                gpu="0",
                archive="archive/",
            ),
        ),
        (
            rel.CTF,
            dict(
                **CTF,
                o="fit/",
                j=2,
                ctffind_exe="ctffind",
                use_noDW=True,
                Box=128,
                CS=2.7,
                HT=300,
                AmpCnst=0.07,
                angpix=2,
                ctfWin=144,
                fast_search=True,
                do_phaseshift=True,
                phase_min=5,
                phase_max=35,
                phase_step=2,
                dFMin=15000,
                dFMax=27000,
                dAst=4500,
                FStep=200,
                ResMin=60,
                ResMax=10,
                tilt_search=True,
                exp_factor_dose=80,
                localsearch_nominal_defocus=5000,
                do_at_most=1,
                only_do_unfinished=True,
            ),
        ),
        (
            rel.CTF,
            dict(
                **CTF,
                do_movie_thon_rings=True,
                movie_rootname="_raw.mrcs",
                avg_movie_frames=2,
            ),
        ),
        (
            rel.CTF,
            dict(
                **CTF,
                use_given_ps=True,
                extra_ice_stats=True,
                ice_min=0.24,
                ice_max=0.29,
            ),
        ),
        (rel.CTF, dict(**CTF, only_make_star=True)),
        (
            rel.ALIGN,
            dict(
                i="tilts.star",
                o="fit/",
                imod_patchtrack=True,
                patch_size=24,
                patch_overlap=20,
                tomogram_thickness=25.6,
                adoc_template="patch.adoc",
                batchtomo_exe="batchruntomo",
            ),
        ),
        (
            rel.ALIGN,
            dict(
                i="tilts.star",
                imod_fiducials=True,
                fiducial_diameter=6,
                do_at_most=1,
                only_do_unfinished=True,
            ),
        ),
        (
            rel.ALIGN,
            dict(
                **AT,
                aretomo_exe="AreTomo2",
                gpu="0",
                aretomo_ctf=True,
                aretomo_phaseshift=True,
                aretomo_tiltcorrect=True,
                aretomo_tiltcorrect_angle=1.25,
                aretomo_reconstruct=True,
                aretomo_VolZ=64,
                aretomo_OutBin=2,
                aretomo_sart=True,
                aretomo_sart_iter=3,
                aretomo_sart_proj=4,
            ),
        ),
        (rel.ALIGN, dict(**AT, aretomo_only_reconstruct=True, aretomo_VolZ=64)),
        (
            rel.RECON,
            dict(
                **VOLUME,
                tn="A",
                j=2,
                x0=0.5,
                y0=-0.5,
                z0=1,
                keep_mean=True,
                do_proj=True,
                centre_proj=-1,
                thickness_proj=4,
                generate_split_tomograms=True,
                ctf=True,
                no_weight=True,
                SNR=6,
                bin=2,
                Fc=True,
                tiltangle_offset=0.75,
                td=5,
                tf=4,
            ),
        ),
        (
            rel.RECON,
            dict(
                i="set.star",
                w=160,
                h=160,
                d=64,
                o="all/",
                only_do_unfinished=True,
                pre_weight=True,
                skip_wiener=True,
                bfactor_per_edose=3.5,
            ),
        ),
        (
            rel.RECON,
            {
                **VOLUME,
                "fourier": True,
                "binned_angpix": 8,
                "lambda": 7,
                "ctf_intact_first_peak": True,
            },
        ),
        (
            rel.RECON,
            dict(**VOLUME, fourier=True, binned_angpix=8, skip_fourier_wiener=True),
        ),
        (
            rel.IMPORT,
            {
                **SERIALEM,
                "images-are-motion-corrected": True,
                "invert-defocus-handedness": True,
                "dose-per-tilt-image": 2,
                "mtf-file": "detector.star",
                "prefix": "WT",
            },
        ),
        (rel.IMPORT, {**SERIALEM, "dose-per-movie-frame": 0.25}),
        (
            rel.IMOD_FID,
            {
                **PY_ALIGN,
                "tomogram-name": "TS1",
                "nominal-fiducial-diameter-nanometers": 6,
            },
        ),
        (
            rel.IMOD_PATCH,
            {
                **PY_ALIGN,
                "tomogram-name": "TS1",
                "patch-size-nanometers": 24,
                "patch-overlap-percentage": 20,
            },
        ),
        (
            rel.ARETOMO,
            {
                **PY_ALIGN,
                "tomogram-name": "TS1",
                "sample-thickness-nanometers": 25.6,
                "do-tilt-angle-offset-correction": True,
                "gpu": [0, 1],
            },
        ),
    ]
    catalog = backend_catalog.discover("RELION")
    expected = {
        (r["tool"], r["option"]): r["default"]
        for r in catalog["options"]
        if r["coverage"] in ("common", "advanced")
    }
    observed = set()
    for tool, parameters in profiles:
        request = settings(tool, **parameters)
        cmd = backend_command.render(request)
        assert isinstance(cmd, rel.Invocation)
        assert cmd.format == "wedge.relion-invocation/1"
        assert not cmd.executable and not cmd.stdin
        assert cmd.catalog_sha256 == catalog["sha256"]["RELION"]
        assert cmd == rel.Invocation.model_validate_json(cmd.model_dump_json())
        assert cmd == rel.compile(
            backend_settings.Settings.model_validate_json(request.model_dump_json())
        )
        assert cmd.canonical == parameters and set(cmd.transport) == set(parameters)
        assert cmd.defaults == {
            k: v for (t, k), v in expected.items() if t == tool and k not in parameters
        }
        for k, value in parameters.items():
            positions = [i for i, token in enumerate(cmd.argv) if token == "--" + k]
            assert positions, (tool, k)
            if value is not True:
                items = value if isinstance(value, list) else [value]
                assert [cmd.argv[i + 1] for i in positions] == list(map(str, items))
            if value != expected[tool, k]:
                observed.add((tool, k))
    assert len(expected) == 166
    assert observed == set(expected)


def test_native_defaults_and_cli_saved_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    request = settings(rel.MOTION, **OWN, use_motioncor2=False, j=1, preexposure=0.5)
    result = rel.compile(request)
    assert result.program == "relion_run_motioncorr"
    assert result.argv == (
        "--i",
        "movies.star",
        "--j",
        "1",
        "--preexposure",
        "0.5",
        "--use_own",
    )
    assert result.transport["use_motioncor2"] == "omitted_false"
    assert result.defaults["o"] == "MotionCorr"
    assert render(rel.ALIGN, **AT).defaults["o"] == "AlignTiltSeries/"
    assert render(rel.CTF, **CTF).defaults["o"] == "CtfEstimate/"
    path = tmp_path / "render.json"
    path.write_text(request.model_dump_json())
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "argv", ["wedge", "science", "command", str(path)])
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out) == result.model_dump(mode="json")
    path.write_text(
        request.model_copy(update={"build": "5.1.1 other"}).model_dump_json()
    )
    assert cli.main() == 1
    assert "build" in json.loads(capsys.readouterr().err)["error"]


def test_motion_precision_and_coupled_modes() -> None:
    at = render(rel.MOTION, **OWN, bin_factor=1.01)
    above = render(rel.MOTION, **OWN, bin_factor=1.01001)
    assert at.canonical["bin_factor"] == 1.01
    assert at.derived["native_float32"] == {"bin_factor": 1.0099999904632568}
    assert (
        at.derived["early_binning"] is False and above.derived["early_binning"] is True
    )
    cmd = render(
        rel.MOTION,
        **OWN,
        j=4,
        max_io_threads=2,
        early_binning=True,
        no_early_binning=True,
        bin_factor=2,
        patch_x=2,
        patch_y=6,
        first_frame_sum=2,
        last_frame_sum=8,
        preexposure=0.5,
        dose_per_frame=0.25,
        dose_weighting=True,
        save_noDW=True,
        even_odd_split=True,
    )
    assert cmd.derived["early_binning"] is False
    assert cmd.derived["local_fit_requested"] is False
    assert cmd.derived["inactive"] == ["early_binning", "patch_x", "patch_y"]
    assert cmd.derived["io_threads"] == 2
    assert cmd.derived["additional_prior_e_A2"] == 0.5
    assert cmd.derived["frame_dose_e_A2"] == 0.25
    assert cmd.derived["save_noDW"] is True
    ext = render(
        rel.MOTION, i="movies.star", use_motioncor2=True, grouping_for_ps=-1, gpu="0:1"
    )
    assert ext.derived["engine"] == "external MotionCor2"
    assert "licensed" in str(ext.derived["execution_limit"])
    assert "--use_own" not in ext.argv and not ext.executable


def test_ctffind_supplied_spectrum_and_ice_window() -> None:
    density = render(rel.CTF, **CTF, ice_min=0.18, ice_max=0.21, j=2)
    assert (
        "--extra_ice_stats" not in density.argv and "--use_given_ps" not in density.argv
    )
    assert density.derived["inactive"] == ["j"]
    source = render(
        rel.CTF,
        **CTF,
        use_noDW=True,
        use_given_ps=True,
        extra_ice_stats=True,
        Box=128,
        angpix=2,
        ctfWin=-1,
        do_phaseshift=True,
        phase_min=10,
        phase_max=90,
        phase_step=2,
    )
    assert source.canonical["use_noDW"] is True
    assert source.derived["use_noDW"] is False
    assert source.derived["sampling_source"] == "spectrum header"
    assert source.derived["inactive"] == ["Box", "angpix", "use_noDW"]
    assert source.derived["phase_range_rad"] == pytest.approx(
        [math.pi / 18, math.pi / 2, math.pi / 90]
    )
    assert (
        render(rel.CTF, **CTF, only_make_star=True).derived["engine"]
        == "RELION log consolidation"
    )


def test_alignment_reuse_and_python_routes() -> None:
    fit = render(
        rel.ALIGN,
        **AT,
        aretomo_tiltcorrect=True,
        aretomo_tiltcorrect_angle=180,
        aretomo_ctf=True,
        aretomo_phaseshift=True,
    )
    assert fit.derived["tilt_offset_deg"] == "estimate"
    assert fit.derived["phase_search_deg"] == [90, 180]
    reuse = render(rel.ALIGN, **AT, aretomo_only_reconstruct=True, aretomo_VolZ=128)
    assert "--aretomo_reconstruct" not in reuse.argv
    assert reuse.derived["aretomo_reconstruct"] and not reuse.derived["align"]
    assert reuse.derived["reconstruction"] == "WBP" and not reuse.derived["ctf"]
    patch = render(
        rel.IMOD_PATCH,
        **PY_ALIGN,
        **{"patch-size-nanometers": 24.25, "patch-overlap-percentage": 20},
    )
    assert patch.derived["patch_size_A"] == 242
    assert patch.derived["aggregate_star"] is True
    py = render(
        rel.ARETOMO,
        **PY_ALIGN,
        **{
            "do-tilt-angle-offset-correction": False,
            "tomogram-name": "seriesA",
            "gpu": [1, 0],
        },
    )
    assert py.program == "relion_python_tomo_align_tilt_series"
    assert py.argv[:6] == (
        "AreTomo",
        "--no-do-tilt-angle-offset-correction",
        "--gpu",
        "1",
        "--gpu",
        "0",
    )
    assert not py.derived["aggregate_star"] and py.derived["output_pixel_size_A"] == 20


def test_serialem_optional_polarity_and_literal_globs() -> None:
    omitted = render(rel.IMPORT, **SERIALEM)
    assert omitted.program == "relion_python_tomo_import"
    assert omitted.argv[0] == "SerialEM"
    assert "data/TS */*.mrc" in omitted.argv
    assert omitted.defaults["invert-defocus-handedness"] is None
    assert omitted.defaults["prefix"] == ""
    assert "inclusive" in str(omitted.derived["dose_source"])
    explicit = render(
        rel.IMPORT,
        **SERIALEM,
        **{
            "invert-defocus-handedness": False,
            "images-are-motion-corrected": False,
            "dose-per-movie-frame": 0.25,
        },
    )
    assert "--no-invert-defocus-handedness" in explicit.argv
    assert "--no-images-are-motion-corrected" in explicit.argv
    assert explicit.derived["rlnTomoHand"] == 1
    assert explicit.derived["image_column"] == "rlnMicrographMovieName"
    assert explicit.derived["dose_source"] == "dose-per-movie-frame"
    corrected = render(
        rel.IMPORT,
        **SERIALEM,
        **{
            "invert-defocus-handedness": True,
            "images-are-motion-corrected": True,
            "dose-per-tilt-image": 2,
        },
    )
    assert corrected.derived["rlnTomoHand"] == -1
    assert corrected.derived["image_column"] == "rlnMicrographName"


def test_reconstruction_effective_values_and_dimensions() -> None:
    real = render(
        rel.RECON,
        **VOLUME,
        i="optimisation.star",
        pre_weight=True,
        skip_wiener=True,
        bin=3,
        do_proj=True,
        centre_proj=1,
        thickness_proj=4,
    )
    assert real.derived["tomograms_source"] == "t"
    assert real.derived["volume_xyz"] == [53, 53, 21]
    assert real.derived["unclipped_slab_planes"] == 5
    assert real.derived["ctf"] and not real.derived["wiener_division"]
    assert real.derived["first_peak_intact"]
    assert not real.derived["applyWeight"]
    ctf = render(rel.RECON, **VOLUME, no_weight=True, ctf=True, SNR=6)
    assert ctf.derived["wiener_division"] and not ctf.derived["applyWeight"]
    assert ctf.derived["first_peak_intact"]
    fourier = render(
        rel.RECON, **VOLUME, fourier=True, bin=2, binned_angpix=6, bfactor_per_edose=3.5
    )
    assert fourier.derived["image_source"] == "per-view halves"
    assert fourier.derived["inactive"] == ["bfactor_per_edose", "bin"]
    assert "volume_xyz" not in fourier.derived
    assert fourier.derived["ctf"] and fourier.derived["wiener_division"]
    assert "solver_warning" in fourier.derived


@pytest.mark.parametrize(
    "tool,values",
    [
        (rel.MOTION, {"i": "movie.star"}),
        (rel.MOTION, {**OWN, "use_motioncor2": True}),
        (rel.MOTION, {**OWN, "j": True}),
        (rel.MOTION, {**OWN, "j": 2**31}),
        (rel.MOTION, {**OWN, "dose_per_frame": 0}),
        (rel.MOTION, {**OWN, "preexposure": -0.1}),
        (rel.MOTION, {**OWN, "dose_weighting": True, "even_odd_split": True}),
        (rel.MOTION, {**OWN, "dose_weighting": True, "voltage": 120}),
        (rel.MOTION, {**OWN, "gain_rot": 1}),
        (rel.MOTION, {**OWN, "first_frame_sum": 4, "last_frame_sum": 3}),
        (rel.MOTION, {**OWN, "bin_factor": 1e-50}),
        (rel.MOTION, {**OWN, "bfactor": 1e39}),
        (rel.MOTION, {**OWN, "grouping_for_ps": 2, "ps_size": 71}),
        (rel.MOTION, {**OWN, "float16": True}),
        (rel.MOTION, {**OWN, "gpu": "0"}),
        (rel.MOTION, {**OWN, "i": "--j"}),
        (rel.MOTION, {**OWN, "i": "raw/*.mrc"}),
        (rel.MOTION, {**OWN, "other_motioncor2_args": "raw"}),
        (
            rel.MOTION,
            {"i": "movies.star", "use_motioncor2": True, "grouping_for_ps": 1},
        ),
        (rel.CTF, {**CTF, "ctfWin": 144, "use_given_ps": True}),
        (rel.CTF, {**CTF, "ctfWin": 144, "do_movie_thon_rings": True}),
        (rel.CTF, {**CTF, "extra_ice_stats": True}),
        (rel.CTF, {**CTF, "ice_min": 0.22, "ice_max": 0.17}),
        (rel.CTF, {**CTF, "movie_rootname": "_movie.mrc"}),
        (rel.CTF, {**CTF, "phase_step": 2.0}),
        (rel.CTF, {**CTF, "ResMin": 6.0}),
        (rel.CTF, {**CTF, "dFMax": 9000}),
        (rel.CTF, {**CTF, "AmpCnst": 1.2}),
        (rel.CTF, {**CTF, "Box": 127.5}),
        (rel.CTF, {**CTF, "Box": 2**24 + 1}),
        (rel.CTF, {"i": "views.star", "fast_search": True}),
        (rel.ALIGN, {"i": "series.star"}),
        (
            rel.ALIGN,
            {"i": "series.star", "imod_patchtrack": True, "patch_overlap": 100},
        ),
        (rel.ALIGN, {**AT, "adoc_template": "file.adoc"}),
        (rel.ALIGN, {**AT, "aretomo_reconstruct": True}),
        (rel.ALIGN, {**AT, "aretomo_sart": True}),
        (rel.ALIGN, {**AT, "aretomo_phaseshift": True}),
        (rel.ALIGN, {**AT, "aretomo_tiltcorrect_angle": 4}),
        (rel.ALIGN, {**AT, "gpu": "0::1"}),
        (rel.ALIGN, {**AT, "other_wrapper_args": "untyped"}),
        (rel.RECON, {**VOLUME, "fourier": True}),
        (rel.RECON, {**VOLUME, "fourier": True, "binned_angpix": 8, "x0": 0.5}),
        (rel.RECON, {**VOLUME, "skip_fourier_wiener": True}),
        (rel.RECON, {**VOLUME, "SNR": 4, "no_weight": True}),
        (rel.RECON, {**VOLUME, "bin": 1000}),
        (rel.RECON, {**VOLUME, "centre_proj": 2}),
        (rel.RECON, {**VOLUME, "tn": "A", "o": "reconstruction.mrc"}),
        (rel.RECON, {**VOLUME, "tn": "A", "only_do_unfinished": True}),
        (rel.IMPORT, {**SERIALEM, "mdoc-file-pattern": "/input/*.mdoc"}),
        (rel.IMPORT, {**SERIALEM, "amplitude-contrast": 7}),
        (rel.IMPORT, {**SERIALEM, "nominal-pixel-size": 0}),
        (rel.IMPORT, {**SERIALEM, "dose-per-movie-frame": 0, "dose-per-tilt-image": 1}),
        (rel.IMPORT, {**SERIALEM, "pipeline_control": "outside"}),
        (rel.IMOD_FID, PY_ALIGN),
        (
            rel.IMOD_PATCH,
            {**PY_ALIGN, "patch-overlap-percentage": 20, "patch-size-nanometers": 0.01},
        ),
        (rel.ARETOMO, {**PY_ALIGN, "gpu": "0:1"}),
        (rel.ARETOMO, {**PY_ALIGN, "gpu": [0, 0]}),
        ("tomo_ctf", {"angpix": 1}),
        ("ctf_refinement", {"do_defocus": True}),
        ("relion_python_tomo_exclude_tilt_images", {"output-directory": "out"}),
    ],
)
def test_reject_wrong_mode_missing_dependency_or_invalid_domain(
    tool: str, values: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        render(tool, **values)
