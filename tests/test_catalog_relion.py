"""RELION 5.1.1 e7823d2 inventory and public setting drafts, without native tools."""

from typing import Any

import pytest
from pydantic import JsonValue

from wedgetomo.backend_catalog import discover
from wedgetomo.backend_settings import Settings, validate

RECON = "reconstruct_tomogram"
ALIGN = "align_tiltseries_runner"
CORR = "motioncorr_runner"
CTF = "ctffind_runner"
IMPORT = "relion_python_tomo_import SerialEM"
ARETOMO = "relion_python_tomo_align_tilt_series AreTomo"

# Independent transcription from the installed --help, preserving letter case.
INSTALLED = """
i t o w h d tn generate_split_tomograms only_do_unfinished bin binned_angpix
tiltangle_offset bfactor_per_edose j no_weight pre_weight Fc SNR ctf skip_wiener
keep_mean td tf x0 y0 z0 fourier skip_fourier_wiener lambda ctf_intact_first_peak
do_proj centre_proj thickness_proj theme list_themes version
""".split()


def entries(tool: str) -> dict[str, dict[str, Any]]:
    result = discover("RELION", tool=tool)
    rows = {r["option"]: r for r in result["options"]}
    assert len(rows) == result["count"]
    return rows


def draft(tool: str, **values: JsonValue) -> Settings:
    return Settings(
        format="wedge.native-settings/1",
        package="RELION",
        build="5.1.1 e7823d2",
        tool=tool,
        parameters=values,
    )


def test_pinned_reconstruction_parser_includes_common_arguments() -> None:
    rows = entries(RECON)
    assert {
        name
        for name, row in rows.items()
        if any(s.startswith("RELION/relion.txt:") for s in row["evidence"])
    } == set(INSTALLED)
    assert all(
        r["build"] == "5.1.1 e7823d2" and "CPU" in r["engine"] for r in rows.values()
    )
    assert rows["i"]["kind"] == rows["t"]["kind"] == "path"
    assert any("optimisation_set.cpp" in s for s in rows["t"]["evidence"])
    assert any("log.cpp" in s for s in rows["theme"]["evidence"])
    assert rows["theme"]["default"] == "molten"
    assert rows["h"]["kind"] == "int"
    assert rows["j"]["default"] == 1
    assert rows["SNR"]["default"] == 10
    assert rows["skip_wiener"]["default"] is False
    assert rows["Fc"]["kind"] == "flag"
    assert "Overrides" in rows["t"]["overrides"][0]
    assert "legacy" in rows["tiltangle_offset"]["limits"]
    assert "Forces ctf on" in rows["skip_wiener"]["overrides"]
    assert "applyWeight" in rows["pre_weight"]["overrides"][0]
    assert "Positive binned_angpix" in rows["bin"]["overrides"][0]
    assert "MPI" in rows["bfactor_per_edose"]["limits"]
    assert "100 Å" in rows["fourier"]["limits"]
    for name in ("x0", "y0", "z0"):
        assert rows[name]["default"] == 0
        assert "0.5" in rows[name]["limits"]


def test_coupled_projection_width_and_case_sensitive_drafts() -> None:
    rows = entries(RECON)
    width = rows["thickness_proj"]["default"]
    assert width == 10
    # Both endpoints are included by the native loop on a sufficiently deep map.
    count = len(range(64 - width // 2, 64 + width // 2 + 1))
    assert count == 11
    assert str(count) in rows["thickness_proj"]["limits"]
    valid = validate(draft(RECON, Fc=True, SNR=8.0, j=1, x0=0.5))
    assert valid.canonical == {"Fc": True, "SNR": 8.0, "j": 1, "x0": 0.5}
    assert valid.defaults["tn"] == "*"
    assert not valid.executable
    for name in ("fc", "snr", "gpu", "force_header_angpix"):
        with pytest.raises(ValueError):
            validate(draft(RECON, **{name: 1}))


def test_delegated_and_particle_dependent_engine_boundaries() -> None:
    align = entries(ALIGN)
    motion = entries(CORR)
    ctf = entries(CTF)
    assert "IMOD" in align["imod_patchtrack"]["engine"]
    assert "AreTomo2" in align["aretomo2"]["engine"]
    assert "AreTomo3" in align["aretomo_exe"]["limits"]
    assert "MotionCor2" in motion["use_motioncor2"]["engine"]
    assert "OpenMP" in motion["use_own"]["engine"]
    assert "CTFFIND" in ctf["ctffind_exe"]["engine"]
    assert ctf["phase_min"]["units"] == "degrees"
    assert ctf["ice_min"]["units"] == "Å⁻¹"
    assert ctf["exp_factor_dose"]["default"] == 100
    assert "use_given_ps" in ctf["extra_ice_stats"]["dependencies"]
    assert motion["interpolate_shifts"]["coverage"] == "experimental"
    assert motion["eer_grouping"]["default"] == 40
    assert 1148 % motion["eer_grouping"]["default"] == 28
    assert "drops" in motion["eer_grouping"]["limits"]
    assert entries("tomo_ctf")["angpix"]["coverage"] == "experimental"
    refine = entries("ctf_refinement")
    assert all(row["coverage"] == "excluded" for row in refine.values())
    assert {"p", "ref1", "ref2", "do_defocus", "per_frame_noise"} <= refine.keys()


@pytest.mark.parametrize(
    "tool,values",
    [
        (ALIGN, {"imod_fiducials": True, "aretomo2": True}),
        (ALIGN, {"other_wrapper_args": "--anything"}),
        (CORR, {"use_own": True, "use_motioncor2": True}),
        (CORR, {"interpolate_shifts": True}),
        (CORR, {"eer_grouping": 0}),
        (CTF, {"do_movie_thon_rings": True, "use_given_ps": True}),
        (IMPORT, {"dose-per-tilt-image": 2.0, "dose-per-movie-frame": 0.1}),
        (RECON, {"fourier": True, "generate_split_tomograms": True}),
        (RECON, {"w": True}),
    ],
)
def test_reject_ambiguous_invalid_and_deferred_settings(
    tool: str, values: dict[str, JsonValue]
) -> None:
    with pytest.raises(ValueError):
        validate(draft(tool, **values))


def test_python_launcher_keeps_rank_syntax_separate() -> None:
    delegated = entries(ARETOMO)
    assert delegated["gpu"]["repeatable"]
    result = validate(draft(ARETOMO, gpu=[0, 3]))
    assert result.canonical["gpu"] == [0, 3]
    assert not result.executable
    assert entries(ALIGN)["gpu"]["kind"] == "str"
    assert "current exposure" in entries(IMPORT)["dose-per-tilt-image"]["limits"]
    with pytest.raises(ValueError):
        validate(draft(ARETOMO, gpu="0:3"))


def test_manager_coverage_reference_and_python_polarity() -> None:
    catalog = discover("RELION")
    rows = catalog["options"]
    assert len({r["tool"] for r in rows}) == 11
    assert catalog["coverage"] == {
        "common": 124,
        "advanced": 42,
        "experimental": 8,
        "excluded": 73,
    }
    stable = [r for r in rows if r["coverage"] in ("common", "advanced")]
    assert len({r["tool"] for r in stable}) == 8
    assert all("Source only" not in r["support"] for r in stable)
    assert entries(IMPORT)["prefix"]["default"] == ""
    assert (
        "--no-invert-defocus-handedness"
        in entries(IMPORT)["invert-defocus-handedness"]["limits"]
    )
    assert "CPU-only" in entries(CORR)["use_motioncor2"]["limits"]
    assert any("strings.cpp" in s for s in entries(CORR)["bin_factor"]["evidence"])
    for key in ("ice_min", "ice_max"):
        row = entries(CTF)[key]
        assert "is_ctffind4" in row["dependencies"]
        assert "extra_ice_stats" not in row["dependencies"]
        assert "_avrot.txt" in row["limits"]
