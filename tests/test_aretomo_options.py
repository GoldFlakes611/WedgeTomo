"""Portable checks of the 2.2.2 argument contract without a native launch."""

import json
import sys
from typing import Any

import pytest

from wedgetomo import aretomo_options, backend_catalog, backend_settings, cli


def settings(**values: Any) -> backend_settings.Settings:
    return backend_settings.Settings(
        format="wedge.native-settings/1",
        package="AreTomo3",
        tool="AreTomo3",
        build="2.2.2",
        parameters=values,
    )


def test_exact_stack_arguments_and_saved_cli_replay(tmp_path, monkeypatch, capsys):
    request = settings(
        Cmd=1,
        InPrefix="input/scene.mrc",
        Kv=300,
        CorrCTF=0,
        AtPatch=[4, 4],
        DarkTol=0.3,
        TiltAxis=[11, -1],
        TiltCor=[0, 0],
        AlignZ=128,
        VolZ=128,
        Serial=0,
        SplitSum=1,
        Gpu=[0],
    )
    result = aretomo_options.compile(request)
    assert (
        result.argv
        == (
            "-AlignZ 128 -AtPatch 4 4 -Cmd 1 -CorrCTF 0 -DarkTol 0.3 -Gpu 0 "
            "-InPrefix input/scene.mrc -Serial 0 -SplitSum 1 -TiltAxis 11 -1 "
            "-TiltCor 0 0 -VolZ 128 -kV 300"
        ).split()
    )
    assert result.canonical["kV"] == 300 and "Kv" not in result.canonical
    assert result.derived["input"] == "tilt series"
    assert result.derived["Serial"] == 0
    assert result.derived["alignment"] == "local fit"
    assert result.derived["ctf_estimation_requested"] is True
    assert result.derived["ctf_estimation_disabled_by_CorrCTF"] is False
    assert result.derived["volumes"][0]["correction_requested"] is False
    assert result.derived["correction_lowpass"] is None
    assert result.derived["ctf_correction"]["status"] == "off"
    assert result.derived["volumes"][0]["correction_lowpass"] is None
    assert not result.stdin and not result.executable
    assert set(result.transport.values()) == {"argv"}
    assert result.program == "AreTomo3" and result.build == "2.2.2"
    assert result.catalog_sha256 == backend_settings.validate(request).catalog_sha256
    assert result == aretomo_options.Invocation.model_validate_json(
        result.model_dump_json()
    )
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("WEDGE_AT_WORKER", raising=False)
    path = tmp_path / "saved.json"
    path.write_text(json.dumps(request.model_dump(), sort_keys=True))
    monkeypatch.setattr(sys, "argv", ["wedge", "science", "command", str(path)])
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out) == result.model_dump(mode="json")
    path.write_text(settings(Kv=300, kV=200).model_dump_json())
    assert cli.main() == 1
    assert "duplicate native setting" in capsys.readouterr().err


def test_exact_native_text_and_numeric_boundaries():
    req = settings(
        gain="data test/new.gain",
        FmDose=0.00390625,
        EerSampling=2,
        McBin=16,
        Gpu=[1, 0],
        Mag=[1.001, 1, -12.345678923],
        Cmd=0,
        InSkips="_ODD,_EVN",
        Serial=1,
        McPatch=[1, 1],
        Group=[1, 1],
    )
    result = aretomo_options.compile(req)
    assert result.argv == [
        "-Cmd",
        "0",
        "-EerSampling",
        "2",
        "-FmDose",
        "0.00390625",
        "-Gain",
        "data test/new.gain",
        "-Gpu",
        "1",
        "0",
        "-Group",
        "1",
        "1",
        "-InSkips",
        "_ODD,_EVN",
        "-Mag",
        "1.001",
        "1",
        "-12.345678923",
        "-McBin",
        "16",
        "-McPatch",
        "1",
        "1",
        "-Serial",
        "1",
    ]
    assert result.canonical["McPatch"] == [1, 1]
    assert result.derived["McPatch"] == [0, 0]
    assert result.derived["input"] == "movies"
    assert result.derived["skip_markers"] == ["_ODD", "_EVN"]
    assert result.derived["ctf_estimation_requested"] is False
    assert result.canonical["Gain"] == "data test/new.gain"
    assert result.derived["inactive"] == []


def test_reconstruction_modes_and_effective_overrides():
    cases = [
        ({"SplitSum": 1}, 1, "SplitSum"),
        ({"SplitSum": 0}, 0, "SplitSum"),
        ({"SplitSum": 1, "Serial": 0}, 0, "Serial"),
        ({"Cmd": 1}, 0, "default"),
    ]
    for values, serial, source in cases:
        report = aretomo_options.compile(settings(**values))
        assert report.derived["Serial"] == serial
        assert report.derived["serial_source"] == source
        assert ("-Serial" in report.argv) == ("Serial" in values)
    reuse = aretomo_options.compile(
        settings(
            Cmd=2,
            VolZ=128,
            AtBin=[1, 2, 2],
            Wbp=1,
            CorrCTF=1,
            Sart=[2, 5],
            ExtZ=128,
            DarkTol=0.25,
            AtPatch=[4, 4],
        )
    ).derived
    assert reuse["alignment"] == "prior ALN"
    assert reuse["ctf_source"] == "prior results"
    assert reuse["ctf_estimation_requested"] is False
    assert reuse["inactive"] == ["AtPatch", "DarkTol", "ExtZ"]
    assert [v["algorithm"] for v in reuse["volumes"]] == ["WBP", "WBP", "SART"]
    assert [v["correction_requested"] for v in reuse["volumes"]] == [True, False, False]
    assert [v["depth_px"] for v in reuse["volumes"]] == [128, 64, 64]
    fit = backend_settings.validate(
        settings(Cmd=1, Align=0, VolZ=0, IntpCor=1, OutXF=1)
    )
    assert fit.derived["alignment"] == "global fit"
    assert fit.derived["volumes"][0]["depth_px"] == 100
    assert fit.derived["inactive"] == ["Align", "IntpCor", "OutXF"]
    extra = backend_settings.validate(settings(VolZ=127, AtBin=[2, 0, 8]))
    assert [v["output"] for v in extra.derived["volumes"]] == [1, 3]
    assert [v["depth_px"] for v in extra.derived["volumes"]] == [100, 14]
    assert extra.derived["volumes"][1]["below_depth_cutoff"]
    repeat = backend_settings.validate(settings(Cmd=3, kV=200, OutImod=2))
    assert repeat.derived["volumes"] == []
    assert repeat.derived["ctf_estimation_requested"]
    assert repeat.derived["OutImod_source"] == "prior IMOD products"
    rotated = backend_settings.validate(settings(Cmd=4, kV=300, TiltAxis=[2.1]))
    assert "180" in rotated.derived["alignment"]
    assert not rotated.derived["ctf_estimation_requested"]
    assert rotated.derived["inactive"] == ["TiltAxis"]


@pytest.mark.parametrize("cmd", [0, 1, 2, 4])
def test_conditional_correction_is_limited_to_the_primary_bin(cmd):
    request = settings(
        Cmd=cmd,
        kV=300,
        CorrCTF=1,
        SplitSum=1,
        Serial=0,
        AtBin=[1, 2, 3],
        VolZ=128,
    )
    preview = aretomo_options.compile(request)
    assert preview.argv[preview.argv.index("-CorrCTF") + 1] == "1"
    assert "15" not in preview.argv
    assert preview.derived["correction_lowpass"] == 15
    info = preview.derived["ctf_correction"]
    assert info["switch"] == 1 and info["source"] == "explicit"
    assert info["status"] == "conditional"
    assert "low-pass setting 15 attenuates fine detail" in info["detail"]
    assert ("loaded" if cmd in (2, 4) else "fitted") in info["detail"]
    primary, second, third = preview.derived["volumes"]
    assert primary["possible_saved_sums"] == ["full", "EVN", "ODD"]
    assert primary["correction_lowpass"] == 15
    for extra in (second, third):
        assert extra["possible_saved_sums"] == ["full"]
        assert extra["correction_lowpass"] is None
        assert not extra["correction_requested"]


def test_implicit_switch_and_filter_are_disclosed_without_injecting_cli_values(
    tmp_path, monkeypatch, capsys
):
    request = settings(Cmd=1, kV=300, SplitSum=0)
    path = tmp_path / "correction.json"
    path.write_text(request.model_dump_json())
    monkeypatch.setattr(sys, "argv", ["wedge", "science", "command", str(path)])
    assert cli.main() == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["argv"] == "-Cmd 1 -SplitSum 0 -kV 300".split()
    assert saved["derived"]["ctf_correction"]["source"] == "native default"
    assert saved["derived"]["correction_lowpass"] == 15
    assert saved["derived"]["volumes"][0]["possible_saved_sums"] == ["full"]
    assert saved == aretomo_options.compile(request).model_dump(mode="json")


def test_correction_request_does_not_imply_a_filter_will_run():
    bypass = backend_settings.validate(settings(Cmd=2, CorrCTF=1)).derived
    assert bypass["volumes"][0]["correction_requested"]
    assert bypass["ctf_correction"]["status"] == "inactive"
    assert "Omitted kV" in bypass["ctf_correction"]["detail"]
    assert bypass["correction_lowpass"] is None
    assert bypass["volumes"][0]["correction_lowpass"] is None
    estimate = backend_settings.validate(settings(Cmd=3, Kv=300, CorrCTF=1)).derived
    assert estimate["ctf_estimation_requested"]
    assert estimate["ctf_correction"]["status"] == "inactive"
    assert "Cmd 3" in estimate["ctf_correction"]["detail"]
    assert estimate["correction_lowpass"] is None
    assert estimate["volumes"] == []


def test_batch_and_reconstruction_consumers():
    draft = settings(
        Cmd=1,
        Serial=1,
        InPrefix="input/scene",
        InSuffix=".mrc",
        InSkips="_ODD,_EVN, _CTF _Vol",
        ReconRange=[-45, 45],
        Wbp=1,
        Sart=[2, 5],
        VolZ=0,
        ExtZ=128,
    )
    report = aretomo_options.compile(draft)
    assert report.derived["skip_markers"] == ["_ODD", "_EVN", "_CTF", "_Vol"]
    assert report.derived["inactive"] == ["ExtZ", "ReconRange", "Sart"]
    assert "all retained projections" in " ".join(report.notes["ReconRange"])
    draft.parameters["AtBin"] = [1, 2, 2]
    extra = aretomo_options.compile(draft)
    assert extra.derived["inactive"] == []
    assert {v["algorithm"] for v in extra.derived["volumes"]} == {"WBP", "SART"}
    assert [v["recon_range_consumer"] for v in extra.derived["volumes"]] == [
        None,
        None,
        "iterative updates only",
    ]
    assert [v["depth_px"] for v in extra.derived["volumes"]] == [100, None, None]


def test_movie_frame_reference_has_a_patch_consumer_only():
    draft = settings(Cmd=0, InPrefix="input/movie.mdoc", FmRef=6)
    assert aretomo_options.compile(draft).derived["inactive"] == ["FmRef"]
    draft.parameters["McPatch"] = [1, 1]
    full = aretomo_options.compile(draft)
    assert full.derived["inactive"] == ["FmRef"]
    assert full.argv[full.argv.index("-FmRef") + 1] == "6"
    assert "first frame" in " ".join(full.notes["FmRef"])
    draft.parameters["McPatch"] = [2, 2]
    assert aretomo_options.compile(draft).derived["inactive"] == []
    draft.parameters["InPrefix"] = "input/scene.mrc"
    assert aretomo_options.compile(draft).derived["inactive"] == ["FmRef", "McPatch"]


@pytest.mark.parametrize(
    "options",
    [
        {"Gpu": [1, 1]},
        {"Gpu": [False]},
        {"Gpu": [-1]},
        {"Cmd": 5},
        {"kV": 0},
        {"Kv": 0},
        {"KV": 300},
        {"Cs": 0},
        {"DarkTol": 0},
        {"DarkTol": 1},
        {"DarkTol": 0.999999999},
        {"AmpContrast": 1},
        {"AmpContrast": -0.1},
        {"Gain": "first", "gain": "second"},
        {"Cmd": 1, "Resume": 1},
        {"LogDir": "old/"},
        {"CropVol": [4, 4]},
        {"TiffOrder": 1},
        {"Patch": [1, 2]},
        {"TotalDose": 1},
        {"FmIntFile": "file"},
        {"EerSampling": 3},
        {"FmRef": 0},
        {"FmRef": -2},
        {"FmInt": 0},
        {"Group": [1, 0]},
        {"McPatch": [1, 1, 0]},
        {"McPatch": [1, 2]},
        {"McPatch": [0, 0]},
        {"AtPatch": [4, 0]},
        {"AtPatch": [65536, 65536]},
        {"AtBin": [0]},
        {"AtBin": [2, 0.5]},
        {"AtBin": [1, 2, 3, 4]},
        {"Mag": [1, 0, 3]},
        {"McTol": 0},
        {"McBin": 0},
        {"ExtPhase": [10, -2]},
        {"TiltAxis": [10, 1, 0]},
        {"TiltCor": [0, 0, 0]},
        {"TiltCor": [0.5]},
        {"ReconRange": [10, -10]},
        {"ReconRange": [10, 10 + 1e-8]},
        {"CorrCTF": [0, 15]},
        {"CorrCTF": [1, 15]},
        {"CorrCTF": [1, 0]},
        {"CorrCTF": 2},
        {"Sart": [1, 0]},
        {"PixSize": 0},
        {"PixSize": 1e-50},
        {"PixSize": 1e100},
        {"InPrefix": "-Gpu"},
        {"Gain": "a\nb"},
        {"InPrefix": "Å" * 128},
        {"TmpDir": "x" * 255},
        {"InSkips": ["a", "b"]},
        {"InSkips": ", ,"},
    ],
)
def test_refuse_unrepresentable_or_ambiguous_settings(options):
    request = settings(**options)
    for validate in (backend_settings.validate, aretomo_options.compile):
        with pytest.raises(ValueError):
            validate(request)


def test_stable_key_coverage_and_replay():
    # Hand-specified representatives. Include inactive controls independently
    # so CLI coverage is never conditional on a particular project profile.
    examples = dict(
        Align=1,
        AlignZ=128,
        AmpContrast=0.1,
        AtBin=[1, 2, 3],
        AtPatch=[4, 4],
        Cmd=2,
        CorrCTF=0,
        Cs=2.7,
        Dark="dark.mrc",
        DarkTol=0.3,
        DefectFile="defects.txt",
        EerSampling=2,
        ExtPhase=[9, 5],
        ExtZ=240,
        FlipGain=1,
        FlipInt=1,
        FlipVol=1,
        FmDose=0.125,
        FmInt=2,
        FmRef=6,
        Gain="gain.mrc",
        Gpu=[0],
        Group=[1, 3],
        InFmMotion=1,
        InPrefix="movie.mdoc",
        InSkips="_ODD,_EVN",
        InSuffix=".mdoc",
        IntpCor=1,
        InvGain=1,
        Mag=[1.001, 1, 23],
        McBin=2,
        McIter=12,
        McPatch=[3, 3],
        McTol=0.1,
        OutDir="out/",
        OutImod=3,
        OutXF=1,
        PixSize=4.265,
        ReconRange=[-52, 52],
        Resume=1,
        RotGain=1,
        Sart=[2, 5],
        Serial=1,
        SplitSum=0,
        TiltAxis=[-3.1, -1],
        TiltCor=[1, 0],
        TmpDir="tmp/",
        VolZ=128,
        Wbp=1,
        kV=300,
    )
    _, rows = backend_catalog._catalog("AreTomo3")
    assert set(examples) == {
        r.option for r in rows if r.coverage in ("advanced", "common")
    }
    for name, value in examples.items():
        draft = settings(**{name: value})
        result = aretomo_options.compile(draft)
        expected = value if isinstance(value, list) else [value]
        assert result.argv == ["-" + name, *map(str, expected)]
        assert result.canonical == {name: value}
        restored = backend_settings.Settings.model_validate_json(
            draft.model_dump_json()
        )
        assert result == aretomo_options.compile(restored)
    with pytest.raises(ValueError):
        aretomo_options.compile(settings(Cmd=1).model_copy(update={"build": "2.2.0"}))
    with pytest.raises(ValueError):
        aretomo_options.compile(settings(Cmd=1).model_copy(update={"package": "IMOD"}))
