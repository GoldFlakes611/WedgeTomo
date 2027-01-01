"""Typed IMOD plans can be checked offline from the installed package."""

import json
from typing import Any

import pytest

from wedgetomo import backend_catalog, backend_settings, imod_options


def settings(tool: str, **parameters: Any) -> backend_settings.Settings:
    return backend_settings.Settings(
        format="wedge.native-settings/1",
        package="IMOD",
        tool=tool,
        build="5.1.12",
        parameters=parameters,
    )


def test_ordered_repeats_precision_and_clean_reload() -> None:
    request = settings(
        "newstack",
        input=["stack 01.mrc", "stack 02.mrc"],
        rotate=-12.123456789123,
        multadd=[[2.25, -1.75], [0.125, 0.0]],
        q=True,
        bin=2,
    )
    invocation = imod_options.compile(request)
    assert invocation.program == "newstack"
    assert invocation.argv == [
        "-BinByFactor",
        "2",
        "-InputFile",
        "stack 01.mrc",
        "-InputFile",
        "stack 02.mrc",
        "-MultiplyAndAdd",
        "2.25,-1.75",
        "-MultiplyAndAdd",
        "0.125,0.0",
        "-QuietOutput",
        "-RotateByAngle",
        "-12.123456789123",
    ]
    assert invocation.stdin == ""
    assert not invocation.executable
    assert set(invocation.transport.values()) == {"argv"}
    assert "ModeToOutput" not in invocation.canonical
    assert invocation.canonical == backend_settings.validate(request).canonical
    reloaded = backend_settings.Settings.model_validate_json(
        json.dumps(request.model_dump(), sort_keys=True)
    )
    assert invocation == imod_options.compile(reloaded)
    assert invocation == imod_options.Invocation.model_validate_json(
        invocation.model_dump_json()
    )


def test_explicit_line_mode_and_parameter_file_precedence() -> None:
    invocation = imod_options.compile(
        settings(
            "newstack",
            usage=True,
            param="named controls.pip",
            bin=2,
            input=["first image.mrc", "second.mrc"],
            Standard=True,
            origin=False,
        )
    )
    assert invocation.argv == [
        "-ParameterFile",
        "named controls.pip",
        "-StandardInput",
        "-help",
    ]
    assert invocation.stdin == (
        "AdjustOrigin 0\nBinByFactor 2\nInputFile first image.mrc\n"
        "InputFile second.mrc\nEndInput\n"
    )
    assert invocation.transport == {
        "StandardInput": "argv",
        "ParameterFile": "argv",
        "InputFile": "stdin",
        "BinByFactor": "stdin",
        "AdjustOrigin": "stdin",
        "usage": "argv",
    }


def test_pip_boolean_negation_and_help_omission() -> None:
    invocation = imod_options.compile(
        settings(
            "model2point",
            FloatingPoint=False,
            input="object #3.mod",
            usage=False,
        )
    )
    assert invocation.argv == ["-InputFile", "object #3.mod", "-StandardInput"]
    assert invocation.stdin == "FloatingPoint 0\nEndInput\n"
    assert invocation.transport["usage"] == "omitted"
    assert invocation.transport["FloatingPoint"] == "stdin"
    assert invocation.canonical["FloatingPoint"] is False


def test_numeric_options_declared_as_boolean_use_lines() -> None:
    test = imod_options.compile(
        settings("ctfplotter", testInv=-23.75, SaveAndExit=True)
    )
    assert test.argv == ["-SaveAndExit", "-StandardInput"]
    assert test.stdin == "TestInversionAndExit -23.75\nEndInput\n"
    cross = imod_options.compile(
        settings(
            "tiltalign",
            CrossValidate=1,
            CVCoverageTargetOrFactor=1.75,
            CVMinAndMaxCoverageFactor=[0.5, 4.25],
        )
    )
    assert cross.argv == ["-CrossValidate", "1", "-StandardInput"]
    assert cross.stdin == (
        "CVCoverageTargetOrFactor 1.75\nCVMinAndMaxCoverageFactor 0.5,4.25\nEndInput\n"
    )


def test_alignlog_literal_selectors() -> None:
    call = imod_options.compile(settings("alignlog", p=True, m=True, e=False))
    assert call.argv == ["-m", "-p"]
    assert call.stdin == ""
    assert call.transport == {"m": "argv", "p": "argv", "e": "omitted"}
    assert imod_options.compile(settings("alignlog", help=True)).argv == ["-help"]


@pytest.mark.parametrize(
    ("tool", "parameters"),
    [
        ("newstack", {"bin": 2, "BinByFactor": 3}),
        ("newstack", {"BinByFactor": 0}),
        ("newstack", {"BinByFactor": "-BinByFactor 2"}),
        ("newstack", {"InputFile": "one.mrc"}),
        ("newstack", {"InputFile": ["first.mrc", "second.mrc\n"]}),
        ("newstack", {"InputFile": ["x" * 1024]}),
        ("newstack", {"InputFile": ["trailing.mrc "]}),
        ("newstack", {"StandardInput": True, "OutputFile": ["file #2"]}),
        ("newstack", {"StandardInput": True, "OutputFile": ["=image.mrc"]}),
        ("newstack", {"StandardInput": True, "OutputFile": [" file.mrc"]}),
        ("newstack", {"StandardInput": True, "OutputFile": ["x" * 102400]}),
        ("model2point", {"IntegerOutput": True, "FloatingPoint": False}),
        ("ctfplotter", {"TestInversionAndExit": 12.5, "StandardInput": False}),
        ("ctfplotter", {"SaveAndExit": False}),
        ("tilt", {"PERPENDICULAR": False, "StandardInput": False}),
        ("tilt", {"UseGPU": 1, "ActionIfGPUFails": [0, 0]}),
        ("tilt", {"UseRayIntersections": True}),
        ("tilt", {"RADIAL": [0.35, 1e-60]}),
        ("tilt", {"XAXISTILT": 1e80}),
        ("alignlog", {"StandardInput": True}),
        ("unknown", {"usage": True}),
    ],
)
def test_invalid_or_lossy_settings_refused_atomically(
    tool: str, parameters: dict[str, Any]
) -> None:
    request = settings(tool, **parameters)
    before = request.model_dump_json()
    with pytest.raises(ValueError):
        imod_options.compile(request)
    assert request.model_dump_json() == before


def test_catalog_build_and_package_are_pinned() -> None:
    original = settings("tilt", THICKNESS=64)
    for changed in ({"build": "5.1.11"}, {"package": "RELION"}):
        with pytest.raises(ValueError):
            imod_options.compile(original.model_copy(update=changed))


def _sample(row: dict[str, Any]) -> Any:
    if row["tool"] == "tilt" and row["option"] == "SLICE":
        return [1, 3, 1]
    kind = row["kind"]
    if kind in {"bool", "flag"}:
        value: Any = True
    elif kind in {"path", "str"}:
        value = "example file"
    elif row.get("choices"):
        value = row["choices"][0]
    else:
        value = min(row.get("maximum", 100000), max(1, row.get("minimum", 1)))
        if kind.startswith("int"):
            value = int(value)
        if kind.endswith("_list"):
            value = [value] * row.get("arity", 1)
    return [value, value] if row.get("repeatable") else value


def test_every_stable_entry_and_alias_has_a_transport() -> None:
    rows = backend_catalog.discover("IMOD")["options"]
    count = 0
    for row in rows:
        if row["coverage"] not in {"advanced", "common"}:
            continue
        tool, name, value = row["tool"], row["option"], _sample(row)
        extra = (
            {"ActionIfGPUFails": [2, 2]} if name == "UseGPU" and tool == "tilt" else {}
        )
        plan = imod_options.compile(settings(tool, **{name: value}, **extra))
        assert plan.canonical[name] == value
        assert plan.transport.keys() == plan.canonical.keys()
        if plan.transport[name] == "stdin":
            assert plan.stdin.startswith(name + " ")
        else:
            switch = "-help" if name == "usage" else "-" + name
            assert plan.argv.count(switch) == (2 if row.get("repeatable") else 1)
        for alias in row["aliases"]:
            assert plan == imod_options.compile(
                settings(tool, **{alias: value}, **extra)
            )
        count += 1
    assert count == 707


@pytest.mark.parametrize("slices", [[1], [0, 31, 2], [3, 20, 0], [1, 3, 1, 2]])
def test_only_unit_slice_increments_are_supported(slices: list[int]) -> None:
    with pytest.raises(ValueError, match="unit step"):
        imod_options.compile(settings("tilt", SLICE=slices))
    assert imod_options.compile(settings("tilt", SLICE=[0, 31])).argv == [
        "-SLICE",
        "0,31",
    ]


@pytest.mark.parametrize("weights", [[2.0, 1.0], [1.0, 1.0, 1.0], [1.5], [-1.0]])
def test_angular_intervals_have_optional_relative_weights(weights: list[float]) -> None:
    with pytest.raises(ValueError, match="DENSWEIGHT"):
        imod_options.compile(settings("tilt", DENSWEIGHT=weights))
    assert imod_options.compile(
        settings("tilt", DENSWEIGHT=[2.0, 2.0, 2.0 / 3.0])
    ).argv == ["-DENSWEIGHT", "2.0,2.0,0.6666666666666666"]
