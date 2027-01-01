"""Portable IMOD inventory tests without the native installation or H0 files."""

import hashlib
import json
from typing import Any

import pytest

from wedgetomo import backend_catalog, backend_settings


def option(tool: str, name: str) -> dict[str, Any]:
    result = backend_catalog.discover("IMOD", tool=tool, option=name)
    assert result["count"] == 1
    selected: dict[str, Any] = result["options"][0]
    return selected


def test_frozen_imod_commands_and_spelling() -> None:
    rows = backend_catalog.discover("IMOD")["options"]
    # Fingerprint computed from the H0 option inventory independently of generation.
    documented = sorted(
        (r["tool"], r["option"], r["roles"])
        for r in rows
        if r["option"] != "StandardInput"
    )
    assert len(documented) == 719
    assert hashlib.sha256(json.dumps(documented).encode()).hexdigest() == (
        "7cba56c5c32968ea11f34c908275e3f02614bdc86f6be7b79460dc13dbfbcffa"
    )
    tools = {r["tool"] for r in rows}
    assert len(tools) == 15
    assert len(rows) == 734
    assert {r["tool"] for r in rows if r["option"] == "StandardInput"} == tools
    spellings: set[tuple[str, str]] = set()
    for row in rows:
        tool = row["tool"]
        for name in [row["option"], *row["aliases"]]:
            assert name and (tool, name) not in spellings
            spellings.add((tool, name))
        refs = row["evidence"]
        if row["option"] == "StandardInput":
            assert "manpages/pip.man:33-69" in refs
            assert row["kind"] == "flag"
        else:
            assert any(ref.startswith(f"IMOD/{tool}.adoc:") for ref in refs)
            prefix = (
                "stage-6/6A/help"
                if tool
                in {"alignlog", "mtffilter", "ctfplotter", "ctfphaseflip", "beadtrack"}
                else "IMOD"
            )
            assert any(ref.startswith(f"{prefix}/{tool}.txt:") for ref in refs)
    assert option("tilt", "Standard")["option"] == "StandardInput"
    assert option("tilt", "EXCLUDE") == option("tilt", "EXCLUDELIST2")
    assert option("tilt", "EXCLUDELIST")["repeatable"]
    assert option("tiltxcorr", "ov") == option("tiltxcorr", "OverlapOfPatchesXandY")
    assert option("ctfplotter", "defTol")["option"] == "DefocusTol"
    assert option("ctfphaseflip", "ac")["option"] == "ActionIfGPUFails"


def test_imod_types_relationships_and_coverage() -> None:
    rows = backend_catalog.discover("IMOD")["options"]
    keys = {(r["tool"], r["option"]) for r in rows}
    for row in rows:
        assert row["build"] == "5.1.12"
        assert all(
            row[key]
            for key in (
                "roles",
                "evidence",
                "limits",
                "summary",
                "units",
                "engine",
                "resources",
                "products",
                "checks",
                "support",
            )
        )
        for key in (*row["dependencies"], *row["exclusions"]):
            assert (row["tool"], key) in keys
        if row["coverage"] in ("experimental", "excluded"):
            assert row["support"].startswith(("Deferred.", "Excluded."))
        if row["default"] is None:
            assert "default" in row["limits"]
            continue
        values = row["default"] if row["kind"].endswith("_list") else [row["default"]]
        assert len(values) == row.get("arity", len(values))
        kind = row["kind"].removesuffix("_list")
        for value in values:
            assert (
                type(value)
                in {
                    "int": (int,),
                    "float": (int, float),
                    "str": (str,),
                    "path": (str,),
                    "flag": (bool,),
                    "bool": (bool,),
                }[kind]
            )
            assert value in row.get("choices", [value])
            assert row.get("minimum", value) <= value <= row.get("maximum", value)


def test_imod_reconstruction_evidence_and_device_defaults() -> None:
    stretch = option("tilt", "COSINTERP")
    assert stretch["default"] == [1, 2] and stretch["kind"] == "int_list"
    assert "GPU" in stretch["limits"] and "local" in stretch["limits"]
    assert not stretch.get("arity")  # Sampling factor may be omitted.
    assert "COSINTERP" in option("tilt", "SuperSampleFactor")["overrides"]
    assert "COSINTERP" in option("tilt", "SIRTIterations")["overrides"]
    action = option("tilt", "ActionIfGPUFails")
    assert action["arity"] == 2 and action["default"] == [0, 0]
    assert (action["minimum"], action["maximum"]) == (0, 2)
    gpu = option("tilt", "UseGPU")
    assert gpu["default"] is None and gpu["minimum"] == 0
    assert "IMOD_USE_GPU2" in " ".join(gpu["overrides"])
    assert "tilt-gpu" in gpu["engine"]
    assert "one-based" in option("tilt", "INCLUDE")["units"]
    assert "zero-based" in option("tilt", "SLICE")["units"]
    for key in (stretch, action, gpu):
        for study in ("geometry", "mixed"):
            assert any(
                ref.startswith(f"H0/{study}/native-text.zip:")
                for ref in key["evidence"]
            )
    assert option("tilt", "PERPENDICULAR")["default"] is True
    assert "RotateBy90" in option("tilt", "PARALLEL")["exclusions"]


def test_imod_global_local_and_patch_geometry() -> None:
    assert option("tiltalign", "CrossValidate")["default"] is None
    assert option("tiltalign", "LocalAlignments")["dependencies"] == ["OutputLocalFile"]
    assert option("tiltalign", "TargetPatchSizeXandY")["default"] == [700, 700]
    assert option("tiltalign", "MinFidsTotalAndEachSurface")["default"] == [8, 3]
    assert option("tiltalign", "MinSizeOrOverlapXandY")["default"] == [0.5, 0.5]
    assert "LocalAlignments" in option("tiltalign", "LocalTiltOption")["dependencies"]
    assert (
        "LocalTiltOption"
        in option("tiltalign", "LocalTiltSecondFixedView")["dependencies"]
    )
    assert option("tiltalign", "LocalTiltNondefaultGroup")["repeatable"]
    assert option("tiltalign", "LocalTiltMapping")["coverage"] == "experimental"
    overlap = option("tiltxcorr", "overlap")
    assert overlap["default"] == [0.33, 0.33] and overlap["kind"] == "float_list"
    assert "NumberOfPatchesXandY" in overlap["exclusions"]
    assert "No matching" in option("tiltxcorr", "PixelSize")["support"]
    assert option("beadtrack", "MaxBeadsInArea")["default"] == 1000
    assert option("point2model", "PixelSpacingOfImage")["units"] == "Å/px"
    assert option("point2model", "ModelPixelSize")["units"] == "nm/px"


def test_imod_dose_detector_and_optical_conventions() -> None:
    for tool in ("alignframes", "mtffilter"):
        factors = option(tool, "CriticalDoseFactors")
        assert factors["default"] == [0.24499, -1.6649, 2.8141]
        assert "libcfshr/filtxcorr.c:378-395" in factors["evidence"]
        assert "0.8" in option(tool, "OptimalDoseScaling")["limits"]
    assert option("alignframes", "eer")["default"] == [1, 10, -1]
    assert option("alignframes", "binning")["default"] == [-1, 1]
    assert option("alignframes", "FixedFrameDoses")["kind"] == "float_list"
    assert "FixedTotalDose" in option("alignframes", "TypeOfDoseFile")["exclusions"]
    assert option("ctfplotter", "TestInversionAndExit")["kind"] == "float"
    assert option("ctfplotter", "DefocusTol")["kind"] == "float"
    assert option("ctfphaseflip", "DefocusTol")["kind"] == "int"
    assert option("ctfplotter", "ExpectedDefocus")["units"] == "nm"
    assert option("ctfplotter", "MaximumAstigmatism")["units"] == "μm"
    for tool in ("ctfplotter", "ctfphaseflip"):
        assert option(tool, "PhasePlateShift")["units"] == "radians"
        assert "PhasePlateShift" in option(tool, "PhaseShiftInDegrees")["exclusions"]


@pytest.mark.parametrize(
    ("tool", "settings"),
    [
        ("tilt", {"COSINTERP": [1, 0]}),
        ("tilt", {"UseGPU": 1, "ActionIfGPUFails": [2, 1]}),
        ("tilt", {"ActionIfGPUFails": [2]}),
        ("tilt", {"INCLUDE": [[1, 2]], "EXCLUDE": [[3]]}),
        (
            "tiltalign",
            {"NumberOfLocalPatchesXandY": [2, 2], "TargetPatchSizeXandY": [700, 700]},
        ),
        ("ctfplotter", {"AutoTruncateAndWeight": 3}),
        ("ctfplotter", {"ChangeColors": True}),
        ("alignlog", {"StandardInput": True}),
        ("alignframes", {"RangeOfSetsToDo": [1, 2]}),
    ],
)
def test_imod_bad_drafts(tool: str, settings: dict[str, Any]) -> None:
    record = backend_settings.Settings(
        format="wedge.native-settings/1",
        package="IMOD",
        build="5.1.12",
        tool=tool,
        parameters=settings,
    )
    with pytest.raises(ValueError):
        backend_settings.validate(record)
