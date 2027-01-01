"""Independent option lists from the 2.2.2 help and bundled 2.2.0 manual."""

from typing import Any

import pytest

from wedgetomo.backend_catalog import discover

HELP = """
InPrefix OutDir PixSize kV Cs FmDose SplitSum Cmd Resume Gpu DefectFile Gain
Dark McPatch McIter McTol McBin Group FmRef RotGain FlipGain InvGain Mag
InFmMotion TiltAxis AlignZ VolZ ExtZ AtBin TiltCor ReconRange AmpContrast
ExtPhase FlipVol FlipInt Sart Wbp DarkTol OutXF OutImod Align IntpCor CorrCTF
""".split()
MANUAL_ONLY = """
AtPatch EerSampling FmInt FmIntFile InMdoc InSkips InSuffix Kv Patch Serial TmpDir TotalDose
""".split()


def entries() -> dict[str, dict[str, Any]]:
    result = discover("AreTomo3", tool="AreTomo3")
    rows = {r["option"]: r for r in result["options"]}
    assert len(rows) == result["count"]
    return rows


def test_worker_and_manual_coverage() -> None:
    rows = entries()
    assert set(HELP + MANUAL_ONLY).issubset(rows)
    assert all(r["build"] == "2.2.2" for r in rows.values())
    assert all(
        any(s.startswith("AreTomo3/AreTomo3.txt:") for s in rows[name]["evidence"])
        for name in HELP
    )
    assert all(
        any(s.startswith("AreTomo3/at-manual.txt:") for s in rows[name]["evidence"])
        for name in MANUAL_ONLY
    )
    assert all(
        rows[name]["coverage"] == "excluded"
        for name in ("InMdoc", "TotalDose", "Patch", "Kv", "FmIntFile", "gain")
    )
    assert rows["Gain"]["coverage"] == "common"
    assert rows["kV"]["units"] == "kV"
    assert rows["AtPatch"]["kind"] == "int_list"
    assert rows["AtPatch"]["arity"] == 2
    assert rows["AtPatch"]["default"] is None
    assert "reliability" in " ".join(rows["AtPatch"]["products"])
    assert "half" in rows["SplitSum"]["limits"]
    assert "estimation" in rows["CorrCTF"]["overrides"][0]
    assert "SART" in " ".join(rows["AtBin"]["overrides"])
    assert "2.2.0" in rows["Cmd"]["limits"]


def test_correction_discloses_the_fixed_native_filter() -> None:
    row = entries()["CorrCTF"]
    assert row["kind"] == "int" and row["default"] == 1
    assert row["choices"] == [0, 1]
    assert "project jobs default to off" in row["support"]
    assert "implicit low-pass setting 15 attenuates fine detail" in row["limits"]
    assert "single switch value" in row["limits"]
    conditions = " ".join(row["overrides"])
    assert "Cmd 3" in conditions and "Omitted kV" in conditions
    assert "EVN and ODD" in conditions and "before correction" in conditions
    assert any("GCorrCTF2D.cu" in source for source in row["evidence"])


@pytest.mark.parametrize(
    ("name", "echo", "advertised"),
    [
        ("Sart", [20, 5], "15 5"),
        ("IntpCor", 0, "1"),
        ("Group", [1, 3], "1 4"),
        ("McIter", 15, "7"),
        ("McTol", 0.1, "0.5"),
        ("FmInt", 10, "15"),
    ],
)
def test_omitted_fields_disclose_drift(
    name: str, echo: object, advertised: str
) -> None:
    item = entries()[name]
    assert any("atRead1-aretomo.log:" in s for s in item["evidence"])
    assert item["default"] == echo
    assert advertised in item["limits"]
    assert "Cmd 2" in item["limits"]


def test_control_does_not_promote_unverified_behavior() -> None:
    rows = entries()
    for name in ("LogDir", "TiffOrder", "CropVol"):
        assert rows[name]["coverage"] == "undocumented"
    for name in ("LogDir", "McPatch", "kV", "DarkTol"):
        assert "aretomo3.global" in rows[name]["limits"]
        assert "6C" in rows[name]["checks"]
        assert "wrapper" in rows[name]["support"]
    assert "OutDir" in rows["LogDir"]["limits"]
    assert "Unapproved" in rows["CropVol"]["support"]
    assert "Unapproved" in rows["TiffOrder"]["support"]
    assert rows["McPatch"]["arity"] == 2
    assert rows["kV"]["default"] == 0
    assert "300 kV" in rows["kV"]["limits"]
    assert any("implicit1/" in source for source in rows["kV"]["evidence"])
    assert rows["DarkTol"]["default"] == pytest.approx(0.7)
    assert rows["CorrCTF"]["choices"] == [0, 1]
    assert not rows["Cmd"]["aliases"]
