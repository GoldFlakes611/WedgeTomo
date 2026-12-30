"""Portable checks against the frozen 6B–6E observation registers."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from wedgetomo import backend_catalog as catalog
from wedgetomo import backend_coverage as coverage

# SHA-256 of each original register and, independently, of its ordered
# (id, class, H0, verdict, measurement count) tuples. No evidence tree is needed.
REGISTER = {
    "IMOD": (
        "6B",
        "9c62a6f07d248f2c3e847c112ab49fd9866fe64908098ec8a566c0638e0b7f32",
        "897ce4b465ebb5b142f5aaad885d026fe539dd6731ffd90e5d3d41594931fc44",
    ),
    "AreTomo3": (
        "6C",
        "bcd9d7e7e86fa2ed78578568f9af183980543ea70761558b86a7a7222fcb44e2",
        "2bfad9dd2af3683ca86e23954e35cafb920d33e43e5ad6be7ef61062137ca695",
    ),
    "WarpTools": (
        "6D",
        "ec42978b9c20864287eb1d5f22bc4480ce9d23b4af5e4d0f09c863856ace553b",
        "d5a46eed8aebbec2f167cfccff07393972d3d8a8fd3e3a6e9a88139ee7bf34ac",
    ),
    "RELION": (
        "6E",
        "4339c7fd8f0e464b00fa9c210736d969264d7b86786bfe27cdd4252c0e116afd",
        "8934c3930c803fd6c12b83f7b6648964b728223d98fcdc2a51285b2b5c6e7608",
    ),
}


def one(package: str, tool: str, option: str) -> coverage.CoverageOption:
    report = coverage.discover(package, tool=tool, option=option)
    assert report.count == len(report.engines) == len(report.packages) == 1
    return report.options[0]


def test_complete_join_and_provenance() -> None:
    report = coverage.discover()
    native = catalog.discover()
    assert report.format == "wedge.backend-coverage/1"
    assert (report.count, report.h0, report.delivered, report.measured) == (
        1453,
        1331,
        1282,
        880,
    )
    assert (
        report.coverage
        == native["coverage"]
        == {
            "common": 657,
            "advanced": 625,
            "experimental": 24,
            "undocumented": 3,
            "excluded": 144,
        }
    )
    assert (
        report.parser_only,
        report.no_independent_effect,
        report.handoff_only,
        report.restricted,
    ) == (422, 27, 3, 33)
    assert (
        report.baseline_sha256
        == "c99b8d82b6f15df588a5228c4ee33f72496b5f7b854b88f97e05773591dad2d9"
    )
    assert len(report.packages) == 4
    for p in report.packages:
        register_id, source, expected = REGISTER[p.package]
        assert (p.register_id, p.register_sha256, p.catalog_sha256) == (
            register_id,
            source,
            native["sha256"][p.package],
        )
        rows = sorted(
            (o for o in report.options if o.package == p.package), key=lambda r: r.line
        )
        assert [(o.register_id, o.line) for o in rows] == [
            (register_id, i) for i in range(1, p.count + 1)
        ]
        actual = [
            (f"{o.tool}.{o.option}", o.coverage, o.h0, o.verdict, o.measurements)
            for o in rows
        ]
        assert hashlib.sha256(json.dumps(actual).encode()).hexdigest() == expected
    for o, r in zip(report.options, native["options"], strict=True):
        assert (o.package, o.build, o.tool, o.option, o.aliases, o.kind, o.engine) == (
            r["package"],
            r["build"],
            r["tool"],
            r["option"],
            tuple(r["aliases"]),
            r["kind"],
            r["engine"],
        )
        assert o.delivered == (o.coverage in {"common", "advanced"})
        assert o.scope and o.guide.startswith(
            f"docs/stages/stage-6/{catalog.PACKAGES[o.package][0]}.md#"
        )
        assert o.measurements or o.coverage != "common"
    assert len(report.engines) == 39
    assert {(e.package, e.engine): e.count for e in report.engines} == Counter(
        (r["package"], r["engine"]) for r in native["options"]
    )
    for e in report.engines:
        rows = [
            o for o in report.options if (o.package, o.engine) == (e.package, e.engine)
        ]
        assert e.tools == tuple(sorted({o.tool for o in rows}))
        assert e.coverage == Counter(o.coverage for o in rows)
        assert e.verdicts == Counter(o.verdict for o in rows)
        assert e.measured == sum(bool(o.measurements) for o in rows)
    assert "linked to operation measurements" in coverage.help_text(report)


def test_filter_and_alias_parity() -> None:
    alias = one("IMOD", "alignframes", "ad")
    assert (
        alias.option == "AdjustAndWriteMdoc"
        and alias.parser_only
        and not alias.measurements
    )
    assert alias == one("IMOD", "alignframes", alias.option)
    all_common = coverage.discover(coverage="common")
    assert all_common.count == all_common.measured == 657
    selection = coverage.discover(tool="ts_reconstruct", coverage="advanced")
    assert (
        selection.count
        == catalog.discover(tool="ts_reconstruct", coverage="advanced")["count"]
    )
    assert {o.tool for o in selection.options} == {"ts_reconstruct"}
    with pytest.raises(ValueError, match="choose a package and tool"):
        coverage.discover(option="ad")
    with pytest.raises(ValueError, match="unknown backend package"):
        coverage.discover("imod")
    with pytest.raises(ValueError, match="no matching native options"):
        coverage.discover("IMOD", tool="alignframes", option="ad", coverage="common")
    with pytest.raises(ValueError, match="no matching native options"):
        coverage.discover("RELION", tool="motioncorr_runner", option="typo")


def test_limits_and_partial_restrictions() -> None:
    report = coverage.discover()
    partial = {
        (o.package, o.tool, o.option): (o.restriction.category, o.restriction.scope)
        for o in report.options
        if o.delivered and o.restriction
    }
    assert partial == catalog.PARTIAL
    assert {o.option for o in report.options if o.coverage == "undocumented"} == {
        "LogDir",
        "TiffOrder",
        "CropVol",
    }
    for o in report.options:
        if o.coverage in {"experimental", "undocumented"}:
            assert (
                o.restriction
                and o.restriction.scope == "entire option"
                and not o.delivered
            )
    historical = one("AreTomo3", "AreTomo3", "LogDir")
    assert (
        historical.measurements
        and historical.restriction
        and "historical" in historical.restriction.note
    )
    correction = one("AreTomo3", "AreTomo3", "CorrCTF")
    assert correction.restriction and "low-pass 15" in correction.restriction.note
    saved = one("AreTomo3", "AreTomo3", "Sart")
    assert "all retained views" in " ".join(saved.scope) and not saved.diagnostic_only
    assert one("RELION", "align_tiltseries_runner", "aretomo_sart").diagnostic_only
    assert "2.95%" in " ".join(one("RELION", "reconstruct_tomogram", "lambda").scope)
    assert "64 px taper" in " ".join(one("IMOD", "tilt", "RADIAL").scope)
    assert "134" in " ".join(one("WarpTools", "filter_quality", "ntilts").gaps)
    assert "DarkTol 0" in " ".join(one("WarpTools", "ts_aretomo3", "axis").scope)
    assert one("WarpTools", "ts_reconstruct", "dont_mask").no_independent_effect
    warp = one("WarpTools", "fs_ctf", "input_norawdata")
    assert warp.parser_only and warp.measurements and warp.no_independent_effect


def test_linked_imod_control_limits() -> None:
    imod = coverage.discover("IMOD")
    gpu = [o for o in imod.options if "64 px taper" in " ".join(o.scope)]
    assert len(gpu) == 18 and all(o.tool == "tilt" and o.measurements for o in gpu)
    no_adapter = [
        o.option for o in imod.options if "No project adapter" in " ".join(o.gaps)
    ]
    assert len(no_adapter) == 9 and "ReadEERWithAntialiasing" in no_adapter
    assert "FindAstigPhaseCuton" in " ".join(
        one("IMOD", "ctfplotter", "SearchPhaseShift").scope
    )
    assert "fallback" in " ".join(one("IMOD", "ctfplotter", "ScanDefocusRange").gaps)


def test_manager_handoff_and_inactive_controls() -> None:
    report = coverage.discover("RELION")
    assert {o.option for o in report.options if o.handoff_only} == {
        "motioncor2_exe",
        "gpu",
        "use_motioncor2",
    }
    assert {o.option for o in report.options if o.no_independent_effect} == {
        "early_binning",
        "j",
        "bfactor_per_edose",
    }
    assert report.depths["manager handoff"] == 3
    detail = coverage.discover(
        "RELION", tool="motioncorr_runner", option="use_motioncor2"
    )
    text = coverage.help_text(detail)
    for phrase in (
        "42 outgoing",
        "MotionCor2 worker deferred",
        "GPU use remain unqualified",
        "6E line 156",
        "relion.md#serialem-and-film",
    ):
        assert phrase in text
    assert "100 Å" in " ".join(one("RELION", "ctffind_runner", "ResMin").gaps)
    assert "CPU/OpenMP" in one("RELION", "reconstruct_tomogram", "lambda").engine


def test_strict_detached_report() -> None:
    result = coverage.discover("RELION", tool="motioncorr_runner", option="use_own")
    assert (
        coverage.CoverageReport.model_validate_json(result.model_dump_json()) == result
    )
    result.verdicts.clear()
    assert coverage.discover(
        "RELION", tool="motioncorr_runner", option="use_own"
    ).verdicts
    with pytest.raises(ValidationError, match="inconsistent coverage counts"):
        coverage.CoverageReport.model_validate_json(result.model_dump_json())


def test_index_cache_checks_replacement_and_catalog_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "coverage.json"
    original = coverage._INDEX.read_bytes()
    path.write_bytes(original)
    monkeypatch.setattr(coverage, "_INDEX", path)
    first = one("IMOD", "alignframes", "ad")
    hits = coverage._load.cache_info().hits
    assert one("IMOD", "alignframes", "ad") == first
    assert coverage._load.cache_info().hits > hits
    for field, value, message in (
        ("build", "wrong", "build mismatch"),
        ("catalog_sha256", "0" * 64, "digest mismatch"),
        ("rows", None, "duplicate coverage"),
    ):
        data = json.loads(original)
        register = next(r for r in data["registers"] if r["package"] == "IMOD")
        if field == "rows":
            register["rows"].append(register["rows"][0])
        else:
            register[field] = value
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=message):
            one("IMOD", "alignframes", "ad")
