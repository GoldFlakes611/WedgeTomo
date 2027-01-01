"""Offline control evidence and measurement definitions through both service interfaces."""

import json
import os
import subprocess
import sys

import pytest

from wedgetomo import backend_coverage, backend_quality, requests


def invoke(tmp_path, *args, refused=False):
    home = tmp_path / "personal"
    result = subprocess.run(
        [sys.executable, "-m", "wedgetomo.cli", "science", *args],
        cwd=tmp_path,
        env=dict(os.environ, WEDGE_HOME=str(home), PATH="", CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == (1 if refused else 0), (result.stdout, result.stderr)
    assert not home.exists()
    if refused:
        assert not result.stdout
        reason = requests.Error.model_validate_json(result.stderr)
        assert reason.code == "INVALID_REQUEST" and reason.error
        return reason.error
    return result.stdout


def test_report_schemas_are_in_the_installed_contract(tmp_path):
    schemas = json.loads(invoke(tmp_path, "schemas"))
    assert schemas["format"] == "wedge.science-schemas/1"
    for model in (backend_coverage.CoverageReport, backend_quality.QualityReport):
        assert schemas["models"][model.__name__] == model.model_json_schema()


def test_catalog_alias_and_worker_limit_across_interfaces(tmp_path):
    def lookup(package, tool, option, category):
        args = (
            "coverage",
            "--package",
            package,
            "--tool",
            tool,
            "--option",
            option,
            "--coverage",
            category,
        )
        result = backend_coverage.discover(
            package, tool=tool, option=option, coverage=category
        )
        assert result.count == 1 and result.format == "wedge.backend-coverage/1"
        assert json.loads(invoke(tmp_path, *args)) == result.model_dump(mode="json")
        human = invoke(tmp_path, *args, "--human")
        assert human.strip() == backend_coverage.help_text(result).strip()
        assert result.options[0].option in human
        return result.options[0]

    alias = lookup("IMOD", "alignframes", "ad", "advanced")
    assert alias.option == "AdjustAndWriteMdoc" and alias.delivered
    worker = lookup("RELION", "motioncorr_runner", "use_motioncor2", "common")
    assert worker.delivered and worker.handoff_only
    assert "MotionCor2 worker deferred" in worker.verdict


@pytest.mark.parametrize(
    ("profile", "field", "unit"),
    [
        (
            "relion.motion",
            "relion-motion.movies.native_accum_motion.total",
            "detector px",
        ),
        ("relion.motion", "relion-motion.movies.global_path_A.total", "Å"),
        ("relion.ctffind5", "relion-optics.estimates.fit.phase_rad", "rad"),
        ("relion.ctffind5", "relion-optics.estimates.reported_phase_deg", "°"),
    ],
)
def test_native_motion_and_phase_units_survive_cli(tmp_path, profile, field, unit):
    args = ("qc-fields", "--profile", profile, "--field", field)
    report = backend_quality.discover(profile, field=field)
    assert report.count == 1 and report.format == "wedge.qc-fields/1"
    assert report.fields[0].id == field and report.fields[0].unit == unit
    assert json.loads(invoke(tmp_path, *args)) == report.model_dump(mode="json")
    human = invoke(tmp_path, *args, "--human")
    assert human.strip() == backend_quality.help_text(report).strip()
    assert field in human and unit in human


@pytest.mark.parametrize(
    "args",
    [
        ("coverage", "--option", "kV"),
        (
            "coverage",
            "--package",
            "RELION",
            "--tool",
            "reconstruct_tomogram",
            "--option",
            "typo",
        ),
        (
            "qc-fields",
            "--profile",
            "imod.beadtrack",
            "--field",
            "relion-motion.movies.global_path_A.total",
        ),
        ("qc-fields", "--profile", "unknown"),
    ],
)
def test_report_lookup_errors_do_not_open_a_project(tmp_path, args):
    invoke(tmp_path, *args, refused=True)
