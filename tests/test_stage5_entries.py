"""The eight entry contracts use native and intermediate evidence, never a stage label alone."""

import json
import subprocess
import sys

import pytest
from entry_fixtures import IDS, INCLUDED, ORDER, document, sha, write

from wedgetomo import intake


def cli(path):
    result = subprocess.run(
        [sys.executable, "-m", "wedgetomo.cli", "intake", "inspect", str(path)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return result.returncode, json.loads(result.stdout)


@pytest.mark.parametrize(
    "kind,next_step",
    [
        ("movies", "motion"),
        ("views", "assemble"),
        ("unaligned", "fit"),
        ("fitted", "apply-geometry"),
        ("resampled", "reconstruct"),
        ("volume", "inspect-volume"),
    ],
)
def test_offline_decisions_and_incomplete_evidence(tmp_path, kind, next_step):
    doc = document(tmp_path, kind)
    path = write(tmp_path, doc)
    originals = {p.name: sha(p.read_bytes()) for p in tmp_path.iterdir()}
    result = intake.inspect(path)
    assert result.format == "wedge.entry-report/1"
    assert result.status == "verified"
    assert next_step in result.eligible
    assert not set(result.eligible).intersection(b.operation for b in result.blocked)
    if kind != "volume":
        assert result.selected == INCLUDED
        assert [v.id for v in result.views] == list(IDS)
        assert [v.acquisition for v in result.views] == list(ORDER)
    if kind == "resampled":
        assert "apply-geometry" not in result.eligible
        assert "fit" not in result.eligible
        assert "alignment" in result.applied
    if kind == "volume":
        assert "reconstruct" not in result.eligible
    assert cli(path) == (0, result.model_dump(mode="json"))
    assert originals == {p.name: sha(p.read_bytes()) for p in tmp_path.iterdir()}

    item = doc["source"]
    file = (
        item["movies"][0]["file"]
        if kind == "movies"
        else item["images"][0]["file"]
        if kind == "views"
        else item["file"]
    )
    target = tmp_path / file["path"]
    raw = target.read_bytes()
    target.unlink()
    missing = intake.inspect(path)
    assert missing.status == "incomplete" and not missing.eligible
    assert file["path"] in missing.missing
    assert cli(path) == (1, missing.model_dump(mode="json"))
    target.write_bytes(raw[:-3])
    conflict = intake.inspect(path)
    assert conflict.status == "contradictory" and not conflict.eligible
    assert conflict.issues
    assert cli(path) == (1, conflict.model_dump(mode="json"))


def test_evidence_required_beyond_stage(tmp_path):
    raw = document(tmp_path, "movies")
    raw["source"]["gain"] = None
    result = intake.inspect(write(tmp_path, raw))
    assert "motion" not in result.eligible
    assert any(
        b.operation == "motion" and "gain" in b.reason.lower() for b in result.blocked
    )
    path = tmp_path / "unknown.json"
    path.write_text(
        json.dumps(
            {
                "format": "wedge.intake/1",
                "series": "lost",
                "source": {"kind": "resampled"},
            }
        )
    )
    result = intake.inspect(path)
    assert result.status == "incomplete" and not result.eligible
    assert cli(path) == (1, result.model_dump(mode="json"))


@pytest.mark.parametrize("stop", ["disk", "validation", "crash", "ok"])
def test_entry_single_copy_and_cleanup(project, tmp_path, monkeypatch, stop):
    import os

    from wedgetomo import capacity, runner, snapshot, storage

    folder = tmp_path / "private"
    request = write(folder, document(folder, "views"))
    original = {p: storage.digest(p) for p in folder.iterdir()}
    monkeypatch.setenv("WEDGE_RESERVE_MIB", "64")
    plan = intake.preview(project, request)
    total = sum(p.stat().st_size for p in folder.glob("*.mrc"))
    cost = plan["storage"]
    assert (
        cost["asset_bytes"]
        == cost["retained_asset_bytes"]
        == cost["peak_staged_asset_bytes"]
        == total
    )
    assert cost["peak_growth_bytes"] == total + cost["metadata_allowance_bytes"]
    options = intake.ingest(project, request, expected=plan["receipt"], save=True)
    job = options["job"]
    if stop == "crash":
        pid = os.fork()
        if not pid:
            write_snapshot = snapshot.write

            def cut(path, data):
                write_snapshot(path, data)
                os._exit(73)

            monkeypatch.setattr(snapshot, "write", cut)
            try:
                runner.run(project, job)
            finally:
                os._exit(74)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 73
        assert runner.reconcile(project, job)["state"] == "interrupted"
    else:
        with monkeypatch.context() as patch:
            if stop == "disk":
                patch.setattr(
                    capacity,
                    "free",
                    lambda _: (
                        0
                        if list((project / "runs").glob("*/incoming/*.mrc"))
                        else 2**34
                    ),
                )
            if stop == "validation":

                def failed(*args):
                    raise ValueError("interrupted readback")

                patch.setattr(intake, "validate", failed)
            result = runner.run(project, job)
            assert result["state"] == ("succeeded" if stop == "ok" else "failed"), (
                result
            )
    assert not list((project / "runs").glob("*/incoming"))
    assert not list((project / "runs").rglob("*.mrc"))
    if stop != "ok":
        assert not list((project / "objects").rglob("*.mrc"))
        result = runner.run(project, job, retry=True)
        assert result["state"] == "succeeded", result
    assert sum(p.stat().st_size for p in (project / "objects").rglob("*.mrc")) == total
    assert original == {p: storage.digest(p) for p in folder.iterdir()}
