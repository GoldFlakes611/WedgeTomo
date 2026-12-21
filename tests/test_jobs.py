import json
import sqlite3
import subprocess
import sys
import time

import pytest

from wedgetomo import jobs, projects, retention, runner, series, storage


def probe(behavior="success", delay=0, source=None):
    return jobs.Config(
        kind="probe", input=source, parameters={"behavior": behavior, "delay_s": delay}
    )


def test_resource_vs_science():
    for name in jobs.PARAMETERS:
        c = jobs.Config.model_validate(jobs.template(name))
        assert c.resources.threads == 1
    for args in [
        {"resources": {"threads": True}},
        {"resources": {"threads": 2}},
        {"resources": {"timeout_s": 0}},
        {"parameters": {"threads": 1}},
        {"parameters": {"delay_s": float("nan")}},
        {"parameters": {"behavior": "shell"}},
    ]:
        with pytest.raises(ValueError):
            jobs.Config(kind="probe", **args)


def test_no_publication_on_invalid_outputs(project):
    jobs.create(project, probe())
    for mode in ["fail", "incomplete", "wrong", "extra", "stale"]:
        jobs.change(project, 1, probe(mode))
        result = runner.run(project, 1)
        assert result["state"] == "failed", result
        assert series.revisions(project) == []
    jobs.change(project, 1, probe())
    good = runner.run(project, 1, retry=True)
    assert good["state"] == "succeeded" and good["number"] == 6
    data = jobs.status(project, 1)["attempts"]
    assert len({row["id"] for row in data}) == 6
    assert data[0]["snapshot"]["requested"]["parameters"]["behavior"] == "fail"
    assert data[-1]["snapshot"]["commands"][0][-4] == good["attempt"]
    assert "probe started" in jobs.logs(project, 1, 1)["log"]
    with pytest.raises(ValueError):
        runner.run(project, 1, retry=True)
    with pytest.raises(sqlite3.IntegrityError), storage.transaction(project) as db:
        db.execute("UPDATE attempts SET snapshot='{}'")


def test_pins_cleanup_hide_and_clone(project, prepared, tmp_path):
    jobs.create(project, probe(source=prepared))
    first = runner.run(project, 1)["revision"]
    assert jobs.clone(project, 1)["job"] == 2
    jobs.change(project, 2, first)
    child = runner.run(project, 2)["revision"]
    later = runner.run(project, 1)["revision"]
    assert first != later
    record = jobs.status(project, 2)
    assert record["config"]["input"] == first
    assert record["attempts"][0]["snapshot"]["inherited"]["revision"] == first
    assert series.describe(project, child)["parent"] == first
    impact = retention.clear(project, first)
    assert impact["consumers"] == [2] and impact["descendants"] == [child]
    artifact = project / series.describe(project, first)["artifacts"][0]["path"]
    other = artifact.parent / "unrelated"
    other.write_text("preserve")
    assert artifact.is_file()
    with pytest.raises(ValueError):
        retention.clear(project, prepared, apply=True)
    assert retention.clear(project, first, apply=True)["status"] == "removed"
    assert other.read_text() == "preserve" and not artifact.exists()
    assert jobs.status(project, 2) == record
    with pytest.raises(ValueError, match="removed"):
        runner.run(project, 2)
    dest = tmp_path / "archived"
    assert (
        retention.clear(project, later, apply=True, archive=dest)["status"]
        == "archived"
    )
    assert projects.inspect(project)["external"][0]["status"] == "available"
    dest.unlink()
    assert projects.inspect(project)["external"][0]["status"] == "missing"
    jobs.remove(project, 2)
    assert len(jobs.status(project)) == 1 and jobs.status(project, 2)["hidden"]
    assert jobs.clone(project, 2)["job"] == 3
    assert jobs.status(project, 3)["config"]["input"] == first


def test_protect_unrelated_and_damaged(project, tmp_path):
    jobs.create(project, probe())
    rid = runner.run(project, 1)["revision"]
    file = project / series.describe(project, rid)["artifacts"][0]["path"]
    file.unlink()
    assert retention.clear(project, rid)["status"] == "missing"
    original = tmp_path / "original"
    original.write_text("precious")
    file.symlink_to(original)
    with pytest.raises(ValueError, match="damaged"):
        retention.clear(project, rid, apply=True)
    file.unlink()
    file.write_text("unrelated")
    with pytest.raises(ValueError, match="damaged"):
        retention.clear(project, rid, apply=True)
    assert original.read_text() == "precious" and file.read_text() == "unrelated"


def running(project, delay=3):
    jobs.create(project, probe(delay=delay))
    proc = subprocess.Popen(
        ["wedge", "job", "run", project, "1"], stdout=subprocess.PIPE
    )
    for _ in range(200):
        status = jobs.status(project, 1)["attempts"]
        if status and "probe started" in jobs.logs(project, 1)["log"]:
            return proc
        time.sleep(0.02)
    proc.kill()
    raise AssertionError("runner did not start")


def test_cancel_active_and_timeout(project, tmp_path):
    proc = running(project)
    with pytest.raises(ValueError, match="active"):
        runner.run(project, 1)
    with pytest.raises(ValueError, match="active"):
        runner.reconcile(project, 1)
    with pytest.raises(ValueError, match="active"):
        projects.backup(project, tmp_path / "snap")
    with pytest.raises(ValueError, match="active"):
        jobs.change(project, 1, probe())
    jobs.cancel(project, 1)
    data = json.loads(proc.communicate(timeout=10)[0])
    assert data["state"] == "cancelled" and proc.returncode == 2
    config = jobs.Config(
        kind="probe", resources=jobs.Resources(timeout_s=1), parameters={"delay_s": 3}
    )
    jobs.change(project, 1, config)
    assert "timeout" in runner.run(project, 1, retry=True)["detail"]
    assert not series.revisions(project)


def test_orphan_child_keeps_lease(project):
    proc = running(project, delay=1.2)
    proc.kill()
    proc.wait(timeout=10)
    with pytest.raises(ValueError, match="active"):
        runner.reconcile(project, 1)
    with pytest.raises(ValueError, match="active"):
        runner.run(project, 1)
    for _ in range(100):
        try:
            result = runner.reconcile(project, 1)
            break
        except ValueError:
            time.sleep(0.04)
    assert result["state"] == "interrupted"
    assert not series.revisions(project)
    jobs.change(project, 1, probe())
    assert runner.run(project, 1, retry=True)["state"] == "succeeded"


def test_crash_at_publication_and_recovery(project):
    jobs.create(project, probe())
    good = runner.run(project, 1)
    code = """import os,sys
from pathlib import Path
from wedgetomo import runner
real=runner.publish
def die(*args):
    real(*args)
    os._exit(79)
runner.publish=die
runner.run(Path(sys.argv[1]),1)"""
    assert subprocess.run([sys.executable, "-c", code, project]).returncode == 79
    assert [r["id"] for r in series.revisions(project)] == [good["revision"]]
    with pytest.raises(ValueError, match="active"):
        runner.run(project, 1)
    assert runner.reconcile(project, 1)["state"] == "interrupted"
    assert runner.run(project, 1, retry=True)["number"] == 3
    assert len(series.revisions(project)) == 2


def test_staged_substitution(project, monkeypatch):
    jobs.create(project, probe())
    original = runner._execute

    def replace(*args):
        product = original(*args)
        product.files["result.json"].write_text("{}")
        return product

    monkeypatch.setattr(runner, "_execute", replace)
    assert runner.run(project, 1)["state"] == "failed"
    assert not series.revisions(project)


@pytest.mark.parametrize("extra", ['"attempt":"stale",', '"sum":99,', '"input":"bad",'])
def test_ambiguous_probe_output(project, monkeypatch, extra):
    from wedgetomo.execution import Execution

    jobs.create(project, probe())
    original = Execution.run

    def inject(ctx, *args):
        log = original(ctx, *args)
        path = ctx.directory / "result.json"
        path.write_text("{" + extra + path.read_text()[1:])
        return log

    monkeypatch.setattr(Execution, "run", inject)
    bad = runner.run(project, 1)
    assert bad["state"] == "failed" and "duplicate JSON field" in bad["detail"]
    assert not series.revisions(project)


def test_stale_log_substitution(project, monkeypatch):
    from wedgetomo.execution import Execution

    jobs.create(project, probe())
    first = runner.run(project, 1)
    previous = jobs.logs(project, 1)["log"]
    original = Execution.run

    def inject(ctx, *args):
        log = original(ctx, *args)
        (ctx.directory / "run.log").write_text(previous)
        return log

    monkeypatch.setattr(Execution, "run", inject)
    bad = runner.run(project, 1)
    assert bad["state"] == "failed" and "log" in bad["detail"]
    captured = jobs.logs(project, 1)["log"]
    assert first["attempt"] not in captured and bad["attempt"] in captured
    assert len(series.revisions(project)) == 1


def test_mutated_service_model(project):
    c = probe()
    c.parameters["behavior"] = "illegal"
    invalid = [
        c,
        probe().model_copy(
            update={
                "resources": jobs.Resources.model_construct(threads=2, timeout_s=120)
            }
        ),
    ]
    for bad in invalid:
        with pytest.raises(ValueError):
            jobs.create(project, bad)
    assert jobs.status(project) == []
    good = probe()
    assert jobs.create(project, good)["job"] == 1
    good.parameters["behavior"] = "wrong"
    previous = jobs.status(project, 1)
    for bad in invalid:
        with pytest.raises(ValueError):
            jobs.change(project, 1, bad)
        assert jobs.status(project, 1) == previous
    assert runner.run(project, 1)["state"] == "succeeded"


def test_service_identity_and_destructive_flags(project):
    jobs.create(project, probe())
    for bad in (True, 1.0, 0, -1, 2**64):
        with pytest.raises(ValueError, match="positive"):
            jobs.remove(project, bad)
        with pytest.raises(ValueError, match="positive"):
            runner.reconcile(project, bad)
    with pytest.raises(ValueError, match="boolean"):
        runner.run(project, 1, retry="false")
    rev = runner.run(project, 1)["revision"]
    with pytest.raises(ValueError, match="boolean"):
        retention.clear(project, rev, apply="false")
    assert retention.clear(project, rev)["status"] == "available"


def test_json_roundtrip_before_service_write(project):
    from decimal import Decimal
    from fractions import Fraction

    import numpy as np

    jobs.create(project, probe())
    for value in (Decimal("0.25"), Fraction(1, 3), np.float32(0.25), np.int64(1)):
        with pytest.raises(ValueError):
            jobs.create(project, probe(delay=value))
        with pytest.raises(ValueError):
            jobs.change(project, 1, probe(delay=value))
        assert len(jobs.status(project)) == 1
        assert jobs.status(project, 1)["config"]["parameters"]["delay_s"] == 0
    for value in (1, 0.5, 0):
        result = jobs.change(project, 1, probe(delay=value))
        assert jobs.status(project, 1)["config"] == result["config"]


@pytest.mark.parametrize(
    "names", [("Series", "SERIES"), ("Åproject", "A\u030aproject")]
)
def test_archive_cannot_land_in_staging(tmp_path, names):
    project, alias = (tmp_path / name for name in names)
    projects.create(tmp_path / "home", project, "probe")
    if not alias.exists():
        alias.symlink_to(project, target_is_directory=True)
    jobs.create(project, probe())
    run = runner.run(project, 1)
    rid = run["revision"]
    archive = alias / "runs" / run["attempt"] / "external"
    with pytest.raises(ValueError, match="outside project"):
        retention.clear(project, rid, apply=True, archive=archive)
    assert not archive.exists() and not projects.inspect(project)["external"]
    assert retention.clear(project, rid)["status"] == "available"


@pytest.mark.parametrize("fault", ["input", "output", "stage", "log"])
def test_recheck_at_commit(project, prepared, monkeypatch, fault):
    """A successful state in an open SQL transaction is still provisional."""
    jobs.create(project, probe(source=prepared))
    first = runner.run(project, 1)
    before = series.revisions(project)
    finish = runner.finish
    original = project / "objects" / prepared / "raw.mrc"
    held = project / "held"
    changes = []

    def damage(db, root, attempt, state, *args):
        info = finish(db, root, attempt, state, *args)
        if state == "succeeded":
            if fault == "input":
                original.rename(held)
            elif fault == "output":
                rid = db.execute(
                    "SELECT id FROM revisions WHERE attempt=?", (attempt,)
                ).fetchone()[0]
                (root / "objects" / rid / "result.json").write_bytes(b"")
            elif fault == "stage":
                (root / "runs" / attempt / "result.json").unlink()
            else:
                (root / "runs" / attempt / "run.log").write_text("wrong")
            changes.append(attempt)
        return info

    with monkeypatch.context() as changeset:
        changeset.setattr(runner, "finish", damage)
        failed = runner.run(project, 1)
    if held.exists():
        held.rename(original)
    assert changes == [failed["attempt"]]
    assert failed["state"] == "failed" and "revision" not in failed
    assert series.revisions(project) == before
    assert "probe finished" in jobs.logs(project, 1)["log"]
    retry = runner.run(project, 1, retry=True)
    assert retry["state"] == "succeeded" and retry["number"] == 3
    assert retry["revision"] != first["revision"]
    assert len(series.revisions(project)) == len(before) + 1
