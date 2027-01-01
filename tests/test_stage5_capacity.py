"""Installed metadata import, pressure, user cancellation and interrupted writes."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from science_fixtures import fitted, provenance

from wedgetomo import (
    capacity,
    jobs,
    metadata,
    operations,
    runner,
    snapshot,
    storage,
    transfer,
)


@pytest.fixture
def portable(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    a, x = fitted()
    b, y = fitted("s2", 0.17)
    # Both series reference the same gain bytes at different original paths.
    b = b.model_copy(
        update={
            "assets": tuple(
                item.model_copy(update={"sha256": a.resources()["gain"].sha256})
                if item.role == "gain"
                else item
                for item in b.assets
            )
        }
    )
    data = snapshot.Snapshot.freeze(provenance(), (a, b), {**x, **y})
    for asset in data.assets():
        p = root / asset.path
        p.parent.mkdir(exist_ok=True)
        p.write_text("s1/gain.mrc" if asset.role == "gain" else asset.path)
    source = root / "series.wtmd"
    snapshot.write(source, data)
    return source


def originals(source):
    return {
        p.relative_to(source.parent): storage.digest(p)
        for p in source.parent.rglob("*")
        if p.is_file()
    }


def test_preview_and_shared_import(project, portable, monkeypatch):
    before = originals(portable)
    calls = []
    check = snapshot.status

    def counted(root, asset):
        calls.append(asset.path)
        return check(root, asset)

    monkeypatch.setattr(snapshot, "status", counted)
    monkeypatch.setenv("WEDGE_RESERVE_MIB", "64")
    preview = transfer.ingest(project, portable, assets=portable.parent, preview=True)
    assert len(calls) == len(set(calls)) == 7
    cli = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "wedgetomo.cli",
                "metadata",
                "import",
                portable,
                "--project",
                project,
                "--assets",
                portable.parent,
                "--preview",
            ]
        )
    )
    assert cli["metadata"] == preview["metadata"]
    cost = preview["storage"]
    assert cost["reserve_bytes"] == 64 * capacity.MIB
    assert cost["shared_bytes"] == len("s1/gain.mrc")
    total = sum(
        (portable.parent / p).stat().st_size for p in before if p != Path(portable.name)
    )
    assert cost["retained_asset_bytes"] == total - cost["shared_bytes"]
    assert (
        cost["peak_growth_bytes"]
        == cost["retained_asset_bytes"] + cost["metadata_allowance_bytes"]
    )
    assert cli["storage"]["peak_growth_bytes"] == cost["peak_growth_bytes"]
    result = transfer.ingest(project, portable, assets=portable.parent)
    with storage.transaction(project, reading=True) as db:
        config = jobs.get(db, result["job"])
    saved = operations.preview(project, config)
    assert saved["storage"]["peak_growth_bytes"] == cost["peak_growth_bytes"]
    data = snapshot.read(project / result["metadata_snapshot"]["path"])
    first, second = [item.resources()["gain"] for item in data.members.values()]
    assert first.path == second.path
    assert first.origin.path == "s1/gain.mrc" and second.origin.path == "s2/gain.mrc"
    assert len(list((project / "objects").glob("*/asset-*.data"))) == 6
    assert not list((project / "runs").glob("*/incoming"))
    assert originals(portable) == before


def test_reservations_and_pressure(project, portable, monkeypatch):
    before = storage.digest(project / storage.DB)
    monkeypatch.setenv("WEDGE_RESERVE_MIB", "64")
    with capacity.writer(project), pytest.raises((ValueError, BlockingIOError)):
        with capacity.writer(portable.parent):
            pytest.fail("second reservation")
    with capacity.writer(project):
        pass
    with monkeypatch.context() as m:
        m.setattr(capacity, "free", lambda _: 64 * capacity.MIB)
        report = transfer.ingest(project, portable, preview=True)["storage"]
        assert report["shortfall_bytes"] == report["peak_growth_bytes"]
        with pytest.raises(ValueError, match="short by"):
            transfer.ingest(project, portable)
    with monkeypatch.context() as m:
        m.setattr(capacity, "memory", lambda: (128 * capacity.MIB, 0.0))
        with pytest.raises(ValueError, match="memory headroom"):
            transfer.ingest(project, portable)
    with monkeypatch.context() as m:
        m.setenv("WEDGE_RESERVE_MIB", "-1")
        with pytest.raises(ValueError, match="WEDGE_RESERVE_MIB"):
            transfer.ingest(project, portable)
    assert before == storage.digest(project / storage.DB)


@pytest.mark.parametrize(
    "stop", ["pressure", "cancel", "failed validation", "interrupted"]
)
def test_import_cleanup(project, portable, monkeypatch, stop):
    before = originals(portable)
    good = transfer.ingest(project, portable)
    published = project / good["metadata_snapshot"]["path"]
    keep = storage.digest(published)
    other = project / "runs" / "unrelated.txt"
    other.write_bytes(b"keep")
    if stop == "interrupted":
        pid = os.fork()
        if pid == 0:
            write = snapshot.write

            def interrupt(path, data):
                write(path, data)
                os._exit(73)

            monkeypatch.setattr(snapshot, "write", interrupt)
            try:
                transfer.ingest(project, portable, assets=portable.parent)
            finally:
                os._exit(74)
        assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 73
        with pytest.raises(ValueError, match="reconcile"):
            transfer.ingest(project, portable)
        assert runner.reconcile(project, 2)["state"] == "interrupted"
    else:
        check = capacity.ImportBudget.check
        monkeypatch.setattr(capacity, "CHUNK", 3)
        monkeypatch.setattr(capacity, "CHECK_BYTES", 6)

        def constrained(self, root, remaining):
            if 0 < remaining < self.asset_bytes:
                if stop == "pressure":
                    monkeypatch.setattr(capacity, "free", lambda _: 0)
                elif stop == "cancel":
                    start = time.monotonic()
                    assert jobs.status(project, 2)["attempts"][-1]["state"] == "running"
                    jobs.cancel(project, 2)
                    assert time.monotonic() - start <= 2.0
            check(self, root, remaining)

        if stop == "failed validation":

            def refuse(*args):
                raise ValueError("asset unavailable")

            monkeypatch.setattr(transfer, "validate", refuse)
        else:
            monkeypatch.setattr(capacity.ImportBudget, "check", constrained)
        with pytest.raises(ValueError, match="metadata import failed"):
            transfer.ingest(project, portable, assets=portable.parent)
        assert jobs.status(project, 2)["attempts"][-1]["state"] == (
            "cancelled" if stop == "cancel" else "failed"
        )
    assert [p.name for p in (project / "objects").iterdir()] == [good["revision"]]
    assert not list((project / "runs").glob("*/incoming"))
    assert not list((project / "runs").glob(".*.wtmd*"))
    assert len(metadata.inspect(project)["publications"]) == 1
    assert storage.digest(published) == keep
    assert other.read_bytes() == b"keep"
    assert before == originals(portable)


def test_cleanup_failure_reports_owned_bytes_and_retries(
    project, portable, monkeypatch
):
    before = originals(portable)
    unlink = Path.unlink

    def blocked(path, *args, **kwargs):
        if path.name.startswith("asset-") and path.parent.parent == project / "objects":
            raise OSError("storage temporarily unavailable")
        unlink(path, *args, **kwargs)

    def reject(*args):
        raise ValueError("validation stopped")

    with monkeypatch.context() as m:
        m.setattr(transfer, "validate", reject)
        m.setattr(Path, "unlink", blocked)
        with pytest.raises(ValueError, match="retry reconciliation") as err:
            transfer.ingest(project, portable, assets=portable.parent)
        assert "storage temporarily unavailable" in str(err.value)
        assert any(
            f"{file} ({file.stat().st_size} bytes)" in str(err.value)
            for file in (project / "objects").glob("*/asset-*.data")
        )
        with pytest.raises(ValueError, match="reconcile"):
            transfer.ingest(project, portable)
    assert runner.reconcile(project, 1)["state"] == "interrupted"
    assert not list((project / "objects").iterdir())
    assert not list((project / "runs").glob("*/incoming"))
    assert originals(portable) == before
    assert runner.run(project, 1, retry=True)["state"] == "succeeded"


def test_json_reserves_memory_before_parsing(portable, project, monkeypatch):
    source = portable.with_suffix(".json")
    source.write_text(json.dumps(snapshot.read(portable).export()))
    before = storage.digest(project / storage.DB)
    monkeypatch.setattr(capacity, "memory", lambda: (128 * capacity.MIB, 0.0))
    monkeypatch.setattr(snapshot, "from_export", lambda _: pytest.fail("parsed JSON"))
    with pytest.raises(ValueError, match="memory headroom"):
        transfer.ingest(project, source, source_format="json", preview=True)
    assert before == storage.digest(project / storage.DB)
