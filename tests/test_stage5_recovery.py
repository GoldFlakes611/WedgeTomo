"""Measured receipt sizes, safe copies and interruption tests on new destinations."""

import errno
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from entry_fixtures import document, write

from wedgetomo import capacity, intake, projects, storage


def allocated(folder):
    if not folder.exists():
        return 0
    return sum(p.stat().st_blocks * 512 for p in (folder, *folder.rglob("*")))


@pytest.fixture(params=["backup", "restore"])
def action(project, tmp_path, request, monkeypatch):
    monkeypatch.setenv("WEDGE_RESERVE_MIB", "64")
    root = tmp_path / "inputs"
    path = write(root, document(root, "volume"))
    result = intake.ingest(
        project, path, expected=intake.preview(project, path)["receipt"]
    )
    assert result["state"] == "succeeded", result
    source = project
    if request.param == "restore":
        source = tmp_path / "backup"
        projects.backup(project, source)
    return getattr(projects, request.param), source, tmp_path / "copies" / "dest"


def cli(method, source, dest, *args):
    return json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "wedgetomo.cli",
                "project",
                method.__name__,
                source,
                dest,
                *args,
            ]
        )
    )


def completed(method, dest):
    assert not list(dest.parent.glob(".wedge-*.partial"))
    assert (dest / storage.DB).is_file()
    if method is projects.restore:
        assert (dest / storage.MARKER).exists()
        shots = projects.inspect(dest)["snapshots"]
        assert len(shots) == 1 and shots[0]["state"] == "verified"
        (visible,) = dest.glob("Intake/*/attempt-*/outputs/volume.mrc")
        (managed,) = dest.glob("objects/*/volume.mrc")
        assert not os.path.samefile(visible, managed)
        assert storage.digest(visible) == storage.digest(managed)
    else:
        assert (dest / projects.SEAL).exists()
        assert not list(dest.glob("Intake/*/attempt-*"))


def test_project_preview_limits_disposable_and_committed_growth(
    action, project, monkeypatch
):
    method, source, dest = action
    dest.parent.mkdir()
    start = projects.inspect(project)
    first = method(source, dest, preview=True)
    second = cli(method, source, dest, "--preview")
    assert first["state"] == second["state"] == "preview"
    budget = first["storage"]
    peak = budget["peak_growth_bytes"]
    assert budget["reserve_bytes"] == 64 << 20 and not dest.exists()
    assert peak == second["storage"]["peak_growth_bytes"]
    assert budget["managed_bytes"] == sum(i["size"] for i in start["artifacts"])
    assert budget["snapshot_bytes"] == sum(i["size"] for i in start["snapshots"])
    assert budget["browsing_asset_bytes"] == (
        budget["managed_bytes"] if method is projects.restore else 0
    )
    floor = budget["reserve_bytes"]
    monkeypatch.setattr(capacity, "free", lambda _: floor + peak - 1)
    assert method(source, dest, preview=True)["storage"]["shortfall_bytes"] == 1
    with pytest.raises(ValueError, match="short by 1 bytes"):
        method(source, dest)
    assert not list(dest.parent.iterdir())
    baseline = allocated(dest.parent)
    checkpoints = []

    def simulate(_):
        growth = allocated(dest.parent) - baseline
        checkpoints.append(growth)
        return floor + peak - growth

    monkeypatch.setattr(capacity, "free", simulate)
    method(source, dest)
    assert len(checkpoints) > 3 and 0 < max(checkpoints) <= peak
    assert allocated(dest) <= peak
    completed(method, dest)
    assert projects.inspect(project) == start
    with pytest.raises((ValueError, FileExistsError)):
        method(source, dest)
    completed(method, dest)


@pytest.mark.parametrize("event", ["during", "enospc", "cleanup", "browse"])
def test_failed_project_copy_is_recoverable(action, project, monkeypatch, event):
    method, source, dest = action
    dest.parent.mkdir()
    before = projects.inspect(project)
    original = capacity.copy_file
    remove = Path.unlink

    def broken(src, to, reserve):
        if to.name == "volume.mrc" and (
            event != "browse" or method is projects.backup or "outputs" in to.parts
        ):
            if event == "during":
                patch.setattr(capacity, "free", lambda _: reserve)
            else:
                to.write_bytes(b"partial private transfer")
                raise OSError(errno.ENOSPC, "simulated transfer interruption")
        return original(src, to, reserve)

    def busy(target, *args, **kwargs):
        if event == "cleanup" and target.name == "volume.mrc":
            raise PermissionError("busy destination")
        return remove(target, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(capacity, "copy_file", broken)
        patch.setattr(Path, "unlink", busy)
        with pytest.raises((OSError, ValueError)) as err:
            method(source, dest)
    assert not dest.exists()
    if event == "cleanup":
        assert "busy destination" in str(err.value) and "24 bytes" in str(err.value)
        (partial,) = dest.parent.glob(".wedge-*.partial")
        file = next(partial.rglob("volume.mrc"))
        assert str(file) in str(err.value)
        notes = file.with_name("research-notes")
        notes.write_text("analyst")
        with pytest.raises(ValueError, match="preserve"):
            method(source, dest)
        assert notes.read_text() == "analyst"
        notes.unlink()
    else:
        assert not list(dest.parent.iterdir())
        assert ("reserve" if event == "during" else "interruption") in str(err.value)
    assert projects.inspect(project) == before
    method(source, dest)
    completed(method, dest)


@pytest.mark.parametrize("phase", ["copy", "published"])
def test_project_transfer_interruption_and_retry(action, project, phase):
    method, source, dest = action
    dest.parent.mkdir()
    before = projects.inspect(project)
    worker = """
import os,sys
from pathlib import Path
from wedgetomo import projects,entry_export
action,phase=sys.argv[1:3]
src,dest=map(Path,sys.argv[3:])
copy=projects._copy
sync=entry_export.sync_dir
def interrupted(source,target,digest):
    if phase=='copy' and target.name=='volume.mrc':
        target.write_bytes(b'partial')
        os._exit(75)
    return copy(source,target,digest)
def finish(parent):
    if phase=='published' and dest.exists():
        os._exit(76)
    return sync(parent)
projects._copy=interrupted
entry_export.sync_dir=finish
getattr(projects,action)(src,dest)
"""
    outcome = subprocess.run(
        [sys.executable, "-c", worker, method.__name__, phase, source, dest], timeout=20
    )
    assert outcome.returncode == (75 if phase == "copy" else 76)
    assert len(list(dest.parent.glob(".wedge-*.partial"))) == 1
    if phase == "copy":
        assert not dest.exists()
        cli(method, source, dest)
    else:
        saved = storage.digest(dest / storage.DB)
        with pytest.raises((ValueError, FileExistsError)):
            method(source, dest)
        assert saved == storage.digest(dest / storage.DB)
    completed(method, dest)
    assert projects.inspect(project) == before
