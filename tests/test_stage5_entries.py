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


@pytest.mark.parametrize("linked", [True, False])
def test_historical_volume_physical_landmark_and_unverified_history(
    project, tmp_path, linked
):
    import mrcfile
    from entry_fixtures import asset

    from wedgetomo import snapshot, transfer

    folder = tmp_path / "historical"
    doc = document(folder, "volume", linked=linked)
    source = doc["source"]
    volume = folder / "volume.mrc"
    origin = (-7.5, 3.25, -2.0)
    with mrcfile.open(volume, mode="r+") as handle:
        handle.header.origin = origin
        handle.data[1, 3, 9] = 19873.5
        handle.update_header_stats()
    source.update(
        origin_A=list(origin),
        file=asset(volume),
        producer="external",
        algorithm="backprojection",
        filter="reported Hann",
        weighting="unweighted",
    )
    request = write(folder, doc)
    report = intake.inspect(request)
    assert report.status == "verified" and report.eligible == ("inspect-volume",)
    assert report.volume.filter == "reported Hann"
    assert bool(report.volume.parents) == linked
    assert cli(request) == (0, report.model_dump(mode="json"))
    result = intake.ingest(
        project, request, expected=intake.preview(project, request)["receipt"]
    )
    assert result["state"] == "succeeded", result
    file = project / result["metadata_snapshot"]["path"]
    for assets in (None, project):
        imported = transfer.ingest(project, file, assets=assets)
        assert imported["state"] == "succeeded", imported
        data = snapshot.read(project / imported["metadata_snapshot"]["path"])
        m = data.members["setB"]
        assert m.volume == report.volume and m.density.grid.origin_A == origin
        assert m.volume.included == (INCLUDED if linked else ())
        assert "Historical corrections and reconstruction settings unverified" in m.gaps
        if assets:
            out = tmp_path / "restored"
            intake.export_native(data, project, out)
            assert (out / "volume.mrc").read_bytes() == volume.read_bytes()
            with mrcfile.open(out / "volume.mrc") as handle:
                import numpy as np

                z, y, x = np.unravel_index(handle.data.argmax(), handle.data.shape)
                assert tuple(
                    np.array(m.volume.origin_A)
                    + np.array([x, y, z]) * np.array(m.volume.voxel_A)
                ) == (8.25, 8.5, -0.25)
                assert float(handle.data[z, y, x]) == 19873.5
    source["origin_A"][2] *= -1
    wrong = intake.inspect(write(folder, doc))
    assert wrong.status == "contradictory" and "origin" in str(wrong.issues)
    assert cli(request) == (1, wrong.model_dump(mode="json"))


@pytest.mark.parametrize("event", ["crash", "space", "cancel", "cleanup"])
def test_recover_owned_export_only(project, tmp_path, monkeypatch, event):
    import os
    from pathlib import Path

    from wedgetomo import capacity, snapshot, storage

    folder = tmp_path / "raw"
    request = write(folder, document(folder, "views"))
    job = intake.ingest(
        project, request, expected=intake.preview(project, request)["receipt"]
    )
    data = snapshot.read(project / job["metadata_snapshot"]["path"])
    output = tmp_path / "transfer"
    preview = intake.export_native(data, project, output, preview=True)
    assert not output.exists()
    assert preview["storage"]["asset_bytes"] == sum(
        p.stat().st_size for p in folder.iterdir()
    )
    before = {path: storage.digest(path) for path in folder.iterdir()}
    with monkeypatch.context() as patch:

        def fail(*args, **kw):
            if event == "crash":
                os._exit(73)
            raise KeyboardInterrupt

        patch.setattr(intake, "inspect", fail)
        if event == "crash":
            pid = os.fork()
            if not pid:
                try:
                    intake.export_native(data, project, output)
                finally:
                    os._exit(74)
            assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 73
            (stage,) = tmp_path.glob(".wedge-export-*.partial")
            # Newly added unrelated material survives a retry without removal.
            notes = stage / "notes"
            notes.write_text("keep")
            with pytest.raises(ValueError, match="preserve"):
                intake.export_native(data, project, output)
            assert notes.read_text() == "keep"
            notes.unlink()
        elif event == "space":
            patch.setattr(
                capacity,
                "free",
                lambda stage: 0 if (stage / "intake.json").exists() else 2**35,
            )
            with pytest.raises(ValueError, match="insufficient disk"):
                intake.export_native(data, project, output)
        elif event == "cleanup":
            unlink = Path.unlink

            def denied(path, *args, **kw):
                if path.name == "intake.json":
                    raise OSError("busy")
                return unlink(path, *args, **kw)

            patch.setattr(Path, "unlink", denied)
            with pytest.raises(
                ValueError, match=r"retry export cleanup.*intake.json.*bytes.*busy"
            ):
                intake.export_native(data, project, output)
        else:
            with pytest.raises(KeyboardInterrupt):
                intake.export_native(data, project, output)
        if event in ("space", "cancel"):
            assert not list(tmp_path.glob(".wedge-export-*.partial"))
        assert not output.exists()
    actual = intake.export_native(data, project, output)
    assert actual["files"] == preview["files"]
    assert not list(tmp_path.glob(".wedge-export-*.partial"))
    assert before == {p: storage.digest(p) for p in folder.iterdir()}
    with pytest.raises(ValueError, match="already exists"):
        intake.export_native(data, project, output)
    for name, expected in actual["files"].items():
        assert storage.digest(output / name) == expected


def test_missing_exposure_blocks_ctf_without_losing_view_ids(tmp_path):
    doc = document(tmp_path, "views")
    for row in doc["source"]["views"]:
        row["prior_e_A2"] = None
        row["exposure_e_A2"] = None
    path = write(tmp_path, doc)
    report = intake.inspect(path)
    assert report.status == "verified"
    assert report.selected == INCLUDED and report.eligible == ("assemble",)
    assert any(
        b.operation == "estimate-ctf" and "exposure" in b.reason for b in report.blocked
    )
    assert cli(path) == (0, report.model_dump(mode="json"))


@pytest.mark.parametrize(
    "kind", ["movies", "views", "unaligned", "fitted", "resampled", "volume"]
)
def test_entry_capacity_covers_browsing_files(project, tmp_path, kind, monkeypatch):
    from wedgetomo import projects, storage

    folder = tmp_path / "evidence"
    doc = document(folder, kind, linked=kind == "volume")
    request = write(folder, doc)
    monkeypatch.setenv("WEDGE_RESERVE_MIB", "64")
    cost = intake.preview(project, request)["storage"]
    volume = (folder / "volume.mrc").stat().st_size if kind == "volume" else 0
    assert cost["browsing_asset_bytes"] == volume
    assert cost["retained_asset_bytes"] == cost["asset_bytes"]
    assert (
        cost["peak_growth_bytes"]
        == cost["asset_bytes"] + volume + cost["metadata_allowance_bytes"]
    )
    plan = intake.preview(project, request)
    result = intake.ingest(project, request, expected=plan["receipt"])
    assert result["state"] == "succeeded" and "folder_warning" not in result

    def check(root):
        attempt = root / result["folder"] / "attempt-001"
        report = json.loads((attempt / "reports/result.json").read_bytes())
        for entry in report["artifacts"]:
            role = entry["role"]
            original = root / entry["path"]
            assert storage.digest(original) == entry["sha256"]
            if role not in ("intake.json", "record.json", "volume.mrc"):
                assert entry["copy"] is None
                assert not (attempt / "outputs" / role).exists()
            else:
                delivered = attempt / entry["copy"]
                assert not original.samefile(delivered)
                assert storage.digest(delivered) == entry["sha256"]

    check(project)
    backup = tmp_path / "backup"
    projects.backup(project, backup)
    moved = tmp_path / "moved"
    projects.restore(backup, moved)
    check(moved)


def test_intake_volume_space_before_registration_and_during_browse(
    project, tmp_path, monkeypatch
):
    from wedgetomo import capacity, runner, storage

    folder = tmp_path / "volume"
    request = write(folder, document(folder, "volume"))
    monkeypatch.setenv("WEDGE_RESERVE_MIB", "64")
    preview = intake.preview(project, request)
    total = preview["storage"]["peak_growth_bytes"]
    reserve = 64 * capacity.MIB
    db = storage.digest(project / storage.DB)
    with monkeypatch.context() as patch:
        patch.setattr(capacity, "free", lambda _: reserve + total - 1)
        assert intake.preview(project, request)["storage"]["shortfall_bytes"] == 1
        with pytest.raises(ValueError, match="short by 1 "):
            intake.ingest(project, request, expected=preview["receipt"])
    assert storage.digest(project / storage.DB) == db
    with monkeypatch.context() as patch:
        patch.setattr(
            capacity,
            "free",
            lambda _: (
                reserve if list((project / "Intake").rglob("job.wtmd")) else 2**34
            ),
        )
        published = intake.ingest(project, request, expected=preview["receipt"])
    assert published["state"] == "succeeded"
    assert "short by" in published["folder_warning"]
    assert not list(project.rglob(".building-*"))
    assert not list((project / "Intake").rglob("outputs/volume.mrc"))
    original = next((project / "objects").rglob("volume.mrc"))
    assert storage.digest(original) == storage.digest(folder / "volume.mrc")

    assert runner.reconcile(project, published["job"])["state"] == "succeeded"
    assert (
        next((project / "Intake").rglob("outputs/volume.mrc")).read_bytes()
        == original.read_bytes()
    )


@pytest.mark.parametrize("phase", ["copy", "published"])
def test_reconcile_interrupted_browsing_copy(project, tmp_path, monkeypatch, phase):
    import os
    from pathlib import Path

    from wedgetomo import capacity, runner, storage

    folder = tmp_path / "volume"
    request = write(folder, document(folder, "volume"))
    job = intake.ingest(
        project,
        request,
        expected=intake.preview(project, request)["receipt"],
        save=True,
    )["job"]
    pid = os.fork()
    if not pid:
        copy = capacity.copy_file
        rename = Path.rename

        def stop(source, destination, reserve):
            copy(source, destination, reserve)
            if phase == "copy" and destination.name == "volume.mrc":
                os._exit(73)

        def cut(path, destination):
            result = rename(path, destination)
            if phase == "published" and destination.name == "attempt-001":
                os._exit(73)
            return result

        monkeypatch.setattr(capacity, "copy_file", stop)
        monkeypatch.setattr(Path, "rename", cut)
        try:
            runner.run(project, job)
        finally:
            os._exit(74)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 73
    (file,) = project.rglob("job.wtmd")
    sha = storage.digest(file)
    assert list(project.rglob(".wedge-export-*.partial"))
    assert runner.reconcile(project, job)["state"] == "succeeded"
    assert not list(project.rglob(".wedge-export-*.partial"))
    (view,) = (project / "Intake").rglob("outputs/volume.mrc")
    assert view.read_bytes() == (folder / "volume.mrc").read_bytes()
    view.write_bytes(b"analyst's copy")
    assert runner.reconcile(project, job)["state"] == "succeeded"
    assert view.read_bytes() == b"analyst's copy"
    assert sha == storage.digest(file)


def test_corrected_images_fit_the_whole_project_preview(project, tmp_path, monkeypatch):
    import entry_fixtures

    from wedgetomo import capacity

    # Four 3 MiB views exceed the metadata allowance if a browsing copy
    # duplicates them. Simulate available space using actual allocated blocks.
    monkeypatch.setattr(entry_fixtures, "XY", (1024, 768))
    monkeypatch.setenv("WEDGE_RESERVE_MIB", "64")
    folder = tmp_path / "views"
    request = write(folder, document(folder, "views"))
    preview = intake.preview(project, request)
    cost = preview["storage"]

    def allocated():
        return sum(p.stat().st_blocks * 512 for p in project.rglob("*"))

    initial = allocated()
    peak = cost["peak_growth_bytes"]
    reserve = 64 * capacity.MIB
    start = reserve + peak + 2 * capacity.MIB
    monkeypatch.setattr(capacity, "free", lambda _: start - (allocated() - initial))
    result = intake.ingest(project, request, expected=preview["receipt"])
    assert result["state"] == "succeeded" and "folder_warning" not in result
    assert allocated() - initial <= peak
    assert capacity.free(project) >= reserve
    assert len(list(project.rglob("view-*.mrc"))) == 4
