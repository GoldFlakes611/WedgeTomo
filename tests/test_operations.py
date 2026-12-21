"""Public CLI, scientific previews, immutable connections and disposable views."""

import contextlib
import json
import os
import runpy
import sqlite3
import sys
from pathlib import Path

import pytest

from wedgetomo import (
    cli,
    diagnostics,
    jobs,
    operations,
    projects,
    runner,
    schema,
    storage,
)


@pytest.fixture
def sources(tmp_path):
    directory = tmp_path / "sources"
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/miniature.py"))[
        "generate"
    ](directory)
    return directory


@pytest.fixture
def call(project, monkeypatch, capsys):
    monkeypatch.chdir(project)

    def invoke(*args, status=0, raw=False):
        monkeypatch.setattr(sys, "argv", ["wedge", *map(str, args)])
        try:
            code = cli.main()
        except SystemExit as error:
            code = error.code
        output = capsys.readouterr()
        assert code == status, output
        return (
            (output.err if status else output.out)
            if raw or status
            else json.loads(output.out)
        )

    return invoke


def tree(path):
    return {
        item.relative_to(path): storage.digest(item) if item.is_file() else None
        for item in path.rglob("*")
    }


def test_number_folder_and_config_give_identical_pins(project, sources, call, tmp_path):
    imp = call("job", "import", "--input", sources / "A", "--json")
    assert imp["folder"] == "Import/job001"
    common = ["job", "exclude", "--exclude", "v4", "--reason", "motion", "--input"]
    before = tree(project)
    previews = [
        call(*common, token, "--dry-run", "--json")
        for token in (
            "1",
            "001",
            "1@1",
            "Import/job001",
            project / "Import/job001",
            imp["revision"],
        )
    ]
    assert all(item == previews[0] for item in previews)
    d = previews[0]
    assert d["pins"] == {"series": imp["revision"]} and d["ordered_ids"] == [
        "v2",
        "v1",
        "v3",
    ]
    assert d["excluded"] == {"v4": "motion"} and d["included"] == 3
    assert d["metadata"]["angpix"] == 2.5 and d["metadata"]["applied"] == []
    assert d["folder"] == "ExcludeTiltImages/job002" and not (
        d["launched"] or d["published"]
    )
    human = call(*common, "1", "--check", raw=True)
    assert "Å/px" in human and "motion" in human and d["folder"] in human
    assert before == tree(project)
    by_folder = call(*common, imp["folder"], "--json")
    config = tmp_path / "configuration.json"
    config.write_text(call("job", "config", "2", raw=True))
    assert json.loads(config.read_text()) == d["config"]
    other = call(
        "job", "submit", "--config", config, "--output", "Custom/named", "--json"
    )
    by_number = call(*common, "1", "--json")
    assert len({x["revision"] for x in (by_number, other, by_folder)}) == 3
    records = [
        call("job", "info", s, "--json")
        for s in ("ExcludeTiltImages/job002", "Custom/named", 4)
    ]
    assert all(
        r["config"] == d["config"]
        and r["results"][0]["pins"] == d["pins"]
        and r["results"][0]["metadata"] == records[0]["results"][0]["metadata"]
        for r in records
    )
    assert [r["id"] for r in call("job", "list", "--json")] == [1, 2, 3, 4]
    assert "Custom/named" in call("job", "list", raw=True)
    assert "succeeded" in call("job", "status", 2, raw=True)
    assert call("job", "status", project, "2") == call("job", "status", 2, "--json")
    assert "verified" in call("job", "logs", 2, "--attempt", 1, raw=True)
    assert call("job", "clone", 2, "--json")["folder"] == "ExcludeTiltImages/job005"
    assert call("job", "run", 5, "--json")["number"] == 1
    assert call("job", "remove", "Custom/named", "--json") == {"hidden": 3}
    assert call("job", "status", 3, "--json")["hidden"]
    assert [r["id"] for r in call("job", "list", "--json")] == [1, 2, 4, 5]
    assert call("compatibility", "--input", 1, "--operation", "exclude", "--json")[
        "eligibility"
    ] == {"exclude": "available"}


def test_ambiguous_stale_and_malformed_references(project, call, sources, tmp_path):
    first = call("job", "import", "--input", sources / "A", "--json")
    second = call("job", "run", 1, "--json")
    assert first["revision"] != second["revision"]
    before = tree(project)
    cmd = ["job", "exclude", "--exclude", "v4", "--reason", "bad", "--input"]
    for token in (
        "1",
        "Import/job001",
        "1@0",
        "1@3",
        "../Import/job001",
        "import/job001",
        "Import/job001/attempt-001",
        "./Import/job001",
        "000",
        "1@1@2",
        str(tmp_path / "Import/job001"),
    ):
        call(*cmd, token, status=1)
    for token in ("1@1", "Import/job001@2"):
        ref = call(*cmd, token, "--json", "--check")
        assert (
            ref["pins"]["series"] == (first if token == "1@1" else second)["revision"]
        )
    assert before == tree(project)
    marker = project / first["folder"] / "job.json"
    marker.write_text(marker.read_text() + " ")
    assert "job.json" in call(*cmd, "Import/job001@1", status=1)
    call("job", "run", 1, status=1)
    assert call(*cmd, "1@2", "--check", "--json")["pins"] == {
        "series": second["revision"]
    }
    assert len(jobs.status(project, 1)["attempts"]) == 2


def test_invalid_options_do_not_create_folders_or_jobs(
    project, call, sources, tmp_path
):
    (project / "Import").mkdir()
    (project / "Import/keep").mkdir()
    (project / "Outside").symlink_to(tmp_path)
    (project / "Import/dangling").symlink_to(tmp_path / "absent")
    base = ["job", "import", "--input", sources / "B"]
    initial = storage.digest(project / storage.DB)
    for name in (
        "Import/keep",
        "Import/dangling",
        "Outside/escape",
        "Import/job002",
        "Import/job01",
        "Objects/test",
        "runs/job001",
        "/tmp/location",
        "Import/x/dir",
        "../folder",
    ):
        call(*base, "--output", name, status=1)
    for bad in (
        ["--threads", "2"],
        ["--timeout-s", "0"],
        ["--assets", sources / "A"],
        ["--input", sources / "B"],
        ["--angpix", "3"],
        ["--sha256", ""],
        ["--reason", "unexpected"],
    ):
        call(*base, *bad, status=1)
    for bad in (
        ["--thr", "2"],
        ["--dry-run", "--save-only"],
        ["--backend", "wedge", "--backend", "wedge"],
        ["--bin", "2"],
        ["--type", "unrecognized"],
    ):
        call(*base, *bad, status=2)
    assert not (tmp_path / "escape").exists()
    assert not jobs.status(project) and storage.digest(project / storage.DB) == initial
    assert call(*base, "--save-only", "--json")["job"] == 1
    assert not list((project / "objects").iterdir())
    call("job", "run", 1, "--json")
    before = tree(project)
    call(*base, "--output", "IMPORT/JOB001", status=1)
    assert tree(project) == before


def test_edited_exports_are_disposable_and_originals_survive_clear(
    project, sources, call, tmp_path
):
    result = call(
        "job", "import", "--type", "alignment", "--input", sources / "aligned", "--json"
    )
    path = project / result["folder"] / "attempt-001"
    for item in (
        "metadata/snapshot.json",
        "metadata/revision.json",
        "metadata/record.json",
        "outputs/aligned.mrc",
        "reports/result.json",
        "commands.json",
        "run.out",
        "run.err",
    ):
        assert (path / item).is_file()
    (path / "metadata/record.json").write_text("edited")
    external = path / "outputs/tomogram-0000.mrc"
    original = storage.digest(external)
    external.write_text("edited")
    extract = call(
        "job", "extract-volume", "--index", "0", "--input", "Import/job001", "--json"
    )
    exported = project / extract["folder"] / "attempt-001/outputs/volume.mrc"
    assert storage.digest(exported) == original
    exported.write_text("user edit")
    impact = call("job", "clear", 2, "--json")
    assert impact["revision"] == extract["revision"] and not impact["applied"]
    call("job", "clear", 1, "--apply", status=1)
    archive = tmp_path / "verified.mrc"
    cleared = call("job", "clear", 2, "--archive", archive, "--apply", "--json")
    assert cleared["status"] == "archived" and "folder_warning" in cleared
    assert exported.read_text() == "user edit" and storage.digest(archive) == original
    projects.backup(project, tmp_path / "backup")
    dest = tmp_path / "restored"
    projects.restore(tmp_path / "backup", dest)
    assert storage.digest(dest / external.relative_to(project)) == original
    assert not (dest / exported.relative_to(project)).exists()
    assert operations.pin(dest, "Import/job001") == result["revision"]


def test_previews_do_not_probe_or_migrate(project, prepared, call, monkeypatch):
    def forbidden(*args, **kw):
        pytest.fail("backend executed during preview")

    monkeypatch.setattr(diagnostics, "executable", forbidden)
    monkeypatch.setattr(runner, "run", forbidden)
    with contextlib.closing(sqlite3.connect(project / storage.DB)) as db, db:
        # The fixture has no scientific jobs. Return to a populated v2 schema.
        for typ, name in db.execute(
            "SELECT type,name FROM sqlite_master WHERE type IN ('table','trigger','view')"
        ).fetchall():
            if (
                any(
                    f"CREATE {typ.upper()} {name} " in stmt
                    or f"CREATE {typ.upper()} {name}(" in stmt
                    for stmt in schema.RELATIONSHIPS
                )
                and typ != "table"
            ):
                db.execute(f'DROP {typ} "{name}"')
        for name in ("catalog", "job_folders", "attempt_roles", "job_roles"):
            db.execute(f'DROP TABLE "{name}"')
        db.execute("PRAGMA user_version=2")
    baseline = tree(project)
    args = ["job", "align", "--backend", "imod", "--input", prepared]
    data = call(*args, "--method", "global-fiducials", "--check", "--json")
    assert data["included"] == 31 and data["metadata"]["output_xyz"] == [160, 160, 31]
    assert data["metadata"]["angpix"] == 10.0 and data["config"]["parameters"] == {
        "method": "global-fiducials"
    }
    assert data["effective"]["binning"] == 1 and data["resources"] == {
        "threads": 1,
        "timeout_s": 120,
    }
    call(*args, "--bin", "2", "--dry-run", status=1)
    assert tree(project) == baseline
    assert "IMOD 5.1.12" in call(
        "job", "align", "--backend", "imod", "--help", raw=True
    )
    assert "RELION 5.1.1" in call(
        "job", "reconstruct", "--backend", "relion", "--help", raw=True
    )


@pytest.mark.parametrize("human", [False, True])
def test_failure_and_retry_keep_per_attempt_views(
    project, sources, call, monkeypatch, human
):
    from wedgetomo import workflow

    create = call("job", "import", "--input", sources / "A", "--save-only", "--json")

    def abort(ctx, c):
        jobs.cancel(ctx.root, create["job"])
        ctx.check()

    with monkeypatch.context() as patch:
        patch.setattr(workflow, "execute", abort)
        call("job", "run", 1, "--json", status=2)
        assert jobs.status(project, 1)["attempts"][0]["state"] == "cancelled"
    if human:
        result = call("job", "retry", 1, raw=True)
        attempts = jobs.status(project, 1)["attempts"]
        assert len(attempts) == 2 and "succeeded" in result
        assert attempts[1]["revision"] in result
    else:
        retry = call("job", "retry", 1, "--json")
        assert retry["state"] == "succeeded" and retry["number"] == 2
    for num, state in enumerate(("cancelled", "succeeded"), 1):
        folder = project / create["folder"] / f"attempt-{num:03}"
        assert (
            json.loads((folder / "reports/result.json").read_text())["state"] == state
        )


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("WEDGE_INTEGRATION") != "1", reason="requires CPU IMOD and RELION"
)
def test_cli_native_exports_and_branches(project, prepared, call):
    aligned = call("job", "align", "--backend", "imod", "--input", prepared, "--json")
    assert aligned["state"] == "succeeded"
    directory = project / aligned["folder"] / "attempt-001"
    assert len(json.loads((directory / "commands.json").read_text())) == 3
    assert (directory / "outputs/aligned.mrc").exists()
    for backend, reference in [("imod", 1), ("relion", aligned["folder"])]:
        args = ["job", "reconstruct", "--backend", backend, "--input", reference]
        call(*args, "--ctf", status=1)
        call(*args, "--dose-weight", status=1)
        call(*args, "--thickness-px", 32, status=1)
        result = call(*args, "--json")
        assert result["state"] == "succeeded"
        assert (project / result["folder"] / "attempt-001/outputs/volume.mrc").is_file()
        record = call("job", "info", result["job"], "--json")
        assert (
            record["config"]["input"]
            == record["results"][0]["parent"]
            == aligned["revision"]
        )
    assert len(jobs.status(project)) == 3


def test_missing_secondary_role_after_cancellation(
    project, sources, call, monkeypatch, tmp_path
):
    from wedgetomo import workflow

    for name in ("A", "B"):
        call("job", "import", "--input", sources / name, "--json")
    call(
        "job",
        "collect",
        "--name",
        "all",
        "--input",
        "1",
        "--input",
        "2",
        "--save-only",
        "--json",
    )

    def abort(ctx, c):
        jobs.cancel(ctx.root, 3)
        ctx.check()

    with monkeypatch.context() as patch:
        patch.setattr(workflow, "execute", abort)
        call("job", "run", 3, "--json", status=2)
    attempt = jobs.status(project, 3)["attempts"][0]
    projects.backup(project, tmp_path / "clean")
    with storage.transaction(project) as db:
        db.execute("DROP TRIGGER immutable_attempt_roles_DELETE")
        db.execute(
            "DELETE FROM attempt_roles WHERE attempt=? AND role='member.0001'",
            (attempt["id"],),
        )
    for run in (
        lambda: projects.inspect(project),
        lambda: projects.backup(project, tmp_path / "damaged"),
        lambda: jobs.status(project, 3),
        lambda: runner.run(project, 3, retry=True),
    ):
        with pytest.raises(ValueError, match="missing input roles"):
            run()
    assert not (tmp_path / "damaged/snapshot.json").exists()


@pytest.mark.parametrize(
    "tracked, saved, managed",
    [(True, False, False), (False, False, True), (False, True, False)],
)
def test_reimport_retains_the_source_path(
    project, sources, call, tracked, saved, managed
):
    call("job", "import", "--input", sources / "aligned", "--json")
    extract = call("job", "extract-volume", "--input", 1, "--index", 1, "--json")
    folder = project / extract["folder"]
    source = (
        project / "objects" / extract["revision"]
        if managed
        else folder / "attempt-001/outputs"
    ) / "volume.mrc"
    cmd = ["job", "import", "--input", source, "--type", "tomogram", "--json"]
    if tracked:
        cmd.append("--track-source")
    if saved:
        cmd.append("--save-only")
    result = call(*cmd)
    call("job", "remove", 3, "--json")
    before = tree(project)
    impact = call("job", "clear", 2, "--json")
    assert impact["source_jobs"] == [3] and impact["tracked_by"] == (
        [result["revision"]] if tracked else []
    )
    assert "import source" in call("job", "clear", 2, "--apply", status=1)
    assert source.is_file() and before == tree(project)
    assert call("job", "clone", 3, "--json")["job"] == 4
    assert call("job", "run", 4, "--json")["state"] == "succeeded"


def test_offline_measured_manifest_retains_a_saved_source_path(
    project, sources, call, tmp_path
):
    call("job", "import", "--input", sources / "aligned", "--json")
    result = call("job", "extract-volume", "--input", 1, "--index", 1, "--json")
    source = project / result["folder"] / "attempt-001/outputs/volume.mrc"
    original = storage.digest(source)

    def rebase(item):
        if "sha256" in item and "path" in item:
            path = (
                source
                if item["path"] == "branch1.mrc"
                else sources / "aligned" / item["path"]
            )
            item["path"] = str(path.relative_to(tmp_path))
        return item

    meta = json.loads((sources / "aligned/series.json").read_text(), object_hook=rebase)
    sidecar = tmp_path / "source.json"
    sidecar.write_text(json.dumps(meta))
    request = call("job", "import", "--input", sidecar, "--save-only", "--json")
    assert request["config"]["parameters"]["source_files"]["tomogram-0001.mrc"] == str(
        source
    )
    sidecar.rename(tmp_path / "unavailable")
    before = tree(project)
    assert call("job", "clear", 2, "--json")["source_jobs"] == [3]
    assert "import source" in call("job", "clear", 2, "--apply", status=1)
    assert tree(project) == before and storage.digest(source) == original
    (tmp_path / "unavailable").rename(sidecar)
    assert call("job", "run", 3, "--json")["state"] == "succeeded"
    config = request["config"]
    del config["parameters"]["source_files"]["tomogram-0001.mrc"]
    tampered = tmp_path / "request.json"
    tampered.write_text(json.dumps(config))
    assert "frozen" in call("job", "submit", "--config", tampered, status=1)


def test_documented_human_job_results_publish_once(project, sources, call, tmp_path):
    # A published job can report eligibility without being a compatibility
    # query. Exercise the default output for actual jobs as well as previews.
    cases = [
        (
            "import",
            "--type",
            "acquisition",
            "--input",
            sources / "raw",
            "--track-source",
        ),
        (
            "import",
            "--type",
            "tilt-series",
            "--input",
            sources / "prepared.json",
            "--acquisition",
            1,
        ),
        ("import", "--type", "alignment", "--input", sources / "aligned"),
        ("extract-volume", "--input", "Import/job003", "--index", 1),
        ("import", "--type", "reference", "--input", sources / "reference.mrc"),
        ("import", "--type", "mask", "--input", sources / "soft.mrc", "--reference", 5),
        ("link", "--input", 4, "--reference", 5, "--mask", 6),
        ("exclude", "--input", 2, "--exclude", "v02", "--reason", "motion"),
        ("import", "--type", "tilt-series", "--input", sources / "B"),
        ("collect", "--input", 8, "--input", 9, "--name", "survey"),
    ]
    for n, parts in enumerate(cases, 1):
        preview = call("job", *parts, "--check", raw=True)
        assert "Preview only." in preview
        assert len(jobs.status(project)) == n - 1
        text = call("job", *parts, raw=True)
        listed = call("job", "list", "--json")
        assert len(listed) == n
        current = listed[-1]
        assert current["number"] == 1 and current["id"] == n
        assert current["folder"] in text and current["revision"] in text
        assert "succeeded" in text
        status = call("job", "info", n, raw=True)
        assert "Attempt 1" in status and "succeeded" in status
        assert len(jobs.status(project, n)["attempts"]) == 1
    assert "CPU only" in call("compatibility", raw=True)
    report = call("compatibility", "--input", 2, raw=True)
    assert "tilt-series" in report and "Scope" in report
    assert "available" in call(
        "compatibility", "--input", 2, "--operation", "exclude", raw=True
    )
    assert "ExcludeTiltImages/job011" in call("job", "clone", 8, raw=True)
    assert not jobs.status(project, 11)["attempts"]
    text = call("job", "run", 11, raw=True)
    assert "succeeded" in text
    assert len(jobs.status(project, 11)["attempts"]) == 1
    config = tmp_path / "reference.json"
    config.write_text(json.dumps(call("job", "config", 5)))
    submitted = call("job", "submit", "--config", config, raw=True)
    attempts = jobs.status(project, 12)["attempts"]
    assert len(attempts) == 1 and "succeeded" in submitted
    assert attempts[0]["revision"] in submitted


@pytest.mark.parametrize(
    "positive,known_prior,expected",
    [(False, False, (0, 0)), (True, False, (4, 0)), (True, True, (4, 4))],
)
def test_preview_distinguishes_exposure_and_prior_dose(
    project, sources, call, positive, known_prior, expected
):
    import re

    doc = sources / "raw/metadata/toy.mrc.mdoc"
    text = doc.read_text()
    if positive:
        text = text.replace("ExposureDose = 0", "ExposureDose = 1.75").replace(
            "FrameDosesAndNumber = 0 2", "FrameDosesAndNumber = 0.875 2"
        )
        if known_prior:
            # Section order is 4, 2, 1, 3. Zero prior for the first view is known.
            priors = iter(("5.25", "1.75", "0", "3.5"))
            text = re.sub(
                "PriorRecordDose = 0",
                lambda _: "PriorRecordDose = " + next(priors),
                text,
            )
        else:
            text = text.replace("PriorRecordDose = 0\n", "")
    doc.write_text(text)
    before = tree(project)
    args = ("job", "import", "--type", "acquisition", "--input", sources / "raw")
    human = call(*args, "--dry-run", raw=True)
    data = call(*args, "--check", "--json")["metadata"]
    exposure, prior = expected
    assert re.search(rf"^Exposure dose records +{exposure}$", human, re.M)
    assert re.search(rf"^Prior dose records +{prior}$", human, re.M)
    assert data["exposure_dose_records"] == exposure
    assert data["prior_dose_records"] == data["dose_records"] == prior
    assert tree(project) == before
    prepared = call("job", "import", "--input", sources / "A", "--check", "--json")
    assert "exposure_dose_records" not in prepared["metadata"]
    assert tree(project) == before
