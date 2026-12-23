"""Publication, relocation, crash consistency, explicit cross-project transfers."""

import json
import os
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

import pytest
from science_fixtures import fitted, provenance

from wedgetomo import (
    jobs,
    metadata,
    projects,
    runner,
    schema,
    snapshot,
    storage,
    transfer,
)


@pytest.fixture
def candidate(tmp_path):
    s1, b1 = fitted()
    s2, b2 = fitted("s2", 0.375)
    root = tmp_path / "source"
    root.mkdir()
    data = snapshot.Snapshot.freeze(provenance(), (s1, s2), {**b1, **b2})
    for a in data.assets():
        file = root / a.path
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(a.path)
    source = root / "job.wtmd"
    receipt = snapshot.write(source, data)
    return data, source, receipt


def test_transfer_keeps_source_ids_assets_and_history(project, candidate, tmp_path):
    data, source, receipt = candidate
    db = project / storage.DB
    before = storage.digest(db)
    assert (
        transfer.ingest(project, source, expected=receipt, preview=True)["state"]
        == "preview"
    )
    assert before == storage.digest(db)
    assert not (project / "MetadataImport").exists()
    with pytest.raises(ValueError, match="external"):
        transfer.ingest(project, source, expected="0" * 64)
    first = transfer.ingest(project, source, expected=receipt)
    second = transfer.ingest(project, source, assets=source.parent)
    p1 = project / first["metadata_snapshot"]["path"]
    p2 = project / second["metadata_snapshot"]["path"]
    assert (
        first["job"] != second["job"]
        and first["revision"] != second["revision"]
        and p1 != p2
    )
    for item in (first, second):
        view = metadata.inspect(project, item["revision"])
        header = view["header"]["provenance"]
        src = data.header.provenance
        assert header["transferred_from"] == [src.source.model_dump(mode="json")]
        assert header["upstream"] == [src.execution.model_dump(mode="json")]
        assert header["upstream_pins"] == [
            [p.model_dump(mode="json") for p in src.pins]
        ]
        assert header["missing"] == [src.missing[0].model_dump(mode="json")]
        assert (
            header["source"]["project"]
            == projects.inspect(project)["id"]
            != src.source.project
        )
        assert header["source"]["revision"] == item["revision"] != src.source.revision
        assert view["members"]["s2"]["views"] == data.export()["members"]["s2"]["views"]
        assert view["blocks"] == data.export()["blocks"]
        missing = sum(x == "missing" for x in view["availability"].values())
        assert missing == (7 if item == first else 0)
        (output,) = header["upstream_outputs"][0]
        assert output["role"] == "evidence" and output["kind"] == "native"
        assert output["origin"] == {
            "path": "s1/evidence.mrc",
            "sha256": src.outputs[0].sha256,
        }
        if item == first:
            # A coincidental filesystem match cannot bind the transferred history.
            assert output["locator"] == "unresolved"
            guessed = project / output["path"]
            guessed.parent.mkdir()
            guessed.write_text("s1/evidence.mrc")
            assert storage.digest(guessed) == output["sha256"]
            assert (
                metadata.inspect(project, item["revision"])["availability"][
                    output["path"]
                ]
                == "missing"
            )
            guessed.unlink()
            guessed.parent.rmdir()
        else:
            assert output["locator"] == "portable"
            assert storage.digest(project / output["path"]) == output["sha256"]
        assert str(tmp_path) not in json.dumps(view["header"])
        assert str(tmp_path) not in json.dumps(view["members"])
    assert storage.digest(source) == receipt
    for f in source.parent.glob("s*/*.mrc"):
        f.write_text("foreign native edit")
    source.rename(tmp_path / "moved.wtmd")
    with storage.transaction(project, reading=True) as db:
        assert db.execute("SELECT count(*) FROM science_blocks").fetchone()[0] == 4
        assert db.execute("SELECT count(*) FROM science_uses").fetchone()[0] == 12
        assert db.execute("SELECT count(*) FROM science_views").fetchone()[0] == 12
        original = metadata.load(db, second["revision"])
        assert original.equivalent(snapshot.read(p2))
    projects.backup(project, tmp_path / "backup")
    restored = tmp_path / "restored"
    report = projects.restore(tmp_path / "backup", restored)
    assert len(report["snapshots"]) == 2
    assert metadata.inspect(project) == metadata.inspect(restored)
    assert snapshot.read(restored / first["metadata_snapshot"]["path"]).equivalent(
        snapshot.read(p1)
    )
    native = next(a for a in original.members["s1"].assets if a.kind == "native")
    (project / native.path).write_text("manual edit")
    audited = metadata.inspect(project, second["revision"])
    assert audited["availability"][native.path] in ("damaged", "unsafe-or-damaged")
    assert audited["members"] == original.export()["members"]
    assert storage.digest(p2) == second["metadata_snapshot"]["sha256"]
    assert (
        metadata.inspect(restored, second["revision"])["availability"][native.path]
        == "verified"
    )


def test_foreign_edits_do_not_become_instructions(project, candidate, tmp_path):
    _, source, receipt = candidate
    entry = transfer.ingest(project, source)
    old = project / entry["metadata_snapshot"]["path"]
    before = metadata.inspect(project, entry["revision"])
    old.write_bytes(b"tampered")
    assert metadata.inspect(project, entry["revision"]) == before
    assert metadata.inspect(project)["publications"][0]["state"] == "damaged"
    with pytest.raises(ValueError):
        projects.backup(project, tmp_path / "invalid")
    assert not (tmp_path / "invalid" / projects.SEAL).exists()
    assert storage.digest(source) == receipt
    another = runner.run(project, entry["job"])
    assert another["state"] == "succeeded" and entry["revision"] != another["revision"]
    assert old.read_bytes() == b"tampered"
    assert metadata.inspect(project)["publications"][1]["state"] == "verified"


@pytest.mark.parametrize(
    "fault",
    [
        "before-stage",
        "staged",
        "after-commit",
        "after-link",
        "after-unlink",
        "before-clear",
    ],
)
def test_crash_boundaries(project, candidate, fault, monkeypatch):
    data, source, receipt = candidate
    first = transfer.ingest(project, source, expected=receipt)
    previous = project / first["metadata_snapshot"]["path"]
    original = previous.read_bytes()
    pid = os.fork()
    if pid == 0:
        try:
            if fault in ("before-stage", "staged"):
                writer = snapshot.write

                def write(path, data):
                    if fault == "staged":
                        writer(path, data)
                    os._exit(77)

                monkeypatch.setattr(snapshot, "write", write)
            elif fault in ("after-commit", "after-link"):
                create = os.link

                def link(source, target, **kwargs):
                    if fault == "after-link":
                        create(source, target, **kwargs)
                    os._exit(77)

                monkeypatch.setattr(os, "link", link)
            elif fault == "after-unlink":
                unlink = Path.unlink

                def remove(self, *args, **kwargs):
                    unlink(self, *args, **kwargs)
                    if self.suffix == ".wtmd":
                        os._exit(77)

                monkeypatch.setattr(Path, "unlink", remove)
            else:
                complete = metadata.reconcile

                def finish(root, db):
                    complete(root, db)
                    os._exit(77)

                monkeypatch.setattr(metadata, "reconcile", finish)
            runner.run(project, first["job"])
        finally:
            os._exit(78)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 77
    assert previous.read_bytes() == original
    precommit = fault in ("before-stage", "staged")
    if precommit:
        assert runner.reconcile(project, first["job"])["state"] == "interrupted"
        assert len(metadata.inspect(project)["publications"]) == 1
        result = runner.run(project, first["job"], retry=True)
        assert result["state"] == "succeeded" and result["number"] == 3
    else:
        with pytest.raises(ValueError, match="pending"):
            metadata.inspect(project)
        metadata.inspect(project, recover=True)
        with pytest.raises(ValueError, match="retry requires"):
            runner.run(project, first["job"], retry=True)
    published = metadata.inspect(project)["publications"]
    assert len(published) == 2 and all(x["state"] == "verified" for x in published)
    assert previous.read_bytes() == original
    with storage.transaction(project, reading=True) as db:
        assert db.execute("SELECT count(*) FROM pending_files").fetchone()[0] == 0
        revived = metadata.load(db, published[-1]["revision"])
    assert (
        revived.blocks == data.blocks
        and revived.header.provenance.missing == data.header.provenance.missing
    )
    assert storage.digest(source) == receipt


def test_pending_conflict_is_never_overwritten(project, candidate, monkeypatch):
    _, source, _ = candidate

    def stop(root, db):
        raise OSError("unavailable")

    with monkeypatch.context() as m:
        m.setattr(metadata, "reconcile", stop)
        with pytest.raises(OSError):
            transfer.ingest(project, source)
    with closing(sqlite3.connect(project / storage.DB)) as conn:
        location = conn.execute("SELECT path FROM publications").fetchone()[0]
    target = project / location
    target.parent.mkdir(parents=True)
    target.write_text("foreign data")
    with pytest.raises(ValueError):
        metadata.inspect(project, recover=True)
    assert target.read_text() == "foreign data"
    target.rename(target.with_suffix(".foreign"))
    assert (
        metadata.inspect(project, recover=True)["publications"][0]["state"]
        == "verified"
    )


def test_failed_job_has_no_publication_and_retry_preserves_older_attempt(
    project, candidate, monkeypatch
):
    _, source, _ = candidate
    first = transfer.ingest(project, source)
    job = first["job"]

    def stop(path, data):
        raise ValueError("full disk")

    with monkeypatch.context() as m:
        m.setattr(snapshot, "write", stop)
        assert runner.run(project, job)["state"] == "failed"
    assert len(metadata.inspect(project)["publications"]) == 1
    assert len(list(project.rglob("job.wtmd"))) == 1
    result = runner.run(project, job, retry=True)
    assert result["number"] == 3 and result["state"] == "succeeded"
    assert len(metadata.inspect(project)["publications"]) == 2
    previous = first["metadata_snapshot"]
    assert storage.digest(project / previous["path"]) == previous["sha256"]
    assert jobs.status(project, job)["attempts"][1]["revision"] is None


@pytest.mark.parametrize("queue", ["ordinary", "managed", "scheduled"])
def test_transactional_upgrade(project, queue):
    with storage.transaction(project) as db:
        if queue != "ordinary":
            schema.enroll(db)
        if queue == "scheduled":
            schema.enable_batches(db)
    current = {"ordinary": 3, "managed": 4, "scheduled": 5}[queue]
    before = storage.digest(project / storage.DB)
    assert metadata.migrate(project, preview=True)["to"] == current + 3
    assert storage.digest(project / storage.DB) == before
    for n in range(1, len(schema.METADATA) + 2):
        with pytest.raises(RuntimeError), storage.transaction(project) as db:
            for sql in schema.METADATA[:n]:
                db.execute(sql)
            if n > len(schema.METADATA):
                db.execute(f"PRAGMA user_version={current + 3}")
            raise RuntimeError
        with storage.transaction(project, reading=True) as db:
            assert schema.version_number(db) == current
            assert not db.execute(
                "SELECT 1 FROM sqlite_schema WHERE name='publications'"
            ).fetchone()
    assert metadata.migrate(project)["to"] == current + 3
    with storage.transaction(project) as db:
        assert schema.has_metadata(db)
        assert schema.managed(db) == (current >= 4) and schema.scheduled(db) == (
            current == 5
        )
        schema.enroll(db)
        schema.enable_batches(db)
        assert (
            schema.version_number(db) == 8
            and schema.managed(db)
            and schema.scheduled(db)
        )


def test_changed_block_in_project_is_detected(project, candidate):
    _, source, _ = candidate
    result = transfer.ingest(project, source)
    with storage.transaction(project) as db:
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE science_blocks SET data=x'00'")
        db.execute("DROP TRIGGER immutable_science_blocks_UPDATE")
        db.execute("UPDATE science_blocks SET data=x'00'")
    with pytest.raises(ValueError):
        metadata.inspect(project, result["revision"])


def test_invalid_or_stale_asset_root(project, candidate, tmp_path):
    _, source, _ = candidate
    log = source.parent / "s1/log.mrc"
    log.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="invalid transfer asset"):
        transfer.ingest(project, source, assets=source.parent)
    log.unlink()
    log.symlink_to(source)
    with pytest.raises(ValueError, match="invalid transfer asset"):
        transfer.ingest(project, source, assets=source.parent)
    assert projects.inspect(project)["jobs"] == []


def test_process_death_during_migration_rolls_back(project):
    with storage.transaction(project, reading=True) as db:
        before = tuple(db.execute("SELECT * FROM project").fetchone())
    pid = os.fork()
    if pid == 0:
        with storage.transaction(project) as db:
            schema.enable_metadata(db)
            os._exit(86)
        os._exit(87)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 86
    with storage.transaction(project) as db:
        assert (
            schema.version_number(db) == 3
            and tuple(db.execute("SELECT * FROM project").fetchone()) == before
        )
        assert not db.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='publications'"
        ).fetchone()
    assert metadata.migrate(project)["to"] == 6


def test_import_preview_and_asset_recheck(project, candidate):
    from wedgetomo import operations

    _, source, receipt = candidate
    result = transfer.ingest(project, source, assets=source.parent, expected=receipt)
    with storage.transaction(project, reading=True) as db:
        recipe = jobs.get(db, result["job"])
    preview = operations.preview(project, recipe)
    assert preview["series_count"] == 2 and preview["included"] == 4
    (source.parent / "s1/log.mrc").unlink()
    with pytest.raises(ValueError, match="inventory changed"):
        runner.run(project, result["job"])
    assert len(jobs.status(project, result["job"])["attempts"]) == 1


def test_recompressed_array_is_the_same_block(project, candidate):
    data, source, _ = candidate
    first = transfer.ingest(project, source)
    with closing(sqlite3.connect(source)) as db, db:
        block = next(b for b in data.blocks.values() if b.spec.encoding == "zlib")
        alternate = zlib.compress(block.decode().tobytes(), level=1)
        assert alternate != block.data
        db.execute("UPDATE block SET data=? WHERE id=?", (alternate, block.spec.id))
    assert snapshot.read(source).equivalent(data)
    second = transfer.ingest(project, source)
    with storage.transaction(project, reading=True) as db:
        assert db.execute("SELECT count(*) FROM science_blocks").fetchone()[0] == len(
            data.blocks
        )
        for entry in (first, second):
            receipt = entry["metadata_snapshot"]
            result = snapshot.read(
                project / receipt["path"], expected=receipt["sha256"]
            )
            assert result.blocks == data.blocks


def test_retransfer_preserves_unresolved_history(project, candidate, tmp_path):
    data, file, _ = candidate
    result = transfer.ingest(project, file)
    source = project / result["metadata_snapshot"]["path"]
    second = tmp_path / "second"
    storage.initialize(second, "new")
    imported = transfer.ingest(second, source, assets=project)
    record = metadata.inspect(second, imported["revision"])
    outputs = record["header"]["provenance"]["upstream_outputs"]
    assert len(outputs) == 2
    assert outputs[0][0]["origin"]["path"] == data.header.provenance.outputs[0].path
    assert outputs[0][0]["locator"] == "unresolved"
    assert outputs[1][0]["role"] == "record.json"
    assert list(record["availability"].values()).count("missing") == 7


def test_verification_uses_all_declared_asset_sizes(project, candidate):
    data, file, _ = candidate
    original = data.header.provenance
    asset = data.members["s1"].assets[0].model_copy(update={"size": 123})
    bad = snapshot.Snapshot.freeze(
        original.model_copy(update={"outputs": (asset,)}),
        tuple(data.members.values()),
        data.blocks,
    )
    path = file.with_name("aliases.wtmd")
    snapshot.write(path, bad)
    info = snapshot.describe(path, assets=file.parent)
    entry = next(a for a in info["assets"] if a["path"] == asset.path)
    assert entry["size"] == 123 and entry["state"] == "unsafe-or-damaged"
    with pytest.raises(ValueError, match="invalid transfer asset"):
        transfer.ingest(project, path, assets=file.parent)


def test_equal_pixel_content_keeps_distinct_branch_labels(project, candidate):
    data, source, _ = candidate
    m = data.members["s1"]
    a = m.assets[0]
    record = m.model_dump()
    record.update(
        assets=(
            a.model_copy(update={"branch": "unweighted"}),
            *m.assets[1:],
            a.model_copy(
                update={"branch": "weighted", "role": "wt", "path": "equal.mrc"}
            ),
        )
    )
    record["history"][-1].update(state="applied")
    paired = snapshot.Snapshot.freeze(
        data.header.provenance,
        (type(m).model_validate(record), data.members["s2"]),
        data.blocks,
    )
    file = source.with_name("paired.wtmd")
    snapshot.write(file, paired)
    (source.parent / "equal.mrc").write_text(a.path)
    for root in (None, source.parent):
        transfer.ingest(project, file, assets=root, preview=True)
        r = transfer.ingest(project, file, assets=root)
        new = snapshot.read(project / r["metadata_snapshot"]["path"])
        branches = new.members["s1"].resources()
        assert branches["wt"].sha256 == branches["orig"].sha256
        assert branches["wt"].source_path != branches["orig"].source_path
        assert branches["wt"].origin.path == "equal.mrc"
        assert (
            branches["wt"].branch == "weighted"
            and branches["orig"].branch == "unweighted"
        )


def test_retain_non_alphabetical_members_through_two_transfers(candidate, tmp_path):
    original, file, _ = candidate
    names = ["s2", "s1"]
    data = snapshot.Snapshot.freeze(
        original.header.provenance,
        tuple(original.members[k] for k in names),
        original.blocks,
    )
    source = file.parent / "reversed.wtmd"
    expected = snapshot.write(source, data)
    assets = file.parent
    for generation in range(2):
        assert [r["series"] for r in snapshot.describe(source)["members"]] == names
        assert list(snapshot.read(source).members) == names
        target = tmp_path / f"recipient-{generation}"
        storage.initialize(target, "new owner")
        result = transfer.ingest(target, source, assets=assets, expected=expected)
        record = metadata.inspect(target, result["revision"])
        assert list(record["members"]) == names
        assert [item["series"] for item in record["header"]["members"]] == names
        assert list(metadata.inspect(target, result["revision"], "s1")["members"]) == [
            "s1"
        ]
        source = target / result["metadata_snapshot"]["path"]
        expected = result["metadata_snapshot"]["sha256"]
        assets = target
    assert [v["series"] for v in snapshot.describe(source)["members"]] == names
