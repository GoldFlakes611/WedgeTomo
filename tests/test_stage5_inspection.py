"""Offline field lookup, selective numerical reads and project migration."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from model_fixtures import example

from wedgetomo import (
    dictionary,
    inspection,
    metadata,
    projects,
    schema,
    snapshot,
    storage,
    transfer,
)

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "tests/fixtures/stage4-local.wtmd"


@pytest.fixture
def file(tmp_path):
    path = tmp_path / "advanced.wtmd"
    snapshot.write(path, example())
    return path


def cli(*args, code=0):
    p = subprocess.run(
        [sys.executable, "-m", "wedgetomo.cli", "metadata", *map(str, args)],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": "", "CUDA_VISIBLE_DEVICES": ""},
    )
    assert p.returncode == code, p.stderr or p.stdout
    return json.loads(p.stdout if code == 0 else p.stderr)


def test_search_reference():
    assert (ROOT / "docs/stages/stage-5/fields.md").read_text() == dictionary.markdown()
    fields = dictionary.search().fields
    assert len(fields) == len(dictionary.BY_KEY)
    assert len({field.group for field in fields}) == 10
    assert (
        dictionary.search("DOSE Prior", group="acquisition").fields[0].key
        == "acquisition.prior_dose"
    )
    assert cli("fields", "defocus", "--group", "optics") == dictionary.search(
        "defocus", group="optics"
    ).model_dump(mode="json")
    assert not dictionary.search("nonexistent term").fields
    assert cli("fields", "--group", "invalid", code=1)["code"] == "INVALID_INPUT"


def test_offline_queries_ignore_all_pixels_and_arrays(file, monkeypatch):
    def refuse(*args):
        pytest.fail("field query loaded a numerical block or pixels")

    monkeypatch.setattr(snapshot, "read_block", refuse)
    monkeypatch.setattr(snapshot, "open_asset", refuse)
    monkeypatch.setattr(snapshot, "digest", refuse)
    ids = {
        "alignment": "local",
        "motion": "path",
        "tilt-refinement": "refined",
        "defocus": "focus",
        "track-mask": "mask",
        "weight": "weights",
    }
    for field in dictionary.search().fields:
        model_id = (
            ids[dictionary.FAMILY.get(field.key, "alignment")]
            if field.scope == "model"
            else None
        )
        view = "v1" if field.scope == "view" else None
        result = inspection.field(file, "s1", field.key, view=view, model_id=model_id)
        assert result.source.revision == "d" * 32 and result.field == field
        if result.validity != "recorded":
            assert result.reason
    prior = inspection.field(file, "s2", "acquisition.prior_dose", view="v1")
    assert prior.value == 2.5 and prior.field.unit == "e⁻/Å²"
    assert cli(
        "field", file, "acquisition.prior_dose", "--series", "s2", "--view", "v1"
    ) == prior.model_dump(mode="json")
    assert (
        inspection.field(file, "s2", "acquisition.dose", view="v2").excluded == "retake"
    )
    assert inspection.field(file, "s1", "reconstruction.origin").validity == "missing"
    assert (
        inspection.field(
            file, "s2", "alignment.mapping", model_id="local"
        ).uncertainty.value
        == 0.01
    )
    assert inspection.field(file, "s1", "qc.definitions").value[0]["models"] == ["mask"]
    assert inspection.field(file, "s1", "lineage.relationships").value[0]["inputs"] == [
        "orig"
    ]
    assert inspection.field(file, "s1", "native.records").value[0]["role"] == "log"
    assert inspection.field(LEGACY, "s2", "series.models").validity == "missing"
    with pytest.raises(ValueError, match="view"):
        inspection.field(file, "s1", "acquisition.dose")
    with pytest.raises(ValueError, match="unknown view"):
        inspection.field(file, "s1", "series.exclusion", view="missing")
    with pytest.raises(ValueError, match="family"):
        inspection.field(file, "s1", "optics.surface", model_id="mask")


def test_numerical_selection_cli_and_python(file, monkeypatch):
    calls = []
    read_block = snapshot.read_block
    decode = snapshot.Block.decode
    decoded = []

    def count_decode(block):
        decoded.append(block.spec.id)
        return decode(block)

    monkeypatch.setattr(snapshot.Block, "decode", count_decode)

    def count(k, spec, data):
        calls.append(k)
        return read_block(k, spec, data)

    monkeypatch.setattr(snapshot, "read_block", count)
    for key, point, n in (
        ("path", (11.0, -5.0, 3.0), 1),
        ("local", (35.0, 29.5), 1),
        ("focus", (1.0, -4.0, 0.0, 125.0), 1),
        ("weights", (0.3125,), 1),
        ("refined", (3.0, -4.0, 8.0), 0),
        ("mask", (1.0,), 2),
    ):
        calls.clear()
        decoded.clear()
        result = inspection.evaluate(file, "s2", key, point)
        assert len(calls) == len(set(calls)) == result.loaded_blocks == n
        assert decoded == calls
        assert cli(
            "evaluate", file, "--series", "s2", "--model", key, "--at", *point
        ) == result.model_dump(mode="json")
        values = result.results
        if key == "path":
            assert (values["dx_A"], values["dy_A"]) == (2.0, -3.0)
        if key == "weights":
            assert values["weight"] == 0.5 and values["state"] == "requested"
        if key == "focus":
            assert values["directional_A"] == pytest.approx(12796.5, abs=1e-10, rel=0)
        if key == "mask":
            assert values == dict(
                view="v1",
                track="b1",
                u_px=5.5,
                v_px=19.0,
                rejected=True,
                reason="outlying point",
            )
    assert (
        cli(
            "evaluate",
            file,
            "--series",
            "s1",
            "--model",
            "local",
            "--at",
            31,
            31,
            "--inverse",
            code=1,
        )["code"]
        == "INVALID_INPUT"
    )
    for key, point in (
        ("local", (1.0, 2.0)),
        ("path", (0.0, 0.0, 6.01)),
        ("mask", (1.01,)),
        ("focus", (10.0,)),
    ):
        with pytest.raises(ValueError):
            inspection.evaluate(file, "s1", key, point)


def test_future_model_is_visible_without_execution(tmp_path):
    file = tmp_path / "future.wtmd"
    snapshot.write(file, example(future=True))
    val = inspection.field(file, "s1", "native.model", model_id="local")
    assert val.validity == "unsupported" and "alignment/9" in val.reason
    assert val.value["uninterpreted_nodes"] == [3.25, 1.5]
    with pytest.raises(ValueError, match="unsupported"):
        inspection.evaluate(file, "s1", "local", (32.0, 31.5))
    assert inspection.evaluate(file, "s2", "weights", (0.5,)).results["weight"] == 0.25


def test_project_queries_and_automatic_writer_version(file, project, monkeypatch):
    preview = transfer.ingest(project, file, preview=True)
    assert preview["metadata"]["requires_models"]
    revision = transfer.ingest(project, file)["revision"]
    with storage.transaction(project, reading=True) as db:
        assert schema.version_number(db) == 9
        schema.check_queue(db)
    access = []
    array = metadata._array

    def count(db, key):
        access.append(key)
        return array(db, key)

    monkeypatch.setattr(metadata, "_array", count)
    value = inspection.field(project, "s2", "lineage.corrections", revision=revision)
    assert [x["state"] for x in value.value] == [
        "applied",
        "applied",
        "estimated",
        "requested",
    ]
    assert value.source.revision == revision and value.origin.revision == "d" * 32
    assert not access
    assert cli(
        "field",
        project,
        "lineage.corrections",
        "--revision",
        revision,
        "--series",
        "s2",
    ) == value.model_dump(mode="json")
    result = inspection.evaluate(
        project, "s2", "focus", (1.0, 1.0, 0.0, 35.0), revision=revision
    )
    assert result.loaded_blocks == len(access) == 1


@pytest.mark.parametrize("start", [6, 7, 8])
def test_writer_upgrade_and_rollback(project, tmp_path, monkeypatch, start):
    entry = transfer.ingest(project, LEGACY)
    if start >= 7:
        with storage.transaction(project) as db:
            schema.enroll(db)
            if start == 8:
                schema.enable_batches(db)
    before = storage.digest(project / storage.DB)
    pub = project / entry["metadata_snapshot"]["path"]
    expected = pub.read_bytes()
    preview = metadata.migrate(project, models=True, preview=True)
    assert preview == {
        "from": start,
        "to": start + 3,
        "scientific_revisions": 1,
        "preview": True,
    }
    assert storage.digest(project / storage.DB) == before
    # Simulate a normal failure in the upgrade method before its transaction exits.
    enable = schema.enable_models

    def interrupted(db):
        enable(db)
        raise OSError("interrupted before commit")

    with monkeypatch.context() as m:
        m.setattr(schema, "enable_models", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            metadata.migrate(project, models=True)
    assert (
        storage.digest(project / storage.DB) == before and pub.read_bytes() == expected
    )
    backup = tmp_path / "legacy-backup"
    projects.backup(project, backup)
    assert cli("migrate", project, "--models") == {**preview, "preview": False}
    assert pub.read_bytes() == expected
    with storage.transaction(project, reading=True) as db:
        assert schema.version_number(db) == start + 3
        assert schema.managed(db) == (start >= 7)
        assert schema.scheduled(db) == (start == 8)
        assert metadata.load(db, entry["revision"]).equivalent(snapshot.read(pub))
    assert metadata.migrate(project, models=True)["from"] == start + 3
    old = tmp_path / "previous"
    projects.restore(backup, old)
    with storage.transaction(old, reading=True) as db:
        assert schema.version_number(db) == start
    assert (old / entry["metadata_snapshot"]["path"]).read_bytes() == expected
    with storage.transaction(project) as db:
        schema.enroll(db)
        schema.enable_batches(db)
        assert schema.scheduled(db) and schema.version_number(db) == 11


def test_missing_and_short_snapshots_prevent_upgrade(project):
    entry = transfer.ingest(project, LEGACY)
    path = project / entry["metadata_snapshot"]["path"]
    # Keep the closed publication untouched and intact. Present a partial copy.
    keep = path.with_suffix(".preserved")
    path.rename(keep)
    try:
        with pytest.raises(ValueError, match="missing snapshot"):
            metadata.migrate(project, models=True)
        path.write_bytes(keep.read_bytes()[:2048])
        with pytest.raises(ValueError, match="damaged snapshot"):
            metadata.migrate(project, models=True)
    finally:
        if path.exists():
            path.unlink()
        keep.rename(path)
    assert metadata.migrate(project, models=True)["from"] == 6


def test_independent_reader_matches_the_distributed_example(tmp_path):
    path = ROOT / "tests/fixtures/stage5-refined.wtmd"
    receipt = "4ce779e81c38d91c3cd77091a7c0743adcfcee53b378341a90ea1398e9f847ee"
    assert snapshot.read(path, expected=receipt).equivalent(example())
    program = ROOT / "scripts/stage5/read_model.py"
    for series, offset in (("s1", 0.0), ("s2", 0.17)):
        opts = [
            sys.executable,
            "-I",
            "-S",
            program,
            path,
            "--series",
            series,
            "--sha256",
            receipt,
            "--model",
            "local",
        ]
        document = json.loads(
            subprocess.check_output([*opts, "--at", "35", "29.5"], cwd=tmp_path)
        )
        # x=11 and y=-9. Normalized coordinates are (5,-2.5).
        # M @ (9,-8)=(12, -1). Center=(31,33), pitch=(1,2).
        # Patch=(10.28125+offset, -.21875) Å.
        expected = (55.53125 + offset, 32.390625)
        assert document["mapped_xy_px"] == pytest.approx(expected, rel=0, abs=1e-10)
        result = inspection.evaluate(path, series, "local", (35.0, 29.5))
        assert (result.results["u_px"], result.results["v_px"]) == pytest.approx(
            expected, rel=0, abs=1e-10
        )
        assert (
            document["definitions"][0]["models"] == ["mask"]
            and document["metrics"][0]["count"] == 2
        )
        assert document["evidence"][0]["role"] == "log"
        failed = subprocess.run(
            [*opts, "--at", "0", "0"], cwd=tmp_path, capture_output=True
        )
        assert failed.returncode != 0 and b"outside patch domain" in failed.stderr
