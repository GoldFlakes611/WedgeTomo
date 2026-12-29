"""Lossless snapshots, JSON, role bindings and inaccessible numerical revisions."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from model_fixtures import advanced, example

from wedgetomo import checks, metadata, requests, science, snapshot, storage, transfer
from wedgetomo.model_record import Model, ModelSet

OLD = Path(__file__).parent / "fixtures/stage4-local.wtmd"


def cli(*args, code=0):
    p = subprocess.run(
        [sys.executable, "-m", "wedgetomo.cli", "metadata", *map(str, args)],
        capture_output=True,
        text=True,
    )
    assert p.returncode == code, p.stderr or p.stdout
    return json.loads(p.stdout if code == 0 else p.stderr)


@pytest.mark.parametrize("legacy", [True, False])
def test_byte_exact_json_and_cli(legacy, tmp_path, project):
    file = tmp_path / "source.wtmd"
    if legacy:
        file.write_bytes(OLD.read_bytes())
    else:
        snapshot.write(file, example())
    before = file.read_bytes()
    data = snapshot.read(file)
    record = cli("export", file, "--json")
    assert record == data.export()
    assert ("models" in record["members"]["s2"]) is not legacy
    restored = snapshot.from_export(record)
    assert data.equivalent(restored)
    rebuilt = tmp_path / "rebuilt.wtmd"
    snapshot.write(rebuilt, restored)
    assert rebuilt.read_bytes() == before
    external = tmp_path / "export.json"
    external.write_text(json.dumps(record, indent=2))
    receipt = storage.digest(external)
    args = [
        "import",
        external,
        "--source-format",
        "json",
        "--project",
        project,
        "--sha256",
        receipt,
    ]
    preview = cli(*args, "--preview")
    assert preview["state"] == "preview"
    result = cli(*args)
    assert result["state"] == "succeeded"
    with storage.transaction(project, reading=True) as db:
        new = metadata.load(db, result["revision"])
    assert new.header.provenance.transferred_from[-1] == data.header.provenance.source
    assert new.header.provenance.upstream[-1] == data.header.provenance.execution
    assert new.blocks == data.blocks
    for name, member in data.members.items():
        assert new.members[name].model_dump(exclude={"assets"}) == member.model_dump(
            exclude={"assets"}
        )
    assert file.read_bytes() == before
    assert storage.digest(external) == receipt


def test_incomplete_or_unsupported_input(tmp_path, project):
    for mode in ("omitted", "truncated", "version", "unknown", "damaged"):
        record = example().export()
        key = next(iter(record["blocks"]))
        if mode == "omitted":
            del record["blocks"][key]
        if mode == "truncated":
            record["blocks"][key]["base64"] = record["blocks"][key]["base64"][:-4]
        if mode == "version":
            record["header"]["format"] = "wedge.job-metadata/8"
        if mode == "unknown":
            record["members"]["s2"]["schema_id"] = "wedge.series/7"
        if mode == "damaged":
            record["blocks"][key]["base64"] = "not base64"
        f = tmp_path / f"{mode}.json"
        f.write_text(json.dumps(record))
        with pytest.raises(ValueError):
            transfer.ingest(project, f, source_format="json")
    with storage.transaction(project, reading=True) as db:
        assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0
    f.write_text('{"members": {}, "members": {}}')
    with pytest.raises(ValueError, match="duplicate"):
        snapshot.read_json(f)
    with pytest.raises(ValueError, match="digest"):
        snapshot.read_json(f, expected="3" * 64)


@pytest.mark.parametrize("future", [True, False])
def test_model_revisions_preserved_and_blocked(tmp_path, project, future):
    data = example(future=future)
    f = tmp_path / "old-fit.wtmd"
    snapshot.write(f, data)
    for item in data.assets():
        file = tmp_path / item.path
        file.parent.mkdir(exist_ok=True)
        file.write_text(item.path)
    result = transfer.ingest(project, f, assets=tmp_path)
    revision = result["revision"]
    received = snapshot.read(project / result["metadata_snapshot"]["path"], series="s1")
    models = received.members["s1"].models
    assert models == data.members["s1"].models
    assert len(received.blocks) == 7
    fit = models.lookup("local")
    assert fit.known is not future
    if future:
        assert fit.parameters["uninterpreted_nodes"] == [3.25, 1.5]
        with pytest.raises(ValueError, match="unsupported model"):
            fit.definition()
    req = requests.Request(
        format="wedge.science-request/1",
        profile="wedge.coordinates",
        inputs=[requests.Target(series="s1", pins={"alignment": revision})],
    )
    preview = checks.preview(project, req)
    assert not preview.eligible
    assert any(
        f.code == ("UNKNOWN_MODEL_REVISION" if future else "MODEL_NOT_REPRESENTABLE")
        for f in preview.members[0].findings
    )


def test_reference_checks():
    member, blocks = advanced()
    original = member.models.lookup("local")
    for update in (
        {"evidence": ("absent",)},
        {"view": "v99"},
        {"frame": "bad"},
        {"arrays": ()},
    ):
        with pytest.raises(ValueError):
            changed = Model.model_validate({**original.model_dump(), **update})
            science.Member.model_validate(
                {**member.model_dump(), "models": ModelSet(items=(changed,))}
            )
    with pytest.raises(ValueError, match="unknown quality"):
        member.models.model_copy(
            update={
                "definitions": (
                    member.models.definitions[0].model_copy(update={"metric": 12}),
                )
            }
        ).check(member)
    del blocks[original.arrays[0]]
    with pytest.raises(ValueError, match="missing"):
        member.check_blocks(blocks)


@pytest.mark.parametrize(
    "update",
    [
        {"track_ids": ("marker-12",)},
        {"view_ids": ("v1", "v0")},
        {"kind": "patch"},
    ],
)
def test_shared_observations_cannot_relabel_a_rejection(update):
    member, _ = advanced()
    (original,) = member.tracks
    # The indices in an observation block only have meaning in its own
    # dictionaries. A second fit may have identical numbers and other IDs.
    alternate = science.Tracks.model_validate({**original.model_dump(), **update})
    for tables in ((original, alternate), (alternate, original)):
        with pytest.raises(ValueError, match="ambiguous rejection mask"):
            science.Member.model_validate({**member.model_dump(), "tracks": tables})
    # A second use of the same table retains one unambiguous interpretation.
    repeated = science.Member.model_validate(
        {**member.model_dump(), "tracks": (original, original)}
    )
    assert repeated.mask_tracks(original.block, original.frame) == original
