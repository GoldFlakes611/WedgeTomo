"""Offline scientific snapshots, explicit file movement and new immutable transfers."""

import json
import shutil
import subprocess
import sys

import pytest
from model_fixtures import example

from wedgetomo import inspection, metadata, snapshot, storage, transfer


def cli(*args):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "wedgetomo.cli", "metadata", *args]
        )
    )


@pytest.fixture
def parcel(tmp_path):
    """Same reference in two directories, different image stacks sharing a basename."""
    source = tmp_path / "source"
    source.mkdir()
    data = example()
    a, b = data.members.values()
    gain = a.resources()["gain"]
    items = tuple(
        item.model_copy(update={"sha256": gain.sha256}) if item.role == "gain" else item
        for item in b.assets
    )
    second = b.model_copy(update={"assets": items})
    data = snapshot.Snapshot.freeze(data.header.provenance, (a, second), data.blocks)
    for asset in data.assets():
        file = source / asset.path
        file.parent.mkdir(exist_ok=True)
        file.write_bytes((gain.path if asset.role == "gain" else asset.path).encode())
        assert storage.digest(file) == asset.sha256
    file = source / "alignment.wtmd"
    snapshot.write(file, data)
    table = transfer.links(file).model_dump(mode="json")
    moved = tmp_path / "separate"
    moved.mkdir()
    for i, item in enumerate(table["files"]):
        new = moved / f"object-{i}"
        shutil.copyfile(source / item["path"], new)
        item["path"] = new.name
    links = tmp_path / "links.json"
    links.write_text(json.dumps(table))
    return file, data, links, moved


def test_explicit_relink_of_metadata_only_alignment(parcel, project, tmp_path):
    file, original, links, moved = parcel
    table = transfer.links(file)
    assert cli("links", file, "--sha256", storage.digest(file)) == table.model_dump(
        mode="json"
    )
    assert table.format == "wedge.asset-links/1"
    assert table.origin == original.header.provenance.source
    assert len(table.files) == 6
    first = transfer.ingest(project, file)
    path = project / first["metadata_snapshot"]["path"]
    before = path.read_bytes()
    unresolved = snapshot.read(path)
    assert all(
        a.locator == "unresolved" for m in unresolved.members.values() for a in m.assets
    )
    assert transfer.links(path).origin == table.origin
    file.parent.rename(tmp_path / "disconnected")
    preview = transfer.ingest(project, path, assets=moved, relink=links, preview=True)
    assert preview["metadata"]["relink_sha256"] == storage.digest(links)
    assert (
        preview["metadata"]["members"][0]["sha256"]
        == unresolved.header.members[0].sha256
    )
    assert preview["storage"]["shared_bytes"] == len("s1/gain.mrc")
    result = cli(
        "import",
        path,
        "--project",
        project,
        "--assets",
        moved,
        "--relink",
        links,
        "--relink-sha256",
        storage.digest(links),
    )
    assert result["job"] == table.origin.job == 2
    assert result["revision"] != first["revision"]
    with storage.transaction(project, reading=True) as db:
        linked = metadata.load(db, result["revision"])
    p = linked.header.provenance
    assert p.transferred_from == (table.origin, unresolved.header.provenance.source)
    assert p.upstream[0] == original.header.provenance.execution
    assert not p.execution.commands and p.missing == original.header.provenance.missing
    assert (
        str(moved) not in p.model_dump_json() and str(links) not in p.model_dump_json()
    )
    assert dict((k.name, k.value) for k in p.execution.requested)[
        "relink_sha256"
    ] == storage.digest(links)
    assert len(list((project / "objects" / result["revision"]).glob("asset-*"))) == 6
    assert (
        linked.members["s1"].resources()["gain"].path
        == linked.members["s2"].resources()["gain"].path
    )
    for key, member in linked.members.items():
        previous = original.members[key]
        assert member.model_dump(exclude={"assets"}) == previous.model_dump(
            exclude={"assets"}
        )
        for item in member.assets:
            prev = previous.resources()[item.role]
            assert item.origin.path == prev.path
            assert storage.digest(project / item.path) == item.sha256 == prev.sha256
        result_px = inspection.evaluate(
            project, key, "local", (35, 29.5), revision=result["revision"]
        )
        assert result_px.results["u_px"] == pytest.approx(
            55.53125 if key == "s1" else 55.70125, abs=1e-10
        )
    assert path.read_bytes() == before
    assert all(
        a.locator == "unresolved" for a in snapshot.read(path).members["s1"].assets
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("changed", "asset links changed"),
        ("missing", "is missing"),
        ("truncated", "damaged"),
        ("other-series", "damaged"),
        ("duplicate", "duplicate asset link"),
        ("unknown", "unknown asset link"),
        ("foreign", "different source"),
        ("absolute", "canonical relative"),
        ("key", "duplicate JSON field"),
        ("root", "explicit asset root"),
    ],
)
def test_relink_refuses_unusable_explicit_files(parcel, project, change, message):
    file, _, links, moved = parcel
    table = json.loads(links.read_bytes())
    item = table["files"][1]
    target = moved / item["path"]
    digest = None
    if change == "changed":
        digest = storage.digest(links)
        table["files"].reverse()
    elif change == "missing":
        target.unlink()
    elif change == "truncated":
        target.write_bytes(target.read_bytes()[:-1])
    elif change == "other-series":
        other = next(
            x for x in table["files"] if x["role"] == item["role"] and x != item
        )
        assert target.stat().st_size == (moved / other["path"]).stat().st_size
        shutil.copyfile(moved / other["path"], target)
    elif change == "duplicate":
        table["files"].append(item)
    elif change == "unknown":
        item["role"] = "other"
    elif change == "foreign":
        table["origin"]["job"] += 1
    elif change == "absolute":
        item["path"] = str(target.absolute())
    elif change == "root":
        moved = None
    text = json.dumps(table)
    if change == "key":
        text = text.replace('{"format":', '{"format":"duplicate","format":', 1)
    links.write_text(text)
    for preview in (True, False):
        with pytest.raises(ValueError, match=message):
            transfer.ingest(
                project,
                file,
                assets=moved,
                relink=links,
                relink_sha256=digest,
                preview=preview,
            )
    with storage.transaction(project, reading=True) as db:
        assert not db.execute("SELECT * FROM jobs").fetchall()
    assert not list((project / "objects").iterdir())


def test_json_partial_relink_is_explicit(parcel, project, tmp_path):
    file, original, links, moved = parcel
    first = transfer.ingest(project, file)
    path = project / first["metadata_snapshot"]["path"]
    doc = tmp_path / "source.json"
    doc.write_text(json.dumps(snapshot.read(path).export()))
    assert cli("links", doc, "--source-format", "json") == transfer.links(
        path
    ).model_dump(mode="json")
    table = json.loads(links.read_text())
    table["files"] = [item for item in table["files"] if item["role"] == "gain"]
    links.write_text(json.dumps(table))
    result = transfer.ingest(
        project, doc, source_format="json", assets=moved, relink=links
    )
    new = snapshot.read(project / result["metadata_snapshot"]["path"])
    assert (
        new.header.provenance.transferred_from[0] == original.header.provenance.source
    )
    for m in new.members.values():
        for a in m.assets:
            assert snapshot.status(project, a) == (
                "verified" if a.role == "gain" else "missing"
            )
    with pytest.raises(ValueError, match="requires a relink file"):
        transfer.ingest(
            project, file, assets=moved, relink_sha256=storage.digest(links)
        )


def test_equal_partners_in_one_member_cannot_share_a_locator(tmp_path, project):
    data = example()
    a = data.members["s1"]
    resource = a.resources()["orig"]
    contents = resource.path.encode()
    first = resource.model_copy(update={"branch": "unweighted"})
    second = resource.model_copy(
        update={"branch": "weighted", "role": "alternative", "path": "s1/other.mrc"}
    )
    assets = tuple(first if x == resource else x for x in a.assets) + (second,)
    new = snapshot.Snapshot.freeze(
        data.header.provenance,
        (a.model_copy(update={"assets": assets}),),
        {k: data.blocks[k] for k in a.block_ids()},
    )
    file = tmp_path / "equal.wtmd"
    snapshot.write(file, new)
    out = transfer.ingest(project, file)
    partial = project / out["metadata_snapshot"]["path"]
    table = transfer.links(partial).model_dump(mode="json")
    table["files"] = [f for f in table["files"] if f["sha256"] == resource.sha256]
    assert {i["role"] for i in table["files"]} == {"orig", "alternative"}
    for item in table["files"]:
        item["path"] = "same.mrc"
    (tmp_path / "same.mrc").write_bytes(contents)
    table_file = tmp_path / "links.json"
    table_file.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="asset locator"):
        transfer.ingest(project, partial, assets=tmp_path, relink=table_file)
    table["files"][1]["path"] = "other.mrc"
    (tmp_path / "other.mrc").write_bytes(contents)
    table_file.write_text(json.dumps(table))
    result = transfer.ingest(project, partial, assets=tmp_path, relink=table_file)
    member = snapshot.read(project / result["metadata_snapshot"]["path"]).members["s1"]
    x, y = (member.resources()[key] for key in ("orig", "alternative"))
    assert x.branch == "unweighted" and y.branch == "weighted"
    assert x.path != y.path and x.sha256 == y.sha256


@pytest.mark.parametrize("change", ["asset", "links"])
def test_relink_rechecks_after_copy_before_publication(
    parcel, project, monkeypatch, change
):
    from wedgetomo import runner

    file, _, links, moved = parcel
    copy = transfer.copy_asset
    target = links if change == "links" else next(moved.iterdir())
    before = target.read_bytes()

    def drift(*args, **kwargs):
        result = copy(*args, **kwargs)
        if target == links or args[2].path == target.name:
            target.write_bytes(before + b" ")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(transfer, "copy_asset", drift)
        with pytest.raises(ValueError, match="asset links changed|relinked asset"):
            transfer.ingest(project, file, assets=moved, relink=links)
    assert not list((project / "objects").iterdir())
    assert not list((project / "runs").glob("*/incoming"))
    target.write_bytes(before)
    assert runner.run(project, 1, retry=True)["state"] == "succeeded"
