"""Project-local measured catalog, separate branches and additive migration."""

import json
import os
import runpy
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from wedgetomo import (
    catalog,
    jobs,
    projects,
    retention,
    runner,
    schema,
    series,
    storage,
)
from wedgetomo.recipes import Recipe


@pytest.fixture
def inputs(tmp_path):
    out = tmp_path / "inputs"
    builder = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/miniature.py")
    )
    builder["generate"](out)
    return out


def request(path, kind="tilt-series", pins=None, **kw):
    source = path / "series.json" if path.is_dir() else path
    if path.is_dir():
        kw["assets"] = str(path)
    return Recipe(
        kind="import",
        pins=pins or {},
        parameters=dict(
            source=str(source), sha256=storage.digest(source), type=kind, **kw
        ),
    )


def publish(root, c):
    j = jobs.create(root, c)["job"]
    result = runner.run(root, j)
    assert result["state"] == "succeeded", result
    return result["revision"]


def snapshots(project):
    with storage.transaction(project) as db:
        return {
            name: [
                tuple(r) for r in db.execute(f'SELECT * FROM "{name}" ORDER BY rowid')
            ]
            for (name,) in db.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }


def test_versioned_dataset_and_revision_override(project, inputs, tmp_path):
    a = publish(project, request(inputs / "A", track_source=True))
    b = publish(project, request(inputs / "B"))
    orig = (inputs / "A/series.json").read_bytes()
    saved = series.describe(project, a)
    assert saved["kind"] == "tilt-series" and saved["metadata"]["ordered_ids"] == [
        "v4",
        "v2",
        "v1",
        "v3",
    ]
    assert saved["record_sha256"] == storage.digest(inputs / "A/series.json")
    assert storage.artifact_path(project, a, "record.json").read_bytes() == orig

    def select(id):
        return publish(
            project,
            Recipe(
                kind="exclude",
                pins={"series": a},
                parameters={"ids": [id], "reason": "contamination"},
            ),
        )

    x = select("v2")
    y = select("v4")
    assert series.describe(project, x)["metadata"]["ordered_ids"] == ["v4", "v1", "v3"]
    assert series.describe(project, y)["metadata"]["ordered_ids"] == ["v2", "v1", "v3"]
    one = publish(
        project,
        Recipe(
            kind="collect",
            pins={"member.0001": b, "member.0000": x},
            parameters={"name": "grid 1"},
        ),
    )
    data = json.loads(orig)
    data["views"][2]["exclusion"] = "manual"
    (inputs / "A/series.json").write_text(json.dumps(data))
    a2 = publish(
        project, request(inputs / "A", pins={"previous": a}, reason="manual review")
    )
    two = publish(
        project,
        Recipe(
            kind="collect",
            pins={"member.0000": a2, "member.0001": b, "previous": one},
            parameters={"name": "grid 1"},
        ),
    )
    assert series.describe(project, a) == saved
    assert series.describe(project, a2)["metadata"]["revision_of"]["revision"] == a
    assert series.describe(project, x)["metadata"]["override"] == dict(
        source=a,
        prior=["v4", "v2", "v1", "v3"],
        reason="contamination",
        excluded=["v2"],
    )
    with pytest.raises(ValueError, match="digest"):
        runner.run(project, 1)
    with pytest.raises(ValueError, match="ambiguous repeated series"):
        jobs.create(
            project,
            Recipe(
                kind="collect",
                pins={"member.0000": a, "member.0001": a2},
                parameters={"name": "grid 1"},
            ),
        )
    with pytest.raises(ValueError, match="cannot consume"):
        jobs.create(project, jobs.Config(kind="align", input=a))
    assert len(jobs.status(project)) == 7
    before = snapshots(project)
    projects.backup(project, tmp_path / "snapshot")
    shutil.rmtree(inputs)
    moved = tmp_path / "relocated"
    restored = projects.restore(tmp_path / "snapshot", moved)
    assert {e["status"] for e in restored["external"]} == {"missing"}
    assert snapshots(moved) == before
    assert series.describe(moved, a) == saved
    collection = series.describe(moved, two)
    assert collection["pins"] == {"member.0000": a2, "member.0001": b, "previous": one}
    assert [m["revision"] for m in collection["metadata"]["members"]] == [a2, b]
    assert [
        m["revision"] for m in series.describe(moved, one)["metadata"]["members"]
    ] == [x, b]
    assert runner.run(moved, 7)["state"] == "succeeded"
    assert jobs.status(moved, 7)["attempts"][0]["revision"] == two
    assert snapshots(project) == before


def test_three_pins_branches_and_cleanup(project, inputs, tmp_path):
    aligned = publish(project, request(inputs / "aligned", "alignment"))
    v0, v1 = [
        publish(
            project,
            Recipe(
                kind="extract-volume",
                pins={"alignment": aligned},
                parameters={"index": i},
            ),
        )
        for i in (0, 1)
    ]
    ref = publish(project, request(inputs / "reference.mrc", "reference"))
    mask = publish(project, request(inputs / "mask.mrc", "mask", {"reference": ref}))
    pins = {"reference": ref, "mask": mask, "volume": v0}
    consumer = publish(project, Recipe(kind="link", pins=pins))
    hist = series.describe(project, consumer)
    assert hist["pins"] == pins
    with storage.transaction(project) as db:
        assert catalog.roles(db, 6) == catalog.roles(db, hist["attempt"]) == pins
        assert {
            r[0]
            for r in db.execute(
                "SELECT revision FROM dependencies WHERE child=?", (consumer,)
            )
        } == set(pins.values())
    assert retention.clear(project, v0)["consumers"] == [6]
    with pytest.raises(ValueError, match="pinned"):
        retention.clear(project, v0, apply=True)
    with pytest.raises(ValueError, match="original"):
        retention.clear(project, ref, apply=True)
    archive = tmp_path / "arc.mrc"
    retention.clear(project, v1, apply=True, archive=archive)
    assert (
        series.describe(project, v1)["metadata"]["source_role"] == "tomogram-0001.mrc"
    )
    archive.unlink()
    assert projects.inspect(project)["external"][0]["status"] == "missing"
    assert series.describe(project, consumer) == hist
    assert runner.run(project, 6)["state"] == "succeeded"
    assert [r["revision"] for r in jobs.status(project, 6)["attempts"]][0] == consumer
    wrong = publish(project, request(inputs / "reference.mrc", "reference"))
    before = snapshots(project)
    for replacements in (
        {"volume": mask, "mask": v0},
        {"reference": mask, "mask": ref},
        {"reference": wrong},
        {"reference": v0, "volume": ref},
        {"volume": v1},
    ):
        with pytest.raises(ValueError):
            jobs.create(project, Recipe(kind="link", pins=pins | replacements))
    assert snapshots(project) == before
    assert (
        storage.digest(inputs / "aligned/branch1.mrc")
        == series.describe(project, v1)["digests"]["volume.mrc"]
    )


def test_reject_tampering_and_atomic_retry(project, inputs, monkeypatch):
    a = publish(project, request(inputs / "A"))
    orig = series.describe(project, a)
    recipe = Recipe(
        kind="exclude", pins={"series": a}, parameters={"ids": ["v1"], "reason": "test"}
    )
    j = jobs.create(project, recipe)["job"]
    recipe.parameters["ids"].append("v4")
    with monkeypatch.context() as m:
        real = runner.publish

        def fault(root, db, rev, files):
            real(root, db, rev, files)
            storage.artifact_path(project, rev, "record.json").write_bytes(b"{}")

        m.setattr(runner, "publish", fault)
        assert runner.run(project, j)["state"] == "failed"
    assert len(series.revisions(project)) == 1
    assert series.describe(project, a) == orig
    result = runner.run(project, j, retry=True)
    assert result["number"] == 2 and result["state"] == "succeeded"
    with storage.transaction(project) as db:
        assert catalog.roles(db, result["attempt"]) == {"series": a}
    assert series.describe(project, result["revision"])["metadata"]["ordered_ids"] == [
        "v4",
        "v2",
        "v3",
    ]
    for sql in (
        "UPDATE job_roles SET revision='x'",
        "DELETE FROM attempt_roles",
        "UPDATE catalog SET profile='x'",
        "UPDATE attempts SET state='failed'",
        "UPDATE jobs SET config='{}'",
    ):
        with pytest.raises(sqlite3.IntegrityError), storage.transaction(project) as db:
            db.execute(sql)
    p = storage.artifact_path(project, a, "record.json")
    p.write_text(p.read_text() + " ")
    assert (
        next(
            item
            for item in series.describe(project, a)["artifacts"]
            if item["role"] == "record.json"
        )["status"]
        == "damaged"
    )
    with pytest.raises(ValueError, match="damaged"):
        runner.run(project, j)
    assert len(jobs.status(project, j)["attempts"]) == 2


def test_rollback_v2_migration(tmp_path):
    root = tmp_path / "v2"
    root.mkdir()
    for d in ("runs", "objects"):
        (root / d).mkdir()
    key = storage.uid()
    (root / ".wedge").write_text(key)
    with sqlite3.connect(root / storage.DB) as db:
        db.execute(f"PRAGMA application_id={schema.APPLICATION}")
        for step in (schema.BASE, schema.SCIENCE):
            for statement in step:
                db.execute(statement)
        db.execute("PRAGMA user_version=2")
        db.execute("INSERT INTO project(id,name) VALUES(?,?)", (key, "old"))
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os,sys
from pathlib import Path
from wedgetomo import schema,storage
def stop(db,version):
    assert version==2
    for sql in schema.RELATIONSHIPS:
        db.execute(sql)
    db.execute("PRAGMA user_version=3")
    os._exit(77)
schema.migrate=stop
with storage.transaction(Path(sys.argv[1])): pass
""",
            str(root),
        ],
        timeout=20,
    )
    assert process.returncode == 77
    with sqlite3.connect(root / storage.DB) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (2,)
        assert not db.execute(
            "SELECT name FROM sqlite_master WHERE name='catalog'"
        ).fetchall()
    assert projects.inspect(root)["schema"] == 3


def test_abandon_publication_and_reconcile(project, inputs):
    a = publish(project, request(inputs / "A"))
    j = jobs.create(
        project,
        Recipe(
            kind="exclude",
            pins={"series": a},
            parameters={"ids": ["v2"], "reason": "ice"},
        ),
    )["job"]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path
from wedgetomo import runner
import sys,os
actual=runner.publish
def stop(*args):
    actual(*args)
    os._exit(78)
runner.publish=stop
runner.run(Path(sys.argv[1]),2)
""",
            str(project),
        ],
        timeout=30,
    )
    assert proc.returncode == 78
    assert len(series.revisions(project)) == 1
    with pytest.raises(ValueError, match="active"):
        runner.run(project, j)
    assert runner.reconcile(project, j)["state"] == "interrupted"
    assert runner.run(project, j, retry=True)["state"] == "succeeded"
    assert len(series.revisions(project)) == 2


def test_writer_race(project, inputs):
    c = request(inputs / "A")
    env = {**os.environ, "RECIPE": c.model_dump_json()}
    cmd = [
        sys.executable,
        "-c",
        """
from wedgetomo import jobs,runner
from pathlib import Path
import os,sys
root=Path(sys.argv[1])
job=jobs.create(root,jobs.Recipe.model_validate_json(os.environ["RECIPE"]))["job"]
assert runner.run(root,job)["state"]=="succeeded"
""",
        str(project),
    ]
    workers = [subprocess.Popen(cmd, env=env) for _ in range(2)]
    assert [w.wait(timeout=30) for w in workers] == [0, 0]
    rows = jobs.status(project)
    assert [j["id"] for j in rows] == [1, 2]
    assert len({r["revision"] for r in rows}) == 2


@pytest.mark.parametrize("role", ["record.json", "stack.mrc", "asset-0000"])
def test_post_copy_loss_never_seals_import(project, inputs, monkeypatch, role):
    job = jobs.create(project, request(inputs / "A"))["job"]
    copy = runner.publish

    def damaged(root, db, revision, files):
        copy(root, db, revision, files)
        storage.artifact_path(root, revision, role).unlink()

    with monkeypatch.context() as m:
        m.setattr(runner, "publish", damaged)
        result = runner.run(project, job)
    assert result["state"] == "failed"
    assert not series.revisions(project)
    assert runner.run(project, job, retry=True)["state"] == "succeeded"


def test_read_history_with_retired_adapter(project, inputs, monkeypatch):
    from wedgetomo import recipes

    rev = publish(project, request(inputs / "A"))
    original = series.describe(project, rev)
    with monkeypatch.context() as m:
        m.setattr(catalog, "PROFILE", "future catalog")
        assert series.describe(project, rev) == original
        with pytest.raises(ValueError, match="read-only"):
            jobs.create(
                project,
                Recipe(
                    kind="collect",
                    pins={"member.0000": rev},
                    parameters={"name": "series"},
                ),
            )
    with monkeypatch.context() as m:
        m.delitem(recipes.SETTINGS, "import")
        assert series.describe(project, rev) == original


def test_missing_catalog_entry_never_falls_back_to_unverified_history(
    project, inputs, tmp_path
):
    a = publish(project, request(inputs / "A"))
    rev = publish(
        project,
        Recipe(kind="collect", pins={"member.0000": a}, parameters={"name": "survey"}),
    )
    projects.backup(project, tmp_path / "good")
    disposable = tmp_path / "damaged"
    projects.restore(tmp_path / "good", disposable)
    with storage.transaction(disposable) as db:
        db.execute("DROP TRIGGER immutable_catalog_DELETE")
        db.execute("DELETE FROM catalog WHERE revision=?", (rev,))
    with pytest.raises(ValueError, match="catalog"):
        series.describe(disposable, rev)
    with pytest.raises(ValueError, match="catalog"):
        projects.backup(disposable, tmp_path / "broken")
    assert not (tmp_path / "broken/snapshot.json").exists()
    assert series.describe(project, rev)["pins"] == {"member.0000": a}
