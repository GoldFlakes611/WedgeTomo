import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from wedgetomo import projects, schema, storage


def command(home, *args, ok=True):
    run = subprocess.run(
        ["wedge", "--home", str(home), "project", *map(str, args)],
        text=True,
        capture_output=True,
    )
    assert (run.returncode == 0) == ok, run
    return json.loads(run.stdout if ok else run.stderr)


INSERT = "INSERT INTO jobs(kind,workspace,config) VALUES('test','w','{}')"


def seed(root, source):
    rid = storage.uid()
    with storage.transaction(root) as db:
        db.execute(
            "INSERT INTO revisions(id,kind,metadata) VALUES(?,'seed','{}')", (rid,)
        )
        db.execute(
            "INSERT INTO external_refs VALUES(?,?,?)",
            (rid, str(source), storage.digest(source)),
        )
        storage.publish(root, db, rid, {"image": source})
        db.execute(
            "INSERT INTO jobs(kind,workspace,config,input) VALUES('test','w','{}',?)",
            (rid,),
        )
    return rid


def test_transfer_without_registry(tmp_path):
    a, b = tmp_path / "personal", tmp_path / "fresh"
    source = tmp_path / "external"
    source.write_text("asset")
    ids = []
    for i in ("A", "B"):
        root = tmp_path / f"project {i}"
        copy = tmp_path / f"copy{i}"
        snap = tmp_path / f"snapshot{i}"
        ids.append(command(a, "create", root)["id"])
        rid = seed(root, source)
        command(a, "backup", root, snap)
        command(b, "register", snap, ok=False)
        restored = command(b, "restore", snap, copy)
        assert restored["jobs"][0]["id"] == 1 and restored["jobs"][0]["input"] == rid
        assert (
            restored["id"] == ids[-1]
            and restored["artifacts"][0]["status"] == "available"
        )
        assert command(b, "register", copy) == command(b, "register", copy)
        command(a, "register", copy, ok=False)
    assert ids[0] != ids[1]
    shutil.rmtree(a)
    source.unlink()
    assert [x["id"] for x in command(b, "list")] == ids
    command(b, "detach", ids[0])
    assert command(b, "open", tmp_path / "copyA")["external"][0]["status"] == "missing"
    assert command(b, "list")[0]["id"] == ids[1]


def test_corrupt_assets_and_foreign_keys(tmp_path):
    root = tmp_path / "p"
    projects.create(tmp_path / "home", root, "p")
    with pytest.raises(sqlite3.IntegrityError), storage.transaction(root) as db:
        db.execute(INSERT)
        db.execute(
            "INSERT INTO jobs(kind,workspace,config,input) VALUES('x','y','{}','unknown')"
        )
    assert not projects.inspect(root)["jobs"]
    source = tmp_path / "original"
    source.write_text("real")
    rid = seed(root, source)
    snap = tmp_path / "snapshot"
    projects.backup(root, snap)
    storage.artifact_path(snap, rid, "image").write_text("bad!")
    with pytest.raises(ValueError, match="damaged"):
        projects.restore(snap, tmp_path / "dest")
    assert not (tmp_path / "dest" / storage.MARKER).exists()
    with pytest.raises(ValueError, match="sealed"):
        projects.restore(root, tmp_path / "live")
    (snap / storage.DB).write_text("wrong")
    with pytest.raises(ValueError, match="checksum"):
        projects.restore(snap, tmp_path / "dest2")
    image = storage.artifact_path(root, rid, "image")
    image.unlink()
    image.symlink_to(source)
    assert projects.inspect(root)["artifacts"][0]["status"] == "damaged"
    with pytest.raises(ValueError):
        projects.backup(root, tmp_path / "broken")
    assert not (tmp_path / "broken" / projects.SEAL).exists()
    assert source.read_text() == "real"


def v1(root):
    root.mkdir()
    for sub in ("objects", "runs"):
        (root / sub).mkdir()
    identity = storage.uid()
    (root / storage.MARKER).write_text(identity)
    with sqlite3.connect(root / storage.DB) as db:
        db.execute(f"PRAGMA application_id={schema.APPLICATION}")
        for statement in schema.BASE:
            db.execute(statement)
        db.execute("INSERT INTO project(id,name) VALUES(?,'old')", (identity,))
        db.execute(INSERT)
        db.execute("PRAGMA user_version=1")


def child(root, body):
    return subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import os,sys,sqlite3\nfrom pathlib import Path\nfrom wedgetomo import storage,schema\nroot=Path(sys.argv[1])\n"
            + body,
            str(root),
        ]
    )


def test_interrupted_migration_and_writes(tmp_path):
    root = tmp_path / "old"
    v1(root)
    proc = child(
        root,
        """def stop(db,v):
    db.execute(schema.SCIENCE[0])
    db.execute("PRAGMA user_version=2")
    os._exit(74)
schema.migrate=stop
with storage.transaction(root): pass""",
    )
    assert proc.wait(timeout=10) == 74
    with sqlite3.connect(root / storage.DB) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
        assert not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='series'"
        ).fetchall()
    projects.backup(root, tmp_path / "copy")
    assert (
        projects.restore(tmp_path / "copy", tmp_path / "moved")["schema"]
        == schema.VERSION
    )
    program = f"with storage.transaction(root) as db:\n    db.execute({INSERT!r})"
    assert child(root, program + "\n    os._exit(75)").wait(timeout=10) == 75
    assert len(projects.inspect(root)["jobs"]) == 1
    procs = [
        child(root, program.replace("db.execute", "for i in range(20): db.execute"))
        for _ in range(2)
    ]
    assert [p.wait(timeout=15) for p in procs] == [0, 0]
    assert [r["id"] for r in projects.inspect(root)["jobs"]] == list(range(1, 42))
    with sqlite3.connect(root / storage.DB) as db:
        db.execute("PRAGMA user_version=999")
    with pytest.raises(ValueError, match="unsupported schema"):
        projects.inspect(root)


def test_unsupported_mount(tmp_path, monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *a, **k: (
            "Filesystem\nserver:/data 1 1" if sys.platform == "darwin" else "nfs"
        ),
    )
    with pytest.raises(ValueError, match="unsupported storage"):
        storage.initialize(tmp_path / "p", "x")
    assert not (tmp_path / "p").exists()


def test_relocation_and_identity(tmp_path):
    root = tmp_path / "a"
    h = tmp_path / "home"
    identifier = projects.create(h, root, "first")["id"]
    dest = tmp_path / "moved"
    root.rename(dest)
    assert projects.listing(h)[0]["status"] == "unavailable"
    with pytest.raises(ValueError, match="already registered"):
        projects.register(h, dest)
    projects.detach(h, identifier)
    projects.register(h, dest)
    (dest / storage.MARKER).write_text(storage.uid())
    with pytest.raises(ValueError, match="identity mismatch"):
        projects.inspect(dest)


def test_bad_seals_do_not_create_destinations(tmp_path):
    root, snap = tmp_path / "p", tmp_path / "snap"
    projects.create(tmp_path / "h", root, "p")
    valid = projects.backup(root, snap)
    for changes in (
        {"id": None},
        {"retained": None},
        {"retained": True},
        {"retained": -1},
        {"id": "bad"},
        {"extra": 0},
        {"database_sha256": []},
    ):
        data = {k: v for k, v in (valid | changes).items() if v is not None}
        (snap / projects.SEAL).write_text(json.dumps(data))
        with pytest.raises(ValueError, match="invalid backup seal"):
            projects.restore(snap, tmp_path / "dest")
        assert not (tmp_path / "dest").exists()
    assert (
        "invalid backup seal"
        in command(tmp_path / "h", "restore", snap, tmp_path / "dest", ok=False)[
            "error"
        ]
    )


def test_bad_version_probe(tmp_path, monkeypatch):
    from wedgetomo import diagnostics

    exe = tmp_path / diagnostics.RELION
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("IMOD_DIR", raising=False)
    for version, rc in [("5.1.1", 17), ("5.1.10", 0)]:
        exe.write_text(
            f"#!/bin/sh\necho 'RELION version: {version}'\necho 'Precision: BASE=double'\nexit {rc}\n"
        )
        exe.chmod(0o700)
        assert "error" in diagnostics.doctor()["programs"][diagnostics.RELION]


def test_corrupt_registry_cannot_merge(tmp_path, project):
    identity = projects.inspect(project)["id"]
    other = storage.uid()
    root = tmp_path / "elsewhere"
    root.mkdir()
    stale = root / "registry.json"
    for text in [
        f'{{"{identity}":"/one","{identity}":"/two"}}',
        f'{{"{identity}":"/one","{other}":"/one"}}',
        f'{{"{other}":"relative"}}',
        '{"not-an-id":"/one"}',
    ]:
        stale.write_text(text)
        with pytest.raises(ValueError, match="registry"):
            projects.register(root, project)
        assert stale.read_text() == text
    with pytest.raises(ValueError, match="outside"):
        projects.register(project / "home", project)
    assert not (project / "home").exists()


@pytest.mark.parametrize("phase", ["backup", "restore"])
def test_whole_group_before_seal(tmp_path, project, prepared, monkeypatch, phase):
    snap = tmp_path / "snap"
    if phase == "restore":
        projects.backup(project, snap)
    original = projects._copy
    paths = []

    def damage(source, dest, expected):
        original(source, dest, expected)
        if dest.name != storage.DB:
            paths.append(dest)
            if len(paths) == 2:
                paths[0].write_bytes(b"damaged after copy")

    monkeypatch.setattr(projects, "_copy", damage)
    target = tmp_path / "target"
    with pytest.raises(ValueError, match="changed before completion"):
        if phase == "backup":
            projects.backup(project, target)
        else:
            projects.restore(snap, target)
    assert not (target / storage.MARKER).exists()
    assert not (target / projects.SEAL).exists()
    assert all(
        a["status"] == "available" for a in projects.inspect(project)["artifacts"]
    )


def test_low_level_short_copy(tmp_path, project, monkeypatch):
    source = tmp_path / "original"
    source.write_bytes(b"complete evidence")
    monkeypatch.setattr(shutil, "copyfileobj", lambda inp, out: out.write(inp.read(1)))
    with pytest.raises(ValueError, match="damaged"):
        seed(project, source)
    assert not projects.inspect(project)["artifacts"]


@pytest.mark.parametrize("action", ["backup", "restore"])
def test_database_damaged_while_copying(
    project, prepared, tmp_path, monkeypatch, action
):
    backup = tmp_path / "good"
    projects.backup(project, backup)
    real = projects._copy
    dest = tmp_path / "damaged"

    def bit_change(source, target, expected):
        real(source, target, expected)
        if target.name == "raw.mrc":
            database = target.parents[2] / storage.DB
            before = database.read_bytes()
            assert b"Synthetic test" in before
            database.write_bytes(
                before.replace(b"Synthetic test", b"Synthetic tesu", 1)
            )

    monkeypatch.setattr(projects, "_copy", bit_change)
    with pytest.raises(ValueError, match="database changed"):
        if action == "backup":
            projects.backup(project, dest)
        else:
            projects.restore(backup, dest)
    assert not (dest / projects.SEAL).exists()
    assert not (dest / storage.MARKER).exists()
    assert projects.inspect(project)["name"] == "Synthetic test"


def test_imod_contradictory_version(tmp_path, monkeypatch):
    from wedgetomo import diagnostics

    monkeypatch.setenv("IMOD_DIR", str(tmp_path))
    (tmp_path / "VERSION").write_text("5.1.12")
    (tmp_path / "bin").mkdir()
    for name in diagnostics.IMOD:
        exe = tmp_path / "bin" / name
        for version in ("5.2.0", "5.1.12 build\\n" + name + " Version 5.1.10"):
            exe.write_text(
                f"#!/bin/sh\nprintf '{name} Version {version} build\\nUsage: {name} options\\n'\n"
            )
            exe.chmod(0o700)
            with pytest.raises(ValueError, match="version"):
                diagnostics.executable(name)


def test_first_backup_read_matches_locked_source(project, tmp_path, monkeypatch):
    dest = tmp_path / "snap"
    original = '{"threshold":51}'
    with storage.transaction(project) as db:
        db.execute(
            "INSERT INTO jobs(kind,workspace,config) VALUES ('test','w',?)", (original,)
        )

    class DamagedCopy(sqlite3.Connection):
        def backup(self, target, *args, **kwargs):
            super().backup(target, *args, **kwargs)
            # The destination stays private until all checks succeed.
            path = Path(target.execute("PRAGMA database_list").fetchone()[2])
            raw = path.read_bytes()
            assert raw.count(original.encode()) == 1
            path.write_bytes(raw.replace(original.encode(), b'{"threshold":50}'))

    connect = sqlite3.connect

    def injected(*args, **kwargs):
        return connect(*args, **kwargs, factory=DamagedCopy)

    monkeypatch.setattr(sqlite3, "connect", injected)
    with pytest.raises(ValueError, match="differs from locked source"):
        projects.backup(project, dest)
    assert not (dest / projects.SEAL).exists()
    with storage.transaction(project) as db:
        assert storage.one(db, "SELECT config FROM jobs")[0] == original


@pytest.mark.parametrize("newline", ["", "\n"])
def test_conflicting_diagnostic_streams(tmp_path, monkeypatch, newline):
    from wedgetomo import diagnostics

    binaries = tmp_path / "bin"
    binaries.mkdir()
    monkeypatch.setenv("IMOD_DIR", str(tmp_path))
    monkeypatch.setenv("PATH", str(binaries))
    (tmp_path / "VERSION").write_text("5.1.12")
    for name in (*diagnostics.IMOD, diagnostics.RELION):
        if name == diagnostics.RELION:
            report = "RELION version: 5.1.1\nPrecision: BASE=double"
            conflict = "RELION version: 5.1.0"
        else:
            report = f"{name} Version 5.1.12 stable\nUsage: {name} options"
            conflict = f"{name} Version 5.1.10 dev"
        exe = binaries / name
        exe.write_text(f"#!/bin/sh\nprintf '%s' '{report}{newline}'\n")
        exe.chmod(0o700)
        assert diagnostics.executable(name)["version"]
        with exe.open("a") as script:
            script.write(f"printf '%s' '{conflict}' >&2\n")
        with pytest.raises(ValueError, match="version"):
            diagnostics.executable(name)


@pytest.mark.parametrize("names", [("MyProject", "MYPROJECT"), ("café", "cafe\u0301")])
def test_physical_project_boundaries(tmp_path, names):
    home = tmp_path / "registry"
    root, alias = (tmp_path / part for part in names)
    # Use a directory symlink if this filesystem distinguishes both spellings.
    root.mkdir()
    distinct = not alias.exists()
    root.rmdir()
    if distinct:
        alias.symlink_to(root, target_is_directory=True)

    with pytest.raises(ValueError, match="outside project"):
        projects.create(alias / "home", root, "first")
    assert not root.exists()
    info = projects.create(home, root, "first")
    assert root.samefile(alias)
    assert projects.register(home, alias)["id"] == info["id"]
    assert len(projects.listing(home)) == 1
    with pytest.raises(ValueError, match="outside project"):
        projects.register(alias / "objects" / "registry", root)
    with pytest.raises(ValueError, match="separate"):
        projects.backup(root, alias / "nested")
    assert not (root / "nested").exists()

    snap = tmp_path / "copy"
    alt = tmp_path / "COPY"
    projects.backup(root, snap)
    if not alt.exists():
        alt.symlink_to(snap, target_is_directory=True)
    with pytest.raises(ValueError, match="separate"):
        projects.restore(snap, alt / "live")
    assert not (snap / "live").exists()
    root.rename(tmp_path / "moved")
    projects.create(tmp_path / "other", root, "second")
    with pytest.raises(ValueError, match="another registration"):
        projects.register(home, alias)
    assert projects.listing(home)[0]["status"] == "unavailable"
    projects.detach(home, info["id"])
    assert projects.register(home, tmp_path / "moved")["id"] == info["id"]
