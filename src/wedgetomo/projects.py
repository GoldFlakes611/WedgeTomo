"""Registry-free project access and sealed, offline transfers."""

import contextlib
import json
import re
import sqlite3
from collections.abc import Iterator
from itertools import zip_longest
from pathlib import Path

from . import capacity, folders, metadata, project_copy, schema, snapshot, sta_io
from .authority import ManagedProject
from .catalog import check_history
from .geometry import require
from .storage import (
    ACTIVE,
    DB,
    MARKER,
    Record,
    _connect,
    atomic,
    availability,
    check_db,
    digest,
    encode,
    initialize_reserved,
    integrity,
    local,
    location,
    locked,
    one,
    regular,
    reserve,
    same_location,
    sync_dir,
    transaction,
    within,
)

SEAL = project_copy.SEAL


@contextlib.contextmanager
def _inspection(root: Path) -> Iterator[sqlite3.Connection]:
    """Keep standalone upgrades, but never compete with the enrolled writer."""
    with contextlib.ExitStack() as stack:
        try:
            db = stack.enter_context(transaction(root))
        except ManagedProject:
            db = stack.enter_context(transaction(root, reading=True))
        yield db


def inspect(root: Path) -> Record:
    root = root.resolve()
    with sta_io.transfer(), _inspection(root) as db:
        integrity(db)
        check_history(db)
        metadata.check(db)
        schema.check_queue(db)
        items = [
            {**dict(r), "status": availability(root, r)}
            for r in db.execute("SELECT * FROM artifacts ORDER BY revision,role")
        ]
        external = []
        for row in db.execute("SELECT * FROM external_refs ORDER BY revision,path"):
            p = Path(row["path"])
            try:
                state = (
                    "missing"
                    if not p.exists()
                    else "available"
                    if regular(p) and digest(p) == row["sha256"]
                    else "damaged"
                )
            except OSError:
                state = "unavailable"
            external.append({**dict(row), "status": state})
        return {
            **dict(one(db, "SELECT * FROM project")),
            "path": str(root),
            "schema": db.execute("PRAGMA user_version").fetchone()[0],
            "jobs": [
                dict(r)
                for r in db.execute(
                    "SELECT id,kind,workspace,input,hidden FROM jobs ORDER BY id"
                )
            ],
            "artifacts": items,
            "external": external,
            **(
                {"snapshots": metadata.listing(root, db)}
                if schema.has_metadata(db)
                else {}
            ),
        }


def _entries(pairs: list[tuple[str, object]]) -> dict[str, str]:
    rows: dict[str, str] = {}
    for key, value in pairs:
        if (
            key in rows
            or not re.fullmatch("[0-9a-f]{32}", key)
            or not isinstance(value, str)
            or "\0" in value
            or not Path(value).is_absolute()
            or value in rows.values()
        ):
            raise ValueError(
                "invalid registry entry, rebuild with project register in a new home"
            )
        rows[key] = value
    return rows


@contextlib.contextmanager
def registry(home: Path) -> Iterator[dict[str, str]]:
    home = home.resolve()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    local(home)
    file = home / "registry.json"
    with locked(home / "registry.lock", create=True):
        require(
            not file.is_symlink() and (not file.exists() or regular(file)),
            "unsafe registry",
        )
        entries = (
            json.loads(file.read_text(), object_pairs_hook=_entries)
            if file.exists()
            else {}
        )
        require(
            isinstance(entries, dict)
            and all(isinstance(p, str) for p in entries.values()),
            "invalid registry",
        )
        before = entries.copy()
        yield entries
        if before != entries:
            atomic(file, encode(entries))


def register(home: Path, root: Path) -> Record:
    require(not within(home, root), "registry must be outside project")
    info = inspect(root)
    identity = info["id"]
    with registry(home) as entries:
        require(
            identity not in entries or same_location(Path(entries[identity]), root),
            f"identity {identity} already registered elsewhere, detach before relocating",
        )
        require(
            all(
                key == identity or not same_location(Path(p), root)
                for key, p in entries.items()
            ),
            "path belongs to another registration",
        )
        entries.setdefault(identity, info["path"])
    return info


def create(home: Path, root: Path, name: str) -> Record:
    root = root.resolve()
    with reserve(root):
        require(not within(home, root), "registry must be outside project")
        with registry(home) as entries:
            require(
                not any(same_location(Path(p), root) for p in entries.values()),
                "path already registered",
            )
            identity = initialize_reserved(root, name)
            entries[identity] = str(root)
    return inspect(root)


def detach(home: Path, identity: str) -> Record:
    with registry(home) as entries:
        require(identity in entries, "unknown registration")
        return {"id": identity, "detached": entries.pop(identity)}


def listing(home: Path) -> list[Record]:
    with registry(home) as entries:
        snapshot = entries.copy()
    result = []
    for identity, path in snapshot.items():
        try:
            with _inspection(Path(path)) as db:
                project = one(db, "SELECT * FROM project")
                require(project["id"] == identity, "path contains different project")
                result.append({**dict(project), "path": path, "status": "available"})
        except (ValueError, OSError, sqlite3.Error) as e:
            result.append(
                {"id": identity, "path": path, "status": "unavailable", "error": str(e)}
            )
    return result


def _copy(source: Path, target: Path, expected: str) -> None:
    require(regular(source), "missing or unsafe retained file")
    capacity.copy_file(source, target, capacity.reserve_bytes())
    require(digest(target) == expected, f"copy failed checksum {source.name}")
    sync_dir(target.parent)


def _assets(db: sqlite3.Connection, source: Path, dest: Path) -> int:
    count = 0
    for row in db.execute("SELECT * FROM artifacts WHERE retention='retained'"):
        state = availability(source, row)
        require(state == "available", f"cannot transfer {row['path']}, {state}")
        target = location(dest, row)
        target.parent.mkdir(mode=0o700, exist_ok=True)
        _copy(location(source, row), target, row["sha256"])
        count += 1
    sync_dir(dest / "objects")
    for item in db.execute("SELECT * FROM artifacts WHERE retention='retained'"):
        require(
            availability(dest, item) == "available",
            f"retained copy changed before completion: {item['role']}",
        )
    if schema.has_metadata(db):
        metadata.check(db)
        for row in db.execute("SELECT * FROM publications"):
            original = metadata.location(source, db, row)
            target = metadata.location(dest, db, row)
            metadata.directories(dest, target)
            _copy(original, target, row["sha256"])
            require(
                snapshot.read(target, expected=row["sha256"]).equivalent(
                    metadata.load(db, row["revision"])
                ),
                "backup publication differs from authoritative values",
            )
    return count


def _compare_database(source: sqlite3.Connection, copy: sqlite3.Connection) -> None:
    """Compare logical contents. SQLite may change the backup header counters."""

    def compare(sql: str) -> None:
        for a, b in zip_longest(source.execute(sql), copy.execute(sql)):
            require(
                a is not None
                and b is not None
                and a == b
                and all(type(x) is type(y) for x, y in zip(a, b, strict=True)),
                "database copy differs from locked source",
            )

    compare("PRAGMA application_id")
    compare("PRAGMA user_version")
    compare("SELECT rowid,* FROM sqlite_master ORDER BY rowid")
    # Every table in this schema has rowids, including sqlite_sequence.
    for (name,) in source.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        quoted = name.replace('"', '""')
        compare(f'SELECT rowid,* FROM "{quoted}" ORDER BY rowid')
    require(
        copy.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
        "SQLite backup integrity failure",
    )


def backup(root: Path, dest: Path, *, preview: bool = False) -> Record:
    """Hold the file coordinator and a reserved SQLite lock across the snapshot."""
    root = root.resolve()
    with transaction(root, reading=preview) as db:
        require(
            not db.execute(f"SELECT 1 FROM attempts WHERE {ACTIVE}").fetchone(),
            "active or uncertain attempts, reconcile first",
        )
        schema.require_empty_queue(db)
        identity = one(db, "SELECT id FROM project")[0]
        copy = project_copy.plan(db, root, dest, identity, "backup")
        if preview:
            return copy.preview()
        integrity(db)
        check_history(db)
        metadata.check(db)
        schema.check_queue(db)
        with sta_io.transfer(), copy.stage() as stage:
            return _backup(root, db, stage, identity, copy.space.reserve_bytes)


def _backup(
    root: Path, db: sqlite3.Connection, dest: Path, identity: str, reserve: int
) -> Record:
    # A separate connection avoids backing up on a writing connection.
    with (
        contextlib.closing(_connect(root / DB, "ro")) as src,
        contextlib.closing(_connect((dest / DB).resolve(), "rwc")) as dst,
    ):
        page_size = int(src.execute("PRAGMA page_size").fetchone()[0])

        def monitor(status: int, remaining: int, total: int) -> None:
            capacity.check_space(dest, reserve + page_size * remaining)

        src.backup(
            dst, pages=max(1, capacity.CHECK_BYTES // page_size), progress=monitor
        )
    # Read from disk using a fresh connection, outside the writer's cache.
    saved_database = digest(dest / DB)
    with contextlib.closing(_connect((dest / DB).resolve(), "ro")) as copy:
        check_db(copy, identity)
        integrity(copy)
        _compare_database(db, copy)
        count = _assets(copy, root, dest)
    require(
        regular(dest / DB) and digest(dest / DB) == saved_database,
        "database changed before sealing backup",
    )
    seal = {
        "format": "wedgetomo-backup-1",
        "id": identity,
        "database_sha256": saved_database,
        "retained": count,
    }
    project_copy.mark(dest / SEAL, encode(seal))
    return seal


def _seal_fields(items: list[tuple[str, object]]) -> Record:
    require(len(dict(items)) == len(items), "duplicate backup seal field")
    return dict(items)


def restore(source: Path, dest: Path, *, preview: bool = False) -> Record:
    require(
        regular(source / SEAL)
        and regular(source / DB)
        and not (source / MARKER).exists(),
        "expected sealed backup, not a live database",
    )
    seal = json.loads((source / SEAL).read_text(), object_pairs_hook=_seal_fields)
    require(
        isinstance(seal, dict)
        and set(seal) == {"format", "id", "database_sha256", "retained"}
        and isinstance(seal["id"], str)
        and re.fullmatch("[a-f0-9]{32}", seal["id"])
        and type(seal["retained"]) is int
        and seal["retained"] >= 0
        and isinstance(seal["database_sha256"], str)
        and re.fullmatch("[a-f0-9]{64}", seal["database_sha256"])
        and seal.get("format") == "wedgetomo-backup-1"
        and digest(source / DB) == seal.get("database_sha256"),
        "invalid backup seal or database checksum",
    )
    with contextlib.closing(_connect((source / DB).resolve(), "ro")) as db:
        check_db(db, seal["id"])
        copy = project_copy.plan(db, source, dest, seal["id"], "restore")
        if preview:
            return copy.preview()
    with sta_io.transfer(), copy.stage() as stage:
        _restore(source, stage, seal)
        project_copy.mark(stage / MARKER, seal["id"])
        folders.rebuild(stage, reserve_bytes=copy.space.reserve_bytes)
        result = inspect(stage)
    return {**result, "path": str(copy.destination)}


def _restore(source: Path, dest: Path, seal: Record) -> None:
    _copy(source / DB, dest / DB, seal["database_sha256"])
    with contextlib.closing(_connect((dest / DB).resolve(), "ro")) as db:
        check_db(db, seal["id"])
        schema.check_queue(db)
        schema.require_empty_queue(db)
        integrity(db)
        check_history(db)
        require(
            not db.execute(f"SELECT 1 FROM attempts WHERE {ACTIVE}").fetchone(),
            "backup includes active attempts",
        )
        require(
            _assets(db, source, dest) == seal["retained"],
            "snapshot membership mismatch",
        )
    require(
        regular(dest / DB) and digest(dest / DB) == seal["database_sha256"],
        "database changed during restore",
    )
