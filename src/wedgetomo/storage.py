"""Local coordination, immutable artifact paths and versioned SQLite ownership."""

import contextlib
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any, NamedTuple

from . import authority, schema
from .geometry import require

DB = "project.sqlite3"
MARKER = ".wedge"
ACTIVE = "state IN ('running','cancelling')"
Record = dict[str, Any]


def uid() -> str:
    return uuid.uuid4().hex


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


digest_reader: ContextVar[Callable[[Path], str] | None] = ContextVar(
    "digest_reader", default=None
)


def digest(path: Path) -> str:
    return (digest_reader.get() or file_digest)(path)


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class FileVersion(NamedTuple):
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int


def version(path: Path) -> FileVersion | None:
    """Identity of a readable local file for routine, read-only queries."""
    try:
        s = path.lstat()
    except FileNotFoundError:
        return None
    if not (stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and os.access(path, os.R_OK)):
        return None
    return FileVersion(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def regular(path: Path) -> bool:
    try:
        s = path.lstat()
        return stat.S_ISREG(s.st_mode) and s.st_nlink == 1
    except FileNotFoundError:
        return False


def local(path: Path) -> None:
    """Fail closed on unknown mounts. No shared filesystem qualification."""
    if sys.platform == "darwin":
        source = (
            subprocess.check_output(["/bin/df", "-P", str(path)], text=True)
            .splitlines()[1]
            .split()[0]
        )
        ok = source.startswith("/dev/disk")
    elif sys.platform == "linux":
        source = subprocess.check_output(
            ["/usr/bin/stat", "-f", "-c", "%T", "--", str(path)], text=True
        ).strip()
        ok = source in {"ext2/ext3", "xfs", "btrfs", "tmpfs", "overlayfs", "zfs"}
    else:
        source = sys.platform
        ok = False
    require(ok, f"unsupported storage {source}, use a local disk on macOS or Linux")


def sync_dir(folder: Path) -> None:
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic(path: Path, contents: str) -> None:
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf8"
    ) as f:
        temp = Path(f.name)
        try:
            f.write(contents)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(temp, path)
            sync_dir(path.parent)
        finally:
            temp.unlink(missing_ok=True)


@contextlib.contextmanager
def locked(path: Path, *, create: bool = False, blocking: bool = True) -> Iterator[int]:
    flags = os.O_RDWR | os.O_NOFOLLOW | (os.O_CREAT if create else 0)
    with os.fdopen(os.open(path, flags, 0o600), "r+b") as stream:
        fd = stream.fileno()
        require(regular(path), "unsafe lock file")
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield fd


def one(db: sqlite3.Connection, sql: str, *args: object) -> sqlite3.Row:
    row = db.execute(sql, args).fetchone()
    require(row is not None, f"record not found {args}")
    return row  # type: ignore[no-any-return]


def _connect(path: Path, mode: str = "rw") -> sqlite3.Connection:
    db = sqlite3.connect(
        path.as_uri() + "?mode=" + mode, uri=True, timeout=5, isolation_level=None
    )
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA synchronous=FULL")
    return db


def check_db(db: sqlite3.Connection, identity: str) -> int:
    require(
        db.execute("PRAGMA application_id").fetchone()[0] == schema.APPLICATION,
        "not a Wedge database",
    )
    version = int(db.execute("PRAGMA user_version").fetchone()[0])
    require(1 <= version <= schema.LAST_VERSION, f"unsupported schema {version}")
    require(
        [r[0] for r in db.execute("SELECT id FROM project")] == [identity],
        "project identity mismatch",
    )
    require(
        db.execute("PRAGMA journal_mode").fetchone()[0] == "delete",
        "unsupported database journal",
    )
    return version


def integrity(db: sqlite3.Connection) -> None:
    require(
        db.execute("PRAGMA quick_check").fetchone()[0] == "ok",
        "SQLite integrity failure",
    )
    require(
        db.execute("PRAGMA foreign_key_check").fetchone() is None, "broken foreign keys"
    )


def same_location(a: Path, b: Path) -> bool:
    """Account for case and Unicode aliases on filesystems that support them."""
    if a == b:
        return True
    try:
        return a.samefile(b)
    except (FileNotFoundError, NotADirectoryError):
        return False


def within(path: Path, root: Path) -> bool:
    """Check even a not-yet-created path against an existing physical directory."""
    base = root.resolve(strict=True)
    target = path.resolve()
    return any(same_location(p, base) for p in (target, *target.parents))


@contextlib.contextmanager
def reserve(path: Path) -> Iterator[None]:
    """Reserve a new directory exclusively before testing physical aliases."""
    local(path.parent)
    path.mkdir(mode=0o700)
    try:
        yield
    except BaseException:
        # Never remove any data, including a project whose registration failed.
        with contextlib.suppress(OSError):
            path.rmdir()
        raise


def initialize(path: Path, name: str) -> str:
    with reserve(path):
        return initialize_reserved(path, name)


def initialize_reserved(path: Path, name: str) -> str:
    require(bool(name.strip()) and len(name) <= 100, "invalid project name")
    identity = uid()
    (path / DB).touch(mode=0o600, exist_ok=False)
    with contextlib.closing(_connect(path / DB)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(f"PRAGMA application_id={schema.APPLICATION}")
        schema.migrate(db, 0)
        db.execute("INSERT INTO project(id,name) VALUES(?,?)", (identity, name))
    (path / "objects").mkdir()
    (path / "runs").mkdir()
    atomic(path / MARKER, identity)
    sync_dir(path.parent)
    return identity


@contextlib.contextmanager
def transaction(root: Path, *, reading: bool = False) -> Iterator[sqlite3.Connection]:
    """Short project transaction, also serializes file publication with backup."""
    root = root.resolve(strict=True)
    local(root)
    require(
        regular(root / MARKER) and regular(root / DB),
        "incomplete project, expected .wedge and project.sqlite3 (restore snapshots first)",
    )
    with locked(root / MARKER):
        if not reading:
            authority.check(root)
        identity = (root / MARKER).read_text()
        require(re.fullmatch("[a-f0-9]{32}", identity), "invalid project marker")
        for sub in ("objects", "runs"):
            folder = root / sub
            require(
                folder.is_dir()
                and not folder.is_symlink()
                and folder.stat().st_dev == root.stat().st_dev,
                f"missing or unsafe {sub}",
            )
        for suffix in ("-journal", "-wal", "-shm"):
            path = root / (DB + suffix)
            require(
                not path.is_symlink() and (not path.exists() or regular(path)),
                "unsafe SQLite sidecar",
            )
        with (
            contextlib.closing(_connect(root / DB, "ro" if reading else "rw")) as db,
            db,
        ):
            db.execute("BEGIN" if reading else "BEGIN IMMEDIATE")
            version = check_db(db, identity)
            if reading and version < schema.VERSION:
                # A preview must never change an older project's schema.
                with contextlib.closing(sqlite3.connect(":memory:")) as copy:
                    copy.row_factory = sqlite3.Row
                    db.backup(copy)
                    copy.execute("PRAGMA trusted_schema=OFF")
                    schema.migrate(copy, version)
                    integrity(copy)
                    copy.execute("PRAGMA query_only=ON")
                    yield copy
                return
            if version < schema.VERSION:
                schema.migrate(db, version)
                integrity(db)
                db.commit()
                db.execute("BEGIN IMMEDIATE")
            if (
                schema.has_metadata(db)
                and db.execute("SELECT 1 FROM pending_files LIMIT 1").fetchone()
            ):
                from .metadata import reconcile

                require(
                    not reading,
                    "pending metadata publication, run metadata recover first",
                )
                reconcile(root, db)
                db.commit()
                db.execute("BEGIN IMMEDIATE")
            yield db
            if (
                not reading
                and schema.has_metadata(db)
                and db.execute("SELECT 1 FROM pending_files LIMIT 1").fetchone()
            ):
                from .metadata import reconcile

                # The journaled row becomes durable first. The coordinator lock
                # spans both transactions. A future writer repairs a lost reply.
                db.commit()
                db.execute("BEGIN IMMEDIATE")
                reconcile(root, db)


def artifact_path(root: Path, revision: str, role: str) -> Path:
    require(
        re.fullmatch("[0-9a-f]{32}", revision)
        and re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", role),
        "unsafe artifact identity",
    )
    folder = root / "objects" / revision
    require(
        not folder.is_symlink() and not folder.parent.is_symlink(),
        "unsafe object directory",
    )
    return folder / role


def location(root: Path, row: sqlite3.Row) -> Path:
    path = artifact_path(root, row["revision"], row["role"])
    require(row["path"] == path.relative_to(root).as_posix(), "artifact path mismatch")
    return path


def availability(root: Path, row: sqlite3.Row) -> str:
    path = location(root, row)
    if row["retention"] != "retained":
        return str(row["retention"])
    if not path.exists() and not path.is_symlink():
        return "missing"
    return (
        "available"
        if regular(path)
        and path.stat().st_size == row["size"]
        and digest(path) == row["sha256"]
        else "damaged"
    )


def verified(root: Path, db: sqlite3.Connection, revision: str, role: str) -> Path:
    row = one(db, "SELECT * FROM artifacts WHERE revision=? AND role=?", revision, role)
    state = availability(root, row)
    require(state == "available", f"{role} is {state}")
    return location(root, row)


def publish(
    root: Path, db: sqlite3.Connection, revision: str, files: dict[str, Path]
) -> None:
    """Only new private objects. An interrupted copy is never catalogued."""
    import shutil

    folder = artifact_path(root, revision, "placeholder").parent
    folder.mkdir(mode=0o700)
    for role, source in files.items():
        target = artifact_path(root, revision, role)
        require(regular(source), f"missing or unsafe source {source.name}")
        size, checksum = source.stat().st_size, digest(source)
        with source.open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out)
            out.flush()
            os.fsync(out.fileno())
        db.execute(
            "INSERT INTO artifacts(revision,role,path,sha256,size) VALUES(?,?,?,?,?)",
            (
                revision,
                role,
                target.relative_to(root).as_posix(),
                checksum,
                size,
            ),
        )
    sync_dir(folder)
    sync_dir(folder.parent)
    # A copy can return after silently dropping bytes. Verify the whole
    # group after the last write against the source identities.
    for role in files:
        verified(root, db, revision, role)
