"""Canonical project records and crash-recoverable job snapshot publication."""

import os
import re
import sqlite3
import stat
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from . import folders, schema, snapshot
from .fields import Block
from .geometry import require
from .science import Member, Source
from .snapshot import Header, Snapshot, canonical, fingerprint, parse
from .storage import (
    ACTIVE,
    FileVersion,
    Record,
    digest,
    integrity,
    one,
    sync_dir,
    transaction,
    uid,
    version,
)


def _views(revision: str, member: Member) -> list[tuple[object, ...]]:
    return [
        (
            revision,
            member.series,
            v.id,
            v.section,
            v.acquisition,
            v.tilt_order,
            v.effective_deg,
            v.exclusion,
        )
        for v in member.views
    ]


def _identity(db: sqlite3.Connection, revision: str) -> Source:
    row = one(
        db,
        """SELECT p.id,a.job,r.attempt FROM revisions r JOIN attempts a ON r.attempt=a.id
                CROSS JOIN project p WHERE r.id=? AND a.state='succeeded' AND r.kind!='probe'""",
        revision,
    )
    return Source(
        project=row["id"], job=row["job"], revision=revision, attempt=row["attempt"]
    )


def _documents(
    db: sqlite3.Connection, revision: str, series: str | frozenset[str] | None
) -> tuple[Header, dict[str, Member]]:
    """Read and cross-check the indexed documents without loading arrays."""
    require(schema.has_metadata(db), "project has no canonical metadata yet")
    row = one(db, "SELECT * FROM science_jobs WHERE revision=?", revision)
    doc = row["header"]
    require(fingerprint(doc) == row["sha256"], "canonical header checksum mismatch")
    header = parse(Header, doc)
    source = header.provenance.source
    require(
        source == _identity(db, revision)
        and (source.job, source.attempt, header.provenance.execution.operation)
        == (row["job"], row["attempt"], row["operation"]),
        "canonical publication identity mismatch",
    )
    from .canonical import check_links

    check_links(db, header.provenance)
    members = {}
    sql = "SELECT * FROM science_members WHERE revision=?"
    rows: Iterable[sqlite3.Row]
    if series is None:
        rows = db.execute(sql, (revision,))
    else:
        # Keep the indexed lookup even for large selections. A fixed count
        # of SQL parameters works with SQLite builds with small bind limits.
        names = (series,) if isinstance(series, str) else sorted(series)
        rows = (
            row
            for key_name in names
            for row in db.execute(sql + " AND series=?", (revision, key_name))
        )
    for item in rows:
        member = parse(Member, item["document"])
        name = item["series"]
        require(
            name == member.series and item["stage"] == member.stage,
            "inconsistent series index",
        )
        views = db.execute(
            """SELECT * FROM science_views WHERE revision=? AND series=? ORDER BY section""",
            (revision, name),
        )
        require(
            [tuple(v) for v in views] == _views(revision, member),
            "inconsistent view index",
        )
        refs = db.execute(
            "SELECT block FROM science_uses WHERE revision=? AND series=? ORDER BY block",
            (revision, name),
        )
        require(
            tuple(r[0] for r in refs) == member.block_ids(), "inconsistent array index"
        )
        members[name] = member
    return header, members


def _array(db: sqlite3.Connection, key: str) -> Block:
    stored = one(db, "SELECT spec,data FROM science_blocks WHERE id=?", key)
    return snapshot.read_block(key, stored["spec"], stored["data"])


def select(
    db: sqlite3.Connection, revision: str, series: str, *, model_id: str | None = None
) -> snapshot.Selected:
    header, members = _documents(db, revision, series)
    require(series in members, "unknown metadata series")
    return snapshot.Selected.collect(
        header, members[series], model_id, lambda key: _array(db, key)
    )


def load(
    db: sqlite3.Connection, revision: str, series: str | frozenset[str] | None = None
) -> Snapshot:
    """Materialize the authoritative values without reading an exported file."""
    header, members = _documents(db, revision, series)
    blocks = {}
    for member in members.values():
        for key in member.block_ids():
            if key not in blocks:
                blocks[key] = _array(db, key)
    return Snapshot.restore(header, members, blocks, series)


def _location(root: Path, db: sqlite3.Connection, source: Source) -> Path:
    row = db.execute(
        "SELECT path FROM job_folders WHERE job=?", (source.job,)
    ).fetchone()
    # Legacy P1 jobs may have no browsing directory.
    name = row[0] if row else f"Metadata/job{source.job:03}"
    folder = folders._directory(root, source.job, name)
    dest = folder / "revisions" / source.revision / "job.wtmd"
    require(
        all(not d.is_symlink() for d in (dest.parent, dest.parent.parent, dest)),
        "unsafe metadata destination",
    )
    return dest


def location(root: Path, db: sqlite3.Connection, row: sqlite3.Row) -> Path:
    target = _location(root, db, _identity(db, row["revision"]))
    require(
        target.relative_to(root).as_posix() == row["path"],
        "publication location mismatch",
    )
    return target


def _stage(root: Path, revision: str) -> Path:
    require(re.fullmatch("[a-f0-9]{32}", revision), "invalid snapshot revision")
    return root / "runs" / f".{revision}.wtmd"


def store(
    root: Path, db: sqlite3.Connection, data: Snapshot, *, reserved: bool = False
) -> Record:
    """Insert into the same transaction as the revision. Re-read before encoding."""
    data.validate()
    if any(m.schema_id == "wedge.series/3" for m in data.members.values()):
        schema.enable_sta(db)
    elif any(m.models is not None for m in data.members.values()):
        schema.enable_models(db)
    head = data.header
    provenance = head.provenance
    source = provenance.source
    revision = source.revision
    require(
        db.in_transaction and source == _identity(db, revision),
        "expected a matching provisional result",
    )
    doc = canonical(head)
    db.execute(
        "INSERT INTO science_jobs VALUES(?,?,?,?,?,?)",
        (
            revision,
            source.job,
            source.attempt,
            provenance.execution.operation,
            doc,
            fingerprint(doc),
        ),
    )
    for key, block in data.blocks.items():
        db.execute(
            "INSERT INTO science_blocks VALUES(?,?,?) ON CONFLICT(id) DO NOTHING",
            (key, canonical(block.spec), block.data),
        )
    for name, member in data.members.items():
        db.execute(
            "INSERT INTO science_members VALUES(?,?,?,?)",
            (revision, name, member.stage, canonical(member)),
        )
        db.executemany(
            "INSERT INTO science_views VALUES(?,?,?,?,?,?,?,?)",
            _views(revision, member),
        )
        db.executemany(
            "INSERT INTO science_uses VALUES(?,?,?)",
            ((revision, name, k) for k in member.block_ids()),
        )
    frozen = load(db, revision)
    require(frozen.equivalent(data), "stored scientific values differ from publication")
    target = _location(root, db, source)
    require(not target.exists(), "snapshot already exists")
    # A private writer reserves this ID before staging, so a failed pre-commit
    # attempt can remove its own snapshot even after a process interruption.
    token = (
        revision
        if reserved or provenance.execution.operation in ("metadata-import", "intake")
        else uid()
    )
    stage = _stage(root, token)
    checksum = snapshot.write(stage, frozen)
    path = target.relative_to(root).as_posix()
    db.execute(
        "INSERT INTO publications VALUES(?,?,?,?)",
        (revision, path, checksum, stage.stat().st_size),
    )
    db.execute("INSERT INTO pending_files VALUES(?,?)", (revision, token))
    return {
        "path": path,
        "sha256": checksum,
        "members": len(data.members),
        "blocks": len(data.blocks),
    }


def _file(path: Path, row: sqlite3.Row, *, links: int = 1) -> None:
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode)
        and info.st_nlink == links
        and info.st_size == row["size"]
        and digest(path) == row["sha256"],
        "changed or unsafe snapshot",
    )


def directories(root: Path, target: Path) -> None:
    d = root
    for part in target.parent.relative_to(root).parts:
        d = d / part
        require(not d.is_symlink(), "unsafe directory in snapshot path")
        if not d.exists():
            d.mkdir(mode=0o700)
            sync_dir(d.parent)
        require(
            d.is_dir() and d.stat().st_dev == root.stat().st_dev,
            "nonlocal snapshot path",
        )


def reconcile(root: Path, db: sqlite3.Connection) -> None:
    """Under the project lock, complete only a trusted durable pending record.

    Link provides create-if-absent semantics. A crash between link and unlink
    leaves two names for the same inode, distinguishable from a foreign file.
    """
    for pending in list(db.execute("SELECT revision,stage FROM pending_files")):
        revision = pending[0]
        row = one(db, "SELECT * FROM publications WHERE revision=?", revision)
        target = location(root, db, row)
        stage = _stage(root, pending[1])
        directories(root, target)
        if not target.exists():
            _file(stage, row)
            require(
                snapshot.read(stage, expected=row["sha256"]).equivalent(
                    load(db, revision)
                ),
                "pending snapshot disagrees with canonical records",
            )
            os.link(stage, target, follow_symlinks=False)
        if stage.exists() or stage.is_symlink():
            _file(stage, row, links=2)
            require(
                target.samefile(stage), "conflicting publication, preserve both files"
            )
            sync_dir(target.parent)
            stage.unlink()
            sync_dir(stage.parent)
        _file(target, row)
        require(
            snapshot.read(target, expected=row["sha256"]).equivalent(
                load(db, revision)
            ),
            "published snapshot disagrees with canonical records",
        )
        sync_dir(target.parent)
        db.execute("DELETE FROM pending_files WHERE revision=?", (revision,))


def _check_index(db: sqlite3.Connection) -> None:
    if not schema.has_metadata(db):
        return
    require(
        db.execute("SELECT 1 FROM pending_files").fetchone() is None,
        "unresolved metadata publication",
    )
    require(
        db.execute("""SELECT r.id FROM revisions r LEFT JOIN publications p ON r.id=p.revision
                WHERE (r.attempt IS NOT NULL AND r.kind!='probe')!=(p.revision IS NOT NULL)
                LIMIT 1""").fetchone()
        is None,
        "missing or unexpected metadata publication",
    )


def check(db: sqlite3.Connection) -> None:
    if not schema.has_metadata(db):
        return
    _check_index(db)
    for row in db.execute("SELECT revision FROM publications"):
        load(db, row[0])


@lru_cache(maxsize=512)
def _listed_digest(path: Path, identity: FileVersion) -> str:
    return digest(path)


def listing(
    root: Path, db: sqlite3.Connection, *, routine: bool = False
) -> list[Record]:
    if not schema.has_metadata(db):
        return []
    items = []
    for row in db.execute("SELECT * FROM publications ORDER BY rowid"):
        target = location(root, db, row)
        state = "missing"
        if target.exists():
            state = "damaged"
            before = version(target)
            if before and before.size == row["size"]:
                actual = _listed_digest(target, before) if routine else digest(target)
                if actual == row["sha256"] and version(target) == before:
                    state = "verified"
        items.append({**dict(row), "state": state})
    return items


def activate(root: Path, db: sqlite3.Connection) -> None:
    if schema.has_metadata(db):
        return
    from .canonical import capture

    schema.enable_metadata(db)
    rows = list(
        db.execute(
            "SELECT id FROM revisions WHERE attempt IS NOT NULL AND kind!='probe' ORDER BY rowid"
        )
    )
    for row in rows:
        store(root, db, capture(root, db, row[0]))
    integrity(db)


def migrate(
    root: Path, *, preview: bool = False, models: bool = False, sta: bool = False
) -> Record:
    """Opt in to newer writers without rewriting previous publications."""
    root = root.resolve(strict=True)
    with transaction(root, reading=preview) as db:
        initial = schema.version_number(db)
        target = (
            initial if schema.has_metadata(db) else initial + schema.METADATA_OFFSET
        )
        count = one(
            db,
            "SELECT count(*) FROM revisions WHERE attempt IS NOT NULL AND kind!='probe'",
        )[0]
        if (sta and not schema.has_sta(db)) or (models and not schema.has_models(db)):
            require(
                not db.execute(
                    f"SELECT 1 FROM attempts WHERE {ACTIVE} LIMIT 1"
                ).fetchone(),
                "active attempts, reconcile before upgrading",
            )
            schema.require_empty_queue(db)
            if schema.has_metadata(db):
                # A one-time pre-upgrade audit of metadata. Bulk image content
                # is independent of a writer-version transition.
                check(db)
                for item in listing(root, db):
                    require(
                        item["state"] == "verified",
                        f"restore {item['state']} snapshot {item['path']} before upgrading",
                    )
            if not schema.has_models(db):
                target += schema.MODELS_OFFSET
            if sta:
                target += schema.STA_OFFSET
        if not preview:
            activate(root, db)
            if models or sta:
                if sta:
                    schema.enable_sta(db)
                else:
                    schema.enable_models(db)
                require(
                    schema.version_number(db) == target,
                    "model migration did not complete",
                )
        return {
            "preview": preview,
            "from": initial,
            "to": target,
            "scientific_revisions": count,
        }


def inspect(
    root: Path,
    revision: str | None = None,
    series: str | None = None,
    *,
    recover: bool = False,
) -> Record:
    root = root.resolve(strict=True)
    with transaction(root, reading=not recover) as db:
        if revision is not None:
            data = load(db, revision, series)
            return {
                **data.export(),
                "loaded_blocks": len(data.blocks),
                "availability": {
                    path: snapshot.status(root, a)
                    for path, a in data.locations().items()
                },
            }
        if recover:
            check(db)
        else:
            _check_index(db)
        return {"publications": listing(root, db, routine=not recover)}
