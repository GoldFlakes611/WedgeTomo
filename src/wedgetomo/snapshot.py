"""Closed, immutable WedgeTomo job metadata and selective standalone readback."""

import base64
import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import BinaryIO, Literal, Self, TypeVar

from pydantic import Field, model_validator

from . import cpu_contract
from .fields import MAX_BLOCK, MAX_DECODED, ArraySpec, Block, Number
from .geometry import require
from .measured import Name, Record, Sha
from .science import Member, Provenance, Resource
from .storage import Record as Result
from .storage import digest, regular, sync_dir

APPLICATION = 0x57544D44
VERSION = 1
MAX_FILE = 512 * 1024**2
MAX_DOCS = 64 * 1024**2
MAX_SERIES = 4096
MAX_BLOCKS = 65536
DDL = {
    "header": "CREATE TABLE header(singleton INTEGER PRIMARY KEY CHECK(singleton=1), document TEXT NOT NULL, sha256 TEXT NOT NULL) STRICT",
    "member": "CREATE TABLE member(series TEXT PRIMARY KEY NOT NULL, document TEXT NOT NULL) STRICT",
    "block": "CREATE TABLE block(id TEXT PRIMARY KEY NOT NULL, spec TEXT NOT NULL, data BLOB NOT NULL) STRICT",
}
SCHEMA = {
    *(("table", k, k, v) for k, v in DDL.items()),
    *(("index", f"sqlite_autoindex_{k}_1", k, None) for k in ("member", "block")),
}
T = TypeVar("T", bound=Record)


def canonical(record: Record) -> str:
    return json.dumps(
        record.model_dump(mode="json"),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def fingerprint(document: str) -> str:
    return hashlib.sha256(document.encode("utf8")).hexdigest()


def parse(kind: type[T], document: str) -> T:
    require(
        type(document) is str and len(document.encode()) <= MAX_BLOCK,
        "invalid document",
    )
    value = kind.model_validate_json(document)
    # Also rejects duplicate keys and absent fields with implicit defaults.
    require(canonical(value) == document, "noncanonical or incomplete document")
    return value


class Entry(Record):
    series: Name
    sha256: Sha


class Header(Record):
    format: Literal["wedge.job-metadata/1"] = "wedge.job-metadata/1"
    provenance: Provenance
    members: tuple[Entry, ...] = Field(min_length=1, max_length=MAX_SERIES)

    @model_validator(mode="after")
    def unique(self) -> Self:
        names = [m.series for m in self.members]
        require(
            len(set(names)) == len(names)
            and not set(names).intersection(
                item.series for item in self.provenance.missing
            ),
            "ambiguous series membership",
        )
        return self


@dataclass(frozen=True)
class Snapshot:
    header: Header
    members: Mapping[str, Member]
    blocks: Mapping[str, Block]

    @classmethod
    def freeze(
        cls,
        provenance: Provenance,
        members: tuple[Member, ...],
        blocks: Mapping[str, Block],
    ) -> Self:
        """Copy and validate canonical values, including nested containers."""
        entries = tuple(
            Entry(series=m.series, sha256=fingerprint(canonical(m))) for m in members
        )
        header = Header(provenance=provenance, members=entries)
        result = cls(
            header, {m.series: Member.model_validate(m) for m in members}, dict(blocks)
        )
        result.validate()
        return result

    @classmethod
    def restore(
        cls,
        header: Header,
        members: Mapping[str, Member],
        blocks: Mapping[str, Block],
        series: str | frozenset[str] | None,
    ) -> Self:
        """Validate the entire retrieved inventory before applying the stored order."""
        data = cls(header, members, blocks)
        data.validate(series)
        ordered = {
            entry.series: members[entry.series]
            for entry in header.members
            if entry.series in members
        }
        return cls(header, ordered, blocks)

    def validate(self, series: str | frozenset[str] | None = None) -> None:
        header = Header.model_validate(self.header)
        docs = {m.series: m.sha256 for m in header.members}
        selected = (
            frozenset(docs)
            if series is None
            else (frozenset((series,)) if isinstance(series, str) else series)
        )
        require(
            bool(selected)
            and self.members.keys() == selected
            and selected <= docs.keys(),
            "incomplete snapshot membership",
        )
        refs: set[str] = set()
        total = len(canonical(header).encode())
        require(total <= MAX_BLOCK, "oversized header")
        for name, member in self.members.items():
            doc = canonical(member)
            total += len(doc.encode())
            require(
                total <= MAX_DOCS
                and len(doc.encode()) <= MAX_BLOCK
                and name == member.series
                and fingerprint(doc) == docs[name],
                "member digest or size mismatch",
            )
            refs.update(member.block_ids())
        require(
            set(self.blocks) == refs and len(refs) <= MAX_BLOCKS,
            "block inventory mismatch",
        )
        require(
            sum(b.spec.size for b in self.blocks.values()) <= MAX_DECODED,
            "decoded size bound exceeded",
        )
        for key, block in self.blocks.items():
            require(block.spec.id == key, "block key mismatch")
            block.decode()
        from . import entry_contract

        indices = {name: i for i, name in enumerate(docs)}
        for member in self.members.values():
            entry_contract.check(header, member, indices[member.series])
            control = member.check_blocks(self.blocks)
            cpu_contract.check(header.provenance, len(header.members), member, control)
        lengths: dict[str, int] = {}
        paths: dict[str, str] = {}
        for asset in self.assets():
            if asset.size is not None:
                require(
                    lengths.setdefault(asset.sha256, asset.size) == asset.size,
                    "conflicting portable asset sizes",
                )
            require(
                paths.setdefault(asset.path, asset.sha256) == asset.sha256,
                "conflicting portable path",
            )

    def assets(self) -> Iterator[Resource]:
        yield from self.header.provenance.outputs
        for outputs in self.header.provenance.upstream_outputs:
            yield from outputs
        for m in self.members.values():
            yield from m.assets

    def locations(self) -> dict[str, Resource]:
        """Check each unique file using the strongest known length, even across aliases."""
        files: dict[str, Resource] = {}
        sizes: dict[str, int] = {}
        for asset in self.assets():
            files[asset.path] = asset
            if asset.size is not None:
                sizes[asset.sha256] = asset.size
        return {
            path: a.model_copy(update={"size": sizes.get(a.sha256)})
            for path, a in files.items()
        }

    def export(self) -> Result:
        return {
            "header": self.header.model_dump(mode="json"),
            "members": {k: v.model_dump(mode="json") for k, v in self.members.items()},
            "blocks": {
                k: {
                    "spec": b.spec.model_dump(mode="json"),
                    "base64": base64.b64encode(b.data).decode("ascii"),
                }
                for k, b in sorted(self.blocks.items())
            },
        }

    def equivalent(self, other: Self) -> bool:
        return (
            self.header == other.header
            and self.members == other.members
            and self.blocks.keys() == other.blocks.keys()
            and all(
                b.spec == other.blocks[k].spec
                and (
                    b.data == other.blocks[k].data
                    or b.decode().tobytes() == other.blocks[k].decode().tobytes()
                )
                for k, b in self.blocks.items()
            )
        )


def from_export(record: Result) -> Snapshot:
    """Reconstruct a complete job from the published JSON interchange format."""
    require(
        type(record) is dict and record.keys() == {"header", "members", "blocks"},
        "expected a complete metadata export",
    )

    def document(raw: object) -> str:
        return json.dumps(
            raw,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )

    header = parse(Header, document(record["header"]))
    rows = record["members"]
    payload = record["blocks"]
    require(
        type(rows) is dict
        and rows.keys() == {entry.series for entry in header.members}
        and type(payload) is dict
        and len(payload) <= MAX_BLOCKS,
        "incomplete metadata export inventory",
    )
    members = {k: parse(Member, document(value)) for k, value in rows.items()}
    blocks = {}
    size = 0
    for key, item in payload.items():
        require(
            type(item) is dict
            and item.keys() == {"spec", "base64"}
            and type(item["base64"]) is str
            and len(item["base64"]) <= 4 * ((MAX_BLOCK + 2) // 3),
            "invalid exported block",
        )
        block = read_block(
            key, document(item["spec"]), base64.b64decode(item["base64"], validate=True)
        )
        size += block.spec.size
        require(size <= MAX_DECODED, "decoded size bound exceeded")
        blocks[key] = block
    return Snapshot.restore(header, members, blocks, None)


def read_json(path: Path, *, expected: str | None = None) -> Snapshot:
    """Read a full export directly, keeping the original source for retry."""
    from .bundle import parse_json
    from .capacity import ImportBudget

    before = path.stat()
    require(
        regular(path) and 0 < before.st_size <= MAX_FILE, "invalid metadata JSON file"
    )
    # The export is parsed in memory. Defer before allocating both the UTF-8
    # and decoded representations, including during a transfer preview.
    ImportBudget.estimate(before.st_size, {}, []).check_memory()
    try:
        with path.open("rb") as stream:
            raw = stream.read(before.st_size + 1)
        require(
            len(raw) == before.st_size and _unchanged(before, path.stat()),
            "metadata export changed during read",
        )
        if expected is not None:
            require(
                hashlib.sha256(raw).hexdigest() == expected,
                "external metadata digest mismatch",
            )
        return from_export(parse_json(raw.decode("utf8")))
    except (TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid metadata JSON record") from exc


def write(stage: Path, data: Snapshot) -> str:
    """Write a private file once. The caller owns staging and publication."""
    data.validate()
    require(
        not stage.is_symlink() and not stage.exists(), "metadata destination exists"
    )
    with stage.open("xb"):
        pass
    doc = canonical(data.header)
    with (
        closing(sqlite3.connect(stage.resolve().as_uri() + "?mode=rw", uri=True)) as db,
        db,
    ):
        db.execute("PRAGMA page_size=4096")
        db.execute("PRAGMA journal_mode=DELETE")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        db.execute(f"PRAGMA application_id={APPLICATION}")
        db.execute(f"PRAGMA user_version={VERSION}")
        for statement in DDL.values():
            db.execute(statement)
        db.execute("INSERT INTO header VALUES(1,?,?)", (doc, fingerprint(doc)))
        db.executemany(
            "INSERT INTO member VALUES(?,?)",
            ((k, canonical(m)) for k, m in data.members.items()),
        )
        db.executemany(
            "INSERT INTO block VALUES(?,?,?)",
            ((k, canonical(b.spec), b.data) for k, b in sorted(data.blocks.items())),
        )
    with stage.open("rb") as f:
        os.fsync(f.fileno())
    sync_dir(stage.parent)
    checksum = digest(stage)
    require(
        read(stage, expected=checksum).equivalent(data), "staged job readback differs"
    )
    return checksum


def _safe_file(path: Path) -> os.stat_result:
    require(
        regular(path) and path.resolve() == path.absolute(),
        "expected a regular standalone metadata file",
    )
    for suffix in ("-wal", "-journal", "-shm"):
        p = Path(str(path) + suffix)
        require(
            not p.exists() and not p.is_symlink(),
            "metadata must have no SQLite sidecars",
        )
    info = path.stat()
    require(0 < info.st_size <= MAX_FILE, "snapshot file exceeds size bound")
    with path.open("rb") as f:
        h = f.read(100)
    require(
        len(h) == 100
        and h[:16] == b"SQLite format 3\0"
        and h[16:20] == b"\x10\x00\x01\x01"
        and h[24:28] == h[92:96]
        and int.from_bytes(h[28:32], "big") * 4096 == info.st_size,
        "invalid or incomplete snapshot header",
    )
    require(
        int.from_bytes(h[68:72], "big") == APPLICATION
        and int.from_bytes(h[60:64], "big") == VERSION,
        "unsupported metadata version or application",
    )
    return info


def _unchanged(before: os.stat_result, after: os.stat_result) -> bool:
    return (
        os.path.samestat(before, after)
        and before.st_size == after.st_size
        and before.st_mtime_ns == after.st_mtime_ns
        and before.st_ctime_ns == after.st_ctime_ns
    )


def _configure(db: sqlite3.Connection) -> None:
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_BLOCK + 4096)
    db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 16384)
    db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 32)
    db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA cell_size_check=ON")
    db.execute("PRAGMA temp_store=MEMORY")
    schema = db.execute(
        "SELECT type,name,tbl_name,sql FROM sqlite_schema LIMIT 6"
    ).fetchall()
    require(
        len(schema) == len(SCHEMA) and set(schema) == SCHEMA,
        "unexpected metadata schema",
    )


def read_block(key: str, spec: str, raw: bytes) -> Block:
    parsed = parse(ArraySpec, spec)
    require(
        key == parsed.id and type(raw) is bytes and 0 < len(raw) <= parsed.size,
        "invalid numerical block",
    )
    return Block(parsed, raw)


def _index(db: sqlite3.Connection) -> Header:
    ((singleton, document, checksum),) = db.execute(
        "SELECT singleton,document,sha256 FROM header LIMIT 2"
    )
    require(
        singleton == 1 and fingerprint(document) == checksum,
        "metadata header checksum mismatch",
    )
    return parse(Header, document)


def _contents(db: sqlite3.Connection, series: str | None) -> Snapshot:
    header = _index(db)
    names = {m.series for m in header.members}
    if series is None:
        require(
            db.execute("PRAGMA integrity_check(1)").fetchall() == [("ok",)],
            "snapshot integrity failure",
        )
        n, amount = db.execute(
            "SELECT count(*),sum(length(CAST(document AS blob))) FROM member"
        ).fetchone()
        require(n == len(names) and amount <= MAX_DOCS, "invalid member inventory")
        rows = db.execute("SELECT series,document FROM member")
    else:
        require(series in names, "unknown metadata series")
        rows = db.execute(
            "SELECT series,document FROM member WHERE series=?", (series,)
        )
    members = {key: parse(Member, doc) for key, doc in rows}
    needed = {ref for m in members.values() for ref in m.block_ids()}
    require(len(needed) <= MAX_BLOCKS, "too many array blocks")
    if series is None:
        n, amount = db.execute(
            "SELECT count(*),coalesce(sum(length(data)),0) FROM block"
        ).fetchone()
        require(n == len(needed) and amount <= MAX_DECODED, "invalid block inventory")
    blocks = {}
    decoded = 0
    for key in sorted(needed):
        ((spec, raw),) = db.execute("SELECT spec,data FROM block WHERE id=?", (key,))
        block = read_block(key, spec, raw)
        decoded += block.spec.size
        require(decoded <= MAX_DECODED, "decoded size bound exceeded")
        blocks[key] = block
    return Snapshot.restore(header, members, blocks, series)


@contextmanager
def _open(path: Path, expected: str | None) -> Iterator[sqlite3.Connection]:
    path = path.absolute()
    before = _safe_file(path)
    if expected is not None:
        require(digest(path) == expected, "external metadata digest mismatch")
    try:
        with closing(
            sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        ) as db:
            _configure(db)
            yield db
    except (sqlite3.Error, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid metadata database") from exc
    require(_unchanged(before, _safe_file(path)), "snapshot changed during read")


def read(
    path: Path, *, series: str | None = None, expected: str | None = None
) -> Snapshot:
    """Read without a project, writes, producer software or implicit asset access."""
    with _open(path, expected) as db:
        return _contents(db, series)


class _SelectedBlock(Block):
    """Reuse a checked array within one immutable model selection only."""

    @cached_property
    def _values(self) -> Number:
        return super().decode()

    def decode(self) -> Number:
        # A caller can reshape its view without changing the cached dimensions.
        return self._values.view()


@dataclass(frozen=True)
class Selected:
    """One verified member document and only the arrays requested for evaluation."""

    header: Header
    member: Member
    blocks: Mapping[str, Block]

    @classmethod
    def collect(
        cls,
        header: Header,
        member: Member,
        model_id: str | None,
        fetch: Callable[[str], Block],
    ) -> Self:
        expected = next(
            (m.sha256 for m in header.members if m.series == member.series), None
        )
        require(expected == fingerprint(canonical(member)), "member digest mismatch")
        blocks: dict[str, Block] = {}
        if model_id is not None:
            if member.models is None:
                raise ValueError("no advanced models for this series")
            model = member.models.lookup(model_id)
            require(model.known, f"unsupported model {model.family}/{model.revision}")
            size = 0
            for key in dict.fromkeys(model.arrays):
                b = fetch(key)
                size += b.spec.size
                require(size <= MAX_DECODED, "selected model too large")
                blocks[key] = _SelectedBlock(b.spec, b.data)
                blocks[key].decode()
            model.check(blocks)
        return cls(header, member, blocks)


def select(
    path: Path, series: str, *, model_id: str | None = None, expected: str | None = None
) -> Selected:
    """Read a field or named model. This is not a complete job audit."""
    with _open(path, expected) as db:
        header = _index(db)
        row = db.execute(
            "SELECT document FROM member WHERE series=?", (series,)
        ).fetchone()
        require(row is not None, "unknown metadata series")
        assert row is not None
        member = parse(Member, row[0])
        require(series == member.series, "incorrect series identity")

        def fetch(key: str) -> Block:
            ((spec, raw),) = db.execute(
                "SELECT spec,data FROM block WHERE id=?", (key,)
            )
            return read_block(key, spec, raw)

        return Selected.collect(header, member, model_id, fetch)


@contextmanager
def open_asset(root: Path, asset: Resource) -> Iterator[BinaryIO]:
    """Resolve every untrusted path component relative to a caller-chosen directory."""
    asset = Resource.model_validate(asset)
    require(asset.locator == "portable", "unresolved asset has no file binding")
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        parts = asset.path.split("/")
        for name in parts[:-1]:
            fd = os.open(
                name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
            )
            os.close(directory)
            directory = fd
        fd = os.open(
            parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory
        )
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "unsafe asset")
            require(
                asset.size is None or info.st_size == asset.size, "asset size changed"
            )
            yield stream
            require(
                _unchanged(info, os.fstat(stream.fileno())), "asset changed during read"
            )
    finally:
        os.close(directory)


def status(root: Path | None, asset: Resource) -> str:
    if asset.locator == "unresolved":
        return "missing"
    if root is None:
        return "unresolved"
    try:
        with open_asset(root, asset) as stream:
            hasher = hashlib.sha256()
            while chunk := stream.read(1048576):
                hasher.update(chunk)
            checksum = hasher.hexdigest()
        return "verified" if checksum == asset.sha256 else "damaged"
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError):
        return "unsafe-or-damaged"


def describe(
    path: Path,
    *,
    assets: Path | None = None,
    expected: str | None = None,
    series: str | None = None,
) -> Result:
    data = read(path, series=series, expected=expected)
    items = data.locations()
    return {
        "format": data.header.format,
        "provenance": data.header.provenance.model_dump(mode="json"),
        "internal": "complete" if series is None else "selected-member",
        "external_digest": "verified" if expected is not None else "not-supplied",
        "sha256": expected if series is not None else digest(path),
        "assets": [
            {**a.model_dump(mode="json"), "state": status(assets, a)}
            for a in items.values()
        ],
        "members": [
            {
                "series": m.series,
                "stage": m.stage,
                "included": m.included,
                "views": len(m.views),
                "gaps": m.gaps,
            }
            for m in data.members.values()
        ],
        "loaded_blocks": len(data.blocks),
        "decoded_bytes": sum(b.spec.size for b in data.blocks.values()),
    }
