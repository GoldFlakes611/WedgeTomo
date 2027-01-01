"""Plan, reserve and privately stage a sealed backup or a complete live project."""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from . import capacity, entry_export, folders, schema
from .geometry import require
from .storage import DB, MARKER, Record, local, sync_dir, within

SEAL = "snapshot.json"


@dataclass(frozen=True)
class Space:
    database_bytes: int
    managed_bytes: int
    snapshot_bytes: int
    browsing_asset_bytes: int
    metadata_allowance_bytes: int
    reserve_bytes: int

    @property
    def payload(self) -> int:
        return (
            self.database_bytes
            + self.managed_bytes
            + self.snapshot_bytes
            + self.browsing_asset_bytes
        )

    @property
    def peak(self) -> int:
        return self.payload + self.metadata_allowance_bytes


@dataclass(frozen=True)
class Copy:
    destination: Path
    action: Literal["backup", "restore"]
    project_id: str
    space: Space
    files: set[str]
    empty: tuple[str, ...]

    def preview(self) -> Record:
        require(not os.path.lexists(self.destination), "output already exists")
        free = capacity.free(self.destination.parent)
        return {
            "format": "wedge.project-transfer/1",
            "state": "preview",
            "action": self.action,
            "id": self.project_id,
            "destination": str(self.destination),
            "storage": {
                **asdict(self.space),
                "estimate": True,
                "free_bytes": free,
                "retained_payload_bytes": self.space.payload,
                "peak_growth_bytes": self.space.peak,
                "shortfall_bytes": max(
                    0, self.space.peak + self.space.reserve_bytes - free
                ),
                "shared_bytes": 0,
                "staged_payload_bytes": self.space.payload,
                "alternative": "Transfer a single job snapshot for offline inspection if a whole project is unnecessary.",
            },
        }

    @contextmanager
    def stage(self) -> Iterator[Path]:
        with entry_export.workspace(
            self.destination,
            f"{self.action}/{self.project_id}",
            self.files,
            empty=self.empty,
            required_bytes=self.space.peak + self.space.reserve_bytes,
        ) as stage:
            (stage / "objects").mkdir()
            (stage / "runs").mkdir()
            yield stage
            capacity.check_space(stage, self.space.reserve_bytes)


def plan(
    db: sqlite3.Connection,
    source: Path,
    dest: Path,
    identity: str,
    action: Literal["backup", "restore"],
) -> Copy:
    require(
        not dest.is_symlink() and not within(dest, source),
        "choose a separate new destination",
    )
    dest = dest.parent.resolve(strict=True) / dest.name
    local(dest.parent)
    # The SQLite journal can remain after an interrupted copy. The only
    # marker created in the hidden tree is the one for the requested action.
    files = {DB, DB + "-journal", MARKER if action == "restore" else SEAL}
    directories: tuple[str, ...] = ("objects", "runs")
    managed = snapshots = visible = 0
    for name, size in db.execute(
        "SELECT path,size FROM artifacts WHERE retention='retained'"
    ):
        files.add(name)
        managed += size
    if schema.has_metadata(db):
        for name, size in db.execute("SELECT path,size FROM publications"):
            files.add(name)
            snapshots += size
    if action == "restore":
        views, empty, visible = folders.restore_inventory(db)
        files.update(views)
        directories += empty
    database = (source / DB).stat().st_size
    # No second tree at publication. Include a rollback journal, formatted
    # attempt reports and logs derived from the database, and block rounding.
    allowance = 8 * capacity.MIB + 16384 * (len(files) + len(directories))
    allowance += database * (4 if action == "restore" else 1)
    space = Space(
        database, managed, snapshots, visible, allowance, capacity.reserve_bytes()
    )
    return Copy(dest, action, identity, space, files, directories)


def mark(path: Path, contents: str) -> None:
    """Only the enclosing directory is published. Keep crash cleanup deterministic."""
    with path.open("x", encoding="utf8") as f:
        f.write(contents)
        f.flush()
        os.fsync(f.fileno())
    sync_dir(path.parent)
