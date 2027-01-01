"""Recoverable private staging for file sets published by directory rename."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from . import capacity
from .geometry import require
from .snapshot import fingerprint
from .storage import regular, sync_dir


def _discard(folder: Path, proof: str, names: set[str], empty: tuple[str, ...]) -> None:
    """Only reclaim an interrupted copy of the same original entry."""
    marker = folder / "owner"
    entry = folder / "entry"
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and regular(marker)
        and marker.read_text(encoding="ascii") == proof,
        f"unrecognized export workspace, preserve {folder}",
    )
    files = {entry / name for name in names}
    directories = {p for f in files for p in f.parents if p.is_relative_to(entry)}
    directories.update(entry / name for name in empty)
    directories.add(entry)
    # Verify the complete inventory first. A new user file must survive recovery.
    paths = list(folder.rglob("*"))
    for path in paths:
        require(
            path == marker
            or (path in files and regular(path))
            or (path in directories and path.is_dir() and not path.is_symlink()),
            f"unexpected file in export workspace, preserve {path}",
        )
    for path in [
        *sorted((p for p in paths if p != marker), key=lambda p: -len(p.parts)),
        marker,
        folder,
    ]:
        try:
            if path.is_dir():
                path.rmdir()
            else:
                path.unlink()
        except OSError as exc:
            raise ValueError(
                f"retry export cleanup for {path} ({path.stat().st_size} bytes): {exc}"
            ) from exc
    sync_dir(folder.parent)


def _owner(destination: Path, identity: str) -> tuple[Path, str]:
    key = fingerprint(destination.name)
    folder = destination.parent / f".wedge-export-{key}.partial"
    proof = "wedge.entry-export/1\n" + identity + "\n" + key + "\n"
    return folder, proof


def finish_published(destination: Path, identity: str) -> None:
    """Only an ownership marker may remain after the directory rename."""
    folder, proof = _owner(destination, identity)
    if os.path.lexists(folder):
        with capacity.writer(destination.parent):
            _discard(folder, proof, set(), ())


@contextmanager
def workspace(
    destination: Path,
    identity: str,
    names: set[str],
    *,
    empty: tuple[str, ...] = (),
    required_bytes: int = 0,
    processing: capacity.ImportBudget | None = None,
) -> Iterator[Path]:
    """Reserve before inspecting or creating private working files."""
    parent = destination.parent
    folder, proof = _owner(destination, identity)
    marker = folder / "owner"
    reservation = (
        capacity.processing(
            parent,
            processing.peak,
            processing.working_bytes,
            processing.reserve_bytes,
            processing.memory_reserve_bytes,
        )
        if processing is not None
        else capacity.writer(parent)
    )
    with reservation:
        if os.path.lexists(folder):
            _discard(folder, proof, names, empty)
        require(not os.path.lexists(destination), "output already exists")
        if required_bytes:
            capacity.check_space(parent, required_bytes)
        folder.mkdir(mode=0o700)
        try:
            with marker.open("x", encoding="ascii") as out:
                out.write(proof)
                out.flush()
                os.fsync(out.fileno())
        except BaseException:
            marker.unlink(missing_ok=True)
            folder.rmdir()
            raise
        try:
            sync_dir(folder)
            stage = folder / "entry"
            stage.mkdir(mode=0o700)
            yield stage
            sync_dir(stage)
            require(not os.path.lexists(destination), "output already exists")
            stage.rename(destination)
            sync_dir(parent)
        finally:
            _discard(folder, proof, names, empty)
