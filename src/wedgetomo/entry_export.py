"""One recoverable, private staging directory per requested entry export."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from . import capacity
from .geometry import require
from .snapshot import fingerprint
from .storage import regular, sync_dir


def _discard(folder: Path, proof: str, names: set[str]) -> None:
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


@contextmanager
def workspace(destination: Path, identity: str, names: set[str]) -> Iterator[Path]:
    """Writers on this filesystem are serialized across projects and retries."""
    parent = destination.parent
    key = fingerprint(destination.name)
    folder = parent / f".wedge-export-{key}.partial"
    marker = folder / "owner"
    proof = "wedge.entry-export/1\n" + identity + "\n" + key + "\n"
    with capacity.writer(parent):
        if os.path.lexists(folder):
            _discard(folder, proof, names)
        require(not os.path.lexists(destination), "output already exists")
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
            _discard(folder, proof, names)
