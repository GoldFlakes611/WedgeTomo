"""Bound the cost of validating large, immutable inputs and finished products."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path

from . import storage
from .capacity import MIB
from .geometry import require

BLOCK = 4 * MIB
# Include a 2x reduced TS_01 detector plane (about 13.6 MiB).
MINIMUM = 8 * MIB


def bandwidth() -> int | None:
    value = os.environ.get("WEDGE_STA_READ_MIB_S")
    if value is None:
        return None
    limit = int(value)
    require(limit >= 8, "limit STA validation to at least 8 MiB/s")
    return limit


@contextmanager
def plane_read(path: Path, check: Callable[[], None]) -> Iterator[None]:
    """Pace stack construction using the same limit as source verification."""
    rate = bandwidth()
    size = path.stat().st_size
    if not rate or size < MINIMUM:
        yield
        return
    end = time.monotonic() + size / (rate * MIB)
    yield
    if hasattr(os, "posix_fadvise"):
        with suppress(OSError), path.open("rb") as src:
            os.posix_fadvise(src.fileno(), 0, size, os.POSIX_FADV_DONTNEED)
    while (remaining := end - time.monotonic()) > 0:
        time.sleep(min(0.5, remaining))
        check()


class Validation:
    """One attempt, including its commit. Never use this table across retries."""

    def __init__(self) -> None:
        self.rate_mib = bandwidth()
        self.cache: dict[storage.FileVersion, str] = {}
        self.bytes_read = 0
        self.reused = 0

    def digest(self, path: Path, check: Callable[[], None] | None = None) -> str:
        stamp = storage.version(path)
        if not stamp or stamp.size < MINIMUM:
            return storage.file_digest(path)
        if stamp in self.cache:
            self.reused += stamp.size
            return self.cache[stamp]
        result = hashlib.sha256()
        offset = 0
        start = time.monotonic()
        checked = start
        with path.open("rb", buffering=0) as stream:
            while block := stream.read(BLOCK):
                result.update(block)
                if self.rate_mib:
                    # Discard completed pages from this sequential verification
                    # pass, without requiring global cache or clock controls.
                    if hasattr(os, "posix_fadvise"):
                        with suppress(OSError):
                            os.posix_fadvise(
                                stream.fileno(),
                                offset,
                                len(block),
                                os.POSIX_FADV_DONTNEED,
                            )
                    delay = (offset + len(block)) / (self.rate_mib * MIB) - (
                        time.monotonic() - start
                    )
                    if delay > 0:
                        time.sleep(delay)
                offset += len(block)
                if check and time.monotonic() - checked > 0.5:
                    check()
                    checked = time.monotonic()
        require(
            offset == stamp.size and storage.version(path) == stamp,
            f"file changed during verification: {path.name}",
        )
        self.bytes_read += stamp.size
        self.cache[stamp] = result.hexdigest()
        return self.cache[stamp]


_current: ContextVar[Validation | None] = ContextVar("sta_validation", default=None)


@contextmanager
def validation() -> Iterator[Validation]:
    active = Validation()
    token = _current.set(active)
    digests = storage.digest_reader.set(active.digest)
    try:
        yield active
    finally:
        storage.digest_reader.reset(digests)
        _current.reset(token)


def verify(path: Path, check: Callable[[], None] | None = None) -> str:
    current = _current.get()
    if current is None and bandwidth() is not None:
        # Interactive reads (views, individual exports) have no attempt cache.
        return Validation().digest(path, check)
    return storage.digest(path) if current is None else current.digest(path, check)


@contextmanager
def transfer() -> Iterator[None]:
    """Honor the workstation limit across one project snapshot or reopening."""
    if _current.get() is not None or bandwidth() is None:
        yield
    else:
        with validation():
            yield


def move(path: Path, destination: Path, expected: str) -> None:
    """Carry a verified file through our private same-directory-tree rename.

    Linux changes ctime on rename. Compare the full version immediately before
    the move, and inode, size and mtime across it. Later changes invalidate it.
    """
    current = _current.get()
    before = storage.version(path)
    if current is None or not before or before.size < MINIMUM:
        path.rename(destination)
        return
    require(
        current.cache.get(before) == expected,
        f"staged product changed before publication: {path.name}",
    )
    path.rename(destination)
    after = storage.version(destination)
    if not after or before[:-1] != after[:-1]:
        raise ValueError(f"changed file during publication: {path.name}")
    current.cache[after] = expected
