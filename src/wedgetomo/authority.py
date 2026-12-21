"""Local project writer lease. Acquire and check under the existing marker lock."""

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from .geometry import require


class ManagedProject(ValueError):
    """The local master must perform this operation."""


_owner: ContextVar[tuple[Path, int, int] | None] = ContextVar("owner", default=None)


@contextmanager
def lease(root: Path) -> Iterator[None]:
    """A directory lock survives removal of individual project files."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ManagedProject("project is owned by a live master") from exc
        token = _owner.set((root, fd, os.getpid()))
        try:
            yield
        finally:
            _owner.reset(token)
    finally:
        os.close(fd)


def check(root: Path) -> None:
    owner = _owner.get()
    if owner is None:
        # A master can only acquire authority under the same marker lock.
        with lease(root):
            return
    path, fd, pid = owner
    require(
        pid == os.getpid()
        and root == path
        and os.path.samestat(root.stat(), os.fstat(fd)),
        "project location changed while managed",
    )
