"""Local headroom, progress and unpublished files for bounded detector reads."""

import os
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Literal

from . import capacity
from .geometry import require
from .measured import Record
from .storage import local

MIB = capacity.MIB
WORKING = 256 * MIB
Check = Callable[[], None]


class Cost(Record):
    format: Literal["wedge.detector-space/1"] = "wedge.detector-space/1"
    directory: str
    shared_source_bytes: int
    scratch_bytes: int
    retained_bytes: int
    staged_output_bytes: int
    peak_growth_bytes: int
    free_bytes: int
    reserve_bytes: int
    shortfall_bytes: int
    working_bytes: int
    memory_reserve_bytes: int
    estimate: Literal[True] = True


def estimate(shared: int, scratch: int, retained: int, directory: Path) -> Cost:
    free = capacity.free(directory)
    reserve = capacity._limit("WEDGE_RESERVE_MIB", 1024)
    # A little room for the output directory entry and block rounding.
    peak = scratch + retained + (MIB if scratch or retained else 0)
    return Cost(
        directory=str(directory),
        shared_source_bytes=shared,
        scratch_bytes=scratch,
        retained_bytes=retained,
        staged_output_bytes=retained,
        peak_growth_bytes=peak,
        free_bytes=free,
        reserve_bytes=reserve,
        shortfall_bytes=max(0, peak + reserve - free) if peak else 0,
        working_bytes=WORKING,
        memory_reserve_bytes=capacity._limit("WEDGE_MEMORY_RESERVE_MIB", 1024),
    )


@dataclass
class Monitor:
    cost: Cost
    cancel: Check
    output_size: int = 0
    scratch_size: int = 0
    _next: float = 0.0
    _written: int = 0

    def poll(self, *, force: bool = False) -> None:
        self.cancel()
        now = time.monotonic()
        if not force and self._written < capacity.CHECK_BYTES and now < self._next:
            return
        self._next = now + 0.25
        self._written = 0
        c = self.cost
        if c.peak_growth_bytes:
            remain = c.peak_growth_bytes - self.scratch_size - self.output_size
            short = remain + c.reserve_bytes - capacity.free(Path(c.directory))
            require(
                short <= 0,
                f"insufficient detector space at {c.directory}, short by {short} bytes including reserve",
            )
        available, pressure = capacity.memory()
        require(
            available >= c.memory_reserve_bytes + c.working_bytes and pressure < 1,
            "insufficient detector memory headroom or excessive memory pressure",
        )

    def write(
        self, stream: BinaryIO, data: memoryview, *, scratch: bool = False
    ) -> None:
        """Bound every write and check both the estimate and actual free space."""
        raw = data.cast("B")
        end = stream.tell() + len(raw)
        bound = self.cost.scratch_bytes if scratch else self.cost.retained_bytes
        require(end <= bound, "detector write exceeds the reserved space")
        for i in range(0, len(raw), capacity.CHUNK):
            self.poll()
            chunk = raw[i : i + capacity.CHUNK]
            require(stream.write(chunk) == len(chunk), "incomplete detector write")
            self._written += len(chunk)
            if scratch:
                self.scratch_size = max(self.scratch_size, stream.tell())
            else:
                self.output_size = max(self.output_size, stream.tell())

    @contextmanager
    def reserve(self) -> Iterator[None]:
        root = Path(self.cost.directory)
        if self.cost.peak_growth_bytes:
            local(root)
        claim = capacity.writer(root) if self.cost.peak_growth_bytes else nullcontext()
        with claim:
            self.poll(force=True)
            yield

    @contextmanager
    def scratch(self) -> Iterator[BinaryIO]:
        """One temporary group on the reserved filesystem, unlinked on open."""
        with tempfile.TemporaryFile(mode="w+b", dir=self.cost.directory) as stream:
            try:
                yield stream
            finally:
                self.scratch_size = 0

    @contextmanager
    def publication(self, file: Path | None) -> Iterator[BinaryIO | None]:
        """Link a complete, synced count stack once. Even a crash leaves no partial."""
        if file is None:
            yield None
            return
        parent = Path(self.cost.directory)
        require(
            file.parent.resolve(strict=True) == parent, "different output filesystem"
        )
        require(not os.path.lexists(file), f"output already exists: {file}")
        flag = getattr(os, "O_TMPFILE", 0)
        require(
            flag and Path("/proc/self/fd").is_dir(),
            "atomic count export needs Linux anonymous files, use inspection without output",
        )
        directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                fd = os.open(".", flag | os.O_RDWR, 0o600, dir_fd=directory)
            except OSError as exc:
                raise ValueError(
                    f"cannot reserve an anonymous output at {parent}: {exc}"
                ) from exc
            with os.fdopen(fd, "w+b") as stream:
                yield stream
                stream.flush()
                os.fsync(fd)
                require(
                    os.fstat(fd).st_size == self.cost.retained_bytes,
                    "incomplete count stack",
                )
                self.poll(force=True)
                os.link(
                    f"/proc/self/fd/{fd}",
                    file.name,
                    dst_dir_fd=directory,
                    follow_symlinks=True,
                )
                os.fsync(directory)
        finally:
            os.close(directory)
