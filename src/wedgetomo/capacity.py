"""Coordinate local transfer and processing capacity across project registries."""

import fcntl
import os
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from . import device
from .geometry import require
from .storage import Record, locked, uid

MIB = 1 << 20
CHUNK = MIB
CHECK_BYTES = 16 * MIB


def _limit(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    require(
        re.fullmatch("[0-9]{1,9}", value) and int(value) > 0, f"invalid {name} in MiB"
    )
    return int(value) * MIB


def free(path: Path) -> int:
    return shutil.disk_usage(path).free


def reserve_bytes() -> int:
    return _limit("WEDGE_RESERVE_MIB", 1024)


def memory_reserve_bytes() -> int:
    return _limit("WEDGE_MEMORY_RESERVE_MIB", 1024)


def memory() -> tuple[int, float]:
    if sys.platform == "darwin":
        # Inactive pages are reclaimable. Do not count compressed pages.
        output = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=3)
        page = re.search(r"page size of (\d+) bytes", output)
        counts = re.findall(r"Pages (?:free|inactive):\s+(\d+)", output)
        if page is None or len(counts) != 2:
            raise ValueError("host memory telemetry unavailable")
        return int(page[1]) * sum(map(int, counts)), 0.0
    return device.host()


@dataclass(frozen=True)
class ImportBudget:
    """Logical sizes. The staged directory becomes the durable object directory."""

    asset_bytes: int
    shared_bytes: int
    metadata_allowance_bytes: int
    reserve_bytes: int
    working_bytes: int
    memory_reserve_bytes: int
    browsing_asset_bytes: int = 0

    @classmethod
    def estimate(
        cls,
        metadata_bytes: int,
        files: dict[str, int],
        references: list[str],
        *,
        browsing_asset_bytes: int = 0,
    ) -> "ImportBudget":
        total = sum(files.values())
        # Allow room for the new snapshot, DB, rollback journal, plan, log,
        # browsing metadata, per-file allocation rounding and parent history.
        overhead = 8 * MIB + 8 * metadata_bytes + 16384 * len(files)
        return cls(
            total,
            sum(files[name] for name in references) - total,
            overhead,
            reserve_bytes(),
            128 * MIB + 8 * metadata_bytes,
            memory_reserve_bytes(),
            browsing_asset_bytes,
        )

    @property
    def peak(self) -> int:
        return (
            self.asset_bytes + self.browsing_asset_bytes + self.metadata_allowance_bytes
        )

    def report(self, root: Path) -> Record:
        available = free(root)
        return {
            "format": "wedge.import-space/1",
            **asdict(self),
            "free_bytes": available,
            "peak_growth_bytes": self.peak,
            "peak_staged_asset_bytes": self.asset_bytes,
            "retained_asset_bytes": self.asset_bytes,
            "total_asset_bytes": self.asset_bytes + self.browsing_asset_bytes,
            "shortfall_bytes": max(0, self.peak + self.reserve_bytes - available),
            "estimate": True,
            "alternative": "Omit --assets for metadata-only inspection. Missing pixels block use.",
        }

    def check(self, root: Path, remaining: int) -> None:
        check_space(
            root,
            self.reserve_bytes
            + self.browsing_asset_bytes
            + self.metadata_allowance_bytes
            + remaining,
        )
        self.check_memory()

    def check_memory(self) -> None:
        available, pressure = memory()
        require(
            available >= self.working_bytes + self.memory_reserve_bytes
            and pressure < 1,
            "insufficient import memory headroom or excessive memory pressure",
        )


def check_space(directory: Path, required: int) -> None:
    short = required - free(directory)
    require(
        short <= 0,
        f"insufficient disk space at {directory}, short by {short} bytes including reserve",
    )


def copy_file(source: Path, destination: Path, reserve_bytes: int) -> None:
    """Protect the reserve during an independent, writable file copy."""
    with source.open("rb") as inp, destination.open("xb") as out:
        remaining = os.fstat(inp.fileno()).st_size
        since_check = CHECK_BYTES
        while chunk := inp.read(CHUNK):
            require(len(chunk) <= remaining, "file grew during copy")
            if since_check >= CHECK_BYTES:
                check_space(destination.parent, reserve_bytes + remaining)
                since_check = 0
            out.write(chunk)
            remaining -= len(chunk)
            since_check += len(chunk)
        require(remaining == 0, "short file during copy")
        out.flush()
        os.fsync(out.fileno())
    check_space(destination.parent, reserve_bytes)


@contextmanager
def _serial(root: Path) -> Iterator[None]:
    """One transfer or admission decision per account and filesystem."""
    name = f"wedgetomo-import-{os.geteuid()}-{root.stat().st_dev}"
    if sys.platform == "linux":
        # Abstract sockets leave no stale reservation on process death.
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as claim:
            try:
                claim.bind("\0" + name)
            except OSError as exc:
                raise ValueError(
                    f"cannot reserve import capacity on {root}: {exc}"
                ) from exc
            yield
    else:
        import pwd

        directory = Path(pwd.getpwuid(os.geteuid()).pw_dir) / ".wedgetomo-devices"
        directory.mkdir(mode=0o700, exist_ok=True)
        with locked(directory / (name + ".lock"), create=True, blocking=False):
            yield


def _home() -> Path:
    from .gpu_lease import _home as device_home

    return device_home()


@contextmanager
def _account() -> Iterator[Path]:
    """Serialize claim creation and removal, also across different mounts."""
    directory = _home()
    directory.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        status = os.fstat(fd)
        require(
            status.st_uid == os.geteuid() and not status.st_mode & 0o077,
            "unsafe resource reservation directory",
        )
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield directory
    finally:
        os.close(fd)


def _reserved(
    root: Path, *, reserve: int = 0, memory_floor: int = 0, clean: bool = False
) -> tuple[int, int]:
    """Count live claims and the largest applicable headroom once."""
    mount = root.stat().st_dev
    disk = ram = 0
    for file in _home().glob("work-*.lock"):
        match = re.fullmatch(
            r"work-(\d+)-(\d+)-(\d+)-(\d+)-(\d+)-[0-9a-f]{32}\.lock", file.name
        )
        if not match:
            continue
        try:
            with locked(file, blocking=False):
                if clean:
                    file.unlink()
        except FileNotFoundError:
            continue
        except BlockingIOError:
            if int(match[1]) == mount:
                disk += int(match[2])
                reserve = max(reserve, int(match[4]))
            ram += int(match[3])
            memory_floor = max(memory_floor, int(match[5]))
    return disk + reserve, ram + memory_floor


def disk_requirement(root: Path, reserve: int) -> int:
    """Read active claims without creating a directory or reclaiming stale ones."""
    if not _home().exists():
        return reserve
    with _account():
        return _reserved(root, reserve=reserve)[0]


@contextmanager
def writer(root: Path) -> Iterator[None]:
    """Transfers keep their existing exclusive claim on the destination."""
    with _serial(root):
        if _home().exists():
            with _account():
                disk, _ = _reserved(root, clean=True)
                require(
                    not disk,
                    f"cannot reserve transfer capacity on {root}, {disk} bytes reserved",
                )
        yield


@contextmanager
def processing(
    root: Path, growth: int, working: int, reserve: int, memory_floor: int
) -> Iterator[int]:
    """Keep concurrent CPU and GPU jobs within their combined headroom."""
    with ExitStack() as held:
        with _serial(root), _account() as directory:
            disk, ram = _reserved(
                root, reserve=reserve, memory_floor=memory_floor, clean=True
            )
            check_space(root, disk + growth)
            available, pressure = memory()
            require(
                available >= ram + working and pressure < 1,
                "insufficient processing memory headroom or excessive memory pressure",
            )
            file = (
                directory
                / f"work-{root.stat().st_dev}-{growth}-{working}-{reserve}-{memory_floor}-{uid()}.lock"
            )
            fd = held.enter_context(locked(file, create=True))
        try:
            yield fd
        finally:
            # A native child can still have its own copy of the lease. Only
            # retire claims whose last inherited descriptor has been closed.
            with _account():
                held.close()
                _reserved(root, clean=True)
