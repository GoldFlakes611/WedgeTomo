"""Host-local physical device reservation shared across a user's projects."""

import os
import pwd
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import device, process_guard
from .geometry import require
from .storage import atomic, encode, locked, regular, sync_dir

# Retain a conservative clearance interval after an interrupted attempt.
# A clear process table alone cannot confirm cleanup on WSL.
AFTER_KILL_S = 15.0


class RecoveryPending(ValueError):
    """The native group has exited. Only the GPU drain remains unresolved."""


class Busy(ValueError):
    """Temporary conflict. A queued ticket can stay queued without launching."""


@dataclass(frozen=True)
class Readiness:
    state: Literal["available", "unavailable", "busy"]
    board: device.Device | None
    reason: str | None = None


def _home() -> Path:
    # HOME and WEDGE_HOME may differ between masters, including after relocation.
    return Path(pwd.getpwuid(os.geteuid()).pw_dir) / ".wedgetomo-devices"


def _paths(uuid: str, *, create: bool = False) -> tuple[Path, Path]:
    require(device.UUID.fullmatch(uuid), "invalid physical device identifier")
    base = _home()
    if create:
        base.mkdir(mode=0o700, exist_ok=True)
    if os.path.lexists(base):
        info = base.lstat()
        require(
            stat.S_ISDIR(info.st_mode)
            and info.st_uid == os.geteuid()
            and not info.st_mode & 0o077,
            "unsafe GPU reservation directory",
        )
    return base / (uuid + ".lock"), base / (uuid + ".pending")


def _check_fd(path: Path, fd: int) -> None:
    info = os.fstat(fd)
    require(
        regular(path)
        and info.st_uid == os.geteuid()
        and not info.st_mode & 0o077
        and os.path.samestat(path.lstat(), info),
        "GPU lease identity changed",
    )


def _available(uuid: str) -> None:
    path, pending = _paths(uuid)
    if os.path.lexists(pending):
        raise Busy("GPU awaiting owner reconciliation")
    if not os.path.lexists(path):
        return
    try:
        with locked(path, blocking=False) as fd:
            _check_fd(path, fd)
            if os.path.lexists(pending):
                raise Busy("GPU awaiting owner reconciliation")
    except BlockingIOError as e:
        raise Busy("GPU is reserved by another attempt") from e


def _admit(usage: device.Usage, memory_mib: int, vram_mib: int) -> None:
    try:
        usage.admit(memory_mib, vram_mib)
    except ValueError as e:
        raise Busy(str(e)) from e


def readiness(memory_mib: int, vram_mib: int) -> Readiness:
    """Read-only. Never create the directory, a reservation or a CUDA context."""
    board = None
    try:
        with device.Monitor() as nv:
            board = nv.device
            board.validate()
            owner = _active.get()
            if owner is not None:
                require(
                    owner.board == board, "physical device changed during operation"
                )
                owner.confirm()
            else:
                _available(board.uuid)
                _admit(nv.sample(), memory_mib, vram_mib)
        return Readiness("available", board)
    except Busy as exc:
        return Readiness("busy", board, str(exc))
    except (*device.ERRORS, KeyError) as exc:
        return Readiness("unavailable", board, str(exc))


def _proof(work: Path) -> Path:
    return process_guard.controls(work) / "gpu-clean"


def _owner(work: Path, uuid: str) -> str:
    info = work.stat()
    return encode(
        dict(uuid=uuid, attempt=work.name, dev=info.st_dev, inode=info.st_ino)
    )


def _matches(path: Path, expected: str) -> bool:
    return (
        regular(path) and path.lstat().st_size < 4096 and path.read_text() == expected
    )


@dataclass(frozen=True)
class Lease:
    board: device.Device
    fd: int
    work: Path
    memory_mib: int
    vram_mib: int
    monitor: device.Monitor
    recovering: bool = False

    def confirm(self) -> Path:
        path, pending = _paths(self.board.uuid)
        _check_fd(path, self.fd)
        return pending

    def start(self) -> None:
        """Only after the project durably records the attempt and physical UUID."""
        pending = self.confirm()
        require(not os.path.lexists(pending), "GPU already awaiting reconciliation")
        require(not os.path.lexists(_proof(self.work)), "stale GPU process evidence")
        atomic(pending, _owner(self.work, self.board.uuid))
        self.before_launch()

    def before_launch(self) -> device.Usage:
        pending = self.confirm()
        require(
            _matches(pending, _owner(self.work, self.board.uuid)),
            "missing GPU ownership record",
        )
        require(
            self.monitor.identity() == self.board, "GPU visibility or identity changed"
        )
        device.disk(self.work, self.memory_mib)
        sample = self.monitor.sample()
        sample.admit(self.memory_mib, self.vram_mib)
        return sample

    def complete(self) -> None:
        """Release a persistent claim only after the process tree and GPU drain."""
        pending = self.confirm()
        expected = _owner(self.work, self.board.uuid)
        present = os.path.lexists(pending)
        require(
            not present or _matches(pending, expected),
            "GPU claim belongs to another attempt",
        )
        events = process_guard.verify(self.work)
        while True:
            drained = self._drain(events)
            with process_guard.control_lock(self.work) as folder:
                # Cancellation can arrive after verified exit, even between
                # clean samples. Discard the samples and settle the device
                # outside the control lock if a stop won that race.
                latest = process_guard.verify(self.work)
                if latest != events:
                    require(
                        [r for r in latest if r["event"] != "stop"] == events
                        and len(latest) == len(events) + 1,
                        "GPU supervision changed during cleanup",
                    )
                    events = latest
                    continue
                atomic(
                    folder / "gpu-drain",
                    encode(
                        dict(
                            device=self.board.record(),
                            final=drained[-1].record(),
                            clear=[u.record() for u in drained],
                            events=events,
                        )
                    ),
                )
                atomic(_proof(self.work), expected)
                break
        if present:
            require(_matches(pending, expected), "GPU claim changed during cleanup")
            pending.unlink()
            sync_dir(pending.parent)

    def _drain(
        self, events: list[process_guard.Event], *, assignment: str | None = None
    ) -> list[device.Usage]:
        require(self.monitor.identity() == self.board, "GPU changed during cleanup")
        require(
            all(
                r.get("device") == (assignment or self.board.uuid)
                for r in events
                if r["event"] == "starting"
            ),
            "supervised device differs from the recorded reservation",
        )
        # NVML process accounting may lag changes in the CUDA context.
        # Require successive clear samples with the same physical identity.
        # The worker can exit between the runner requesting a stop (e.g.
        # loss of telemetry) and the guardian delivering TERM. It still
        # needs the same clearance as a signalled worker. A cancellation
        # before launch has no owned process or CUDA context to drain.
        if any(r["event"] == "owned" for r in events) and any(
            r["event"] in ("stop", "term") for r in events
        ):
            ended = max(r["time_ns"] for r in events if r["event"] == "verified")
            elapsed = (time.time_ns() - ended) / 1e9
            require(elapsed >= 0, "invalid completion time for GPU supervisor")
            if elapsed < AFTER_KILL_S:
                # Recovery runs inside a short transaction. Keep the claim
                # until a subsequent check instead of sleeping under the lock.
                if self.recovering:
                    raise Busy("GPU accounting still settling after interruption")
                time.sleep(AFTER_KILL_S - elapsed)
        start = time.monotonic()
        drained: list[device.Usage] = []
        while len(drained) < 3:
            usage = self.monitor.sample()
            if usage.processes:
                drained.clear()
            else:
                drained.append(usage)
            if len(drained) >= 3:
                break
            if time.monotonic() - start >= 2.0:
                raise ValueError(
                    "GPU compute processes remain, reconciliation required"
                )
            time.sleep(0.05)
        return drained


_active: ContextVar[Lease | None] = ContextVar("local_device_lease", default=None)


@contextmanager
def reserve(
    work: Path, memory_mib: int, vram_mib: int, *, recover: str | None = None
) -> Iterator[Lease]:
    require(_active.get() is None, "nested GPU reservation")
    with device.Monitor() as nv:
        board = nv.device
        board.validate()
        if recover is not None:
            require(board.uuid == recover, "the recorded GPU is unavailable")
        path, pending = _paths(board.uuid, create=True)
        with locked(path, create=True, blocking=False) as fd:
            _check_fd(path, fd)
            if recover is None:
                if os.path.lexists(pending):
                    raise Busy("GPU awaiting owner reconciliation")
                _admit(nv.sample(), memory_mib, vram_mib)
                device.disk(work.parent, memory_mib)
            lease = Lease(
                board, fd, work, memory_mib, vram_mib, nv, recover is not None
            )
            token = _active.set(lease)
            try:
                yield lease
            finally:
                _active.reset(token)


def verify(work: Path, uuid: str) -> None:
    _, pending = _paths(uuid)
    expected = _owner(work, uuid)
    require(
        _matches(_proof(work), expected) and not os.path.lexists(pending),
        "GPU cleanup unconfirmed, reconcile the attempt",
    )
