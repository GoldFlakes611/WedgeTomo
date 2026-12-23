"""Owner-only local control over a private Unix socket. No network or shell."""

import contextlib
import os
import socket
import sqlite3
import stat
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import Field

from . import batches, jobs, local_queue, scheduler
from .bundle import Strict, parse_json
from .geometry import require
from .lane import Batch, Identity
from .local_queue import Coordinator, Limits
from .storage import Record, encode, local, locked, regular, sync_dir, uid, within

ENDPOINT = "master.address"


class Endpoint(Strict):
    format: Literal["wedge.master/1"] = "wedge.master/1"
    device: int
    inode: int
    created_ns: int
    address: str = Field(pattern=r"^/tmp/wedge-[a-f0-9]{32}/control$")

    @classmethod
    def bound(cls, listener: socket.socket) -> "Endpoint":
        address = listener.getsockname()
        info = Path(address).lstat()
        return cls(
            address=address,
            device=info.st_dev,
            inode=info.st_ino,
            created_ns=info.st_ctime_ns,
        )

    def remove_stale_socket(self) -> None:
        path = Path(self.address)
        with contextlib.suppress(FileNotFoundError):
            parent = path.parent.lstat()
            if (
                not stat.S_ISDIR(parent.st_mode)
                or parent.st_uid != os.geteuid()
                or parent.st_mode & 0o077
            ):
                return
            info = path.lstat()
            if (
                stat.S_ISSOCK(info.st_mode)
                and info.st_uid == os.geteuid()
                and (info.st_dev, info.st_ino, info.st_ctime_ns)
                == (self.device, self.inode, self.created_ns)
            ):
                path.unlink()
                with contextlib.suppress(OSError):
                    path.parent.rmdir()


def read_endpoint(path: Path) -> Endpoint:
    require(regular(path), "missing or unsafe master address")
    info = path.lstat()
    require(
        info.st_uid == os.geteuid()
        and info.st_mode & 0o077 == 0
        and info.st_size < 1024,
        "unexpected master address permissions or size",
    )
    raw = path.read_text(encoding="utf8")
    endpoint = Endpoint.model_validate(parse_json(raw))
    require(endpoint.model_dump_json() == raw, "unrecognized master address record")
    return endpoint


@contextlib.contextmanager
def publish_endpoint(home: Path, endpoint: Endpoint) -> Iterator[None]:
    """Under the installation lease, replace only a recognized stale record."""
    path = home / ENDPOINT
    if os.path.lexists(path):
        original = path.lstat()
        previous = read_endpoint(path)
        # Do not disturb a live listener even if someone removed its lock file.
        with socket.socket(socket.AF_UNIX) as check:
            check.settimeout(1)
            try:
                check.connect(previous.address)
            except (FileNotFoundError, ConnectionRefusedError):
                pass
            else:
                raise ValueError("existing master socket still active")
        require(
            os.path.samestat(original, path.lstat())
            and read_endpoint(path) == previous,
            "master address changed during restart",
        )
        previous.remove_stale_socket()
        path.unlink()
    payload = endpoint.model_dump_json().encode()
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        sync_dir(home)
        try:
            yield
        finally:
            # Keep the file open so a replacement cannot reuse its inode.
            with contextlib.suppress(FileNotFoundError):
                if (
                    regular(path)
                    and os.path.samestat(path.lstat(), os.fstat(stream.fileno()))
                    and path.stat().st_size == len(payload)
                    and path.read_bytes() == payload
                ):
                    path.unlink()
                    sync_dir(home)


@contextlib.contextmanager
def control_socket(instance: str) -> Iterator[socket.socket]:
    directory = Path("/tmp") / ("wedge-" + instance)
    directory.mkdir(mode=0o700)
    path = directory / "control"
    try:
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(path))
            identity = path.lstat()
            try:
                listener.listen()
                listener.settimeout(0.1)
                yield listener
            finally:
                with contextlib.suppress(FileNotFoundError):
                    if stat.S_ISSOCK(identity.st_mode) and os.path.samestat(
                        identity, path.lstat()
                    ):
                        path.unlink()
    finally:
        # Never recursively delete another file placed alongside the socket.
        with contextlib.suppress(OSError):
            directory.rmdir()


class Command(Strict):
    action: Literal[
        "status",
        "pause",
        "resume",
        "drain",
        "stop",
        "enqueue",
        "cancel",
        "submit",
        "batch_cancel",
        "snapshot",
        "consume",
        "reset",
        "edit",
        "recheck",
        "detach",
        "cancel_stop",
    ]
    project: str | None = None
    numbers: list[int] = Field(default_factory=list)
    memory_mib: int = Field(default=256, gt=0, lt=2**63)
    retry: bool = False
    spec: Batch | None = None
    config: jobs.Config | Identity | None = None
    batch: Identity | None = None
    expected: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


def private(home: Path) -> None:
    local(home)
    stat = home.stat()
    require(
        home.is_dir() and stat.st_uid == os.geteuid() and not stat.st_mode & 0o077,
        "master needs an owner-only home directory (mode 0700)",
    )


def authenticate(conn: socket.socket) -> None:
    """Check kernel-supplied peer credentials in both directions."""
    if sys.platform == "darwin":
        version, user = struct.unpack_from(
            "=II", conn.getsockopt(0, socket.LOCAL_PEERCRED, 128)
        )
        require(version == 0, "unsupported peer credential format")
    elif sys.platform == "linux":
        _, user, _ = struct.unpack(
            "=iII", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
    else:
        raise ValueError("unsupported local socket platform")
    require(user == os.geteuid(), "unauthorized master peer")


def receive(conn: socket.socket, limit: int) -> Record:
    with conn.makefile("rb") as stream:
        message = stream.readline(limit + 1)
    require(
        len(message) <= limit and message.endswith(b"\n"),
        "incomplete or oversized master message",
    )
    data = parse_json(message.decode())
    if not isinstance(data, dict):
        raise ValueError("expected a master object")
    return data


def online(home: Path) -> bool:
    """Check the installation lease, never the last PID or stale socket path."""
    lock = home / "master.lock"
    if not regular(lock):
        return False
    try:
        with locked(lock, blocking=False):
            return False
    except BlockingIOError:
        return True


def request(home: Path, command: Command) -> Record:
    home = home.resolve(strict=True)
    private(home)
    if command.action == "status" and not online(home):
        return {"health": "offline", "stale_address": (home / ENDPOINT).exists()}
    endpoint = read_endpoint(home / ENDPOINT)
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(15)
        conn.connect(endpoint.address)
        authenticate(conn)
        conn.sendall((command.model_dump_json() + "\n").encode())
        response = receive(conn, 16 * 1024 * 1024)
    if "error" in response:
        raise ValueError(response["error"])
    return response


def handle(
    coordinator: Coordinator,
    project: str,
    instance: str,
    command: Command,
    monitor: scheduler.Monitor,
) -> Record:
    root = coordinator.root
    action = command.action
    if action in ("reset", "edit"):
        require(command.project == str(root), "wrong project for this master")
        require(len(command.numbers) == 1, "expected a single job")
        if action == "reset":
            from .reset import reset

            return reset(root, command.numbers[0], apply=True)
        if command.config is None:
            raise ValueError("missing job configuration")
        return jobs.change(root, command.numbers[0], command.config)
    if action in ("snapshot", "consume"):
        from . import subsets

        require(command.project == str(root), "wrong project for this master")
        if not command.batch:
            raise ValueError("expected batch or snapshot ID")
        if action == "snapshot":
            return subsets.freeze(root, command.batch, command.numbers)
        return subsets.consume(root, command.batch)
    if action in ("submit", "batch_cancel", "recheck"):
        require(command.project == str(root), "wrong project for this master")
        if action == "submit":
            if not command.spec or not command.expected:
                raise ValueError("missing batch or preview")
            require(not coordinator.stopping, "master is stopping")
            outcome = batches.submit(
                root, command.spec, command.expected, retry_of=command.batch
            )
        elif action == "batch_cancel":
            if not command.batch or len(command.numbers) > 1:
                raise ValueError("expected batch and optional job")
            outcome = batches.cancel(
                root, command.batch, command.numbers[0] if command.numbers else None
            )
        else:
            outcome = scheduler.recheck(root, command.batch)
        monitor.wake()
        return outcome
    if action in ("enqueue", "cancel"):
        require(command.project == str(root), "wrong project for this master")
        if action == "cancel":
            require(len(command.numbers) == 1, "expected one job to cancel")
            monitor.wake()
            return jobs.cancel(root, command.numbers[0])
        return {
            "tickets": coordinator.submit(
                command.numbers, command.memory_mib, command.retry
            )
        }
    if action in ("stop", "detach", "cancel_stop"):
        if action == "cancel_stop":
            scheduler.cancel_all(root)
            monitor.wake()
        if action == "detach":
            coordinator.detach = True
        coordinator.stopping = True
    elif action in ("pause", "drain", "resume"):
        coordinator.pause(action != "resume")
    records = local_queue.entries(root)
    for record in records:
        if (
            record["state"] == "queued"
            and record["memory_mib"] > coordinator.limits.memory_mib
        ):
            record["blocked"] = "exceeds current memory budget"
        elif record["state"] == "queued":
            if record.get("gpus", 0) > coordinator.limits.gpus:
                record["blocked"] = "physical GPU disabled by current master"
            elif record.get("gpus", 0) and coordinator.pending_gpu:
                record["blocked"] = "GPU awaiting owner reconciliation"
            elif record["ticket"] in coordinator.deferred:
                record["blocked"] = coordinator.deferred[record["ticket"]][1]
    scheduled = scheduler.summary(root)
    waiting = [r for r in scheduled["active"] if r["sent_ns"] or r["cancelling"]]
    return {
        "slurm": scheduled,
        "instance": instance,
        "pid": os.getpid(),
        "project": project,
        "root": str(root),
        "lane": "local",
        "limits": coordinator.limits.model_dump(),
        "health": "reconciling"
        if coordinator.unresolved or any(r["error"] for r in waiting)
        else "ready",
        "unresolved": coordinator.unresolved,
        "pending_gpu": sorted(coordinator.pending_gpu),
        "dispatch": "stopping"
        if coordinator.stopping
        else "paused"
        if coordinator.paused
        else "enabled",
        "active": list(coordinator.work),
        "reserved_mib": sum(m for _, m, _ in coordinator.work.values()),
        "reserved_gpus": sum(g for _, _, g in coordinator.work.values()),
        "drained": not coordinator.work
        and not coordinator.unresolved
        and not waiting
        and not monitor.future,
        "detaching": coordinator.detach,
        "requests": records,
    }


def serve(home: Path, root: Path, limits: Limits, paused: bool) -> None:
    os.umask(0o077)
    private(home)
    require(
        root.stat().st_uid == os.geteuid(), "project must belong to the master owner"
    )
    require(not within(home, root), "master home must be outside project")
    require(
        limits.cpus <= (os.cpu_count() or 1), "CPU budget exceeds local logical CPUs"
    )
    instance = uid()
    # The short private runtime path avoids platform-dependent sun_path truncation.
    with (
        locked(home / "master.lock", create=True, blocking=False),
        control_socket(instance) as listener,
        publish_endpoint(home, Endpoint.bound(listener)),
        local_queue.own(root) as project,
        ThreadPoolExecutor(max_workers=limits.slots) as pool,
        ThreadPoolExecutor(max_workers=1) as observer,
    ):
        coordinator = Coordinator(root, limits, pool, paused)
        monitor = scheduler.Monitor(root, observer)
        print(
            encode(
                {
                    "instance": instance,
                    "project": project,
                    "pid": os.getpid(),
                    "root": str(root),
                }
            ),
            flush=True,
        )
        while True:
            coordinator.tick()
            monitor.tick(coordinator.paused or coordinator.stopping, coordinator.detach)
            if (
                coordinator.stopping
                and not coordinator.work
                and not coordinator.processes_uncertain
                and monitor.future is None
                and (coordinator.detach or not monitor.pending)
            ):
                return
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            with conn:
                conn.settimeout(2)
                try:
                    authenticate(conn)
                    command = Command.model_validate(receive(conn, 256 * 1024))
                    reply = handle(coordinator, project, instance, command, monitor)
                except (
                    ValueError,
                    OSError,
                    sqlite3.Error,
                    subprocess.SubprocessError,
                    RecursionError,
                    OverflowError,
                ) as exc:
                    reply = {"error": str(exc)}
                # A client disconnect must never unwind the coordinator.
                with contextlib.suppress(OSError, UnicodeError):
                    conn.sendall((encode(reply) + "\n").encode())


def start(home: Path, root: Path, limits: Limits, paused: bool = False) -> Record:
    home = home.resolve()
    root = root.resolve(strict=True)
    require(not within(home, root), "master home must be outside project")
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    private(home)
    require(type(paused) is bool, "paused must be boolean")
    env = {
        **os.environ,
        **dict.fromkeys(
            (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ),
            "1",
        ),
    }
    with tempfile.NamedTemporaryFile(
        dir=home, prefix="master-", suffix=".log", delete=False
    ) as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-P",
                "-m",
                "wedgetomo.master",
                str(home),
                str(root),
                limits.model_dump_json(),
                encode(paused),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=log,
            start_new_session=True,
            env=env,
        )
    assert process.stdout is not None
    with process.stdout:
        line = process.stdout.readline()
    if not line:
        process.wait()
        reason = Path(log.name).read_text(errors="replace").strip().splitlines()
        detail = reason[-1] if reason else f"exit {process.returncode}"
        raise ValueError(f"master failed to start ({detail}), see {log.name}")
    result: Record = parse_json(line.decode())
    return {**result, "log": log.name}


def foreground(home: Path, root: Path, job: int, retry: bool) -> Record:
    """Wait for precisely the requested ticket. Never replay an indeterminate call."""
    command = Command(
        action="enqueue", project=str(root.resolve()), numbers=[job], retry=retry
    )
    ticket = request(home, command)["tickets"][0]
    while True:
        for row in local_queue.entries(root):
            if row["ticket"] == ticket:
                if row.get("report_pending") or row["state"] in (
                    "queued",
                    "running",
                    "cancelling",
                ):
                    break
                require(
                    row["number"] is not None, row["detail"] or "request did not start"
                )
                return {
                    "job": job,
                    "attempt": ticket,
                    "number": row["number"],
                    "state": row["state"],
                    "detail": row["detail"],
                    **({"revision": row["revision"]} if row["revision"] else {}),
                    **{k: row[k] for k in local_queue.REPORT_FIELDS if k in row},
                }
        if not online(home):
            raise ValueError(f"master stopped, inspect ticket {ticket} before retrying")
        time.sleep(0.1)


if __name__ == "__main__":
    serve(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Limits.model_validate_json(sys.argv[3]),
        parse_json(sys.argv[4]),
    )
