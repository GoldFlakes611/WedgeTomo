"""Lease-holding parent of a single local process group. No project database access."""

import ctypes
import fcntl
import json
import os
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

GRACE_S = 2.0
POLL_S = 0.1
Event = dict[str, Any]


def controls(work: Path) -> Path:
    if not re.fullmatch("[a-f0-9]{32}", work.name):
        raise ValueError("unsafe process identity")
    folder = work.with_suffix(".processes")
    info = folder.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("unsafe process records")
    return folder


def event(work: Path, step: int, kind: str, **values: object) -> None:
    folder = controls(work)
    target = folder / f"{step}-{kind}.json"
    body = {
        "attempt": work.name,
        "step": step,
        "event": kind,
        "time_ns": time.time_ns(),
        **values,
    }
    tmp = folder / f".{os.getpid()}-{step}-{kind}.tmp"
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(body, f)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, target)
    finally:
        tmp.unlink()
    fd = os.open(folder, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def control_lock(work: Path) -> Iterator[Path]:
    """Serialize stop requests with the final installation of a GPU drain."""
    folder = controls(work)
    fd = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield folder
    finally:
        os.close(fd)


def request_stop(work: Path) -> None:
    with control_lock(work) as folder:
        # Cancellation remains a durable job decision even after all native
        # work is over. A drained attempt has no process left to stop.
        if (folder / "gpu-clean").exists():
            return
        try:
            event(work, 0, "stop")
        except FileExistsError:
            pass


def records(work: Path) -> list[Event]:
    result = []
    for p in controls(work).glob("*.json"):
        info = p.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
            raise ValueError("unsafe process evidence")
        data = json.loads(p.read_bytes())
        if (
            not isinstance(data, dict)
            or data.get("attempt") != work.name
            or type(data.get("step")) is not int
            or type(data.get("time_ns")) is not int
            or data.get("event")
            not in ("starting", "owned", "stop", "term", "kill", "verified")
            or (data["step"] == 0) != (data["event"] == "stop")
            or data["step"] < 0
            or p.name != f"{data['step']}-{data.get('event')}.json"
        ):
            raise ValueError("unrecognized process evidence")
        result.append(data)
    return sorted(result, key=lambda x: x["time_ns"])


def verify(work: Path) -> list[Event]:
    events = records(work)
    opened = {r["step"] for r in events if r["event"] == "starting"}
    closed = {
        r["step"] for r in events if r["event"] == "verified" and r.get("empty") is True
    }
    observed = {r["step"] for r in events if r["event"] != "stop"}
    if opened != closed or observed != opened:
        raise ValueError(
            "local process termination unconfirmed, inspect process records"
        )
    for step in observed:
        by_event = {r["event"]: r for r in events if r["step"] == step}
        leader = by_event.get("owned", {}).get("leader")
        if (
            ("owned" in by_event and (type(leader) is not int or leader <= 0))
            or any(
                by_event[k].get("leader") != leader
                for k in ("term", "kill", "verified")
                if k in by_event
            )
            or ("term" in by_event and not leader)
            or ("kill" in by_event and "term" not in by_event)
        ):
            raise ValueError(
                "local process identity unconfirmed, inspect process records"
            )
    return events


def adopt_orphans() -> None:
    if sys.platform == "linux":
        # PR_SET_CHILD_SUBREAPER applies only to this private helper process.
        if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "cannot supervise descendants")
    elif sys.platform != "darwin":
        raise ValueError("unsupported process ownership platform")


def descendants(group: int) -> bool:
    """Called with the session leader exited, still waitable and unreaped."""
    if sys.platform == "darwin":
        # libproc enumerates only this private group. Include the zombie leader
        # until verification is done, so no later process can reuse its ID.
        ids = (ctypes.c_int * 256)()
        lib = ctypes.CDLL(None, use_errno=True)
        n = lib.proc_listpgrppids(group, ids, ctypes.sizeof(ids))
        if n < 0:
            raise OSError(ctypes.get_errno(), "cannot inspect owned process group")
        if not n:
            # A failed enumeration cannot by itself establish an empty group.
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                return False
            raise ValueError("cannot verify owned group")
        return any(pid != group for pid in ids[:n])
    # A Linux subreaper inherits orphaned descendants. Reap them here, keeping
    # the leader waitable. Never signal a PID obtained from a file or this list.
    path = Path(f"/proc/self/task/{os.getpid()}/children")
    for value in path.read_text().split():
        child = int(value)
        if child != group:
            try:
                if os.waitpid(child, os.WNOHANG)[0] == 0:
                    return True
            except ChildProcessError:
                return True
    return any(int(pid) != group for pid in path.read_text().split())


def exited(pid: int) -> bool:
    waitid = getattr(os, "waitid", None)
    if waitid is None:
        raise ValueError("local supervision requires waitid with WNOWAIT")
    status = waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    return status is not None and status.si_pid == pid


def signal_owned(proc: subprocess.Popen[bytes], sig: signal.Signals) -> None:
    # This helper is the only waiter. WNOWAIT prevents leader PID reuse even
    # when an early-exiting leader leaves a TERM-resistant worker behind.
    if proc.returncode is not None:
        raise ValueError("process group no longer owned")
    if not exited(proc.pid):
        try:
            if os.getpgid(proc.pid) != proc.pid or os.getsid(proc.pid) != proc.pid:
                raise ValueError("process escaped owned session")
        except ProcessLookupError:
            if not exited(proc.pid):
                raise
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        if not exited(proc.pid):
            raise


def supervise(step: int, lease: int, deadline: float, argv: list[str]) -> None:
    work = Path.cwd()
    folder = controls(work)
    stop = folder / "0-stop.json"
    adopt_orphans()
    # The parent holds a second copy of the lease. A crash cannot expose
    # this attempt as idle while either supervisor or the native child lives.
    descriptors: tuple[int, ...] = (lease,)
    extra: Event = {}
    floor = 0
    if value := os.environ.pop("WEDGE_SPACE_FD", None):
        fd = int(value)
        if fd <= 2 or fd == lease or not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("unsafe storage lease descriptor")
        descriptors = (*descriptors, fd)
        floor = int(os.environ.pop("WEDGE_SPACE_FLOOR"))
        limit = int(os.environ.pop("WEDGE_SPACE_LIMIT"))
        # Constrain only this isolated supervisor and the workers it starts.
        # Never raise a limit set by the caller.
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        if soft == resource.RLIM_INFINITY or limit < soft:
            resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))
    if value := os.environ.pop("WEDGE_GPU_FD", None):
        for item in value.split(","):
            fd = int(item)
            if fd <= 2 or fd in descriptors or not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("unsafe GPU lease descriptor")
            descriptors = (*descriptors, fd)
        extra["device"] = os.environ["CUDA_VISIBLE_DEVICES"]
    event(work, step, "starting", guardian=os.getpid(), **extra)
    if stop.exists() or time.monotonic() > deadline:
        event(
            work,
            step,
            "verified",
            empty=True,
            exit=None,
            reason="cancelled before launch" if stop.exists() else "execution timeout",
        )
        return
    try:
        cwd = work / "sta-work" if os.environ.pop("WEDGE_STA_WORK", None) else work
        proc = subprocess.Popen(
            argv, cwd=cwd, start_new_session=True, pass_fds=descriptors
        )
    except OSError:
        event(
            work,
            step,
            "verified",
            empty=True,
            exit=None,
            reason="unable to launch child",
        )
        raise
    event(work, step, "owned", leader=proc.pid)
    term: float | None = None
    escalated = False
    reason = ""
    while True:
        done = exited(proc.pid)
        if done and not descendants(proc.pid):
            code = proc.wait()
            event(
                work,
                step,
                "verified",
                empty=True,
                leader=proc.pid,
                exit=code,
                reason=reason,
            )
            return
        now = time.monotonic()
        short = floor + (16 << 20) - shutil.disk_usage(work).free if floor else 0
        if term is None and (stop.exists() or now > deadline or done or short > 0):
            reason = (
                "execution timeout"
                if now > deadline
                else "cancelled"
                if stop.exists()
                else f"insufficient disk space, short by {short} bytes including reserve"
                if short > 0
                else "lingering child"
            )
            signal_owned(proc, signal.SIGTERM)
            term = time.monotonic()
            event(work, step, "term", leader=proc.pid, reason=reason)
        if term is not None and not escalated and now - term >= GRACE_S:
            signal_owned(proc, signal.SIGKILL)
            escalated = True
            event(work, step, "kill", leader=proc.pid, grace_s=now - term)
        time.sleep(POLL_S)


if __name__ == "__main__":
    os.umask(0o077)
    supervise(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4:])
