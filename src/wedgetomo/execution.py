"""Immutable process plans. Child processes run outside database transactions."""

import hashlib
import os
import platform
import select
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from . import __version__, diagnostics, process_guard, storage
from .bundle import parse_json
from .fields import Block
from .geometry import require
from .jobs import PRIMARY, Config
from .science import Execution as ScientificExecution
from .science import Member, Missing, Pin, Resource, Source
from .storage import Record, digest, encode, one, regular, transaction, verified

if TYPE_CHECKING:
    from . import sta_reservation
    from .gpu_lease import Lease
    from .gpu_run import Capture as DeviceCapture
    from .pixelio import GeneratedStack
    from .sta_activity import Capture as ActivityCapture


def probe_plan(config: Config, attempt: str) -> Record:
    p = config.effective()
    argv = [
        sys.executable,
        "-I",
        "-m",
        "wedgetomo.worker",
        attempt,
        p["behavior"],
        str(p["delay_s"]),
        config.input or "-",
    ]
    return {
        "commands": [argv],
        "outputs": [["result.json"]],
        "software": {"python": platform.python_version(), "wedgetomo": __version__},
    }


@dataclass(frozen=True)
class Payload:
    """Validated scientific values, kept out of command plans and process logs."""

    members: tuple[Member, ...]
    blocks: dict[str, Block]
    missing: tuple[Missing, ...] = ()
    transferred_from: tuple[Source, ...] = ()
    upstream: tuple[ScientificExecution, ...] = ()
    upstream_pins: tuple[tuple[Pin, ...], ...] = ()
    upstream_outputs: tuple[tuple[Resource, ...], ...] = ()
    execution: ScientificExecution | None = None


@dataclass(frozen=True)
class Product:
    kind: str
    metadata: Record
    files: dict[str, Path]
    payload: Payload | None = None
    hashes: dict[str, str] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        for role, path in self.files.items():
            require(regular(path), f"unsafe output {role}")
            self.hashes[role] = digest(path)


@dataclass
class Execution:
    root: Path
    attempt: str
    directory: Path
    lease: int
    plan: Record
    deadline: float
    index: int = 0
    receipts: dict[str, tuple[int, int, int, str]] = field(default_factory=dict)

    captured: bytearray = field(default_factory=bytearray)
    validated_output: str | None = None
    gpu: "Lease | None" = None
    sta_group: "sta_reservation.Reservation|None" = None
    device_evidence: list[Record] = field(default_factory=list)
    expected: dict[str, "str | GeneratedStack"] = field(default_factory=dict)
    work_fd: int | None = None
    next_audit: float = 0.0
    bound_files: dict[Path, storage.FileVersion] = field(default_factory=dict)
    sta_external: dict[str, Path] = field(default_factory=dict)

    def bind_stack(self, path: Path, stack: "GeneratedStack") -> None:
        self.expected[path.relative_to(self.directory).as_posix()] = stack

    def control(self, name: str, contents: bytes) -> None:
        with (self.directory / name).open("xb") as output:
            output.write(contents)
        self.expected[name] = hashlib.sha256(contents).hexdigest()

    def log_text(self) -> str:
        return self.captured.decode(errors="replace")

    def check_log(self) -> None:
        path = self.directory / "run.log"
        require(
            regular(path) and path.read_bytes() == self.captured,
            "stale or damaged live log",
        )

    def append(self, data: bytes) -> None:
        if self.work_fd is not None:
            from .job_budget import LOG

            require(
                len(self.captured) + len(data) <= LOG, f"job log exceeds {LOG} bytes"
            )
        self.captured.extend(data)
        path = self.directory / "run.log"
        require(regular(path), "unsafe log")
        with os.fdopen(
            os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW), "ab"
        ) as log:
            log.write(data)

    def seal(self, name: str) -> tuple[int, int, int, str]:
        p = self.directory / name
        require(
            regular(p) and p.resolve().is_relative_to(self.directory),
            f"missing or unsafe {name}",
        )
        status = p.stat()
        expected = self.expected.get(name)
        if expected is None or isinstance(expected, str):
            value = digest(p)
            require(
                expected is None or expected == value,
                f"staged input changed before execution: {name}",
            )
        else:
            value = expected.digest(p)
        return status.st_ino, status.st_mtime_ns, status.st_ctime_ns, value

    def check_receipts(self) -> None:
        for path, stamp in self.bound_files.items():
            require(storage.version(path) == stamp, f"bound input changed: {path.name}")
        for name, receipt in self.receipts.items():
            require(
                self.seal(name) == receipt,
                f"staged file changed after process exit: {name}",
            )

    def check(self) -> None:
        if time.monotonic() > self.deadline:
            raise ValueError("execution timeout")
        self.check_capacity()
        with transaction(self.root) as db:
            state = one(db, "SELECT state FROM attempts WHERE id=?", self.attempt)[0]
            require(state == "running", "cancelled or superseded attempt")

    def check_capacity(self, *, final: bool = False) -> None:
        if self.work_fd is None:
            return
        from .job_budget import monitor

        now = time.monotonic()
        audit = final or now >= self.next_audit
        monitor(self.directory, self.plan["work_budget"], audit=audit)
        if audit:
            self.next_audit = now + 1.0

    def _preflight(self) -> None:
        # Previously seen files and new worker inputs must all still exist.
        # Hash each one just once, including when advancing a multi-step job.
        pending = self.receipts.keys() | self.expected.keys()
        for file in self.directory.rglob("*"):
            if self.plan.get("sta_workspace") and file.is_relative_to(
                self.directory / "sta-work"
            ):
                # Native managers update job-local tables between calls. Their
                # pinned inputs are checked separately using bound_files.
                continue
            require(not file.is_symlink(), "unsafe staging symlink")
            name = file.relative_to(self.directory).as_posix()
            if file.is_file() and name != "run.log":
                current = self.seal(name)
                require(
                    self.receipts.setdefault(name, current) == current,
                    f"staged file changed before execution: {name}",
                )
                pending.discard(name)
        if pending:
            raise ValueError(f"missing staged input before execution: {min(pending)}")
        self.expected.clear()

    def run(
        self, stdin: Path | None = None, *, native_env: dict[str, str] | None = None
    ) -> str:
        self.check()
        argv = self.plan["commands"][self.index]
        outputs = self.plan["outputs"][self.index]
        self._preflight()
        for name in outputs:
            require(not (self.directory / name).exists(), f"stale staged output {name}")
        self.index += 1
        self.check_log()
        self.append((f"\nAttempt {self.attempt}\n$ " + encode(argv) + "\n").encode())
        start = len(self.captured)
        # The child cannot write or seek in the visible log. Pipe backpressure
        # bounds outstanding text even when a native tool writes unexpectedly fast.
        reader, writer = os.pipe()
        with (
            os.fdopen(reader, "rb", buffering=0) as incoming,
            os.fdopen(writer, "wb") as stream,
        ):
            os.set_blocking(reader, False)

            def drain() -> None:
                for _ in range(16):
                    data = incoming.read(65536)
                    if not data:
                        return
                    self.append(data)

            require(
                ("gpu" in self.plan) == (self.gpu is not None),
                "GPU reservation and command plan disagree",
            )
            env = {**diagnostics.environment(), "HOME": str(self.directory)}
            if native_env is not None:
                require(
                    self.plan.get("sta_workspace"), "expected private STA workspace"
                )
                local = self.directory / "sta-work"
                require(
                    local.is_dir() and not local.is_symlink(), "missing STA workspace"
                )
                env.update(native_env)
                env.update(
                    HOME=str(local / ".home"),
                    TMPDIR=str(local / ".tmp"),
                    WEDGE_STA_WORK="1",
                )
                self.check_receipts()
            capture: DeviceCapture | ActivityCapture | None = None
            descriptors: tuple[int, ...] = (self.lease,)
            if self.work_fd is not None:
                descriptors = (*descriptors, self.work_fd)
                env["WEDGE_SPACE_FD"] = str(self.work_fd)
                env["WEDGE_SPACE_FLOOR"] = str(self.plan["work_budget"]["reserve"])
                env["WEDGE_SPACE_LIMIT"] = str(self.plan["work_budget"]["growth"])
            if self.gpu is not None:
                from . import gpu_run, profiles

                capture = gpu_run.Capture(
                    self.gpu,
                    self.index,
                    profiles.get(self.plan["gpu"]["profile"]),
                    self.plan["resources"]["timeout_s"],
                )
                capture.after_staging(self.check)
                env.update(capture.begin(argv))
                descriptors = (*descriptors, self.gpu.fd)
                self.check()
                self.check_receipts()
            if self.sta_group and self.index in self.sta_group.steps:
                from . import sta_activity

                require(
                    native_env
                    and env["CUDA_VISIBLE_DEVICES"] == self.sta_group.binding.visible,
                    "STA device allocation changed",
                )
                capture = sta_activity.Capture(
                    self.sta_group, self.index, self.plan["sta_gpu"]
                )
                env.update(capture.begin(argv))
                descriptors = (*descriptors, *self.sta_group.descriptors)
                self.check()
            with (stdin or Path(os.devnull)).open("rb") as inp:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        str(Path(process_guard.__file__).resolve()),
                        str(self.index),
                        str(self.lease),
                        str(self.deadline),
                        *argv,
                    ],
                    cwd=self.directory,
                    env=env,
                    stdin=inp,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=descriptors,
                )
            try:
                next_check = time.monotonic()
                next_sample = next_check + 0.01
                while proc.poll() is None:
                    if select.select([reader], [], [], 0.01 if capture else 0.1)[0]:
                        drain()
                    if proc.poll() is not None:
                        break
                    now = time.monotonic()
                    if capture and now >= next_sample:
                        capture.sample()
                        next_sample = now + 0.01
                    if now >= next_check:
                        self.check()
                        next_check = now + 0.09
            except BaseException:
                if proc.poll() is None:
                    process_guard.request_stop(self.directory)
                proc.wait()
                raise
            finally:
                drain()
            verified = [
                r
                for r in process_guard.verify(self.directory)
                if r["step"] == self.index and r["event"] == "verified"
            ]
            require(
                proc.returncode == 0 and len(verified) == 1, "local supervisor failed"
            )
            received = verified[0]
            require(not received["reason"], received["reason"])
            require(
                received["exit"] == 0, f"{Path(argv[0]).name} exited {received['exit']}"
            )
            if capture is not None:
                self.device_evidence.append(
                    capture.finish(proc.pid, received["leader"])
                )
        self.check_receipts()
        for name in outputs:
            self.receipts[name] = self.seal(name)
        text = self.captured[start:].decode(errors="replace")
        self.append(
            (
                "\nVerified outputs "
                + encode({name: self.receipts[name][-1] for name in outputs})
                + "\n"
            ).encode()
        )
        self.check_log()
        return text


def stage_probe(ctx: Execution, c: Config) -> None:
    if c.effective()["behavior"] != "checksum":
        return
    if not c.input:
        raise ValueError("checksum probe requires an input")
    inherited = ctx.plan["inherited"]
    role = PRIMARY.get(inherited["kind"])
    if not role:
        raise ValueError("input lacks a supported primary product")
    with transaction(ctx.root, reading=True) as db:
        original = verified(ctx.root, db, c.input, role)
    copy = ctx.directory / "input.bin"
    with original.open("rb") as src, copy.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    copy.chmod(0o400)
    require(digest(copy) == inherited["digests"][role], "input changed during staging")


def probe(ctx: Execution, c: Config) -> Product:
    files = {"run.log", "result.json"}
    expected: Record = {
        "attempt": ctx.attempt,
        "input": c.input or "-",
        "sum": sum([3, 8]),
    }
    if c.effective()["behavior"] == "checksum":
        files.add("input.bin")
        inherited = ctx.plan["inherited"]
        expected["input_sha256"] = inherited["digests"][PRIMARY[inherited["kind"]]]
    log = ctx.run()
    require(
        f"probe started {ctx.attempt}\nprobe finished\n" == log,
        "missing probe completion",
    )
    path = ctx.directory / "result.json"
    require(
        {p.name for p in ctx.directory.iterdir()} == files and regular(path),
        "incomplete or unexpected output",
    )
    data = parse_json(path.read_text())
    require(
        isinstance(data, dict) and type(data.get("sum")) is int and data == expected,
        "wrong or stale result",
    )
    return Product("probe", data, {"result.json": path})
