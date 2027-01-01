"""One supervised manager and its serial delegates, in a private work area.

Run with Python -I. The package supervisor owns this process group. Record
the child's actual arguments and exit even if a generated shell script masks
an error. A caller can stop the entire tree using normal job cancellation.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_DEVICE_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "CUDA_CACHE_DISABLE",
    "CUDA_INJECTION64_PATH",
    "WEDGE_TRACE_ATTEMPT",
    "WEDGE_TRACE_DIR",
)


def _lease() -> int:
    fd = int(os.environ["WEDGE_RELION_GPU_FD"])
    if fd <= 2 or not stat.S_ISREG(os.fstat(fd).st_mode):
        raise ValueError("missing guarded RELION device lease")
    return fd


def _save(path: Path, value: object) -> None:
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, allow_nan=False)
        f.write("\n")


def _ctffind5(data: bytes, stem: str) -> bytes:
    """Only the two observed 5.0.2 dialogues for single summed projections."""
    fields = data.split(b"\n")
    if fields[-1] != b"" or len(fields) not in (20, 23):
        raise ValueError("unexpected CTFFIND 5.0.2 response count or line ending")
    fields.pop()
    phase = len(fields) == 22
    numbers = fields[2:12] + [fields[15]] + fields[17:-2]
    if (
        fields[1] != (stem + ".ctf").encode("ascii")
        or fields[12] != b"no"
        or fields[13] not in (b"yes", b"no")
        or fields[14] != b"yes"
        or fields[16] != (b"yes" if phase else b"no")
        or fields[-2:] != [b"no", b"no"]
        or not all(
            re.fullmatch(rb"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", field)
            for field in numbers
        )
    ):
        raise ValueError("unexpected CTFFIND 5.0.2 controls or tilt requested")
    # During phase search 5.0.2 skips tilt. The two final answers disable
    # thickness and expert mode. Otherwise the last expert answer is missing.
    return data if phase else data + b"no\n"


def _stdin(task: Path, ctffind5: bool = False) -> bytes:
    data = sys.stdin.buffer.read(65537)
    if not 0 < len(data) <= 65536:
        raise ValueError("missing or excessive CTFFIND answers")
    image = data.splitlines()[0].decode("ascii")
    match = re.fullmatch(r"(ctf/images/v[0-9]{4})(?:_win)?\.mrc", image)
    if not match or not (task / image).is_file():
        raise ValueError("unexpected CTFFIND input")
    stem = match[1]
    with (task / f"{stem}.manager.stdin").open("xb") as f:
        f.write(data)
    worker = _ctffind5(data, stem) if ctffind5 else data
    with (task / f"{stem}.worker.stdin").open("xb") as f:
        f.write(worker)
    return worker


def _child(root: Path, config: dict[str, Any], name: str, arguments: list[str]) -> int:
    task = root / "task"
    binary = config["executables"][name]
    env = config["children"][name]
    descriptors: tuple[int, ...] = ()
    if name == "AreTomo2":
        # Only this child can see the device and load the CUPTI observer.
        descriptors = (_lease(),)
        env.update({k: os.environ["WEDGE_RELION_" + k] for k in _DEVICE_KEYS})
        if "NVIDIA_VISIBLE_DEVICES" in os.environ:
            env["NVIDIA_VISIBLE_DEVICES"] = os.environ["NVIDIA_VISIBLE_DEVICES"]
    prepared = None
    if name == "ctffind":
        ctffind5 = config.get("ctffind5", False)
        if ctffind5 and arguments:
            raise ValueError("expected CTFFIND 5.0.2 summed-image dialogue")
        prepared = _stdin(task, ctffind5)
    if name == "batchruntomo":
        if len(arguments) != 8 or arguments[0] != "-DirectiveFile":
            raise ValueError("expected a single Etomo directive")
        path = Path(arguments[1])
        with path.open("rb") as f:
            data = f.read(1024 * 1024 + 1)
        if not 0 < len(data) <= 1024 * 1024:
            raise ValueError("expected bounded, nonempty alignment directive")
        with (task / "etomo.adoc").open("xb") as f:
            f.write(data)
    start = time.monotonic_ns()
    with subprocess.Popen(
        [binary, *arguments],
        env=env,
        pass_fds=descriptors,
        stdin=subprocess.PIPE if prepared is not None else None,
    ) as process:
        process.communicate(input=prepared)
    row = dict(
        program=name,
        arguments=arguments,
        pid=process.pid,
        exit=process.returncode,
        elapsed_ns=time.monotonic_ns() - start,
    )
    with (root / "relion-work" / "calls.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(row) + "\n")
    return process.returncode if process.returncode >= 0 else 128 - process.returncode


def _aliases(root: Path, config: dict[str, Any]) -> None:
    folder = root / "relion-work" / "bin"
    folder.mkdir()
    for name in config["children"]:
        alias = folder / name
        command = [sys.executable, "-I", str(Path(__file__).resolve()), str(root), name]
        alias.write_text(
            "#!/bin/sh\nexec " + shlex.join(command) + ' "$@"\n', encoding="utf8"
        )
        alias.chmod(0o700)


def _manager(root: Path, config: dict[str, Any]) -> int:
    work = root / "relion-work"
    task = root / "task"
    _aliases(root, config)
    path = work / "calls.jsonl"
    path.touch(exist_ok=False)
    command = config["command"]
    argv = [config["executables"][command["program"]], *command["arguments"]]
    env = config["environment"]
    descriptors: tuple[int, ...] = ()
    if "AreTomo2" in config["children"]:
        descriptors = (_lease(),)
        env["WEDGE_RELION_GPU_FD"] = str(descriptors[0])
        env.update({"WEDGE_RELION_" + k: os.environ[k] for k in _DEVICE_KEYS})
        if "NVIDIA_VISIBLE_DEVICES" in os.environ:
            env["NVIDIA_VISIBLE_DEVICES"] = os.environ["NVIDIA_VISIBLE_DEVICES"]
    start = time.monotonic_ns()
    with subprocess.Popen(
        argv, env=env, cwd=task, pass_fds=descriptors, stdin=subprocess.DEVNULL
    ) as manager:
        code = manager.wait()
    elapsed = time.monotonic_ns() - start
    calls = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    _save(task / "trace.json", calls)
    for row in calls:
        if row["exit"] != 0:
            print(
                f"RELION child {row['program']} exited {row['exit']}", file=sys.stderr
            )
            return 1
    if code != 0:
        print(f"{command['program']} exited {code}", file=sys.stderr)
        return 1
    if [row["program"] for row in calls] != config["expected"]:
        raise ValueError("missing or unexpected RELION child program")
    for name in config["image_links"]:
        link = task / "ctf" / name
        if not link.is_symlink() or link.resolve(strict=True) != task / name:
            raise ValueError("RELION delegated the wrong image to CTFFIND")
        link.unlink()
    _save(
        root / "relion-complete.json",
        dict(
            manager=command["program"],
            pid=manager.pid,
            exit=code,
            elapsed_ns=elapsed,
            delegates=len(calls),
            image_links=config["image_links"],
        ),
    )
    return 0


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path.cwd()
    config = json.loads((root / "relion-run.json").read_bytes())
    if len(argv) > 1:
        return _child(root, config, argv[2], argv[3:])
    return _manager(root, config)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
