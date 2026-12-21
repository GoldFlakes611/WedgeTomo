"""Deterministic child for lifecycle verification. No project or scientific access."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    token, mode, delay, parent = sys.argv[1:]
    if mode == "resistant":
        # Disposable ownership test. This child deliberately closes the
        # attempt lease and ignores TERM, remaining in the parent's group.
        read, ready = os.pipe()
        with subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-c",
                "import os,signal,sys,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
                "os.write(int(sys.argv[1]),b'R');time.sleep(float(sys.argv[2]))",
                str(ready),
                delay,
            ],
            pass_fds=(ready,),
        ) as child:
            os.close(ready)
            with os.fdopen(read, "rb") as pipe:
                if pipe.read(1) != b"R":
                    return 24
            print(f"probe started {token}", flush=True)
            if child.wait() != 0:
                return 25
    else:
        print(f"probe started {token}", flush=True)
        time.sleep(float(delay))
    if mode == "fail":
        return 23
    if mode == "incomplete":
        return 0
    data: dict[str, object] = {
        "attempt": token if mode != "stale" else "previous",
        "input": parent,
        "sum": 11 if mode != "wrong" else 12,
    }
    if mode == "checksum":
        with Path("input.bin").open("rb") as source:
            data["input_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    with Path("result.json").open("x") as f:
        json.dump(data, f)
    if mode == "extra":
        Path("unexpected").touch(exist_ok=False)
    print("probe finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
