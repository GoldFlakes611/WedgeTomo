"""One sealed, single-command worker. Only standard library imports, no project API."""

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

Item = dict[str, Any]


def check(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(work: Path) -> dict[str, str]:
    result = {}
    for p in work.rglob("*"):
        check(not p.is_symlink(), "symlink in staging")
        if p.is_dir():
            continue
        check(p.is_file() and p.stat().st_nlink == 1, "unsafe staged file")
        result[p.relative_to(work).as_posix()] = sha(p)
    return result


def write_new(path: Path, item: Item) -> None:
    # Never overwrite an earlier launch or final receipt, even on a requeue.
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(item, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.link(tmp, path)
    tmp.unlink()
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stop(folder: Path, index: int) -> bool:
    return (folder / f"stop-{index}").exists()


def verify_inputs(task: Item, work: Path, executables: dict[Path, str]) -> None:
    """Check the sealed inputs before submission and again at worker startup."""

    def check_program(path: Path, expected: str) -> None:
        if path not in executables:
            check(
                path.is_file() and os.access(path, os.X_OK), "inaccessible executable"
            )
            executables[path] = sha(path)
        check(executables[path] == expected, "executable changed")

    check(inventory(work) == task["inputs"], "input manifest differs")
    program = Path(task["argv"][0])
    check_program(program, task["executable"])
    if task["native_binary"] is not None:
        real = program.parent / "realbin" / program.name
        binary = real if task["engine"] == "imod" and real.is_file() else program
        check_program(binary, task["native_binary"])


def invoke(
    task: Item, folder: Path, index: int, work: Path, log: Path, *, fixed: bool
) -> tuple[int, str]:
    verify_inputs(task, work, {})
    argv = task["argv"]
    if stop(folder, index):
        return 125, "cancelled before worker launch"
    source = work / "tilt.in" if task["engine"] == "imod" else Path(os.devnull)
    deadline = time.monotonic() + task["timeout_s"]
    with source.open("rb") as inp, log.open("xb") as out:
        process = subprocess.Popen(
            argv,
            stdin=inp,
            stdout=out,
            stderr=subprocess.STDOUT,
            cwd=work,
            env={**task["env"], "HOME": str(work)},
        )
        detail = ""
        try:
            while True:
                try:
                    return process.wait(timeout=0.2), detail
                except subprocess.TimeoutExpired:
                    # Slurm owns active single jobs and individual array elements.
                    # A selected step inside a shared allocation must cooperate
                    # without stopping that allocation or any siblings.
                    if fixed and stop(folder, index):
                        detail = "task cancelled"
                    elif time.monotonic() > deadline:
                        detail = "task execution timeout"
                    if detail:
                        process.terminate()
                        try:
                            process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            process.kill()
                        return process.wait(), detail
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            os.fsync(out.fileno())


def cluster_name() -> str:
    reported = os.environ.get("SLURM_CLUSTER_NAME")
    if reported == "wtlab":
        return reported
    # On the isolated Noble build batch and step environments can both say
    # "(null)". Only trust the observed lab's protected Slurm configuration.
    check(
        reported == "(null)"
        and os.uname().nodename == "wtlab"
        and Path("/sys/block/vda/serial").read_text().strip() == "WTLAB",
        "wrong worker cluster",
    )
    config = Path("/etc/slurm/slurm.conf")
    item = config.lstat()
    check(
        stat.S_ISREG(item.st_mode)
        and item.st_uid == 0
        and not item.st_mode & 0o022
        and re.findall(r"(?m)^ClusterName=(\S+)", config.read_text()) == ["wtlab"],
        "unverified local cluster",
    )
    return "wtlab"


def execute(folder: Path, spec: Item, digest: str, index: int) -> int:
    check(0 <= index < len(spec["tasks"]), "index outside frozen mapping")
    task = spec["tasks"][index]
    env = os.environ
    work = folder.parent / task["attempt"]
    check(work.resolve(strict=True) == work and work.is_dir(), "invalid stage")
    fixed = spec["mode"] == "fixed"
    array = spec["mode"] == "array"
    check(
        (
            env.get("SLURM_ARRAY_TASK_ID") == str(index)
            if array
            else "SLURM_ARRAY_TASK_ID" not in env
        ),
        "unexpected array identity",
    )
    start = {
        "token": spec["token"],
        "spec_sha256": digest,
        "index": index,
        "attempt": task["attempt"],
        "series": task["series"],
        "job": task["job"],
        "input": task["input"],
        "definition": task["definition"],
        "cluster": cluster_name(),
        "cluster_env": env["SLURM_CLUSTER_NAME"],
        "uid": os.getuid(),
        "scheduler_id": int(
            env["SLURM_ARRAY_JOB_ID"] if array else env["SLURM_JOB_ID"]
        ),
        "raw": int(env["SLURM_JOB_ID"]),
        "node": env["SLURMD_NODENAME"],
        "step": env.get("SLURM_STEP_ID", "batch"),
        "devices": env.get("SLURM_STEP_GPUS" if fixed else "SLURM_JOB_GPUS", ""),
        "visible": env.get("CUDA_VISIBLE_DEVICES", ""),
        "started_ns": time.time_ns(),
    }
    write_new(folder / f"started-{index}.json", start)
    log = work / "run.log"
    code, detail = invoke(task, folder, index, work, log, fixed=fixed)
    finished = time.time_ns()
    write_new(
        folder / f"result-{index}.json",
        {
            **start,
            "finished_ns": finished,
            "exit": code,
            "detail": detail,
            "files": inventory(work),
            "log": sha(log) if log.exists() else None,
        },
    )
    return 0 if not code and not detail else 1


def steps(path: Path, spec: Item, digest: str) -> int:
    """Place independent steps into explicit single-host slots. Keep siblings alive."""
    hostlist = subprocess.check_output(
        ["/usr/bin/scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
        text=True,
        timeout=10,
    ).splitlines()
    check(
        len(hostlist) == len(set(hostlist)) == spec["nodes"]
        and all(re.fullmatch("wt[12]", n) for n in hostlist),
        "unexpected allocation",
    )
    slots = (hostlist * spec["slots"])[: spec["limit"]]
    check(len(slots) == spec["limit"], "not enough allocated slots")
    queue = iter(range(len(spec["tasks"])))

    def run(node: str) -> None:
        for index in queue:
            attempt = spec["tasks"][index]["attempt"]
            if stop(path.parent, index):
                write_new(
                    path.parent / f"step-{index}.json",
                    {
                        "index": index,
                        "attempt": attempt,
                        "skipped": True,
                        "spec_sha256": digest,
                        "scheduler_id": int(os.environ["SLURM_JOB_ID"]),
                        "ended_ns": time.time_ns(),
                    },
                )
                continue
            devices = spec["gpus"]
            command = [
                "/usr/bin/srun",
                "--exact",
                "--exclusive",
                "--mpi=none",
                "--nodes=1",
                "--ntasks=1",
                "--cpus-per-task=1",
                f"--nodelist={node}",
                f"--mem={spec['memory_mib']}M",
                f"--job-name=wt-{attempt}",
                f"--gres=gpu:{devices}" if devices else "--gres=none",
                sys.executable,
                "-I",
                "-m",
                "wedgetomo.slurm_worker",
                str(path),
                digest,
                str(index),
            ]
            # Per-step receipts distinguish an unsuccessful element from an
            # allocation failure. Do not turn one bad task into sibling loss.
            result = subprocess.run(command)
            write_new(
                path.parent / f"step-{index}.json",
                {
                    "index": index,
                    "attempt": attempt,
                    "exit": result.returncode,
                    "ended_ns": time.time_ns(),
                },
            )

    with ThreadPoolExecutor(max_workers=len(slots)) as workers:
        list(workers.map(run, slots))
    return 0


def main(args: list[str]) -> int:
    os.umask(0o077)
    path = Path(args[0])
    check(
        path.is_absolute()
        and path.resolve(strict=True) == path
        and path.is_file()
        and path.stat().st_nlink == 1,
        "invalid manifest path",
    )
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check(digest == args[1], "changed submission specification")
    spec = json.loads(raw)
    target = spec["token"]
    if len(args) == 3 and spec["mode"] == "fixed":
        target = spec["tasks"][int(args[2])]["attempt"]
    check(
        os.getuid() == spec["uid"] != 0
        and cluster_name() == "wtlab"
        and os.environ.get("SLURM_JOB_NAME") == "wt-" + target
        and path.parent.name == spec["token"]
        and os.environ.get("SLURM_RESTART_COUNT", "0") == "0",
        "unexpected Slurm launch",
    )
    if spec["mode"] == "fixed" and len(args) == 2:
        return steps(path, spec, digest)
    check((len(args) == 3) == (spec["mode"] == "fixed"), "wrong worker mode")
    index = int(
        args[2] if len(args) == 3 else os.environ.get("SLURM_ARRAY_TASK_ID", "0")
    )
    return execute(path.parent, spec, digest, index)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
