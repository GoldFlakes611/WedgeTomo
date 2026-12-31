"""Create sealed worker manifests. Revalidate their staged products at the master."""

import math
import os
import re
import shlex
import shutil
import signal
import sys
import time
from pathlib import Path

from . import diagnostics, jobs, runner, slurm_worker
from .batches import reserve_bytes
from .bundle import parse_json
from .execution import Execution, probe, stage_probe
from .geometry import require
from .lane import Batch, private_path
from .placement import Pool
from .storage import Record, digest, encode, regular, sync_dir, transaction


def folder(root: Path, token: str) -> Path:
    require(re.fullmatch("[0-9a-f]{32}", token), "invalid submission ID")
    return runner.directory(root, token)


def write_once(path: Path, data: str) -> None:
    with path.open("x", encoding="utf8") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o400)
    sync_dir(path.parent)


def cancellation(root: Path, token: str, index: int) -> None:
    directory = folder(root, token)
    private_path(directory)
    path = directory / f"stop-{index}"
    if not path.exists():
        try:
            write_once(path, token)
        except FileExistsError:
            pass
    require(regular(path) and path.read_text() == token, "changed stop marker")


def _check_workspace(root: Path, request: Batch) -> None:
    private_path(root)
    require(
        shutil.disk_usage(root).free >= reserve_bytes(request),
        "insufficient staging space",
    )


def stage(
    root: Path, token: str, request: Batch, tasks: list[Record], capacity: Pool
) -> Record:
    settings = request.settings(capacity)
    _check_workspace(root, request)
    path = folder(root, token)
    path.mkdir(mode=0o700)
    private_path(path)
    manifest = path / "manifest.json"
    plan = settings["preview"]
    spec: Record = {
        "token": token,
        "uid": os.geteuid(),
        "mode": settings["mode"],
        "nodes": settings["nodes_per_allocation"],
        "limit": plan["concurrency_ceiling"],
        "slots": plan["slots_per_node"],
        "memory_mib": request.request.task.memory_mib,
        "gpus": request.request.task.gpus,
        "tasks": [],
    }
    executables: dict[str, str] = {}
    for i, (task, member) in enumerate(zip(tasks, request.members, strict=True)):
        snapshot = parse_json(task["snapshot"])
        c = jobs.Config.model_validate(snapshot["requested"])
        lane = snapshot["slurm"]
        attempt = task["attempt"]
        require(
            (lane["index"], lane["token"], lane["series"], snapshot["attempt"], c.kind)
            == (i, token, member.series, attempt, request.request.task.engine)
            and member.job == task["job"]
            and task["idx"] == i
            and task["series"] == member.series
            and lane["request"] == request.request.model_dump()
            and lane["site"] == request.site.model_dump(),
            "immutable task mapping mismatch",
        )
        work = runner.directory(root, attempt)
        work.mkdir(mode=0o700)
        if c.kind == "probe":
            stage_probe(Execution(root, attempt, work, -1, snapshot, math.inf), c)
        else:
            from .native import stage_reconstruction

            stage_reconstruction(
                Execution(root, attempt, work, -1, snapshot, math.inf), c
            )
        for p in work.rglob("*"):
            if p.is_file():
                require(regular(p), "unsafe staged input")
                p.chmod(0o400)
                with p.open("rb") as f:
                    os.fsync(f.fileno())
        sync_dir(work)
        argv = snapshot["commands"][0]
        require(
            len(snapshot["commands"]) == 1
            and Path(argv[0]).is_absolute()
            and os.access(argv[0], os.X_OK),
            "missing executable or unsupported command plan",
        )
        if argv[0] not in executables:
            executables[argv[0]] = digest(Path(argv[0]))
        software = {}
        if c.kind != "probe":
            program = Path(argv[0])
            software = snapshot["software"][program.name]
            require(
                software["path"] == str(program)
                and software["sha256"] == executables[str(program)],
                "planned executable changed before staging",
            )
        spec["tasks"].append(
            {
                "attempt": attempt,
                "series": member.series,
                "job": member.job,
                "input": c.input,
                "definition": lane["definition"],
                "engine": c.kind,
                "inputs": slurm_worker.inventory(work),
                "argv": argv,
                "executable": executables[argv[0]],
                "native_binary": software.get("binary_sha256"),
                "env": diagnostics.environment()
                if c.kind != "probe"
                else {"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
                "timeout_s": c.resources.timeout_s,
            }
        )
    write_once(manifest, encode(spec))
    sync_dir(path.parent)
    return invocation(path, token, settings, digest(manifest))


def invocation(path: Path, token: str, settings: Record, checksum: str) -> Record:
    """Regenerate a saved invocation after a pause, including the interpreter path."""
    manifest = path / "manifest.json"
    argv = [
        *settings["sbatch"],
        f"--job-name=wt-{token}",
        f"--comment=wt-{token}",
        f"--chdir={path}",
        f"--output={path}/slurm-%A_%a.log",
    ]
    # This shell has exactly one command with constant switches and shell-quoted
    # paths. No job parameter, series name or site option enters the script.
    script = (
        "#!/bin/sh\numask 077\nexec "
        + shlex.join(
            [
                sys.executable,
                "-I",
                "-m",
                "wedgetomo.slurm_worker",
                str(manifest),
                checksum,
            ]
        )
        + "\n"
    )
    return {
        "settings": settings,
        "argv": argv,
        "spec_sha256": checksum,
        "script": script,
    }


def read_file(path: Path) -> Record:
    require(
        regular(path) and path.stat().st_size <= 8 * 1024**2,
        "missing or unsafe worker record",
    )
    value = parse_json(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("malformed worker record")
    return value


def recheck(
    root: Path, token: str, request: Batch, tasks: list[Record], checksum: str
) -> None:
    """A paused or recovered submission may have outlived its inputs."""
    _check_workspace(root, request)
    directory = folder(root, token)
    private_path(directory)
    manifest = directory / "manifest.json"
    require(
        regular(manifest) and digest(manifest) == checksum, "staging manifest changed"
    )
    spec = read_file(manifest)
    executables: dict[Path, str] = {}
    for task, item in zip(tasks, spec["tasks"], strict=True):
        if task["ended"]:
            continue
        require(item["attempt"] == task["attempt"], "staged attempt changed")
        work = runner.directory(root, task["attempt"])
        private_path(work)
        slurm_worker.verify_inputs(item, work, executables)
        # A task can pin an entire revision while copying only some of its
        # artifacts. A sealed work directory alone cannot verify that promise.
        if task["input"] is not None:
            snapshot = parse_json(task["snapshot"])
            config = jobs.Config.model_validate(snapshot["requested"])
            with transaction(root, reading=True) as db:
                require(
                    config.input == task["input"]
                    and runner.inherited(root, db, config) == snapshot["inherited"],
                    "pinned inputs changed before submission",
                )


def check_resources(
    resources: str, cpus: int, memory: int, gpus: int, nodes: int
) -> None:
    pairs = [x.split("=", 1) for x in resources.split(",")]
    values = {k: v for k, v in pairs}
    require(len(values) == len(pairs), "duplicate allocated resource")
    mem = re.fullmatch(r"([0-9]+)([MG])", values.get("mem", ""))
    require(
        mem
        and int(mem[1]) * (1024 if mem[2] == "G" else 1) == memory
        and values.get("cpu") == str(cpus)
        and values.get("node") == str(nodes)
        and values.get("gres/gpu", "0") == str(gpus),
        "allocated resources differ from request",
    )


def allocation(record: Record, settings: Record) -> None:
    n = settings["nodes_per_allocation"]
    host = settings["per_node"]
    check_resources(
        record["resources"],
        n * host["cpus"],
        n * host["memory_mib"],
        n * host["gpus"],
        n,
    )


def step_recorded(root: Path, task: Record) -> bool:
    """Look for signs of a step after the allocation stopped unexpectedly."""
    path = folder(root, task["token"])
    private_path(path)
    for prefix in ("started", "result", "step"):
        try:
            (path / f"{prefix}-{task['idx']}.json").lstat()
        except FileNotFoundError:
            continue
        return True
    return False


def skipped_step(
    root: Path, task: Record, call: Record, account: Record
) -> Record | None:
    """Absence from sacct alone can never establish a skipped step."""
    path = folder(root, task["token"])
    i = task["idx"]
    report = path / f"step-{i}.json"
    marker = path / f"stop-{i}"
    if not task["requested_ns"] or not report.exists():
        return None
    private_path(path)
    data = read_file(report)
    if data.get("skipped") is not True:
        return None
    require(
        regular(marker)
        and marker.read_text() == task["token"]
        and data["index"] == i
        and data["attempt"] == task["attempt"]
        and str(data["scheduler_id"]) == account["id"]
        and data["spec_sha256"] == call["spec_sha256"]
        and digest(path / "manifest.json") == call["spec_sha256"]
        and task["requested_ns"] <= data["ended_ns"] <= time.time_ns()
        and int(account["start"]) <= data["ended_ns"] // 10**9 <= int(account["end"])
        and not (path / f"started-{i}.json").exists()
        and not (path / f"result-{i}.json").exists(),
        "inconsistent skipped step",
    )
    return data


def verify_worker(
    root: Path,
    task: Record,
    call: Record,
    account: Record,
    step: Record | None,
    *,
    stopped: bool = False,
) -> Record:
    path = folder(root, task["token"])
    private_path(path)
    spec = path / "manifest.json"
    require(
        regular(spec) and digest(spec) == call["spec_sha256"], "changed worker manifest"
    )
    saved = read_file(spec)
    i = task["idx"]
    item = saved["tasks"][i]
    launch = read_file(path / f"started-{i}.json")
    result = read_file(path / f"result-{i}.json")
    plan = parse_json(task["snapshot"])
    expected = {
        "token": task["token"],
        "index": i,
        "series": task["series"],
        "job": task["job"],
        "attempt": task["attempt"],
        "input": task["input"],
        "spec_sha256": call["spec_sha256"],
        "definition": plan["slurm"]["definition"],
        "uid": os.geteuid(),
        "cluster": "wtlab",
        "scheduler_id": int(account["id"].split("_")[0]),
        "raw": int(account["raw"]),
    }
    require(
        all(encode(launch.get(k)) == encode(v) for k, v in expected.items())
        and all(encode(result.get(k)) == encode(v) for k, v in launch.items())
        and item["attempt"] == task["attempt"]
        and item["argv"] == plan["commands"][0]
        and result["index"] == i
        and result["series"] == task["series"],
        "wrong series, input or launch receipt",
    )
    if stopped:
        marker = path / f"stop-{i}"
        require(
            task["requested_ns"]
            and task["requested_ns"] <= result["finished_ns"]
            and regular(marker)
            and marker.read_text() == task["token"]
            and type(result["exit"]) is int
            and (
                (
                    result["detail"] == "cancelled before worker launch"
                    and result["exit"] == 125
                )
                or (
                    result["detail"] == "task cancelled"
                    and step
                    and result["exit"] in (-signal.SIGTERM, -signal.SIGKILL)
                )
            ),
            "no verified worker cancellation",
        )
    else:
        require(
            type(result["exit"]) is int
            and result["exit"] == 0
            and result["detail"] == "",
            "worker did not complete successfully",
        )
    # Slurm records cancellation on the allocation before finishing teardown
    # of its steps. The worker can still acknowledge its own stop in that gap.
    teardown = (
        stopped and step is not None and account["state"].split()[0] == "CANCELLED"
    )
    end = int(account["end"])
    if teardown:
        assert step is not None
        require(
            int(account["start"])
            <= int(step["start"])
            <= result["started_ns"] // 10**9
            <= end,
            "unverified stop during allocation teardown",
        )
        end = int(step["end"])
    require(
        type(result["started_ns"]) is int
        and type(result["finished_ns"]) is int
        and call["sent_ns"]
        <= result["started_ns"]
        <= result["finished_ns"]
        <= time.time_ns()
        and int(account["start"])
        <= result["started_ns"] // 10**9
        <= result["finished_ns"] // 10**9
        <= end,
        "stale or reordered worker times",
    )
    settings = parse_json(call["settings"])
    allocation(account, settings)
    node = result["node"]
    require(
        node in {"wt1", "wt2"}
        and (node == account["nodes"] or account["nodes"] in ("wt[1-2]", "wt1,wt2")),
        "unexpected worker node",
    )
    devices = result["devices"].split(",") if result["devices"] else []
    require(
        len(devices) == len(set(devices)) == saved["gpus"]
        and all(d in ("0", "1", "2", "3") for d in devices),
        "incorrect simulated GPU assignment",
    )
    if saved["mode"] == "fixed":
        require(
            step
            and step["id"] == f"{account['id']}.{result['step']}"
            and step["state"] == ("FAILED" if stopped else "COMPLETED")
            and step["exit"] == ("1:0" if stopped else "0:0")
            and step["name"] == "wt-" + task["attempt"]
            and step["nodes"] == node,
            "unexpected or failed step",
        )
        assert step is not None
        check_resources(step["resources"], 1, saved["memory_mib"], saved["gpus"], 1)
        receipt = path / f"step-{i}.json"
        # A cancelled batch process may never return from srun. Require
        # the receipt for every publication and reject conflicting receipts.
        if not teardown or os.path.lexists(receipt):
            report = read_file(receipt)
            require(
                report["index"] == i
                and report["attempt"] == task["attempt"]
                and type(report["exit"]) is int
                and (report["exit"] != 0) == stopped,
                "unexpected or failed step receipt",
            )
    else:
        require(
            result["step"] == "batch"
            and account["id"]
            == str(expected["scheduler_id"])
            + (f"_{i}" if saved["mode"] == "array" else ""),
            "wrong scheduler element",
        )
    if stopped:
        return result
    work = runner.directory(root, task["attempt"])
    private_path(work)
    actual = slurm_worker.inventory(work)
    require(
        result["files"] == actual
        and actual.get("run.log") == result["log"]
        and all(actual.get(k) == v for k, v in item["inputs"].items())
        and set(actual) == set(item["inputs"]) | set(plan["outputs"][0]) | {"run.log"},
        "worker files missing, stale or changed",
    )
    return result


class Collected(Execution):
    """Replay the recorded invocation through the same validators, never execute it again."""

    def append(self, data: bytes) -> None:
        self.captured.extend(data)

    def check_log(self) -> None:
        self.check_receipts()

    def run(
        self, stdin: Path | None = None, *, native_env: dict[str, str] | None = None
    ) -> str:
        require(native_env is None, "STA execution needs the local project runner")
        self.check()
        require(
            self.index == 0 and len(self.plan["commands"]) == 1,
            "unexpected replay command",
        )
        self.index += 1
        self.check_receipts()
        argv = self.plan["commands"][0]
        data = (self.directory / "run.log").read_bytes()
        outputs = {key: self.receipts[key][-1] for key in self.plan["outputs"][0]}
        self.append((f"\nAttempt {self.attempt}\n$ " + encode(argv) + "\n").encode())
        self.append(data)
        self.append(("\nVerified outputs " + encode(outputs) + "\n").encode())
        self.check_receipts()
        return data.decode(errors="replace")


def publish(root: Path, task: Record, evidence: Record) -> Record:
    result = evidence["worker"]
    work = runner.directory(root, task["attempt"])
    plan = parse_json(task["snapshot"])
    c = jobs.Config.model_validate(plan["requested"])
    ctx = Collected(root, task["attempt"], work, -1, plan, math.inf)
    ctx.receipts = {key: ctx.seal(key) for key in result["files"]}
    require(
        {k: v[-1] for k, v in ctx.receipts.items()} == result["files"],
        "staged bytes changed",
    )
    if c.kind == "probe":
        product = probe(ctx, c)
    else:
        from . import native

        interval = (result["started_ns"] // 10**9, result["finished_ns"] // 10**9)
        product = native.execute(ctx, c, interval=interval)
    return runner._commit(ctx, c, product, scheduler=evidence)
