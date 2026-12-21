"""Run the two-researcher CLI exercise inside an otherwise idle, disposable wtlab."""

import argparse
import hashlib
import json
import os
import pwd
import random
import re
import subprocess
import time
from pathlib import Path


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def log(event, **kwargs):
    print(json.dumps({"at_ns": time.time_ns(), "event": event, **kwargs}), flush=True)


def queue():
    rows = subprocess.check_output(
        ["/usr/bin/squeue", "-r", "-h", "-o", "%i|%u|%j|%k|%T|%r|%N|%V|%S|%b"],
        text=True,
        timeout=10,
    ).splitlines()
    log("squeue", rows=rows)
    return [line.split("|") for line in rows]


def wait_for(get, ready, limit=450):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        value = get()
        if ready(value):
            return value
        time.sleep(1)
    raise TimeoutError("inspect batch status and squeue before proceeding")


class Client:
    """The driver orchestrates as guest root. All scientific and CLI calls drop privileges."""

    def __init__(self, user, source, name):
        self.user = user
        self.home = Path("/home") / user
        self.source = self.home / source / "scripts/stage3"
        self.dest = self.home / name
        self.root = self.dest / "project"
        self.config = self.dest / "home"
        self.bin = self.home / "venv/bin"
        account = pwd.getpwnam(user)
        check(
            account.pw_uid > 0 and Path(account.pw_dir) == self.home,
            "unexpected test account",
        )

    def run(self, *args, data="", deny=False):
        argv = list(map(str, args))
        start = time.time_ns()
        result = subprocess.run(
            [
                "/usr/sbin/runuser",
                "-u",
                self.user,
                "--",
                "/usr/bin/env",
                "-i",
                "HOME=" + str(self.home),
                "USER=" + self.user,
                "LOGNAME=" + self.user,
                "PATH=" + str(self.bin) + ":/usr/bin:/bin",
                "WEDGE_HOME=" + str(self.config),
                "OPENBLAS_NUM_THREADS=1",
                "OMP_NUM_THREADS=1",
                "LC_ALL=C.UTF-8",
                "TZ=UTC",
                *argv,
            ],
            cwd="/",
            timeout=120,
            capture_output=True,
            text=True,
            input=data,
        )
        log(
            "command",
            user=self.user,
            argv=argv,
            start_ns=start,
            rc=result.returncode,
            stderr=result.stderr[:1600],
            stdout=result.stdout[:600] if not deny else "",
        )
        if deny:
            check(
                result.returncode != 0
                and not result.stdout
                and re.search(
                    r"permission denied|access/permission denied|not permitted|access denied|invalid user id",
                    result.stderr,
                    re.I,
                ),
                "expected an explicit permission denial",
            )
        else:
            result.check_returncode()
        return result.stdout

    def cli(self, *args):
        return json.loads(self.run("wedge", *args))

    def put(self, name, content):
        path = self.dest / name
        self.run(
            "python",
            "-I",
            "-c",
            "import sys; open(sys.argv[1],'x').write(sys.stdin.read())",
            path,
            data=json.dumps(content),
        )
        return path

    def read(self, path):
        return self.run("/bin/cat", path)

    def setup(self, seed, tasks, delay, first, parallel):
        r = json.loads(
            self.run(
                "python",
                "-I",
                self.source / "probe_batch.py",
                self.dest,
                "--seed",
                seed,
                "--tasks",
                tasks,
                "--parallel",
                parallel,
                "--delay",
                delay,
                "--first-delay",
                first,
            )
        )
        self.project = r["id"]
        self.order = r["order"]
        self.setup_spec = json.loads(self.read(self.dest / "batch.json"))
        return self.cli("master", "start", self.root)

    def submit(self, path):
        preview = self.cli("batch", "preview", self.root, path, "--live")
        reply = self.cli("batch", "submit", self.root, path)
        log("submitted", user=self.user, settings=preview["settings"], **reply)
        return reply

    def status(self, batch, history=False):
        result = self.cli(
            "batch", "status", self.root, batch, *(["--history"] if history else [])
        )
        log(
            "status",
            user=self.user,
            batch=batch,
            counts=result["counts"],
            succeeded=result["succeeded"],
            outstanding=result["outstanding"],
            tasks=[
                [
                    t["job"],
                    t["idx"],
                    t["group"],
                    t["phase"],
                    t["scheduler_id"],
                    t["error"],
                ]
                for t in result["tasks"]
            ],
        )
        check(
            result["project"] == self.project
            and sum(result["counts"].values()) == result["expected"],
            "mixed project or counts",
        )
        return result

    def terminal(self, batch):
        return wait_for(lambda: self.status(batch), lambda r: not r["outstanding"])

    def audit(self, batch, path):
        data = self.status(batch, True)
        raw = self.run(
            "python",
            "-I",
            self.source / "audit_probes.py",
            self.dest,
            "-",
            "--request",
            path,
            data=json.dumps(data),
        )
        for line in raw.splitlines():
            log("independent", user=self.user, **json.loads(line))
        return data

    def restart(self, old, delay):
        state = self.cli("master", "stop", "--now")
        check(
            state["instance"] == old["instance"] and state["detaching"], "wrong master"
        )
        time.sleep(delay)
        queue()
        new = self.cli("master", "start", self.root)
        check(
            new["instance"] != old["instance"] and new["project"] == old["project"],
            "restart identity",
        )
        log("restart", user=self.user, previous=old, detached=state["slurm"], new=new)
        return new


def private_challenge(a, b, submission):
    token = "wt-" + submission["submission"]
    rows = wait_for(
        queue,
        lambda rows: sum(r[4] == "RUNNING" and r[2] == token for r in rows) >= 2,
        45,
    )
    identity = next(
        r[0]
        for r in rows
        if r[1] == "wta"
        and r[2] == r[3] == token
        and r[4] == "RUNNING"
        and r[0].endswith("_0")
    )
    check(re.fullmatch("[1-9][0-9]*_0", identity), "missing active test element")
    b.run("/usr/bin/scancel", identity, deny=True)
    check(
        any(r[0] == identity and r[4] == "RUNNING" and r[2] == token for r in queue()),
        "unrelated task no longer active",
    )
    b.run("wedge", "--home", a.config, "master", "status", deny=True)
    b.run("wedge", "job", "logs", a.root, a.order[0], deny=True)
    return identity


def later_spec(b):
    value = b.setup_spec
    members = value["members"]
    # Run the short competitor first. In a second request give a fast result
    # time to publish before the long second task and the pending siblings.
    small = {
        **value,
        "request": {**value["request"], "tasks": 1},
        "members": members[-1:],
    }
    rest = {
        **value,
        "request": {**value["request"], "tasks": len(members) - 1},
        "members": [members[1], members[0], *members[2:-1]],
    }
    return b.put("small.json", small), b.put("rest.json", rest), rest


def recovery(b, instance, rest_path, rest, rng):
    submit = b.submit(rest_path)
    batch = submit["batch"]
    before = wait_for(
        lambda: b.status(batch),
        lambda r: r["succeeded"] == 1 and r["counts"]["running"] == 1,
        90,
    )
    selected = rng.choice(rest["members"][2:])
    time.sleep(rng.uniform(0.1, 2.5))
    queue()
    start = time.time_ns()
    ack = b.cli("batch", "cancel", b.root, batch, "--job", selected["job"])
    received = time.time_ns()
    check(len(ack["cancelling"]) == 1, "expected one durable cancellation")
    task, when = next(iter(ack["cancelling"].items()))
    check(
        start <= when <= ack["acknowledged_ns"] <= received,
        "missing cancellation acknowledgement",
    )
    snap = b.cli("batch", "snapshot", b.root, batch)
    subset = snap["snapshot"]
    check(
        not snap["complete"] and len(snap["products"]) == 1 and snap["missing"],
        "no live partial collection",
    )
    check(b.cli("batch", "inspect", b.root, subset) == snap, "snapshot changed")
    exp = b.dest / "export"
    b.cli("batch", "export", b.root, subset, exp)
    product = next(iter(snap["products"].values()))
    data = b.read(exp / product["revision"] / "result.json")
    check(
        hashlib.sha256(data.encode()).hexdigest() == product["artifacts"]["result.json"]
        and json.loads(data)["attempt"] == product["attempt"],
        "corrupt export",
    )
    jobs = b.cli("batch", "consume", b.root, subset)["consumers"]
    check(
        len(jobs) == 1 and jobs[0]["input"] == product["revision"], "wrong pinned input"
    )
    downstream = b.cli("job", "run", b.root, jobs[0]["job"])
    check(downstream["state"] == "succeeded", "failed checksum job")
    result = json.loads(
        b.read(b.root / "objects" / downstream["revision"] / "result.json")
    )
    check(
        result["input"] == product["revision"]
        and result["input_sha256"] == product["artifacts"]["result.json"],
        "wrong downstream product",
    )
    live = b.status(batch)
    check(live["counts"]["running"] == 1, "sibling ended before snapshot consumption")
    queue()
    b.restart(instance, rng.uniform(0.3, 3))
    check(
        b.cli("batch", "inspect", b.root, subset) == snap, "snapshot changed on restart"
    )
    partial = b.terminal(batch)
    stopped = [t for t in partial["tasks"] if t["state"] == "cancelled"]
    check(
        len(stopped) == 1
        and stopped[0]["attempt"] == task
        and stopped[0]["job"] == selected["job"]
        and partial["succeeded"] == partial["expected"] - 1,
        "collateral cancellation",
    )
    log(
        "cancellation",
        task=task,
        batch=batch,
        request_ns=start,
        durable_ns=when,
        ack_ns=ack["acknowledged_ns"],
        received_ns=received,
        verified_ns=stopped[0]["verified_ns"],
        snapshot=subset,
        downstream=downstream,
        earlier=before["counts"],
    )
    updated = {
        **rest["request"],
        "tasks": 1,
        "wall_time_s": 360,
        "task": {**rest["request"]["task"], "memory_mib": 192},
    }
    resources = b.put("retry.json", updated)
    retry = ("batch", "retry", b.root, batch, "--resources", resources)
    dry = b.cli(*retry, "--dry-run")
    check(
        [t["job"] for t in dry["members"]] == [selected["job"]],
        "unexpected retry scope",
    )
    again = b.cli(*retry)
    check(again["tasks"] == 1 and again["round"] == 2, "duplicate retry")
    check(b.terminal(batch)["complete"], "incomplete retry")
    final = b.audit(batch, rest_path)
    check(
        b.cli("batch", "inspect", b.root, subset) == snap,
        "late arrival changed snapshot",
    )
    for x, y in zip(partial["tasks"], final["tasks"], strict=True):
        if x["state"] == "succeeded":
            check(
                x["revision"] == y["revision"] and x["attempt"] == y["attempt"],
                "lost previous result",
            )
        else:
            check(
                x["attempt"] != y["attempt"]
                and y["number"] == x["number"] + 1
                and final["submissions"][-1]["settings"]["per_node"]["memory_mib"]
                == 192,
                "retry did not use a new attempt with new resources",
            )
    return final


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("source", help="installed source directory name within each home")
    p.add_argument("name", help="fresh directory name within each home")
    p.add_argument("--seed", type=int, default=71821)
    p.add_argument(
        "--tasks", type=int, default=14, help="12 to 100 probes in the longer array"
    )
    args = p.parse_args()
    check(
        os.getuid() == os.geteuid() == 0
        and os.uname().nodename == "wtlab"
        and Path("/sys/block/vda/serial").read_text().strip() == "WTLAB"
        and [n.name for n in Path("/sys/class/net").iterdir()] == ["lo"],
        "disposable guest only",
    )
    check(
        12 <= args.tasks <= 100
        and all(
            re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]{0,48}", v)
            for v in (args.source, args.name)
        ),
        "bad exercise settings",
    )
    os.umask(0o077)
    os.environ.clear()
    os.environ.update(PATH="/usr/bin:/bin", LC_ALL="C", TZ="UTC")
    check(not queue(), "start from idle nodes")
    rng = random.Random(args.seed)
    log("settings", **vars(args))
    a, b = [Client(user, args.source, args.name) for user in ("wta", "wtb")]
    start_a = a.setup(args.seed, args.tasks, 4, rng.randrange(23, 30), 2)
    start_b = b.setup(args.seed, 6, 2, rng.randrange(50, 59), 1)
    check(start_a["project"] != start_b["project"], "shared project")
    small, other, rest = later_spec(b)
    long = a.submit(a.dest / "batch.json")
    early = b.submit(small)
    target = private_challenge(a, b, long)
    a.restart(start_a, rng.uniform(0.5, 3.5))
    check(a.status(long["batch"])["outstanding"], "array did not outlive restart")
    check(b.terminal(early["batch"])["complete"], "competing job failed")
    b.audit(early["batch"], small)
    check(a.terminal(long["batch"])["complete"], "array failed after restart")
    audited = a.audit(long["batch"], a.dest / "batch.json")
    check(
        any(t["job"] == b.order[-1] for t in audited["tasks"]), "no shared job number"
    )
    b.run(
        "/bin/cat",
        a.root / "objects" / audited["tasks"][0]["revision"] / "result.json",
        deny=True,
    )
    got = recovery(b, start_b, other, rest, rng)
    for client in (a, b):
        check(client.cli("master", "status")["drained"], "work remains")
        check(client.cli("master", "stop")["drained"], "stop not confirmed")
        wait_for(
            lambda client=client: client.cli("master", "status"),
            lambda r: r["health"] == "offline",
            20,
        )
    check(not queue(), "lingering allocations")
    nodes = subprocess.check_output(
        ["/usr/bin/scontrol", "-od", "show", "nodes"], text=True, timeout=15
    ).splitlines()
    log("release", nodes=nodes)
    check(
        nodes
        and all(
            "CPUAlloc=0 " in s and "AllocMem=0 " in s and "GresUsed=gpu:0" in s
            for s in nodes
        ),
        "resource leak",
    )
    log(
        "verified",
        seed=args.seed,
        target=target,
        large=audited["succeeded"],
        small=1,
        selective=got["succeeded"],
        project_a=a.project,
        project_b=b.project,
    )


if __name__ == "__main__":
    main()
