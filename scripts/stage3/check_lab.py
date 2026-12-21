"""Exercise the disposable wtlab Slurm installation without Wedge or GPUs."""

import argparse
import os
import re
import shlex
import subprocess
import time
import uuid
from pathlib import Path

A = "wta"
B = "wtb"
TAG = "check-" + uuid.uuid4().hex[:10]
ACCOUNTING = "JobID%60,JobName%64,User,State%40,ExitCode,Submit,Eligible,Start,End,NodeList%50,ReqTRES%90,AllocTRES%90,ElapsedRaw"
WORKER = """#!/bin/bash
set -eu
printf 'start %s %s %s %s %s %s %s %s\\n' "$(date +%s%N)" "$(id -un)" "$SLURMD_NODENAME" "${SLURM_ARRAY_TASK_ID:-x}" "${SLURM_JOB_GPUS:--}" "${SLURM_STEP_GPUS:--}" "${CUDA_VISIBLE_DEVICES:--}" "${SLURM_STEP_ID:-batch}"
sleep "$1"
printf 'end %s\\n' "$(date +%s%N)"
"""


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(*argv, user=None, ok=True, quiet=False, data=None):
    args = list(argv)
    if user:
        args = ["runuser", "-u", user, "--", *args]
    cmd = subprocess.run(
        args,
        cwd="/" if not user else "/home/" + user,
        capture_output=True,
        text=True,
        timeout=45,
        input=data,
    )
    if not quiet or (ok and cmd.returncode):
        print(time.time_ns(), shlex.join(args), "rc", cmd.returncode, flush=True)
        print(cmd.stdout.rstrip(), cmd.stderr.rstrip(), flush=True)
    if ok:
        cmd.check_returncode()
    return cmd


def wait(predicate, seconds=120):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(1)
    raise TimeoutError(predicate)


def submit(user, name, *flags, duration=4, script=None, reject=False):
    cmd = run(
        "sbatch",
        "--parsable",
        "--account=lab",
        "--partition=lab",
        f"--job-name={TAG}-{name}",
        "--time=00:05:00",
        f"--output={TAG}/%A_%a.log",
        *flags,
        data=script or f"#!/bin/bash\nexec bash {TAG}/worker {duration}\n",
        user=user,
        ok=not reject,
    )
    if cmd.returncode:
        check(
            "Requested node configuration is not available" in cmd.stderr
            or "Memory specification can not be satisfied" in cmd.stderr
            or "More processors requested than permitted" in cmd.stderr,
            "unexpected rejection",
        )
        return ""
    job = cmd.stdout.strip().split(";")[0]
    check(re.fullmatch("[1-9][0-9]*", job), "no receipt")
    return job


def queue(quiet=False):
    return run(
        "squeue", "-rah", "-o", "%i|%u|%j|%T|%r|%N|%V|%S|%b", quiet=quiet
    ).stdout.splitlines()


def accounting(job, steps=False, quiet=False):
    return (
        run(
            "sacct",
            "-nP",
            *([] if steps else ["-X"]),
            "-j",
            job,
            "-o",
            ACCOUNTING,
            quiet=quiet,
        )
        .stdout.strip()
        .splitlines()
    )


def done(job, count=1, state="COMPLETED", user=A, seconds=120):
    def complete():
        rows = [s.split("|") for s in accounting(job, quiet=True)]
        if len(rows) != count or any(
            row[3] in {"RUNNING", "PENDING", "COMPLETING"} for row in rows
        ):
            return False
        accounting(job, steps=True)
        check(
            all(row[2] == user and row[3].split()[0] == state for row in rows),
            "unexpected terminal state or owner",
        )
        return rows

    return wait(complete, seconds)


def idle():
    wait(lambda: not queue(quiet=True))
    data = run("scontrol", "-od", "show", "nodes").stdout
    check(
        data
        and all(
            "CPUAlloc=0 " in s
            and "AllocMem=0 " in s
            and "State=IDLE " in s
            and "GresUsed=gpu:0" in s
            for s in data.splitlines()
        ),
        "resources not released",
    )


def log(user, job, idx=4294967294):
    text = run("cat", f"{TAG}/{job}_{idx}.log", user=user).stdout
    start, end = text.splitlines()
    fields = start.split()
    check(
        fields[0] == "start" and fields[2] == user and end.startswith("end "),
        "bad transcript",
    )
    check(fields[4] == ("x" if idx == 4294967294 else str(idx)), "index mismatch")
    return (int(fields[1]), int(end.split()[1]), fields[3], fields[5:])


def overlap(rows):
    return max(sum(a <= r[0] < b for a, b, *_ in rows) for r in rows)


def impossible(*flags):
    job = submit(A, "impossible", *flags, reject=True)
    if job:
        row = next(s for s in queue() if s.startswith(f"{job}|{A}|{TAG}-impossible|"))
        check("|PENDING|" in row, "impossible request started")
        run("scancel", job, user=A)
        done(job, state="CANCELLED")
    idle()


def array():
    job = submit(A, "wave", "--array=0-3%2", "--gres=gpu:1", "--mem=128M", duration=6)
    wait(
        lambda: (
            sum(r.startswith(job + "_") and "|RUNNING|" in r for r in queue(True)) == 2
        )
    )
    queue()
    run("scontrol", "show", "node", "-o", "-d")
    done(job, 4)
    rows = [log(A, job, i) for i in range(4)]
    check(overlap(rows) == 2 and all(r[3][0].isdigit() for r in rows), "wrong GPU wave")
    print("Peak overlap", overlap(rows), "worker intervals in ns", rows)
    for a in rows:
        for b in rows:
            if a is not b and a[0] < b[1] and b[0] < a[1] and a[2] == b[2]:
                check(a[3][0] != b[3][0], "simultaneous device reuse")
    idle()


def pending_reason(job):
    # The first reply can precede the scheduling cycle and still say None.
    def reason():
        return any(
            row.startswith(job + "|")
            and "|PENDING|" in row
            and "|PENDING|None|" not in row
            for row in queue(True)
        )

    wait(reason, 9)
    queue()


def single_host():
    job = submit(A, "four", "--gres=gpu:4", "--mem=128M", duration=13)
    wait(lambda: any(r.startswith(f"{job}|") and "|RUNNING|" in r for r in queue(True)))
    run("scontrol", "show", "job", "-d", job)
    run("scontrol", "-od", "show", "node")
    other = submit(B, "occupied", "--gres=gpu:1", "--mem=128M")
    row = next(line for line in queue() if line.startswith(other + "|"))
    check("|PENDING|" in row, "temporarily occupied device should wait")
    pending_reason(other)
    done(job)
    check(set(log(A, job)[3][0].split(",")) == set("0123"), "four devices not assigned")
    done(other, user=B)
    log(B, other)
    idle()
    script = f"""#!/bin/bash
set -eu
for i in 0 1; do
 srun -N1 -n1 -c1 --mem=128M --exact --exclusive --gres=gpu:2 bash {TAG}/worker 12 > {TAG}/step$i.log &
 p[$i]=$!
done
wait "${{p[0]}}"
wait "${{p[1]}}"
"""
    job = submit(
        A, "pair", "--gres=gpu:4", "--cpus-per-task=2", "--mem=256M", script=script
    )

    def both():
        return (
            len(
                re.findall(
                    r"StepId=\d+\.\d+ ",
                    run(
                        "scontrol", "show", "step", job, "-o", quiet=True, ok=False
                    ).stdout,
                )
            )
            == 2
        )

    wait(both, 45)
    run("scontrol", "show", "step", job, "-d")
    done(job)
    reports = [
        run("cat", f"{TAG}/step{i}.log", user=A).stdout.splitlines() for i in (0, 1)
    ]
    devices = [set(x[0].split()[6].split(",")) for x in reports]
    check(
        all(len(d) == 2 for d in devices) and devices[0] | devices[1] == set("0123"),
        "step devices",
    )
    check(
        min(int(x[1].split()[1]) for x in reports)
        > max(int(x[0].split()[1]) for x in reports),
        "steps did not overlap",
    )
    idle()


def two_hosts():
    impossible("--nodes=1", "--gres=gpu:4")
    impossible("--nodes=1", "--mem=2048M")
    script = f"""#!/bin/bash
set -eu
srun --exact -N2 -n2 -c1 --ntasks-per-node=1 --gres=gpu:2 bash -c 'exec bash {TAG}/worker 8 > {TAG}/"$SLURMD_NODENAME".log'
"""
    job = submit(
        A,
        "both",
        "--nodes=2",
        "--ntasks-per-node=1",
        "--gres=gpu:2",
        "--mem=128M",
        script=script,
    )
    wait(lambda: any(r.startswith(f"{job}|") and "|RUNNING|" in r for r in queue(True)))
    run("scontrol", "show", "nodes", "-o", "-d")
    run("scontrol", "show", "job", job, "-d")
    done(job)
    for node in ("wt1", "wt2"):
        row = run("cat", f"{TAG}/{node}.log", user=A).stdout.splitlines()[0].split()
        check(
            row[3] == node and set(row[6].split(",")) == {"0", "1"}, "bad host mapping"
        )
    idle()


def compete():
    job = submit(A, "large", "--array=0-3%2", "--mem=128M", duration=14)
    wait(
        lambda: (
            sum(r.startswith(job + "_") and "|RUNNING|" in r for r in queue(True)) == 2
        )
    )
    other = submit(B, "small", "--mem=128M", duration=3)
    rows = queue()
    check(
        any(line.startswith(other + "|") and "|PENDING|" in line for line in rows),
        "no observed contention",
    )
    target = next(
        r.split("|")[0] for r in rows if r.startswith(job + "_") and "|RUNNING|" in r
    )
    run("scontrol", "show", "job", target, "-d")
    run("scontrol", "-od", "show", "node")
    read = run("cat", f"/home/wta/{TAG}/worker", user=B, ok=False)
    check(read.returncode and "Permission denied" in read.stderr, "unauthorized read")
    cancel = run("scancel", target, user=B, ok=False)
    check(
        "Invalid user" in cancel.stderr
        or "denied" in cancel.stderr.lower()
        or "privilege" in cancel.stderr.lower(),
        "no explicit cancellation refusal",
    )
    check(
        any(line.startswith(target + "|") and "|RUNNING|" in line for line in queue()),
        "cross-user stop",
    )
    pending_reason(other)
    done(job, 4)
    done(other, user=B)
    rows = [log(A, job, i) for i in range(4)] + [log(B, other)]
    check(overlap(rows) == 2, "unexpected overlap")
    print("Peak overlap", overlap(rows), "worker intervals in ns", rows)
    idle()


def node_and_timeout():
    job = submit(A, "timeout", "--nodelist=wt1", "--time=00:01:00", duration=240)
    wait(lambda: any(r.startswith(job + "|") and "|RUNNING|" in r for r in queue(True)))
    run("systemctl", "stop", "wt-node@wt2")
    try:
        wait(
            lambda: (
                "down"
                in run("sinfo", "-hNn", "wt2", "-o", "%T", quiet=True).stdout.lower()
            ),
            100,
        )
        run("sinfo", "-Nl")
        run("scontrol", "show", "node", "wt2")
        done(job, state="TIMEOUT", seconds=160)
        other = submit(B, "survivor", "--nodelist=wt1")
        done(other, user=B)
        check(log(B, other)[2] == "wt1", "wrong surviving host")
    finally:
        run("systemctl", "start", "wt-node@wt2")
    wait(
        lambda: (
            run("sinfo", "-Nh", "-o", "%T", quiet=True).stdout.split()
            == ["idle", "idle"]
        )
    )
    idle()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scenario", choices=("one", "two", "array", "contention", "failure")
    )
    scenario = parser.parse_args().scenario
    check(
        os.geteuid() == 0
        and Path("/etc/wt-lab").is_file()
        and Path("/sys/block/vda/serial").read_text().strip() == "WTLAB"
        and os.uname().nodename == "wtlab"
        and os.listdir("/sys/class/net") == ["lo"],
        "isolated guest required",
    )
    info = run("scontrol", "show", "config", quiet=True).stdout
    check(re.search(r"ClusterName\s+= wtlab\b", info), "unexpected cluster")
    for key in (
        "ProctrackType",
        "SelectTypeParameters",
        "TaskPlugin",
        "JobAcctGatherType",
        "ClusterName",
    ):
        print(next(line for line in info.splitlines() if line.startswith(key + " ")))
    run("ip", "-br", "address")
    run("ip", "route")
    for user in (A, B):
        run("id", user=user)
        run("mkdir", "-m700", TAG, user=user)
        run("bash", "-c", f"umask 077; cat > {TAG}/worker", user=user, data=WORKER)
    idle()
    {
        "one": single_host,
        "two": two_hosts,
        "array": array,
        "contention": compete,
        "failure": node_and_timeout,
    }[scenario]()
    print("PASS", scenario, TAG, flush=True)


if __name__ == "__main__":
    main()
