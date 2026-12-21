"""Inspect a finished probe batch independently using only Python and Slurm."""

import argparse
import hashlib
import json
import os
import pwd
import re
import subprocess
import sys
from pathlib import Path


def check(value, detail):
    if not value:
        raise SystemExit(detail)


def digest(path):
    check(path.is_file() and not path.is_symlink(), f"missing file {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(submission):
    job = submission["scheduler_id"]
    check(type(job) is int and job > 0, "no Slurm receipt")
    env = {
        "PATH": "/usr/bin:/bin",
        "LC_ALL": "C",
        "TZ": "UTC",
        "SLURM_TIME_FORMAT": "%s",
    }
    fields = "JobID%64,JobIDRaw,JobName%80,User,UID,Cluster,State%40,ExitCode,Submit,Eligible,Start,End,NodeList,AllocTRES"
    text = subprocess.check_output(
        [
            "/usr/bin/sacct",
            "-nP",
            "--array",
            "--duplicates",
            "-j",
            str(job),
            "-o",
            fields,
        ],
        env=env,
        text=True,
        timeout=30,
    )
    rows = [
        dict(
            zip(
                [s.split("%")[0] for s in fields.split(",")],
                line.split("|"),
                strict=True,
            )
        )
        for line in text.splitlines()
    ]
    check(len({r["JobID"] for r in rows}) == len(rows), "duplicate Slurm identity")
    print(json.dumps({"submission": submission["token"], "slurm": rows}))
    return {r["JobID"]: r for r in rows}


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("directory", type=Path, help="directory made by probe_batch.py")
    p.add_argument(
        "status", help="output of wedge batch status ... --history, or - for stdin"
    )
    p.add_argument("--request", type=Path, help="override this example's batch.json")
    p.add_argument("--out-of-order", action="store_true")
    p.add_argument("--overlap", type=int, choices=(1, 2))
    a = p.parse_args()
    root = a.directory / "project"
    requested = json.loads((a.request or a.directory / "batch.json").read_text())
    report = (
        json.load(sys.stdin)
        if a.status == "-"
        else json.loads(Path(a.status).read_text())
    )
    members = requested["members"]
    check(report["project"] == (root / ".wedge").read_text(), "project mismatch")
    check(
        report["expected"]
        == len(members)
        == len(report["tasks"])
        == report["succeeded"],
        "incomplete coverage",
    )
    seen = set()
    events = []
    order = []
    allocations = {}
    owner = pwd.getpwuid(os.getuid()).pw_name
    for submission in report["submissions"]:
        token = submission["token"]
        check(
            re.fullmatch("[0-9a-f]{32}", token) and submission["owner"] == owner,
            "foreign submission",
        )
        if not submission["scheduler_id"]:
            check(
                all(t["state"] != "succeeded" for t in submission["attempts"]),
                "missing receipt",
            )
            continue
        allocations[token] = (submission, records(submission))
    for idx, (member, task) in enumerate(zip(members, report["tasks"], strict=True)):
        check(
            member == {"series": task["series"], "job": task["job"]},
            "series order mismatch",
        )
        token = task["token"]
        submission, slurm = allocations[token]
        check(
            submission["request"]["members"][task["idx"]] == member,
            "element order mismatch",
        )
        job = str(submission["scheduler_id"])
        mode = submission["settings"]["mode"]
        identity = job + ("_" + str(task["idx"]) if mode == "array" else "")
        row = slurm[identity]
        check(
            (
                row["User"],
                row["UID"],
                row["Cluster"],
                row["JobName"],
                row["State"],
                row["ExitCode"],
            )
            == (owner, str(os.getuid()), "wtlab", "wt-" + token, "COMPLETED", "0:0"),
            "wrong accounting",
        )
        folder = root / "runs" / token
        started = json.loads((folder / f"started-{task['idx']}.json").read_text())
        receipt = json.loads((folder / f"result-{task['idx']}.json").read_text())
        check(
            all(receipt[k] == v for k, v in started.items()),
            "launch differs from completion",
        )
        check(
            (
                receipt["series"],
                receipt["attempt"],
                receipt["job"],
                receipt["index"],
                receipt["scheduler_id"],
                str(receipt["raw"]),
                receipt["spec_sha256"],
            )
            == (
                member["series"],
                task["attempt"],
                member["job"],
                task["idx"],
                int(job),
                row["JobIDRaw"],
                digest(folder / "manifest.json"),
            ),
            "wrong launch identity",
        )
        if mode == "fixed":
            step = slurm[job + "." + receipt["step"]]
            check(
                step["JobName"] == "wt-" + task["attempt"]
                and step["State"] == "COMPLETED",
                "wrong step",
            )
            row = step
        check(row["NodeList"] == receipt["node"], "wrong node")
        devices = receipt["devices"].split(",") if receipt["devices"] else []
        gpu = submission["request"]["request"]["task"]["gpus"]
        check(
            len(set(devices)) == len(devices) == gpu
            and (not gpu or f"gres/gpu={gpu}" in row["AllocTRES"].split(",")),
            "wrong GPU count",
        )
        check(
            receipt["exit"] == 0
            and int(row["Start"])
            <= receipt["started_ns"] // 10**9
            <= receipt["finished_ns"] // 10**9
            <= int(row["End"]),
            "interval inconsistent",
        )
        output = root / "objects" / task["revision"] / "result.json"
        check(
            digest(output) == receipt["files"]["result.json"]
            and json.loads(output.read_text())
            == {"attempt": task["attempt"], "input": "-", "sum": 11},
            "wrong product",
        )
        for key in ("attempt", "revision", "series"):
            check((key, task[key]) not in seen, "reused " + key)
            seen.add((key, task[key]))
        reserved = {(receipt["node"], d) for d in devices}
        events.extend(
            [
                (receipt["started_ns"], 1, idx, reserved),
                (receipt["finished_ns"], -1, idx, reserved),
            ]
        )
        order.append((receipt["finished_ns"], idx))
    running = peak = 0
    used = set()
    for _, delta, _, reserved in sorted(events):
        if delta > 0:
            check(not used & reserved, "simultaneous claims on a simulated device")
            used.update(reserved)
        else:
            check(reserved <= used, "unexpected release")
            used.difference_update(reserved)
        running += delta
        peak = max(peak, running)
    check(
        not running and not used and peak <= requested["request"]["max_concurrent"],
        "bad overlap",
    )
    if a.overlap:
        check(a.overlap == peak, "expected overlap not observed")
    finished = [i for _, i in sorted(order)]
    check(
        not a.out_of_order or finished != list(range(len(members))),
        "expected out-of-order completion",
    )
    print(
        json.dumps(
            {
                "verified": len(members),
                "peak": peak,
                "completion_order": finished,
                "worker_intervals_ns": [
                    [ts, d, i, sorted(s)] for ts, d, i, s in sorted(events)
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
