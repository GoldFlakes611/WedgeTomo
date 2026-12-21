"""Run the pinned P1 calibration sequentially. Use --slurm only inside wtlab."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from wedgetomo import batches, jobs, master, projects, series
from wedgetomo.lane import Batch
from wedgetomo.local_queue import Limits
from wedgetomo.master import Command


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "directory", type=Path, help="new directory in an unprivileged account"
    )
    parser.add_argument(
        "--slurm",
        action="store_true",
        help="repeat both CPU reconstructions through the lab's Slurm",
    )
    args = parser.parse_args()
    os.umask(0o077)
    base = args.directory.resolve()
    base.mkdir(mode=0o700)
    root = base / "project"
    home = base / "home"
    scripts = Path(__file__).resolve().parents[1]
    os.environ["WEDGE_HOME"] = str(home)
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(scripts / "phantom.py"),
            str(base / "input"),
            "--oracle",
        ],
        check=True,
    )
    fixtures = scripts.parent / "evidence/M0/fixture.sha256"
    for line in fixtures.read_text().splitlines():
        digest, name = line.split()
        if digest != hashlib.sha256((base / "input" / name).read_bytes()).hexdigest():
            raise ValueError(f"changed P1 fixture {name}")
    project = projects.create(home, root, "P1 scheduler qualification")
    source = series.import_bundle(root, base / "input")["revision"]
    timeout = 900
    info = {"project": project["id"], "source": source}
    print(json.dumps(info), flush=True)

    def create(engine, rid):
        config = jobs.Config(
            kind=engine, input=rid, resources=jobs.Resources(timeout_s=timeout)
        )
        return jobs.create(root, config)["job"]

    @contextmanager
    def session():
        master.start(home, root, Limits())
        action = "detach"
        try:
            yield
            action = "stop"
        finally:
            if master.online(home):
                state = master.request(home, Command(action=action))
                end = time.monotonic() + 40
                while master.online(home):
                    if time.monotonic() > end:
                        raise RuntimeError(
                            f"inspect master before further work: {state}"
                        )
                    time.sleep(0.1)

    def local(number):
        outcome = master.foreground(home, root, number, False)
        print(json.dumps({"local": outcome}), flush=True)
        if outcome["state"] != "succeeded":
            raise ValueError(f"local job {number} failed, inspect job logs")
        return outcome["revision"]

    def scheduled(engine, number):
        spec = Batch.model_validate(
            {
                "members": [{"job": number, "series": "P1-" + engine}],
                "request": {
                    "task": {"engine": engine, "memory_mib": 512},
                    "tasks": 1,
                    "max_concurrent": 1,
                    "wall_time_s": timeout,
                    "placement": {"mode": "array"},
                },
            }
        )
        preview = batches.inspect(root, spec, live=True)
        cmd = Command(
            action="submit", project=str(root), spec=spec, expected=preview["digest"]
        )
        batch = master.request(home, cmd)["batch"]
        print(json.dumps({"scheduled_job": number, "batch": batch}), flush=True)
        deadline = time.monotonic() + timeout + 120
        last = None
        while time.monotonic() < deadline:
            now = batches.status(root, batch)
            task = now["tasks"][0]
            state = (task["phase"], task["scheduler_id"], task["error"])
            if state != last:
                print(time.time_ns(), state, flush=True)
                last = state
            if not now["outstanding"]:
                break
            time.sleep(2)
        report = batches.status(root, batch, history=True)
        (base / f"{engine}-batch.json").write_text(json.dumps(report, indent=2) + "\n")
        if not report["complete"]:
            raise ValueError(
                f"inspect batch {batch} and job {number}: {report['tasks'][0]}"
            )
        return report["tasks"][0]["revision"]

    align = create("align", source)
    with session():
        info["alignment"] = local(align)
    ids = {engine: create(engine, info["alignment"]) for engine in ("imod", "relion")}
    with session():
        for engine, number in ids.items():
            info["local-" + engine] = local(number)
        if args.slurm:
            for engine, number in ids.items():
                info["slurm-" + engine] = scheduled(engine, number)
    (base / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info), flush=True)
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(scripts / "stage3" / "audit_p1.py"),
            str(root),
            *(["--slurm"] if args.slurm else []),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
