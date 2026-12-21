"""Prepare an independent, disposable lab example. No master or scheduler required."""

import argparse
import json
import os
import random
from pathlib import Path

from wedgetomo import jobs, projects
from wedgetomo.lane import Batch


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "directory", type=Path, help="new private directory outside existing projects"
    )
    p.add_argument("--tasks", type=int, default=4)
    p.add_argument(
        "--mode",
        choices=["array", "one", "two"],
        default="array",
        help="one and two request the four-device fixed lab allocations",
    )
    p.add_argument("--gpus", type=int, default=1, help="simulated devices per probe")
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--seed", type=int, default=71821)
    p.add_argument("--delay", type=float, default=4)
    p.add_argument(
        "--first-delay", type=float, help="override the first scheduled delay"
    )
    a = p.parse_args()
    if not 1 <= a.tasks <= 100:
        p.error("use one to 100 probes")
    numbers = list(range(1, a.tasks + 1))
    random.Random(a.seed).shuffle(numbers)
    members = [{"job": n, "series": f"tilt_{n:03}"} for n in numbers]
    placement = {"mode": "array"}
    if a.mode != "array":
        nodes = 1 if a.mode == "one" else 2
        placement = {
            "mode": "fixed",
            "allocation": {
                "nodes": nodes,
                "per_node": {
                    "cpus": 2 // nodes,
                    "memory_mib": 256 // nodes,
                    "gpus": 4 // nodes,
                },
            },
        }
    spec = Batch.model_validate(
        {
            "members": members,
            "request": {
                "placement": placement,
                "task": {"engine": "probe", "memory_mib": 128, "gpus": a.gpus},
                "tasks": len(members),
                "max_concurrent": a.parallel,
                "wall_time_s": 300,
            },
        }
    )
    configs = [
        jobs.Config(
            kind="probe",
            parameters={
                "delay_s": a.first_delay
                if n == numbers[0] and a.first_delay is not None
                else a.delay
            },
        )
        for n in sorted(numbers)
    ]
    os.umask(0o077)
    dest = a.directory.resolve()
    dest.mkdir(mode=0o700)
    root = dest / "project"
    project = projects.create(dest / "home", root, "Test tilt series")
    for index, config in enumerate(configs, 1):
        if jobs.create(root, config)["job"] != index:
            raise ValueError("unexpected job numbering")
    (dest / "batch.json").write_text(spec.model_dump_json(indent=2) + "\n")
    print(
        json.dumps(
            {
                "id": project["id"],
                "root": str(root),
                "home": str(dest / "home"),
                "request": str(dest / "batch.json"),
                "seed": a.seed,
                "order": numbers,
            }
        )
    )


if __name__ == "__main__":
    main()
