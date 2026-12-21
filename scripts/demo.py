"""Exercise the installed CLI, always in a fresh directory, with no metadata editing."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="new workspace, must not already exist")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--smoke",
        action="store_true",
        help="CPU import and process recovery without native tools",
    )
    group.add_argument("--imod-only", action="store_true", help="stop after Tilt")
    args = parser.parse_args()
    work = args.work.absolute()
    work.mkdir(mode=0o700)
    root = work / "project"
    env = {**os.environ, "WEDGE_HOME": str(work / "home")}

    def cli(*parts, expected=0):
        result = subprocess.run(
            ["wedge", *map(str, parts)], text=True, env=env, capture_output=True
        )
        if result.returncode != expected:
            raise SystemExit(
                f"wedge {parts} returned {result.returncode}\n{result.stderr}{result.stdout}"
            )
        return json.loads(result.stdout)

    def save(name, data):
        (work / name).write_text(json.dumps(data, indent=2) + "\n")
        return work / name

    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("phantom.py")),
            str(work / "input"),
        ],
        check=True,
    )
    save("doctor.json", cli("doctor"))
    cli("project", "create", root)
    source = cli("import", root, work / "input")["revision"]
    summary = {"prepared": source}

    def create(kind, revision):
        config = cli("job", "template", kind)
        file = save(kind + ".json", config)
        cli("job", "validate", file)
        job = cli("job", "create", root, file)["job"]
        cli("job", "connect", root, job, revision)
        return job

    if args.smoke:
        bad = save(
            "incomplete.json",
            {
                "kind": "probe",
                "input": source,
                "parameters": {"behavior": "incomplete"},
            },
        )
        job = cli("job", "create", root, bad)["job"]
        failed = cli("job", "run", root, job, expected=2)
        if failed["state"] != "failed" or len(cli("revisions", root)) != 1:
            raise SystemExit("invalid attempt published")
        good = save("probe.json", {"kind": "probe", "input": source})
        cli("job", "edit", root, job, good)
        ok = cli("job", "retry", root, job)
        if ok["number"] != 2 or ok["job"] != job or ok["attempt"] == failed["attempt"]:
            raise SystemExit("invalid retry")
        summary["probe"] = ok["revision"]
    else:
        alignment = cli("job", "run", root, create("align", source))["revision"]
        summary["alignment"] = alignment
        summary["imod"] = cli("job", "run", root, create("imod", alignment))["revision"]
        if not args.imod_only:
            summary["relion"] = cli("job", "run", root, create("relion", alignment))[
                "revision"
            ]
            pair = cli("compare", root, summary["imod"], summary["relion"])
            save("comparison.json", pair)
            summary["max_pair_A"] = pair["pair"]["max_distance_A"]
    save("summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
