"""Package and restore a synthetic mixed project. Always use new private destinations."""

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

from miniature import generate
from verify_transfer import check, inventory, migrated

from wedgetomo import projects
from wedgetomo.comparison import compare

EXAMPLE = Path(__file__).resolve().parents[1] / "example"
READERS = ("tilt", "tiltalign", "relion_tomo_reconstruct_tomogram")
JOBS = (
    ["import", "--type", "acquisition", "--input", "../data/raw", "--track-source"],
    [
        "import",
        "--type",
        "tilt-series",
        "--input",
        "../data/prepared.json",
        "--acquisition",
        "4",
    ],
    ["import", "--type", "alignment", "--input", "../data/aligned"],
    ["extract-volume", "--input", "Import/job006", "--index", "1"],
    ["import", "--input", "../data/reference.mrc", "--type", "reference"],
    ["import", "--input", "../data/soft.mrc", "--type", "mask", "--reference", "8"],
    ["link", "--input", "7", "--reference", "8", "--mask", "9"],
    ["exclude", "--input", "5", "--exclude", "v02", "--reason", "motion"],
    ["import", "--type", "tilt-series", "--input", "../data/B"],
    ["collect", "--input", "11@1", "--input", "12", "--name", "survey"],
    *[
        ["reconstruct", "--backend", backend, "--input", "1", "--save-only"]
        for backend in ("imod", "relion")
    ],
)


def invoke(root, *args, native=False):
    env = dict(os.environ, WEDGE_HOME=str(root.parent / "unused-registry"))
    if not native:
        for key in (
            "IMOD_DIR",
            "IMOD_QTLIBDIR",
            "LD_LIBRARY_PATH",
            "DYLD_LIBRARY_PATH",
        ):
            env.pop(key, None)
        env["PATH"] = str(Path(sys.executable).parent)
        check(
            not any(shutil.which(k, path=env["PATH"]) for k in READERS),
            "expected isolated venv",
        )
    cmd = ["wedge", "job", *args, "--json"]
    proc = subprocess.run(
        cmd, check=False, cwd=root, env=env, capture_output=True, text=True
    )
    check(
        proc.returncode == 0,
        f"{cmd} exited {proc.returncode}: {proc.stderr or proc.stdout}",
    )
    return json.loads(proc.stdout)


def create(example, dest):
    """Keep the registry, scratch inputs and host binaries outside the snapshot."""
    with tempfile.TemporaryDirectory(prefix="wedge-sender-") as tmp:
        sender = Path(tmp).resolve()
        project = sender / "Project"
        rows, artifacts = inventory(example / "backup")
        projects.restore(example / "backup", project)
        check(
            (migrated(rows), artifacts) == inventory(project),
            "P1 migration changed history",
        )
        generate(sender / "data")
        for number, cmd in enumerate(JOBS, 4):
            result = invoke(project, *cmd)
            state = "new" if number > 13 else "succeeded"
            check(
                result["job"] == number and result["state"] == state, "unexpected job"
            )
        again = invoke(project, "run", "11")
        check(
            again["number"] == 2 and again["state"] == "succeeded",
            "missing second attempt",
        )
        live = projects.inspect(project)
        check(
            len(live["external"]) == 6
            and all(a["status"] == "available" for a in live["external"]),
            "expected all six original files at the sender",
        )
        before = inventory(project)
        check(len(before[1]) == 94, "mixed demo needs 94 retained files")
        projects.backup(project, dest)
        check(
            before == inventory(dest) == inventory(project),
            "backup did not preserve project",
        )
    print(
        json.dumps(
            {
                "snapshot": str(dest),
                "project_id": live["id"],
                "jobs": 15,
                "available_before_transfer": len(live["external"]),
                "retained": len(before[1]),
            },
            indent=2,
        )
    )


def verify(backup, dest, native):
    """Read the snapshot, restore, compare every SQL row and digest, then branch."""
    before = inventory(backup)
    rows, files = before
    check(
        len(rows["jobs"]) == 15
        and len(rows["attempts"]) == 14
        and len(rows["external_refs"]) == 6
        and len(files) == 94,
        "expected mixed demo project",
    )
    dest.mkdir(mode=0o700)
    root = dest / "Restored"
    report = projects.restore(backup, root)
    check(inventory(root) == before, "restored SQL history or file digests differ")
    check(
        len(report["external"]) == 6
        and all(a["status"] == "missing" for a in report["external"]),
        "expected absent originals",
    )
    check(
        len(report["artifacts"]) == 94
        and all(a["status"] == "available" for a in report["artifacts"]),
        "missing managed content",
    )
    check(not list((root / "runs").iterdir()), "staging leaked")
    jobs = invoke(root, "list")
    check(
        len(jobs) == 15
        and jobs[10]["number"] == 2
        and [j["state"] for j in jobs[-2:]] == ["new", "new"],
        "attempt mismatch",
    )
    check(len(jobs[9]["pins"]) == 3 and len(jobs[12]["pins"]) == 2, "input roles lost")
    check(jobs[10]["revision"] not in jobs[12]["pins"].values(), "old branch repinned")
    check(
        jobs[13]["input"] == jobs[14]["input"] == jobs[0]["revision"],
        "alignment mismatch",
    )
    check(compare(root, "2", "3")["pair"]["max_distance_A"] == 0.0, "P1 moved")
    check(
        not (dest / "unused-registry").exists() and inventory(root) == before,
        "inspection changed project",
    )
    summary = {
        "project_id": report["id"],
        "rows": {key: len(val) for key, val in rows.items()},
        "retained": len(files),
        "missing_originals": len(report["external"]),
        "all_rows_and_hashes_equal": True,
        "alignment": jobs[0]["revision"],
        "first_selection": jobs[12]["pins"],
        "current_selection": jobs[10]["revision"],
    }
    if native:
        for job in ("14", "15"):
            check(
                invoke(root, "run", job, native=True)["state"] == "succeeded",
                f"failed continuation {job}",
            )
        measured = compare(root, "14", "15")
        check(
            measured["alignment"] == jobs[0]["revision"]
            and measured["pair"]["max_distance_A"] == 0.0,
            "new reader pair changed calibration",
        )
        new_rows, new_files = inventory(root)
        for key, records in rows.items():
            if key != "sqlite_sequence":
                check(
                    new_rows[key][: len(records)] == records,
                    f"old rows changed in {key}",
                )
        check(
            files.items() <= new_files.items() and len(new_rows["attempts"]) == 16,
            "old bytes or attempts changed",
        )
        summary.update(
            continued_jobs=[14, 15], pair_max_A=measured["pair"]["max_distance_A"]
        )
    check(inventory(backup) == before, "source snapshot changed")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    pack = sub.add_parser(
        "create", help="extend a copy of the shipped synthetic backup"
    )
    pack.add_argument("destination", type=Path)
    pack.add_argument("--example", type=Path, default=EXAMPLE)
    receive = sub.add_parser(
        "verify", help="offline comparison, optionally run two saved jobs"
    )
    receive.add_argument("backup", type=Path)
    receive.add_argument("destination", type=Path)
    receive.add_argument("--with-tools", action="store_true")
    args = parser.parse_args()
    try:
        target = args.destination.absolute()
        check(
            not target.exists() and not target.is_symlink(), "choose a new destination"
        )
        src = (args.example if args.operation == "create" else args.backup).resolve(
            strict=True
        )
        check(
            not target.resolve().is_relative_to(src),
            "choose a destination outside the input",
        )
        if args.operation == "create":
            create(src, target)
        else:
            verify(src, target, args.with_tools)
    except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
