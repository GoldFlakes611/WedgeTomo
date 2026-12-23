"""Verify the P1 demo after relocation. Only disposable copies undergo cleanup."""

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from copy import deepcopy
from pathlib import Path

from wedgetomo import jobs, projects, retention, series
from wedgetomo.bundle import parse_json
from wedgetomo.comparison import compare
from wedgetomo.storage import within


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(report):
    return json.dumps(report, allow_nan=False, sort_keys=True)


def verify_reports(source, ids, files, measured):
    """Reconcile the portable JSON reports and input copies with the restored run."""
    summary = {
        "prepared": measured["source"],
        "alignment": measured["alignment"],
        "imod": measured["lineage"]["imod"]["revision"],
        "relion": measured["lineage"]["relion"]["revision"],
        "max_pair_A": measured["pair"]["max_distance_A"],
    }
    check(canonical(ids) == canonical(summary), "inconsistent demo summary")
    for name in ("raw.mrc", "bundle.json"):
        artifact = f"objects/{summary['prepared']}/{name}"
        path = source / "input" / name
        check(
            path.resolve(strict=True) == path and digest(path) == files[artifact],
            f"input copy differs from restored original: {name}",
        )
    programs = {
        tool: details
        for job in measured["lineage"].values()
        for tool, details in job["software"].items()
    }
    doctor = parse_json((source / "doctor.json").read_text())
    check(
        isinstance(doctor, dict)
        and doctor.get("versions_match") is True
        and doctor.get("programs") == programs,
        "diagnostic inventory differs from actual job tools",
    )
    saved = parse_json((source / "comparison.json").read_text())
    expected = deepcopy(measured)
    for engine in ("imod", "relion"):
        check(
            isinstance(saved, dict)
            and isinstance(saved.get(engine), dict)
            and isinstance(saved[engine].get("signal"), dict),
            f"missing or malformed {engine} comparison",
        )
        for old, new, field in (
            (saved[engine], expected[engine], "min_contrast"),
            (saved[engine]["signal"], expected[engine]["signal"], "max_abs_error"),
        ):
            # The same cross-platform float64 allowance as the numerical replay.
            check(
                type(old.get(field)) is float and abs(old[field] - new[field]) <= 1e-9,
                f"comparison mismatch for {engine} {field}",
            )
            new[field] = old[field]
    check(
        canonical(saved) == canonical(expected),
        "comparison differs from restored result",
    )


NEW_TABLES = {"job_roles", "attempt_roles", "catalog", "job_folders"}


def migrated(rows):
    """Only an additive v2 → v3 migration is expected on the P1 fixture."""
    if rows["user_version"] == [(2,)]:
        return {**rows, **{k: [] for k in NEW_TABLES}, "user_version": [(3,)]}
    return rows


def inventory(root):
    """Independent SQL and byte inventory including IDs, JSON, logs and sequences."""
    uri = (root / "project.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        check(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "integrity")
        check(not db.execute("PRAGMA foreign_key_check").fetchall(), "foreign keys")
        tables = {
            row[0]
            for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        allowed = set(
            "project jobs attempts revisions artifacts external_refs series exposures logs sqlite_sequence".split()
        )
        version = db.execute("PRAGMA user_version").fetchone()[0]
        check(version in (2, 3, 6), "unexpected schema version")
        if version in (3, 6):
            allowed |= NEW_TABLES
        if version == 6:
            allowed.update(
                "science_jobs science_members science_views science_blocks science_uses publications pending_files".split()
            )
            check(
                not db.execute("SELECT 1 FROM pending_files").fetchone(),
                "unfinished publication",
            )
            for rid, relative, sha, size in db.execute("SELECT * FROM publications"):
                published = root / relative
                check(
                    published.resolve() == published
                    and published.is_relative_to(root)
                    and published.parts[-3:] == ("revisions", rid, "job.wtmd")
                    and published.is_file()
                    and published.stat().st_size == size
                    and digest(published) == sha,
                    "invalid job metadata",
                )

        check(tables == allowed, "unexpected schema")
        rows = {
            key: db.execute(f'SELECT * FROM "{key}" ORDER BY rowid').fetchall()
            for key in sorted(allowed)
        }
        for pragma in ("application_id", "user_version"):
            rows[pragma] = db.execute(f"PRAGMA {pragma}").fetchall()
        entries = db.execute(
            "SELECT revision, role, path, sha256, size FROM artifacts WHERE retention='retained'"
        ).fetchall()
    observed = {}
    for rev, role, relative, sha, size in entries:
        path = root / relative
        check(
            relative == f"objects/{rev}/{role}"
            and path.resolve().is_relative_to(root / "objects")
            and not path.is_symlink()
            and path.is_file()
            and path.stat().st_size == size
            and digest(path) == sha,
            f"bad retained file {relative}",
        )
        observed[relative] = sha
    return rows, observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="example or fresh full demo directory"
    )
    parser.add_argument(
        "work", type=Path, help="new verification directory outside the source"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="also require native tools to be absent from PATH and IMOD_DIR unset",
    )
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    work = args.work.resolve()
    check(not within(work, source), "choose a separate work directory")
    if args.offline:
        check(
            not os.environ.get("IMOD_DIR")
            and not any(
                shutil.which(n)
                for n in (
                    "point2model",
                    "tiltalign",
                    "newstack",
                    "tilt",
                    "relion_tomo_reconstruct_tomogram",
                )
            ),
            "use a clean inspection environment",
        )
    ids = parse_json((source / "summary.json").read_text())
    check(
        isinstance(ids, dict)
        and all(
            isinstance(ids.get(key), str)
            for key in ("prepared", "alignment", "imod", "relion")
        ),
        "expected summary.json from a complete two-engine demo",
    )
    work.mkdir(mode=0o700)
    original = source / "backup"
    if not original.exists():
        # Detach only the registration created here. Never touch the user's registry.
        live = source / "project"
        first_home = work / "first-home"
        first = projects.register(first_home, live)
        projects.detach(first_home, first["id"])
        check(not projects.listing(first_home), "detach failed")
        original = work / "backup"
        projects.backup(live, original)
        check(inventory(live) == inventory(original), "snapshot differs from original")
    sealed, files = inventory(original)
    expected = migrated(sealed)
    check(
        len(expected["revisions"]) == 4
        and len(expected["attempts"]) == 3
        and len(files) == 52
        and not expected["external_refs"],
        "expected a pristine full P1 run",
    )
    home = work / "registry"
    dest = work / "restored"
    check(not home.exists(), "registry already present")
    subprocess.run(
        ["wedge", "--home", home, "project", "restore", original, dest],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    reg = projects.register(home, dest)
    check(reg["id"] == expected["project"][0][0], "project id changed")
    check(
        inventory(dest) == (expected, files),
        "restored records or retained bytes changed",
    )
    check(not list((dest / "runs").iterdir()), "staging leaked")
    for number, key, parent in [
        (1, "alignment", "prepared"),
        (2, "imod", "alignment"),
        (3, "relion", "alignment"),
    ]:
        rev = series.describe(dest, ids[key])
        attempt = jobs.status(dest, number)["attempts"][0]
        check(
            rev["parent"]
            == ids[parent]
            == attempt["input"]
            == attempt["snapshot"]["inherited"]["revision"]
            and attempt["revision"] == ids[key]
            and attempt["id"] == rev["attempt"]
            and attempt["state"] == "succeeded"
            and jobs.logs(dest, number)["log"],
            f"bad job {number}",
        )
    measured = compare(dest, ids["imod"], ids["relion"])
    verify_reports(source, ids, files, measured)
    projects.detach(home, reg["id"])
    check(
        not projects.listing(home) and inventory(dest) == (expected, files),
        "detach changed project",
    )
    projects.register(home, dest)

    # Cleanup stays inside a new working copy with its own external archive.
    scratch = work / "cleanup-test"
    projects.restore(original, scratch)
    plan = retention.clear(scratch, ids["alignment"])
    check(
        plan["consumers"] == [2, 3]
        and set(plan["descendants"]) == {ids["imod"], ids["relion"]}
        and not plan["applied"],
        "incorrect impact preview",
    )
    archive = work / "archive.mrc"
    retention.clear(scratch, ids["imod"], apply=True, archive=archive)
    retention.clear(scratch, ids["relion"], apply=True)
    check(
        projects.inspect(scratch)["external"][0]["status"] == "available",
        "archive unavailable",
    )
    archive.rename(work / "relocated.mrc")
    updated = work / "after-backup"
    projects.backup(scratch, updated)
    restored = work / "after-cleanup"
    report = projects.restore(updated, restored)
    check(report["external"][0]["status"] == "missing", "external loss hidden")
    states = {
        a["revision"]: a["status"]
        for a in report["artifacts"]
        if a["role"] == "volume.mrc"
    }
    check(
        states == {ids["imod"]: "archived", ids["relion"]: "removed"}, "wrong retention"
    )
    history, kept = inventory(restored)
    check(
        len(kept) == len(files) - 2
        and all(
            history[key] == expected[key]
            for key in expected
            if key not in {"artifacts", "external_refs"}
        ),
        "cleanup lost history",
    )
    check(
        inventory(dest) == (expected, files) and inventory(original) == (sealed, files),
        "source or primary restore changed",
    )
    print(
        json.dumps(
            {
                "result": "PASS",
                "project": reg["id"],
                "restored": str(dest),
                "registry": str(home),
                "offline_checked": args.offline,
                "rows": {
                    k: len(v)
                    for k, v in expected.items()
                    if k not in {"application_id", "user_version"}
                },
                "verified_files": len(files),
                "retained_after_cleanup": len(kept),
                "missing_external": 1,
                "pair_max_A": measured["pair"]["max_distance_A"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
        print(f"Transfer verification failed: {exc}", file=sys.stderr)
        sys.exit(2)
