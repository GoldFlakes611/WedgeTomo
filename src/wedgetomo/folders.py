"""Disposable browsing copies. The job catalog is the only source of identity."""

import json
import os
import re
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from . import capacity, schema
from .geometry import require
from .storage import Record, digest, location, one, regular, sync_dir, transaction

_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}/[A-Za-z][A-Za-z0-9_-]{0,63}")


def path(db: sqlite3.Connection, job: int) -> str:
    return str(one(db, "SELECT path FROM job_folders WHERE job=?", job)[0])


def _directory(root: Path, job: int, candidate: str) -> Path:
    require(
        _PATTERN.fullmatch(candidate)
        and candidate.split("/")[0].lower() not in ("objects", "runs"),
        "expected a project-relative Operation/folder output",
    )
    target = root / candidate
    numbered = re.fullmatch(r"job(\d+)", target.name, re.I)
    require(
        not numbered or target.name == f"job{job:03}",
        "folder number must match the project job number",
    )
    require(
        not target.parent.is_symlink()
        and not target.is_symlink()
        and (
            not target.parent.exists()
            or target.parent.is_dir()
            and target.parent.stat().st_dev == root.stat().st_dev
        ),
        "unsafe job folder",
    )
    return target


def destination(
    root: Path, db: sqlite3.Connection, operation: str, job: int, output: str | None
) -> str:
    candidate = output if output is not None else f"{operation}/job{job:03}"
    target = _directory(root, job, candidate)
    require(
        not target.exists()
        and not db.execute(
            "SELECT 1 FROM job_folders WHERE path=?", (candidate,)
        ).fetchone(),
        "job folder already exists",
    )
    return candidate


def _json(obj: object) -> bytes:
    return (
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()


def _marker(db: sqlite3.Connection, job: int) -> bytes:
    row = one(db, "SELECT id,config FROM jobs WHERE id=?", job)
    config = json.loads(row["config"])
    if schema.scheduled(db):
        # A folder identifies the definition at registration. Resetting a P1
        # job must never overwrite a manually edited marker or earlier copy.
        prior = db.execute(
            "SELECT prior FROM job_resets WHERE job=? ORDER BY through_number LIMIT 1",
            (job,),
        ).fetchone()
        if prior:
            config = json.loads(prior[0])["config"]
    return _json(
        {
            "format": "wedge.folder/1",
            "project": one(db, "SELECT id FROM project")[0],
            "job": job,
            "output": path(db, job),
            "config": config,
        }
    )


def ensure(
    root: Path,
    db: sqlite3.Connection,
    job: int,
    *,
    create: bool = False,
    restoring: bool = False,
) -> Path:
    target = _directory(root, job, path(db, job))
    marker = target / "job.json"
    expected = _marker(db, job)
    if create or not target.exists():
        target.parent.mkdir(mode=0o700, exist_ok=True)
        if restoring and target.exists():
            require(
                {p.name for p in target.iterdir()} == {"revisions"},
                "unexpected restored job folder",
            )
        else:
            target.mkdir(mode=0o700)
        with marker.open("xb") as f:
            f.write(expected)
            f.flush()
            os.fsync(f.fileno())
        sync_dir(target)
        sync_dir(target.parent)
    require(
        regular(marker)
        and marker.stat().st_size == len(expected)
        and marker.read_bytes() == expected,
        "job.json changed or missing, inspect by number and preserve manual edits separately",
    )
    return target


def register(
    root: Path, db: sqlite3.Connection, job: int, operation: str, output: str | None
) -> str:
    folder = destination(root, db, operation, job, output)
    db.execute("INSERT INTO job_folders VALUES(?,?)", (job, folder))
    ensure(root, db, job, create=True)
    return folder


def browsable(operation: str, role: str) -> bool:
    """Keep input references in result.json and export original packages on demand."""
    if operation == "intake":
        return role in ("record.json", "intake.json", "volume.mrc", "counts.mrc")
    return not role.startswith(("asset-", "movie-"))


_ATTEMPT_FILES = {
    "metadata/snapshot.json",
    "metadata/revision.json",
    "commands.json",
    "run.out",
    "run.err",
    "reports/result.json",
}


def _copy_name(role: str) -> str:
    return ("metadata/" if role == "record.json" else "outputs/") + role


def restore_inventory(db: sqlite3.Connection) -> tuple[set[str], tuple[str, ...], int]:
    """Plan editable job views from the catalog, without reading scientific images."""
    if schema.version_number(db) < schema.VERSION:
        return set(), (), 0
    names = {
        f"{folder}/job.json" for (folder,) in db.execute("SELECT path FROM job_folders")
    }
    empty = []
    for folder, number in db.execute(
        """SELECT f.path,a.number FROM job_folders f JOIN attempts a ON f.job=a.job"""
    ):
        base = f"{folder}/attempt-{number:03}"
        names.update(f"{base}/{name}" for name in _ATTEMPT_FILES)
        empty.append(f"{base}/outputs")
    payload = 0
    for folder, number, operation, role, size in db.execute(
        """SELECT f.path,a.number,j.kind,i.role,i.size FROM artifacts i
           JOIN revisions r ON r.id=i.revision JOIN attempts a ON a.id=r.attempt
           JOIN jobs j ON j.id=a.job JOIN job_folders f ON f.job=a.job
           WHERE i.retention='retained'"""
    ):
        if browsable(operation, role):
            names.add(f"{folder}/attempt-{number:03}/{_copy_name(role)}")
            payload += size
    return names, tuple(empty), payload


@contextmanager
def _attempt_stage(
    target: Path,
    attempt: str,
    budget: capacity.ImportBudget | None,
    restoring: bool,
    copies: set[str],
    scientific: bool,
) -> Iterator[Path]:
    if restoring:
        # The enclosing restore has its own private, recoverable staging directory.
        target.mkdir(mode=0o700)
        yield target
        return
    if budget is not None:
        from .entry_export import workspace

        with workspace(
            target,
            attempt,
            _ATTEMPT_FILES | copies,
            empty=("metadata", "outputs", "reports"),
            processing=budget if scientific else None,
        ) as stage:
            # A committed import remains available if its browsing view
            # cannot be created. Report a warning and allow reconciliation.
            budget.check(stage, 0)
            yield stage
        return
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".building-") as tmp:
        stage = Path(tmp)
        yield stage
        stage.rename(target)


def _copy_attempt(
    root: Path,
    db: sqlite3.Connection,
    job: int,
    number: int,
    *,
    restore_reserve: int | None = None,
) -> None:
    dest = ensure(root, db, job)
    row = one(
        db,
        """SELECT a.*, j.kind AS operation,l.content,r.id AS revision,r.metadata FROM attempts a
        JOIN jobs j ON j.id=a.job
        JOIN logs l ON l.attempt=a.id LEFT JOIN revisions r ON r.attempt=a.id
        WHERE a.job=? AND a.number=?""",
        job,
        number,
    )
    target = dest / f"attempt-{number:03}"
    require(
        not target.exists() and not target.is_symlink(),
        "attempt view exists, preserving it unchanged",
    )
    rev = row["revision"]
    plan = json.loads(row["snapshot"])
    budget = None
    reserve = restore_reserve
    items = list(
        db.execute("SELECT * FROM artifacts WHERE revision=? ORDER BY role", (rev,))
    )
    copies = {
        _copy_name(item["role"]): item["size"]
        for item in items
        if item["retention"] == "retained" and browsable(row["operation"], item["role"])
    }
    if restore_reserve is None and ("import_budget" in plan or "work_owner" in plan):
        if "import_budget" in plan:
            budget = capacity.ImportBudget(**plan["import_budget"])
        else:
            budget = capacity.ImportBudget.estimate(
                len(row["snapshot"].encode()) + len(row["content"].encode()),
                {},
                [],
                browsing_asset_bytes=sum(copies.values()),
            )
        reserve = budget.reserve_bytes
    with _attempt_stage(
        target,
        row["id"],
        budget,
        restore_reserve is not None,
        set(copies),
        "work_owner" in plan,
    ) as stage:
        if reserve is not None:
            capacity.check_space(stage, reserve)
        for name in ("metadata", "outputs", "reports"):
            (stage / name).mkdir()
        (stage / "metadata" / "snapshot.json").write_text(
            row["snapshot"], encoding="utf8"
        )
        (stage / "commands.json").write_bytes(_json(plan["commands"]))
        (stage / "run.out").write_text(row["content"], encoding="utf8")
        (stage / "run.err").write_text(
            "The coordinator captured stdout and stderr together in run.out.\n"
        )
        if rev:
            (stage / "metadata" / "revision.json").write_text(
                row["metadata"], encoding="utf8"
            )
        artifacts = []
        for item in items:
            role = item["role"]
            copy = None
            if _copy_name(role) in copies:
                copy = _copy_name(role)
                original = location(root, item)
                require(regular(original), "missing or unsafe result")
                if reserve is None:
                    shutil.copyfile(original, stage / copy)
                else:
                    capacity.copy_file(original, stage / copy, reserve)
                require(
                    digest(stage / copy) == item["sha256"],
                    "changed result during folder export",
                )
            artifacts.append({**dict(item), "copy": copy})
        report = {
            k: row[k]
            for k in (
                "id",
                "job",
                "number",
                "state",
                "detail",
                "started",
                "ended",
                "revision",
            )
        }
        (stage / "reports" / "result.json").write_bytes(
            _json({**report, "artifacts": artifacts})
        )


def recover_attempt(
    root: Path, db: sqlite3.Connection, job: int, number: int, attempt: str
) -> None:
    """A crash can occur after publication while copying a visible volume."""
    from .entry_export import finish_published

    target = ensure(root, db, job) / f"attempt-{number:03}"
    if os.path.lexists(target):
        finish_published(target, attempt)
    else:
        _copy_attempt(root, db, job, number)


def project_attempt(root: Path, result: Record) -> Record:
    """An export failure cannot change the terminal status of an attempt."""
    try:
        with transaction(root) as db:
            job = result["job"]
            if not db.execute(
                "SELECT 1 FROM job_folders WHERE job=?", (job,)
            ).fetchone():
                return result
            result["folder"] = path(db, job)
            _copy_attempt(root, db, job, result["number"])
    except (OSError, sqlite3.Error, ValueError) as exc:
        result["folder_warning"] = f"Could not export attempt view: {exc}"
    return result


def rebuild(root: Path, *, reserve_bytes: int = 0) -> None:
    """Run only on a newly restored project. No native software required."""
    with transaction(root) as db:
        for (job,) in db.execute("SELECT job FROM job_folders ORDER BY job"):
            ensure(root, db, job, create=True, restoring=True)
            for (number,) in db.execute(
                "SELECT number FROM attempts WHERE job=? ORDER BY number", (job,)
            ):
                _copy_attempt(root, db, job, number, restore_reserve=reserve_bytes)


def discard_copy(
    root: Path, db: sqlite3.Connection, revision: str, role: str, digest_expected: str
) -> str | None:
    row = db.execute(
        """SELECT a.job,a.number,f.path FROM attempts a JOIN revisions r ON r.attempt=a.id
            JOIN job_folders f ON f.job=a.job WHERE r.id=?""",
        (revision,),
    ).fetchone()
    if not row:
        return None
    try:
        dest = _directory(root, row["job"], row["path"])
        attempt = dest / f"attempt-{row['number']:03}"
        target = attempt / "outputs" / role
        if not target.exists() and not target.is_symlink():
            return None
        require(
            not attempt.is_symlink()
            and not target.parent.is_symlink()
            and regular(target)
            and digest(target) == digest_expected,
            "preserved changed or unsafe browsing copy",
        )
        target.unlink()
        return None
    except (OSError, ValueError) as exc:
        return str(exc)


def number(db: sqlite3.Connection, root: Path, reference: str) -> int:
    if re.fullmatch(r"[0-9]{1,19}", reference):
        value = int(reference)
        require(0 < value < 2**63, "invalid job number")
        return int(one(db, "SELECT id FROM jobs WHERE id=?", value)[0])
    candidate = Path(reference)
    if candidate.is_absolute():
        require(candidate.is_relative_to(root), "job folder outside this project")
        reference = candidate.relative_to(root).as_posix()
    require(
        _PATTERN.fullmatch(reference),
        "expected a job number or project-relative job folder",
    )
    row = one(db, "SELECT * FROM job_folders WHERE path=?", reference)
    require(row["path"] == reference, "use the exact saved job folder spelling")
    folder = _directory(root, row["job"], reference)
    marker = folder / "job.json"
    expected = _marker(db, row["job"])
    require(
        regular(marker)
        and marker.stat().st_size == len(expected)
        and marker.read_bytes() == expected,
        "job.json changed or missing, inspect by number",
    )
    return int(row["job"])


def revision(db: sqlite3.Connection, root: Path, reference: str) -> str:
    if re.fullmatch(r"[0-9a-f]{32}", reference):
        return str(one(db, "SELECT id FROM revisions WHERE id=?", reference)[0])
    token, sep, suffix = reference.partition("@")
    job = number(db, root, token)
    if sep:
        require(
            re.fullmatch(r"[1-9][0-9]{0,17}", suffix),
            "invalid attempt qualifier, use JOB@N",
        )
        return str(
            one(
                db,
                """SELECT r.id FROM attempts a JOIN revisions r ON a.id=r.attempt
            WHERE a.job=? AND a.number=? AND a.state='succeeded'""",
                job,
                int(suffix),
            )[0]
        )
    rows = list(
        db.execute(
            """SELECT r.id,a.state FROM attempts a LEFT JOIN revisions r ON a.id=r.attempt
        WHERE a.job=? AND a.number>? ORDER BY a.number""",
            (job, schema.boundary(db, job)),
        )
    )
    require(
        rows and rows[-1]["state"] == "succeeded" and rows[-1]["id"],
        "job has no current successful outcome, specify a successful JOB@N or revision",
    )
    require(
        sum(r["id"] is not None for r in rows) == 1,
        "ambiguous job with multiple results, use JOB@N or a revision ID",
    )
    return str(rows[-1]["id"])
