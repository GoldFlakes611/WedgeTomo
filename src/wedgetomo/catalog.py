"""Sealed scientific history. Eligibility is checked separately on each use."""

import hashlib
import sqlite3
from pathlib import Path

from .bundle import parse_json
from .geometry import require
from .recipes import SCIENTIFIC, SETTINGS, Recipe
from .storage import Record, availability, encode, one

PROFILE = "wedge.catalog/1"
INTAKE = "wedge.measured-intake/3"
PROCESSING = "wedge.measured-processing/4"
MEASURED = {"acquisition", "tilt-series", "measured-alignment", "selection"}


def current_input(kind: str, metadata: Record) -> bool:
    """A historical verdict is not a grant to process an unverified input."""
    if kind in MEASURED and metadata.get("verified_by") != INTAKE:
        return False
    # A development fit could be internally consistent after substituting
    # an inter-image shift. Preserve those records, never process them anew.
    generated = (
        kind in {"measured-alignment", "selection"} and "inherited_assets" in metadata
    ) or (kind == "tomogram" and "native_sha256" in metadata)
    return not generated or metadata.get("native_checks") == PROCESSING


LEGACY = frozenset({"prepared", "probe", "alignment", "imod", "relion"})


def roles(db: sqlite3.Connection, owner: int | str) -> dict[str, str]:
    sql = (
        "SELECT role,revision FROM job_roles WHERE job=?"
        if isinstance(owner, int)
        else "SELECT role,revision FROM attempt_roles WHERE attempt=?"
    )
    return dict(db.execute(sql + " ORDER BY role", (owner,)))


def _evidence(db: sqlite3.Connection, rid: str, profile: str) -> tuple[Record, str]:
    """Use original serialized fields. Reading history never regenerates argv."""
    row = one(
        db,
        """SELECT r.*,a.job,a.number,a.id AS run,a.input,a.snapshot,
            l.content,j.config,j.kind AS operation,j.workspace,j.input AS primary_input,f.path AS folder
            FROM revisions r JOIN attempts a ON r.attempt=a.id
            JOIN jobs j ON j.id=a.job JOIN job_folders f ON f.job=a.job
            JOIN logs l ON l.attempt=a.id WHERE r.id=? AND a.state='succeeded'""",
        rid,
    )
    pins = roles(db, row["run"])
    snap = parse_json(row["snapshot"])
    config = parse_json(row["config"])
    require(
        pins == roles(db, row["job"]) == config["pins"]
        and config == snap["requested"]
        and row["operation"] == config["kind"]
        and row["workspace"] == config["workspace"]
        and row["input"] == row["parent"] == row["primary_input"]
        and row["run"] == snap["attempt"]
        and row["folder"] == snap["output"]
        and set(snap["inherited"]) == set(pins)
        and all(
            snap["inherited"][role]["revision"] == rev for role, rev in pins.items()
        ),
        "inconsistent pinned relationships",
    )
    items = list(
        db.execute(
            "SELECT role,sha256,size,path FROM artifacts WHERE revision=? ORDER BY role",
            (rid,),
        )
    )
    hashes = {a["role"]: a["sha256"] for a in items}
    require("record.json" in hashes, "missing catalog record")
    original = [profile, list(row), sorted(pins.items()), [list(i) for i in items]]
    digest = hashlib.sha256(encode(original).encode()).hexdigest()
    return {
        "profile": profile,
        "revision": rid,
        "kind": row["kind"],
        "record_sha256": hashes["record.json"],
        "digests": hashes,
        "pins": pins,
        "metadata": parse_json(row["metadata"]),
    }, digest


def seal(db: sqlite3.Connection, rid: str) -> None:
    evidence, checksum = _evidence(db, rid, PROFILE)
    db.execute(
        "INSERT INTO catalog VALUES(?,?,?,?)",
        (rid, PROFILE, evidence["record_sha256"], checksum),
    )


def history(db: sqlite3.Connection, rid: str) -> Record:
    entry = db.execute("SELECT * FROM catalog WHERE revision=?", (rid,)).fetchone()
    require(entry is not None, f"missing catalog seal for revision {rid}")
    record, checksum = _evidence(db, rid, entry["profile"])
    require(
        checksum == entry["seal"] and record["record_sha256"] == entry["record_sha256"],
        "catalog evidence checksum mismatch",
    )
    return {**record, "seal": checksum}


def inherit(root: Path, db: sqlite3.Connection, c: Recipe) -> Record:
    """Validate every reachable parent once, including non-primary inputs."""
    if c.kind == "sta":
        return {
            role: {
                "revision": rid,
                "sha256": one(
                    db, "SELECT sha256 FROM publications WHERE revision=?", rid
                )[0],
            }
            for role, rid in c.pins.items()
        }
    if c.kind == "intake":
        require(
            c.parameters.get("project") == one(db, "SELECT id FROM project")[0],
            "intake request belongs to a different project",
        )
        if c.input:
            from . import checks, snapshot

            checksum = checks.Graph(db).verify(c.input)
            row = one(db, "SELECT header FROM science_jobs WHERE revision=?", c.input)
            header = snapshot.parse(snapshot.Header, row["header"])
            p = header.provenance
            require(
                len(header.members) == 1
                and (*p.upstream, p.execution)[0].operation == "intake",
                "previous revision must be a published intake",
            )
            return {
                "previous": {
                    "series": header.members[0].series,
                    "revision": c.input,
                    "sha256": checksum,
                }
            }
        return {}
    if c.kind in SCIENTIFIC:
        from .links import require_current

        return require_current(root, db, c)
    visited: dict[str, Record] = {}
    active: set[str] = set()

    def load(rid: str) -> Record:
        if rid in visited:
            return visited[rid]
        require(rid not in active, "cyclic scientific lineage")
        active.add(rid)
        data = history(db, rid)
        require(data["profile"] == PROFILE, "historical profile is read-only")
        for item in db.execute("SELECT * FROM artifacts WHERE revision=?", (rid,)):
            state = availability(root, item)
            require(state == "available", f"{rid}/{item['role']} is {state}")
        parents = {key: load(pin) for key, pin in data["pins"].items()}
        attempt = one(
            db,
            "SELECT snapshot FROM attempts a JOIN revisions r ON r.attempt=a.id WHERE r.id=?",
            rid,
        )
        require(
            parse_json(attempt["snapshot"])["inherited"] == parents,
            "inherited records differ from pinned inputs",
        )
        active.remove(rid)
        visited[rid] = data
        return data

    result: Record = {}
    for role, kinds in c.roles().items():
        rid = c.pins[role]
        require(
            one(db, "SELECT kind FROM revisions WHERE id=?", rid)[0] in kinds,
            f"{role} needs {sorted(kinds)}",
        )
        item = load(rid)
        if role != "previous":
            require(
                current_input(item["kind"], item["metadata"]),
                "historical measured input is read-only, re-import its evidence with the current checks",
            )
        result[role] = item
    return result


def check_job(db: sqlite3.Connection, job: int) -> None:
    """Even an interrupted attempt must retain all roles and its original intent."""
    row = one(
        db,
        "SELECT j.*,f.path FROM jobs j LEFT JOIN job_folders f ON j.id=f.job WHERE j.id=?",
        job,
    )
    config = parse_json(row["config"])
    pins = roles(db, job)
    require(
        isinstance(config, dict)
        and row["path"]
        and config.get("pins") == pins
        and row["kind"] == config.get("kind")
        and row["workspace"] == config.get("workspace"),
        "missing or inconsistent scientific job relationship",
    )
    for n, item in enumerate(
        db.execute(
            """SELECT a.*,l.attempt AS logged, r.id AS revision FROM attempts a
                 LEFT JOIN logs l ON l.attempt=a.id LEFT JOIN revisions r ON r.attempt=a.id
                 WHERE a.job=? ORDER BY a.number""",
            (job,),
        ),
        1,
    ):
        snapshot = parse_json(item["snapshot"])
        require(
            isinstance(snapshot, dict)
            and snapshot.get("attempt") == item["id"]
            and snapshot.get("output") == row["path"]
            and snapshot.get("requested") == config
            and row["input"] == item["input"]
            and item["number"] == n
            and roles(db, item["id"]) == pins
            and bool(item["logged"]) == (item["state"] not in ("running", "cancelling"))
            and bool(item["revision"]) == (item["state"] == "succeeded"),
            "inconsistent scientific attempt or missing input roles",
        )


def check_history(db: sqlite3.Connection) -> None:
    """Check catalog completeness independently of which seals survived."""
    if db.execute("PRAGMA user_version").fetchone()[0] < 3:
        return
    for job, kind, folder in db.execute(
        "SELECT j.id,j.kind,f.path FROM jobs j LEFT JOIN job_folders f ON f.job=j.id"
    ):
        # Earlier versions also stored opaque, unversioned definitions.
        if kind in SETTINGS or (
            folder and kind not in {"probe", "align", "imod", "relion"}
        ):
            check_job(db, job)
    for row in db.execute("""SELECT r.id,r.kind,r.attempt,c.revision
            FROM revisions r LEFT JOIN catalog c ON c.revision=r.id"""):
        if row["revision"] or (row["attempt"] and row["kind"] not in LEGACY):
            history(db, row["id"])

    from .dispatch import check_history as check_scientific_batches

    check_scientific_batches(db)
