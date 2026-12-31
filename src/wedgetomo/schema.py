"""DDL is executed one statement at a time inside BEGIN IMMEDIATE."""

import sqlite3

APPLICATION = 0x57444745
BASE = (
    """CREATE TABLE project(id TEXT PRIMARY KEY NOT NULL, name TEXT NOT NULL,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE jobs(
    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, workspace TEXT NOT NULL,
    config TEXT NOT NULL, input TEXT REFERENCES revisions(id), hidden INTEGER NOT NULL DEFAULT 0 CHECK(hidden IN (0,1)),
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE attempts(
    id TEXT PRIMARY KEY NOT NULL, job INTEGER NOT NULL REFERENCES jobs(id),
    number INTEGER NOT NULL CHECK(number>0), input TEXT REFERENCES revisions(id),
    snapshot TEXT NOT NULL, state TEXT NOT NULL CHECK(state IN
    ('running','cancelling','failed','cancelled','succeeded','interrupted')),
    started TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, ended TEXT, detail TEXT,
    UNIQUE(job,number))""",
    "CREATE UNIQUE INDEX active_job ON attempts(job) WHERE state IN ('running','cancelling')",
    """CREATE TABLE revisions(
    id TEXT PRIMARY KEY NOT NULL, kind TEXT NOT NULL, parent TEXT REFERENCES revisions(id),
    attempt TEXT UNIQUE REFERENCES attempts(id), metadata TEXT NOT NULL,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""",
    """CREATE TABLE artifacts(
    revision TEXT NOT NULL REFERENCES revisions(id), role TEXT NOT NULL,
    path TEXT NOT NULL UNIQUE, sha256 TEXT NOT NULL, size INTEGER NOT NULL CHECK(size>=0),
    retention TEXT NOT NULL DEFAULT 'retained' CHECK(retention IN ('retained','removed','archived')),
    PRIMARY KEY(revision,role))""",
    """CREATE TABLE external_refs(
    revision TEXT NOT NULL REFERENCES revisions(id), path TEXT NOT NULL, sha256 TEXT NOT NULL,
    PRIMARY KEY(revision,path))""",
)
SCIENCE = (
    """CREATE TABLE series(
    revision TEXT PRIMARY KEY REFERENCES revisions(id), source_id TEXT NOT NULL, frame TEXT NOT NULL,
    pixel_A REAL NOT NULL CHECK(pixel_A>0), axis_deg REAL NOT NULL, history TEXT NOT NULL)""",
    """CREATE TABLE exposures(
    series TEXT NOT NULL REFERENCES series(revision), uid TEXT NOT NULL,
    acquisition INTEGER NOT NULL, angle_deg REAL NOT NULL, section INTEGER NOT NULL,
    selected_index INTEGER, exclusion TEXT, sha256 TEXT NOT NULL, pre_exposure REAL NOT NULL,
    defocus_A REAL NOT NULL, tracks TEXT NOT NULL, PRIMARY KEY(series,uid),
    UNIQUE(series,acquisition), UNIQUE(series,section), UNIQUE(series,selected_index),
    CHECK((selected_index IS NULL) != (exclusion IS NULL)))""",
    """CREATE TABLE logs(
    attempt TEXT PRIMARY KEY REFERENCES attempts(id), content TEXT NOT NULL)""",
    """CREATE TRIGGER freeze_snapshot BEFORE UPDATE OF id,job,number,input,snapshot,started ON attempts
    BEGIN SELECT RAISE(ABORT,'attempt snapshot is immutable'); END""",
    """CREATE TRIGGER freeze_artifact BEFORE UPDATE OF revision,role,path,sha256,size ON artifacts
    BEGIN SELECT RAISE(ABORT,'artifact identity is immutable'); END""",
    *(
        f"""CREATE TRIGGER immutable_{table}_{op} BEFORE {op} ON {table}
        BEGIN SELECT RAISE(ABORT,'immutable {table}'); END"""
        for table in (
            "project",
            "revisions",
            "series",
            "exposures",
            "external_refs",
            "logs",
        )
        for op in ("UPDATE", "DELETE")
    ),
)
# New roles are additive. Never rewrite a v2 snapshot, seal or JSON document.
RELATIONSHIPS = (
    """CREATE TABLE job_roles(
    job INTEGER NOT NULL REFERENCES jobs(id), role TEXT NOT NULL,
    revision TEXT NOT NULL REFERENCES revisions(id), PRIMARY KEY(job,role))""",
    """CREATE TABLE attempt_roles(
    attempt TEXT NOT NULL REFERENCES attempts(id), role TEXT NOT NULL,
    revision TEXT NOT NULL REFERENCES revisions(id), PRIMARY KEY(attempt,role))""",
    "CREATE INDEX job_consumers ON job_roles(revision)",
    "CREATE INDEX attempt_consumers ON attempt_roles(revision)",
    """CREATE TABLE catalog(
    revision TEXT PRIMARY KEY NOT NULL REFERENCES revisions(id), profile TEXT NOT NULL,
    record_sha256 TEXT NOT NULL CHECK(length(record_sha256)=64),
    seal TEXT NOT NULL CHECK(length(seal)=64))""",
    """CREATE TABLE job_folders(
    job INTEGER PRIMARY KEY REFERENCES jobs(id),
    path TEXT NOT NULL UNIQUE COLLATE NOCASE)""",
    """CREATE VIEW dependencies AS
    SELECT id AS child,parent AS revision FROM revisions WHERE parent IS NOT NULL
    UNION SELECT r.id,a.revision FROM attempt_roles a JOIN revisions r ON r.attempt=a.attempt""",
    """CREATE TRIGGER immutable_workflow BEFORE UPDATE OF kind,workspace,config,input ON jobs
    WHEN EXISTS(SELECT 1 FROM job_folders WHERE job=OLD.id)
    BEGIN SELECT RAISE(ABORT,'immutable workflow definition'); END""",
    """CREATE TRIGGER prevent_new_job_roles BEFORE INSERT ON job_roles
    WHEN EXISTS(SELECT 1 FROM attempts WHERE job=NEW.job)
    BEGIN SELECT RAISE(ABORT,'job has frozen attempts'); END""",
    """CREATE TRIGGER prevent_new_attempt_roles BEFORE INSERT ON attempt_roles
    WHEN NOT EXISTS(SELECT 1 FROM attempts a JOIN job_roles j ON j.job=a.job
        WHERE a.id=NEW.attempt AND j.role=NEW.role AND j.revision=NEW.revision AND a.state='running')
    BEGIN SELECT RAISE(ABORT,'attempt must pin existing job role while running'); END""",
    """CREATE TRIGGER freeze_terminal BEFORE UPDATE OF state,ended,detail ON attempts
    WHEN OLD.state NOT IN ('running','cancelling')
    BEGIN SELECT RAISE(ABORT,'immutable completed attempt'); END""",
    *(
        f"""CREATE TRIGGER immutable_{table}_{op} BEFORE {op} ON {table}
        BEGIN SELECT RAISE(ABORT,'immutable {table}'); END"""
        for table in ("job_roles", "attempt_roles", "catalog", "job_folders")
        for op in ("UPDATE", "DELETE")
    ),
)
STEPS = (BASE, SCIENCE, RELATIONSHIPS)
VERSION = len(STEPS)


def migrate(db: sqlite3.Connection, version: int) -> None:
    for target, step in enumerate(STEPS[version:], start=version + 1):
        for statement in step:
            db.execute(statement)
        db.execute(f"PRAGMA user_version={target}")


# Only explicit enrollment crosses this compatibility boundary. Ordinary projects
# still migrate to VERSION and remain usable with the previous release.
MANAGED_VERSION = 4
QUEUE = (
    """CREATE TABLE local_dispatch(
        id INTEGER PRIMARY KEY CHECK(id=1), paused INTEGER NOT NULL CHECK(paused IN (0,1)))""",
    "INSERT INTO local_dispatch VALUES(1,0)",
    """CREATE TABLE local_queue(
        ticket TEXT PRIMARY KEY NOT NULL CHECK(length(ticket)=32),
        job INTEGER NOT NULL REFERENCES jobs(id),
        config TEXT NOT NULL,
        memory_mib INTEGER NOT NULL CHECK(memory_mib > 0),
        retry INTEGER NOT NULL CHECK(retry IN (0,1)),
        submitted TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        state TEXT NOT NULL DEFAULT 'queued' CHECK(state IN ('queued','started','rejected','cancelled')),
        detail TEXT)""",
    """CREATE TABLE local_reports(
        ticket TEXT PRIMARY KEY NOT NULL REFERENCES local_queue(ticket) REFERENCES attempts(id),
        fields TEXT NOT NULL)""",
    *(
        f"""CREATE TRIGGER immutable_local_reports_{op} BEFORE {op} ON local_reports
        BEGIN SELECT RAISE(ABORT,'immutable local report'); END"""
        for op in ("UPDATE", "DELETE")
    ),
    "CREATE UNIQUE INDEX queued_job ON local_queue(job) WHERE state='queued'",
    """CREATE TRIGGER freeze_request BEFORE UPDATE ON local_queue
        WHEN OLD.state!='queued' OR NEW.state='queued' OR
        NEW.ticket!=OLD.ticket OR NEW.job!=OLD.job OR NEW.config!=OLD.config OR
        NEW.memory_mib!=OLD.memory_mib OR NEW.retry!=OLD.retry OR NEW.submitted!=OLD.submitted
        BEGIN SELECT RAISE(ABORT,'immutable local request'); END""",
    """CREATE TRIGGER keep_request BEFORE DELETE ON local_queue
        BEGIN SELECT RAISE(ABORT,'immutable local request'); END""",
)


def enroll(db: sqlite3.Connection) -> None:
    """Run in the coordinator's transaction after checking exclusive ownership."""
    version = version_number(db)
    if version in (VERSION, VERSION + METADATA_OFFSET, MODELS_VERSION, STA_VERSION):
        for statement in QUEUE:
            db.execute(statement)
        db.execute(f"PRAGMA user_version={version + 1}")


def managed(db: sqlite3.Connection) -> bool:
    return bool(
        db.execute("PRAGMA user_version").fetchone()[0]
        in (
            MANAGED_VERSION,
            SCHEDULED_VERSION,
            MANAGED_VERSION + METADATA_OFFSET,
            SCHEDULED_VERSION + METADATA_OFFSET,
            MANAGED_VERSION + METADATA_OFFSET + MODELS_OFFSET,
            MODELS_VERSION + 2,
            STA_VERSION + 1,
            LAST_VERSION,
        )
    )


def require_empty_queue(db: sqlite3.Connection) -> None:
    if (
        managed(db)
        and db.execute("SELECT 1 FROM local_queue WHERE state='queued'").fetchone()
    ):
        raise ValueError("queued jobs, finish or cancel first")


def check_queue(db: sqlite3.Connection) -> None:
    """Reject an ambiguous ticket/attempt relationship on restart or transfer."""
    if not managed(db):
        return
    if db.execute("SELECT COUNT(*) FROM local_dispatch WHERE id=1").fetchone()[0] != 1:
        raise ValueError("missing local dispatch settings")
    invalid = db.execute("""
        SELECT 1 FROM local_queue q LEFT JOIN attempts a ON q.ticket=a.id
        WHERE (q.state='started')!=(a.id IS NOT NULL) OR q.job!=a.job
        LIMIT 1""").fetchone()
    if invalid:
        raise ValueError("local queue attempt mismatch")
    check_batches(db)


# Only the master may opt a project into scheduled execution. Preserve the
# original schema 4 queue, all attempt numbers, logs and scientific records.
SCHEDULED_VERSION = 5
BATCH = (
    """CREATE TABLE batches(
        id TEXT PRIMARY KEY NOT NULL CHECK(length(id)=32), created_ns INTEGER NOT NULL,
        definition TEXT NOT NULL, digest TEXT NOT NULL CHECK(length(digest)=64))""",
    """CREATE TABLE submissions(
        token TEXT PRIMARY KEY NOT NULL CHECK(length(token)=32),
        batch TEXT NOT NULL REFERENCES batches(id), number INTEGER NOT NULL CHECK(number>0),
        request TEXT NOT NULL, root TEXT NOT NULL, owner TEXT NOT NULL, uid INTEGER NOT NULL,
        created_ns INTEGER NOT NULL, UNIQUE(batch,number))""",
    """CREATE TABLE tasks(
        attempt TEXT PRIMARY KEY NOT NULL REFERENCES attempts(id),
        token TEXT NOT NULL REFERENCES submissions(token), idx INTEGER NOT NULL CHECK(idx>=0),
        series TEXT NOT NULL, job INTEGER NOT NULL REFERENCES jobs(id),
        UNIQUE(token,idx), UNIQUE(token,series), UNIQUE(token,job))""",
    """CREATE TABLE prepared_calls(
        token TEXT PRIMARY KEY NOT NULL REFERENCES submissions(token), staged TEXT NOT NULL)""",
    """CREATE TABLE calls(
        token TEXT PRIMARY KEY NOT NULL REFERENCES submissions(token),
        sent_ns INTEGER NOT NULL, spec_sha256 TEXT NOT NULL CHECK(length(spec_sha256)=64),
        settings TEXT NOT NULL, argv TEXT NOT NULL, script TEXT NOT NULL)""",
    """CREATE TABLE receipts(
        token TEXT PRIMARY KEY NOT NULL REFERENCES calls(token),
        scheduler_id INTEGER NOT NULL CHECK(scheduler_id>0), received_ns INTEGER NOT NULL,
        source TEXT NOT NULL CHECK(source IN ('sbatch','recovered')), raw TEXT NOT NULL)""",
    """CREATE TABLE contacts(
        token TEXT PRIMARY KEY NOT NULL REFERENCES submissions(token),
        next_ns INTEGER NOT NULL, live_ns INTEGER, history_ns INTEGER,
        misses INTEGER NOT NULL DEFAULT 0, error TEXT)""",
    """CREATE TABLE observations(
        attempt TEXT NOT NULL REFERENCES tasks(attempt), seen_ns INTEGER NOT NULL,
        phase TEXT NOT NULL, status TEXT NOT NULL)""",
    "CREATE INDEX latest_observation ON observations(attempt,seen_ns)",
    """CREATE TABLE cancellation_requests(
        attempt TEXT PRIMARY KEY NOT NULL REFERENCES attempts(id), requested_ns INTEGER NOT NULL)""",
    """CREATE TABLE outcomes(
        attempt TEXT PRIMARY KEY NOT NULL REFERENCES tasks(attempt), verified_ns INTEGER NOT NULL,
        evidence TEXT NOT NULL)""",
    """CREATE TABLE job_resets(
        job INTEGER NOT NULL REFERENCES jobs(id), through_number INTEGER NOT NULL,
        created_ns INTEGER NOT NULL, prior TEXT NOT NULL, PRIMARY KEY(job,through_number))""",
    "DROP TRIGGER immutable_workflow",
    """CREATE TRIGGER immutable_workflow BEFORE UPDATE OF kind,workspace,config,input ON jobs
    WHEN EXISTS(SELECT 1 FROM job_folders WHERE job=OLD.id) AND
    (NEW.kind!=OLD.kind OR OLD.kind NOT IN ('align','imod','relion') OR NOT EXISTS(
       SELECT 1 FROM job_resets WHERE job=OLD.id
       AND through_number=(SELECT MAX(number) FROM attempts WHERE job=OLD.id)))
    BEGIN SELECT RAISE(ABORT,'immutable workflow definition'); END""",
    """CREATE TABLE subsets(
        id TEXT PRIMARY KEY NOT NULL, batch TEXT NOT NULL REFERENCES batches(id),
        created_ns INTEGER NOT NULL, coverage TEXT NOT NULL)""",
    """CREATE TABLE subset_pins(
        subset TEXT NOT NULL REFERENCES subsets(id), series TEXT NOT NULL,
        revision TEXT NOT NULL REFERENCES revisions(id), PRIMARY KEY(subset,series))""",
    """CREATE TABLE subset_consumers(
        job INTEGER PRIMARY KEY REFERENCES jobs(id), subset TEXT NOT NULL, series TEXT NOT NULL,
        FOREIGN KEY(subset,series) REFERENCES subset_pins(subset,series))""",
    "CREATE INDEX pinned_outputs ON subset_pins(revision)",
    *(
        f"""CREATE TRIGGER immutable_{table}_{op} BEFORE {op} ON {table}
        BEGIN SELECT RAISE(ABORT,'immutable {table}'); END"""
        for table in (
            "batches",
            "submissions",
            "tasks",
            "prepared_calls",
            "calls",
            "receipts",
            "observations",
            "cancellation_requests",
            "outcomes",
            "job_resets",
            "subsets",
            "subset_pins",
            "subset_consumers",
        )
        for op in ("UPDATE", "DELETE")
    ),
)


def scheduled(db: sqlite3.Connection) -> bool:
    return version_number(db) in (
        SCHEDULED_VERSION,
        SCHEDULED_VERSION + METADATA_OFFSET,
        MODELS_VERSION + 2,
        LAST_VERSION,
    )


def enable_batches(db: sqlite3.Connection) -> None:
    if not managed(db):
        raise ValueError("enroll the project with the master first")
    if not scheduled(db):
        for statement in BATCH:
            db.execute(statement)
        db.execute(f"PRAGMA user_version={version_number(db) + 1}")


def scheduled_attempt(db: sqlite3.Connection, attempt: str) -> bool:
    return (
        scheduled(db)
        and db.execute("SELECT 1 FROM tasks WHERE attempt=?", (attempt,)).fetchone()
        is not None
    )


def check_batches(db: sqlite3.Connection) -> None:
    if not scheduled(db):
        return
    if db.execute("""
        SELECT 1 FROM submissions s LEFT JOIN contacts c ON c.token=s.token
        WHERE c.token IS NULL OR NOT EXISTS (SELECT 1 FROM tasks t WHERE t.token=s.token)
        UNION ALL
        SELECT 1 FROM tasks t JOIN attempts a ON a.id=t.attempt
        LEFT JOIN outcomes o ON o.attempt=t.attempt
        LEFT JOIN local_queue q ON q.ticket=t.attempt
        WHERE t.job!=a.job OR (a.ended IS NULL)!=(o.attempt IS NULL) OR q.ticket IS NOT NULL
        UNION ALL
        SELECT 1 FROM subset_consumers c JOIN jobs j ON j.id=c.job
        JOIN subset_pins p ON c.subset=p.subset AND c.series=p.series
        WHERE j.input IS NOT p.revision
        UNION ALL
        SELECT 1 FROM subset_pins p JOIN subsets ss ON ss.id=p.subset
        JOIN revisions r ON r.id=p.revision
        LEFT JOIN tasks t ON t.attempt=r.attempt
        LEFT JOIN submissions s ON s.token=t.token
        WHERE t.series IS NOT p.series OR ss.batch IS NOT s.batch
        UNION ALL
        SELECT 1 FROM job_resets b LEFT JOIN attempts a
        ON a.job=b.job AND a.number=b.through_number WHERE a.ended IS NULL
        LIMIT 1""").fetchone():
        raise ValueError("invalid scheduled attempt history")
    from .batches import check_mappings

    check_mappings(db)


def boundary(db: sqlite3.Connection, job: int) -> int:
    if not scheduled(db):
        return 0
    return int(
        db.execute(
            "SELECT COALESCE(MAX(through_number),0) FROM job_resets WHERE job=?", (job,)
        ).fetchone()[0]
    )


# Versions 6, 7 and 8 retain the exact scheduling state of versions 3, 4 and 5.
# A pre-metadata writer must refuse a project once it owns these records.
METADATA_OFFSET = 3
# 9, 10 and 11 mark the first projects that may own /2 member records.
# Keep identical tables, IDs and scheduling state. Older writers then refuse
# to open the project instead of discarding a model they do not understand.
MODELS_OFFSET = 3
MODELS_VERSION = VERSION + METADATA_OFFSET + MODELS_OFFSET
# Preserve the standalone / managed / scheduled triplet on each writer change.
STA_OFFSET = 3
STA_VERSION = MODELS_VERSION + STA_OFFSET
LAST_VERSION = STA_VERSION + 2
METADATA = (
    """CREATE TABLE science_jobs(
        revision TEXT PRIMARY KEY NOT NULL REFERENCES revisions(id),
        job INTEGER NOT NULL REFERENCES jobs(id), attempt TEXT NOT NULL UNIQUE REFERENCES attempts(id),
        operation TEXT NOT NULL, header TEXT NOT NULL, sha256 TEXT NOT NULL CHECK(length(sha256)=64))""",
    """CREATE TABLE science_members(
        revision TEXT NOT NULL REFERENCES science_jobs(revision), series TEXT NOT NULL,
        stage TEXT NOT NULL, document TEXT NOT NULL, PRIMARY KEY(revision,series))""",
    "CREATE INDEX science_by_series ON science_members(series,stage,revision)",
    """CREATE TABLE science_views(
        revision TEXT NOT NULL, series TEXT NOT NULL, view_id TEXT NOT NULL, section INTEGER NOT NULL,
        acquisition INTEGER, tilt_order INTEGER NOT NULL, angle_deg REAL NOT NULL, exclusion TEXT,
        PRIMARY KEY(revision,series,view_id),
        FOREIGN KEY(revision,series) REFERENCES science_members(revision,series))""",
    """CREATE TABLE science_blocks(
        id TEXT PRIMARY KEY NOT NULL CHECK(length(id)=64), spec TEXT NOT NULL, data BLOB NOT NULL)""",
    """CREATE TABLE science_uses(
        revision TEXT NOT NULL, series TEXT NOT NULL, block TEXT NOT NULL REFERENCES science_blocks(id),
        PRIMARY KEY(revision,series,block),
        FOREIGN KEY(revision,series) REFERENCES science_members(revision,series))""",
    """CREATE TABLE publications(
        revision TEXT PRIMARY KEY NOT NULL REFERENCES science_jobs(revision),
        path TEXT NOT NULL UNIQUE, sha256 TEXT NOT NULL CHECK(length(sha256)=64),
        size INTEGER NOT NULL CHECK(size>0))""",
    """CREATE TABLE pending_files(
        revision TEXT PRIMARY KEY NOT NULL REFERENCES publications(revision),
        stage TEXT NOT NULL UNIQUE CHECK(length(stage)=32))""",
    *(
        f"""CREATE TRIGGER immutable_{table}_{op} BEFORE {op} ON {table}
        BEGIN SELECT RAISE(ABORT,'immutable {table}'); END"""
        for table in (
            "science_jobs",
            "science_members",
            "science_views",
            "science_blocks",
            "science_uses",
            "publications",
        )
        for op in ("UPDATE", "DELETE")
    ),
)


def version_number(db: sqlite3.Connection) -> int:
    return int(db.execute("PRAGMA user_version").fetchone()[0])


def has_metadata(db: sqlite3.Connection) -> bool:
    return VERSION + METADATA_OFFSET <= version_number(db) <= LAST_VERSION


def enable_metadata(db: sqlite3.Connection) -> None:
    if has_metadata(db):
        return
    version = version_number(db)
    if not db.in_transaction or not VERSION <= version <= SCHEDULED_VERSION:
        raise ValueError("metadata migration requires an active project transaction")
    for sql in METADATA:
        db.execute(sql)
    db.execute(f"PRAGMA user_version={version + METADATA_OFFSET}")


def has_models(db: sqlite3.Connection) -> bool:
    return MODELS_VERSION <= version_number(db) <= LAST_VERSION


def enable_models(db: sqlite3.Connection) -> None:
    if not db.in_transaction or not has_metadata(db):
        raise ValueError("model migration requires a project transaction with metadata")
    if not has_models(db):
        db.execute(f"PRAGMA user_version={version_number(db) + MODELS_OFFSET}")


def has_sta(db: sqlite3.Connection) -> bool:
    return STA_VERSION <= version_number(db) <= LAST_VERSION


# Additive to the /3 scientific records. A file has one owner. Earlier
# results keep their native path bindings even after a new job reuses it.
STA_LINKS = (
    """CREATE TABLE IF NOT EXISTS sta_origins(
        revision TEXT NOT NULL, role TEXT NOT NULL, path TEXT NOT NULL,
        size INTEGER NOT NULL CHECK(size>=0),
        PRIMARY KEY(revision,role),
        FOREIGN KEY(revision,path) REFERENCES external_refs(revision,path))""",
    """CREATE TABLE IF NOT EXISTS sta_links(
        consumer TEXT NOT NULL REFERENCES revisions(id), name TEXT NOT NULL,
        kind TEXT NOT NULL, owner TEXT NOT NULL REFERENCES revisions(id),
        role TEXT NOT NULL, external INTEGER NOT NULL CHECK(external IN (0,1)),
        PRIMARY KEY(consumer,name))""",
    "CREATE INDEX IF NOT EXISTS sta_users ON sta_links(owner,role)",
    """CREATE TABLE IF NOT EXISTS sta_extractions(
        fingerprint TEXT NOT NULL, revision TEXT NOT NULL REFERENCES revisions(id),
        particle TEXT NOT NULL, PRIMARY KEY(fingerprint,revision,particle))""",
    "CREATE INDEX IF NOT EXISTS sta_by_particle ON sta_extractions(particle,fingerprint)",
)


def enable_sta(db: sqlite3.Connection) -> None:
    """Older clients must refuse /3 documents before making any changes."""
    enable_models(db)
    if not has_sta(db):
        db.execute(f"PRAGMA user_version={version_number(db) + STA_OFFSET}")
    for statement in STA_LINKS:
        db.execute(statement)
