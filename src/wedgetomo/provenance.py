"""Bind native job evidence and its source to the exact committed records."""

import hashlib
import re
import sqlite3
from pathlib import Path

from . import alignment, diagnostics
from .bundle import Bundle, parse_json
from .execution import Execution, Product
from .geometry import require
from .jobs import Config
from .readers import check_log, controls, volume_path
from .series import source_data
from .storage import Record, artifact_path, availability, encode, one, transaction

PREFIX = "\nWedgeTomo evidence v1 SHA-256 "


def _hash(
    run: sqlite3.Row, kind: str, metadata: str, hashes: dict[str, str], transcript: str
) -> str:
    # Hash the original JSON as text so a change of type or precision is visible.
    data = [
        run["id"],
        run["job"],
        run["number"],
        run["input"],
        run["snapshot"],
        kind,
        metadata,
        sorted(hashes.items()),
        transcript,
    ]
    return hashlib.sha256(encode(data).encode()).hexdigest()


def _hashes(db: sqlite3.Connection, rid: str) -> dict[str, str]:
    return dict(
        db.execute("SELECT role,sha256 FROM artifacts WHERE revision=?", (rid,))
    )


def _transcripts(
    db: sqlite3.Connection,
    run: sqlite3.Row,
    kind: str,
    b: Bundle,
    hashes: dict[str, str],
    transcript: str,
) -> tuple[Record, dict[str, str]]:
    logs: dict[str, str] = {}
    snapshot: Record = parse_json(run["snapshot"])
    config = Config.model_validate(snapshot["requested"])
    parent = one(db, "SELECT * FROM revisions WHERE id=?", run["input"])
    expected_kind = "align" if kind == "alignment" else kind
    require(
        config.input == run["input"]
        and config.kind == expected_kind
        and parent["kind"] == ("prepared" if kind == "alignment" else "alignment")
        and snapshot["inherited"]
        == {
            "revision": parent["id"],
            "kind": parent["kind"],
            "metadata": parse_json(parent["metadata"]),
            "digests": _hashes(db, parent["id"]),
        }
        and snapshot["attempt"] == run["id"]
        and snapshot["workdir"] == "runs/" + run["id"]
        and snapshot["effective"] == config.effective()
        and snapshot["resources"] == config.resources.model_dump()
        and snapshot["ordered_ids"] == list(b.selection)
        and snapshot["pixel_A"] == b.pixel_A
        and snapshot["frame"] == b.frame
        and snapshot["history"]
        == (
            list(b.history)
            if kind == "alignment"
            else [*b.history, "global_translation"]
        ),
        "inconsistent native attempt lineage",
    )
    rows = [v.row() for v in b.selected()]
    if kind == "alignment":
        commands = alignment.COMMANDS
        outputs = [["tracks.fid"], list(alignment.FIT_FILES), ["aligned.mrc"]]
    else:
        commands = [controls(kind, rows)[0]]
        outputs = [[volume_path(kind)]]
    software = snapshot["software"]
    require(
        set(software) == {cmd[0] for cmd in commands}
        and snapshot["outputs"] == outputs,
        "mismatched native tools or outputs",
    )
    for expected, argv, files in zip(
        commands, snapshot["commands"], outputs, strict=True
    ):
        program = expected[0]
        item = software[program]
        require(
            item["version"] == ("5.1.12" if program in diagnostics.IMOD else "5.1.1")
            and all(
                re.fullmatch("[0-9a-f]{64}", item[k])
                for k in ("sha256", "binary_sha256")
            )
            and argv == [item["path"], *expected[1:]],
            "different native version or arguments",
        )
        start = f"\nAttempt {run['id']}\n$ " + encode(argv) + "\n"
        require(transcript.startswith(start), "native command log mismatch")
        log, sep, transcript = transcript[len(start) :].partition("\nVerified outputs ")
        receipt, newline, transcript = transcript.partition("\n")
        require(
            sep
            and newline
            and receipt
            == encode(
                {
                    name: hashes[Path(name).name if kind != "relion" else "volume.mrc"]
                    for name in files
                }
            ),
            "native output receipt mismatch",
        )
        if kind != "alignment":
            check_log(kind, log, rows, run["id"])
        logs[program] = log
    require(not transcript, "unexpected native transcript")
    return snapshot, logs


def check_record(
    db: sqlite3.Connection,
    revision: sqlite3.Row,
) -> tuple[sqlite3.Row, dict[str, str], str]:
    """Check a native record even when a managed result has been cleared."""
    run = one(
        db,
        "SELECT * FROM attempts WHERE id=? AND state='succeeded'",
        revision["attempt"],
    )
    require(run["input"] == revision["parent"], "inconsistent attempt parent")
    content = one(db, "SELECT content FROM logs WHERE attempt=?", run["id"])[0]
    transcript, sep, checksum = content.rpartition(PREFIX)
    hashes = _hashes(db, revision["id"])
    kind = revision["kind"]
    require(
        sep
        and checksum
        == _hash(run, kind, revision["metadata"], hashes, transcript) + "\n",
        "native evidence checksum mismatch",
    )
    return run, hashes, transcript


def published(
    root: Path,
    db: sqlite3.Connection,
    revision: sqlite3.Row,
    b: Bundle,
) -> tuple[sqlite3.Row, Record]:
    run, hashes, transcript = check_record(db, revision)
    require(
        hashes
        and all(
            availability(root, a) == "available"
            for a in db.execute(
                "SELECT * FROM artifacts WHERE revision=?", (revision["id"],)
            )
        ),
        "missing or changed native evidence",
    )
    snapshot, logs = _transcripts(db, run, revision["kind"], b, hashes, transcript)
    if revision["kind"] == "alignment":
        alignment.recheck_fit(
            artifact_path(root, revision["id"], "tracks.fid").parent,
            b,
            alignment.Solution.model_validate_json(revision["metadata"]),
            logs,
            set(hashes),
        )
    return run, snapshot


def alignment_input(
    root: Path, db: sqlite3.Connection, rid: str
) -> tuple[sqlite3.Row, Bundle, sqlite3.Row, Record]:
    align = one(db, "SELECT * FROM revisions WHERE id=? AND kind='alignment'", rid)
    b, _ = source_data(root, db, align["parent"])
    run, snap = published(root, db, align, b)
    return align, b, run, snap


def verify_publication(
    root: Path, db: sqlite3.Connection, revision: sqlite3.Row
) -> None:
    """Replay the exact sealed record and its ancestors before SQL commit."""
    parent = revision["parent"]
    if revision["kind"] == "alignment":
        bundle, _ = source_data(root, db, parent)
    else:
        _, bundle, _, _ = alignment_input(root, db, parent)
    published(root, db, revision, bundle)


def seal(ctx: Execution, product: Product) -> None:
    """Recheck the live input and the complete transcript before final publication."""
    transcript = ctx.log_text()
    with transaction(ctx.root) as db:
        run = one(db, "SELECT * FROM attempts WHERE id=?", ctx.attempt)
        require(run["state"] == "running", "cancelled before publication")
        require(run["snapshot"] == encode(ctx.plan), "changed native snapshot")
        if product.kind == "alignment":
            b, _ = source_data(ctx.root, db, run["input"])
        else:
            _, b, _, _ = alignment_input(ctx.root, db, run["input"])
        _transcripts(db, run, product.kind, b, product.hashes, transcript)
        checksum = _hash(
            run, product.kind, encode(product.metadata), product.hashes, transcript
        )
    end = PREFIX + checksum + "\n"
    ctx.append(end.encode())
    require(ctx.log_text() == transcript + end, "failed to seal native evidence")
