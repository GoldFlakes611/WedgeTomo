"""Import from private copies. One transaction attaches every exposure and artifact."""

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

from .bundle import Bundle, parse_json
from .catalog import LEGACY, history
from .geometry import require
from .storage import (
    Record,
    availability,
    digest,
    encode,
    one,
    publish,
    regular,
    transaction,
    uid,
    verified,
)


def import_bundle(root: Path, source: Path, track_source: bool = False) -> Record:
    require(type(track_source) is bool, "track_source must be boolean")
    revision = uid()
    with tempfile.TemporaryDirectory() as folder:
        stage = Path(folder)
        files = {}
        expected = {}
        for role, limit in (("bundle.json", 1_000_000), ("raw.mrc", 3277824)):
            path = source / role
            require(
                regular(path) and path.stat().st_size <= limit,
                f"missing, unsafe or oversized {role}",
            )
            expected[role] = (path.stat().st_size, digest(path))
            files[role] = stage / role
        for role, staged in files.items():
            shutil.copyfile(source / role, staged)
            require(
                regular(staged)
                and (staged.stat().st_size, digest(staged)) == expected[role],
                f"{role} changed during staging",
            )
        bundle = Bundle.parse(files["bundle.json"].read_text(encoding="utf8"))
        bundle.verify(files["raw.mrc"])
        with transaction(root) as db:
            db.execute(
                "INSERT INTO revisions(id,kind,metadata) VALUES(?,'prepared',?)",
                (revision, encode(bundle.model_dump(exclude={"views", "selection"}))),
            )
            db.execute(
                "INSERT INTO series VALUES(?,?,?,?,?,?)",
                (
                    revision,
                    bundle.series,
                    bundle.frame,
                    bundle.pixel_A,
                    bundle.axis_deg,
                    encode(bundle.history),
                ),
            )
            positions = {key: i for i, key in enumerate(bundle.selection)}
            for view in bundle.views:
                db.execute(
                    "INSERT INTO exposures VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        revision,
                        view.id,
                        view.acquisition,
                        view.angle_deg,
                        view.section,
                        positions.get(view.id),
                        view.exclusion,
                        view.sha256,
                        view.pre_exposure_e_A2,
                        view.defocus_A,
                        encode(view.tracks_px),
                    ),
                )
            publish(root, db, revision, files)
            actual = {
                row["role"]: (row["size"], row["sha256"])
                for row in db.execute(
                    "SELECT * FROM artifacts WHERE revision=?", (revision,)
                )
            }
            require(actual == expected, "artifact changed during import publication")
            for name, captured in expected.items():
                # Check every managed file again after the last copy and
                # preserve the original bytes that passed validation.
                verified(root, db, revision, name)
                original = source / name
                require(
                    regular(original)
                    and (original.stat().st_size, digest(original)) == captured,
                    f"source {name} changed during import",
                )
                if track_source:
                    db.execute(
                        "INSERT INTO external_refs VALUES(?,?,?)",
                        (revision, str(original.resolve()), captured[1]),
                    )
    return {
        "revision": revision,
        "series": bundle.series,
        "selected": len(bundle.selection),
        "total": len(bundle.views),
    }


def load(db: sqlite3.Connection, revision: str) -> Bundle:
    meta = parse_json(
        one(
            db,
            "SELECT metadata FROM revisions WHERE id=? AND kind='prepared'",
            revision,
        )["metadata"]
    )
    require(
        isinstance(meta, dict)
        and set(meta) == set(Bundle.model_fields) - {"selection", "views"},
        "inconsistent prepared metadata fields",
    )
    series = one(db, "SELECT * FROM series WHERE revision=?", revision)
    require(
        (
            series["source_id"],
            series["frame"],
            series["pixel_A"],
            series["axis_deg"],
            parse_json(series["history"]),
        )
        == (
            meta["series"],
            meta["frame"],
            meta["pixel_A"],
            meta["axis_deg"],
            meta["history"],
        ),
        "inconsistent series record",
    )
    views = []
    selected = []
    for v in db.execute(
        "SELECT * FROM exposures WHERE series=? ORDER BY acquisition", (revision,)
    ):
        views.append(
            dict(
                id=v["uid"],
                acquisition=v["acquisition"],
                section=v["section"],
                angle_deg=v["angle_deg"],
                sha256=v["sha256"],
                pre_exposure_e_A2=v["pre_exposure"],
                defocus_A=v["defocus_A"],
                exclusion=v["exclusion"],
                tracks_px=parse_json(v["tracks"]),
            )
        )
        if v["selected_index"] is not None:
            selected.append((v["selected_index"], v["uid"]))
    require(
        sorted(i for i, _ in selected) == list(range(31)), "incomplete selected indices"
    )
    return Bundle.parse(
        encode({**meta, "views": views, "selection": [u for _, u in sorted(selected)]})
    )


def _check_manifest(
    root: Path, db: sqlite3.Connection, revision: str, bundle: Bundle
) -> None:
    evidence = Bundle.parse(
        verified(root, db, revision, "bundle.json").read_text(encoding="utf8")
    )
    require(
        evidence.model_copy(
            update={"views": tuple(sorted(evidence.views, key=lambda v: v.acquisition))}
        )
        == bundle,
        "metadata no longer agrees with original",
    )


def source_data(
    root: Path, db: sqlite3.Connection, revision: str
) -> tuple[Bundle, Path]:
    bundle = load(db, revision)
    _check_manifest(root, db, revision, bundle)
    return bundle, verified(root, db, revision, "raw.mrc")


def describe(root: Path, revision: str) -> Record:
    with transaction(root, reading=True) as db:
        row = one(db, "SELECT * FROM revisions WHERE id=?", revision)
        assets = [
            {**dict(item), "status": availability(root, item)}
            for item in db.execute(
                "SELECT * FROM artifacts WHERE revision=? ORDER BY role", (revision,)
            )
        ]
        report = {**dict(row), "artifacts": assets}
        if (
            row["kind"] not in LEGACY
            or db.execute(
                "SELECT 1 FROM catalog WHERE revision=?", (revision,)
            ).fetchone()
        ):
            report.update(history(db, revision))
        elif row["kind"] == "prepared":
            bundle = load(db, revision)
            states = {a["role"]: a["status"] for a in assets}
            require(
                set(states) == {"bundle.json", "raw.mrc"},
                "incomplete prepared artifact inventory",
            )
            if states["bundle.json"] == "available":
                _check_manifest(root, db, revision, bundle)
            else:
                report["warning"] = (
                    "original manifest unavailable, showing unverified database metadata"
                )
            report["metadata"] = bundle.model_dump(mode="json")
        else:
            if row["kind"] in ("alignment", "imod", "relion"):
                from .provenance import check_record

                check_record(db, row)
            report["metadata"] = json.loads(row["metadata"])
        return report


def revisions(root: Path) -> list[Record]:
    with transaction(root, reading=True) as db:
        return [
            dict(r)
            for r in db.execute(
                "SELECT id,kind,parent,attempt,created FROM revisions ORDER BY rowid"
            )
        ]
