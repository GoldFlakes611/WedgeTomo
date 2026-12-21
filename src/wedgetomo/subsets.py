"""Immutable progressive result selections, verified exports and explicit consumers."""

import os
import shutil
import sqlite3
import time
from pathlib import Path

from . import batches, jobs
from .bundle import parse_json
from .geometry import require
from .lane import Batch
from .placement import Request
from .storage import (
    Record,
    digest,
    encode,
    one,
    reserve,
    sync_dir,
    transaction,
    uid,
    verified,
    within,
)


def freeze(root: Path, batch: str, numbers: list[int]) -> Record:
    require(isinstance(numbers, list), "expected a list of job numbers")
    numbers = list(numbers)
    for number in numbers:
        jobs.check_number(number)
    require(len(numbers) == len(set(numbers)), "duplicate selection")
    with transaction(root) as db:
        members = batches.definition(db, batch)["members"]
        expected = {m["job"]: m["series"] for m in members}
        require(set(numbers) <= expected.keys(), "job outside batch")
        rows = {r["job"]: r for r in batches.latest(db, batch)}
        selected = numbers or [n for n in expected if rows[n]["state"] == "succeeded"]
        require(selected, "no successful series yet")
        products = {}
        for n in selected:
            row = rows[n]
            require(
                row["state"] == "succeeded" and row["revision"],
                f"job {n} has no validated result",
            )
            product = batches.product(root, db, row["revision"])
            require(
                product["attempt"] == row["attempt"]
                and product["job"] == n
                and row["series"] == expected[n],
                "wrong source attempt",
            )
            products[expected[n]] = product
        coverage = {
            "expected": list(expected.values()),
            "complete": len(products) == len(expected),
            "missing": [expected[n] for n, r in rows.items() if not r["verified_ns"]],
            "failed": {
                expected[n]: r["state"]
                for n, r in rows.items()
                if r["verified_ns"] and r["state"] != "succeeded"
            },
            "excluded": [
                s
                for n, s in expected.items()
                if n not in selected and rows[n]["state"] == "succeeded"
            ],
            "products": products,
        }
        subset = uid()
        now = time.time_ns()
        db.execute(
            "INSERT INTO subsets VALUES(?,?,?,?)",
            (subset, batch, now, encode(coverage)),
        )
        db.executemany(
            "INSERT INTO subset_pins VALUES(?,?,?)",
            [(subset, s, r["revision"]) for s, r in products.items()],
        )
        return {"snapshot": subset, "batch": batch, "created_ns": now, **coverage}


def _read(root: Path, db: sqlite3.Connection, subset: str) -> Record:
    item = one(db, "SELECT * FROM subsets WHERE id=?", subset)
    data = parse_json(item["coverage"])
    pins = dict(
        db.execute("SELECT series,revision FROM subset_pins WHERE subset=?", (subset,))
    )
    require(
        pins and {k: v["revision"] for k, v in data["products"].items()} == pins,
        "snapshot pin mismatch",
    )
    for series, revision in pins.items():
        require(
            batches.product(root, db, revision) == data["products"][series],
            "snapshot output identity changed",
        )
    return {
        "snapshot": subset,
        "batch": item["batch"],
        "created_ns": item["created_ns"],
        **data,
    }


def inspect(root: Path, subset: str) -> Record:
    with transaction(root, reading=True) as db:
        return _read(root, db, subset)


def export(root: Path, subset: str, dest: Path) -> Record:
    """A destination is a complete export only after its final manifest exists."""
    root = root.resolve()
    require(
        not within(dest, root) and not dest.is_symlink(),
        "export must be outside project",
    )
    dest = dest.resolve()
    with transaction(root, reading=True) as db:
        data = _read(root, db, subset)
        sources = {
            s: {
                role: verified(root, db, p["revision"], role) for role in p["artifacts"]
            }
            for s, p in data["products"].items()
        }
    with reserve(dest):
        for series, files in sources.items():
            product = data["products"][series]
            directory = dest / product["revision"]
            directory.mkdir(mode=0o700)
            for role, source in files.items():
                target = directory / role
                with source.open("rb") as src, target.open("xb") as out:
                    shutil.copyfileobj(src, out)
                    out.flush()
                    os.fsync(out.fileno())
                require(
                    digest(target) == product["artifacts"][role],
                    "copy verification failed",
                )
            sync_dir(directory)
        with (dest / "snapshot.json").open("x", encoding="utf8") as out:
            out.write(encode(data))
            out.flush()
            os.fsync(out.fileno())
        sync_dir(dest)
        sync_dir(dest.parent)
    return {**data, "destination": str(dest)}


def consume(root: Path, subset: str) -> Record:
    """Create a checksum job for each selected primary product, without dispatch."""
    with transaction(root) as db:
        data = _read(root, db, subset)
        saved = []
        for series, product in data["products"].items():
            config = jobs.Config(
                kind="probe",
                input=product["revision"],
                parameters={"behavior": "checksum"},
            )
            jobs.check_pin(db, config)
            number = db.execute(
                "INSERT INTO jobs(kind,workspace,config,input) VALUES(?,?,?,?)",
                (config.kind, config.workspace, config.model_dump_json(), config.input),
            ).lastrowid
            db.execute(
                "INSERT INTO subset_consumers VALUES(?,?,?)", (number, subset, series)
            )
            saved.append({"series": series, "job": number, "input": config.input})
        return {"snapshot": subset, "complete": data["complete"], "consumers": saved}


def retry(root: Path, batch: str, request: Request | None) -> Batch:
    if request is not None:
        require(isinstance(request, Request), "expected a resource request")
        request = Request.model_validate(request.model_dump())
    with transaction(root, reading=True) as db:
        frozen = batches.definition(db, batch)
        current = Batch.model_validate_json(
            one(
                db,
                "SELECT request FROM submissions WHERE batch=? ORDER BY number DESC LIMIT 1",
                batch,
            )[0]
        )
        rows = batches.latest(db, batch)
        require(
            all(x["verified_ns"] for x in rows),
            "wait for confirmed outcomes before retrying",
        )
        pending = {r["series"] for r in rows if r["state"] != "succeeded"}
        require(pending, "nothing left to retry")
        members = [
            {"job": m["job"], "series": m["series"]}
            for m in frozen["members"]
            if m["series"] in pending
        ]
        if request is not None:
            require(
                request.tasks == len(pending),
                "retry task count must equal unfinished count",
            )
        resources = (current.request if request is None else request).model_dump()
        resources["tasks"] = len(pending)
        spec = Batch.model_validate(
            {
                "members": members,
                "request": resources,
                "site": current.site.model_dump(),
            }
        )
        batches.verify_retry(root, db, batch, spec, batches._members(root, db, spec))
        return spec
