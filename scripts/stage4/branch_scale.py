"""Measure two metadata branches and two selections without native workloads."""

import argparse
import json
import os
import resource
import runpy
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from wedgetomo import metadata, requests, services, snapshot, storage, transfer
from wedgetomo.geometry import require


def branch(base, names, fixture, index):
    members, blocks = [], {}
    for i, name in enumerate(names):
        member, values = fixture["fitted"](name, index + i / 1024)
        members.append(member)
        blocks.update(values)
    provenance = fixture["provenance"](
        ("d" if index else "e") * 32, ("f" if index else "c") * 32
    )
    data = snapshot.Snapshot.freeze(provenance, tuple(members), blocks)
    require(len(data.blocks) == len(names) + 2, "unexpected block sharing")
    for asset in data.assets():
        path = base / "markers" / asset.path
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            path.write_text(asset.path)
        require(storage.digest(path) == asset.sha256, "marker mismatch")
    path = base / f"input{index}.wtmd"
    digest = snapshot.write(path, data)
    result = transfer.ingest(
        base / "project", path, assets=base / "markers", expected=digest
    )
    require(result["state"] == "succeeded", result["detail"])
    return result["revision"]


def storage_report(project):
    sizes = Counter()
    count = 0
    for item in project.rglob("*"):
        if not item.is_file():
            continue
        count += 1
        if item.name.startswith(storage.DB):
            kind = "database"
        elif item.suffix == ".wtmd":
            kind = "snapshots"
        elif item.name.startswith("asset-") and item.suffix == ".data":
            kind = "markers"
        else:
            kind = "other"
        sizes[kind] += item.stat().st_size
    with storage.transaction(project, reading=True) as db:
        pages = dict(db.execute("SELECT name,sum(pgsize) FROM dbstat GROUP BY name"))
        blocks, payload = db.execute(
            "SELECT count(*),sum(length(data)) FROM science_blocks"
        ).fetchone()
        free = (
            db.execute("PRAGMA freelist_count").fetchone()[0]
            * db.execute("PRAGMA page_size").fetchone()[0]
        )
    return dict(
        files=count,
        bytes=dict(sizes),
        total_bytes=sum(sizes.values()),
        database_pages_bytes=pages,
        free_page_bytes=free,
        unique_blocks=blocks,
        encoded_block_bytes=payload,
    )


def count_reads(project, *args, audit=False):
    """Repeat one untimed read, counting decoded blocks including shared repeats."""
    keys = []
    read = snapshot.read_block

    def counted(key, spec, data):
        keys.append(key)
        return read(key, spec, data)

    with patch.object(snapshot, "read_block", counted):
        if audit:
            with storage.transaction(project, reading=True) as db:
                metadata.check(db)
        else:
            metadata.inspect(project, *args)
    return dict(total=len(keys), distinct=len(set(keys)))


def measure(base, n):
    os.environ["WEDGE_HOME"] = str(base / "home")
    fixture = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "tests/science_fixtures.py")
    )
    project = base / "project"
    storage.initialize(project, "Synthetic branch benchmark")
    names = [f"viewset{i:03}" for i in range(n)]
    timings = {}

    def timed(label, func, *args):
        start = time.perf_counter()
        output = func(*args)
        timings.setdefault(label, []).append(time.perf_counter() - start)
        return output

    branches = [
        timed("generate_and_import", branch, base, names, fixture, j) for j in range(2)
    ]
    revisions = []
    for j in range(2):
        selection = requests.Selection(
            format="wedge.science-selection/1",
            name="mixed",
            previous=revisions[-1] if revisions else None,
            choices=[
                requests.Choice(
                    series=name,
                    revision=branches[(i + j) % 2],
                    reason="alternate branches",
                )
                for i, name in enumerate(names)
            ],
        )
        result = timed("publish_selection", services.select, project, selection)
        revisions.append(result["revision"])
    for _ in range(5):
        publications = timed("list", metadata.inspect, project)["publications"]
        require(
            len(publications) == 4
            and all(p["state"] == "verified" for p in publications),
            "incomplete listing",
        )
        single = timed(
            "one_series", metadata.inspect, project, revisions[-1], names[n // 2]
        )
        require(single["loaded_blocks"] == 3, "unexpected single-series block count")
    for j, rid in enumerate(revisions):
        with storage.transaction(project, reading=True) as db:
            data = timed("full_selection", metadata.load, db, rid)
            require(
                len(data.blocks) == n + 2 and list(data.members) == names,
                "incomplete selection",
            )
            for i, name in enumerate(names):
                actual = data.members[name].views[0].transform.rigid.shift_px
                require(
                    actual == (0.125 + (i + j) % 2 + i / 1024, -1.375),
                    "changed selection",
                )
    listing = count_reads(project)
    lookup = count_reads(project, revisions[-1], names[n // 2])
    require(lookup == dict(total=3, distinct=3), "nonselective lookup")
    # The original 0.4.0 list included this audit. Measure it separately on
    # the same four revisions, after all timed reads and value comparisons.
    audit = count_reads(project, audit=True)
    report = storage_report(project)
    require(report["unique_blocks"] == 2 * n + 2, "failed to share numerical blocks")
    return dict(
        series=n,
        native_jobs=0,
        seconds=timings,
        storage=report,
        loaded_blocks=dict(
            list=listing, one=lookup, full=len(data.blocks), audit=audit
        ),
        peak_process_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_child_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, choices=(5, 30, 100))
    args = parser.parse_args()
    if args.series:
        with tempfile.TemporaryDirectory() as directory:
            print(json.dumps(measure(Path(directory), args.series), allow_nan=False))
    else:
        for count in (5, 30, 100):
            subprocess.run(
                [sys.executable, __file__, "--series", str(count)], check=True
            )
