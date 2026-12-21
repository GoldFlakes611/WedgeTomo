"""Verify the common parent, reader evidence and real volumes without launching tools."""

import json
from pathlib import Path

from . import folders
from .alignment import Solution, check_title
from .geometry import AXES, DISTANCE, errors, read_mrc, require
from .provenance import alignment_input, published
from .readers import check_reader
from .reconstruction import check_tilt_report, metadata, validate
from .storage import Record, one, transaction, verified


def _check_measurements(saved: Record, measured: Record) -> None:
    # The recorded bytes have already been checked against their checksum.
    # A fresh float64 calculation may differ slightly across CPU libraries.
    expected = {**measured, "signal": dict(measured["signal"])}
    for old, new, field in (
        (saved, expected, "min_contrast"),
        (saved["signal"], expected["signal"], "max_abs_error"),
    ):
        require(
            abs(old[field] - new[field]) <= 1e-9,
            f"saved measurement mismatch for {field}",
        )
        new[field] = old[field]
    require(saved == expected, "saved measurement mismatch")


def compare(root: Path, imod: str, relion: str) -> Record:
    root = root.resolve(strict=True)
    with transaction(root, reading=True) as db:
        imod = folders.revision(db, root, imod)
        relion = folders.revision(db, root, relion)
        measured = (
            one(db, "SELECT kind FROM revisions WHERE id=?", imod)[0] == "tomogram"
        )
    if measured:
        from . import measured_comparison

        return measured_comparison.compare(root, imod, relion)
    with transaction(root, reading=True) as db:
        outputs = {
            engine: one(
                db, "SELECT * FROM revisions WHERE id=? AND kind=?", rid, engine
            )
            for engine, rid in [("imod", imod), ("relion", relion)]
        }
        parent = outputs["imod"]["parent"]
        require(
            parent == outputs["relion"]["parent"], "two distinct alignment revisions"
        )
        align, b, fit, plan = alignment_input(root, db, parent)
        solution = Solution.model_validate_json(align["metadata"])
        path = verified(root, db, parent, "aligned.mrc")
        stack = read_mrc(path, (31, 160, 160), native="aligned")
        check_title(path, align["attempt"], b"NEWSTACK:")
        solution.verify(b, align["parent"], stack)
        hashes = {t.uid: t.sha256 for t in solution.transforms}
        rows = solution.rows(b)
        tools = {
            "alignment": {
                "revision": parent,
                "attempt": fit["id"],
                "job": fit["job"],
                "software": plan["software"],
            }
        }
        results = {}
        for kind, revision in outputs.items():
            run, snapshot = published(root, db, revision, b)
            tools[kind] = {
                "revision": revision["id"],
                "attempt": run["id"],
                "job": run["job"],
                "software": snapshot["software"],
            }
            meta = json.loads(revision["metadata"])
            require(
                meta == metadata(kind, parent, b, solution, meta["measurements"]),
                "different inputs, native frame or corrections",
            )
            volume = verified(root, db, revision["id"], "volume.mrc")
            check_reader(volume.parent, kind, rows, hashes)
            measured = validate(volume, kind, b, stack, run["id"])
            if kind == "imod":
                check_tilt_report(
                    one(db, "SELECT content FROM logs WHERE attempt=?", run["id"])[0],
                    path,
                    volume,
                )
            _check_measurements(meta["measurements"], measured)
            results[kind] = measured
        pair = errors(results["imod"]["positions_A"], results["relion"]["positions_A"])
        return {
            "alignment": parent,
            "source": align["parent"],
            "ordered_ids": list(b.selection),
            "excluded": solution.excluded,
            "history": list(solution.history),
            "frame": solution.frame,
            "pixel_A": solution.pixel_A,
            "limits_axes_A": list(AXES),
            "limit_distance_A": DISTANCE,
            "lineage": tools,
            "pair": pair,
            **results,
        }
