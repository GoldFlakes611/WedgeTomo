"""Read one published series with Python and NumPy. No WedgeTomo or backends.

This narrow example expects a trusted digest and is not a general file validator.
"""

import argparse
import hashlib
import json
import math
import sqlite3
import zlib
from contextlib import closing
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np


def need(condition):
    if not condition:
        raise ValueError("inconsistent or unsupported job metadata")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def array(db, key):
    ((doc, encoded),) = db.execute("SELECT spec,data FROM block WHERE id=?", (key,))
    spec = json.loads(doc)
    # Array identity uses compact, sorted JSON with ASCII escapes.
    need(sha(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()) == key)
    need(
        spec["format"] == "wedge.array/1"
        and spec["dtype"] in ("<f8", "<f4", "<i8", "<i4", "<u4", "<u2", "|u1")
    )
    shape = spec["shape"]
    need(
        1 <= len(shape) == len(spec["axes"]) <= 8
        and all(type(x) is int and x > 0 for x in shape)
    )
    length = math.prod(shape) * np.dtype(spec["dtype"]).itemsize
    need(0 < len(encoded) <= length <= 16 << 20)
    if spec["encoding"] == "zlib":
        decoder = zlib.decompressobj()
        raw = decoder.decompress(encoded, length + 1)
        need(decoder.eof and not decoder.unconsumed_tail and not decoder.unused_data)
    else:
        need(spec["encoding"] == "raw")
        raw = encoded
    need(len(raw) == length and sha(raw) == spec["sha256"])
    values = np.frombuffer(raw, dtype=spec["dtype"]).reshape(shape)
    need(np.isfinite(values).all())
    return spec, values


def center(frame):
    need(
        frame["centers"] == "(N-1)/2"
        and frame["axes"] == "+column,+row"
        and frame["hand"] == "right"
    )
    return (np.asarray(frame["xy"], float) - 1) / 2


def map_point(db, view, xy, inverse):
    model = view["transform"]
    need(
        view["transform_state"] == "known"
        and model["convention"] == "rotate-then-shift-plus-source-field"
    )
    source, target = model["source"], model["target"]
    shift = np.array(model["rigid"]["shift_px"]) * target["angpix"]
    matrix = np.array(model["rigid"]["matrix"]).reshape(2, 2)
    need(
        abs(np.linalg.det(matrix) - 1) < 1e-5
        and np.allclose(matrix.T @ matrix, np.eye(2), rtol=0, atol=1e-5)
    )
    if inverse:
        need(model["local"] is None)
        point = (np.asarray(xy) - center(target)) * target["angpix"]
        return np.linalg.solve(matrix, point - shift) / source["angpix"] + center(
            source
        )
    point = (np.asarray(xy) - center(source)) * source["angpix"]
    projected = matrix @ point + shift
    local = model["local"]
    if local:
        need(
            local["basis"] == "bilinear"
            and local["direction"] == "forward"
            and local["boundary"] == "closed-error-outside"
            and local["domain"] == "source-centered-A"
        )
        spec, grid = array(db, local["block"])
        need(
            spec["dtype"] in ("<f8", "<f4")
            and spec["axes"] == ["y", "x", "xy"]
            and spec["unit"] == "Å"
            and list(grid.shape) == [*local["shape_yx"], 2]
        )
        ny, nx, _ = grid.shape
        start = np.array(local["start_A"])
        step = np.array(local["step_A"])
        last = np.array([nx - 1, ny - 1])
        # Independent high-precision evaluation. A binary64 coefficient may
        # require over a thousand decimal places for its exact expansion.
        bounds = np.empty((2, 2))
        with localcontext() as ctx:
            ctx.prec = 1600
            scale = Decimal(source["angpix"])
            for k in range(2):
                first = Decimal(local["start_A"][k])
                end = first + int(last[k]) * Decimal(local["step_A"][k])
                mid = Decimal(source["xy"][k] - 1) / 2
                bounds[:, k] = [float((a + scale * mid) / scale) for a in (first, end)]
        need(np.isfinite(bounds).all() and np.all(bounds[0] < bounds[1]))
        need(np.all(xy >= bounds[0]) and np.all(xy <= bounds[1]))
        # Preserve both closed endpoints, even if normalization by a decimal
        # knot spacing would place the last knot above its integer index.
        ij = np.clip((point - start) / step, 0, last)
        u, v = np.where(xy == bounds[0], 0, np.where(xy == bounds[1], last, ij))
        # The full tent basis provides an independent sum, including endpoints.
        wx = np.maximum(1 - abs(u - np.arange(nx)), 0)
        wy = np.maximum(1 - abs(v - np.arange(ny)), 0)
        projected += np.einsum("j,i,jik->k", wy, wx, grid)
    return projected / target["angpix"] + center(target)


def read(path, receipt, series, view_id=None, xy=None, inverse=False):
    need(
        path.is_file()
        and not path.is_symlink()
        and path.stat().st_size <= 512 * 1024**2
    )
    with path.open("rb") as stream:
        need(hashlib.file_digest(stream, "sha256").hexdigest() == receipt)
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, (16 << 20) + 4096)
        need(db.execute("PRAGMA application_id").fetchone() == (0x57544D44,))
        need(db.execute("PRAGMA user_version").fetchone() == (1,))
        ((document, checksum),) = db.execute("SELECT document,sha256 FROM header")
        need(sha(document.encode()) == checksum)
        header = json.loads(document)
        need(header["format"] == "wedge.job-metadata/1")
        (entry,) = [e for e in header["members"] if e["series"] == series]
        ((record,),) = db.execute(
            "SELECT document FROM member WHERE series=?", (series,)
        )
        need(sha(record.encode()) == entry["sha256"])
        member = json.loads(record)
        need(member["series"] == series and member["schema_id"] == "wedge.series/1")
        included = member["projection_ids"] or [
            v["id"] for v in member["views"] if v["exclusion"] is None
        ]
        result = {
            "source": header["provenance"]["source"],
            "series": series,
            "included": included,
            "missing": header["provenance"]["missing"],
        }
        if view_id is not None:
            (view,) = [v for v in member["views"] if v["id"] == view_id]
            result["mapped_xy"] = map_point(db, view, xy, inverse).tolist()
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--series", required=True)
    parser.add_argument("--view")
    parser.add_argument("--xy", type=float, nargs=2)
    parser.add_argument("--inverse", action="store_true")
    args = parser.parse_args()
    if bool(args.view) != bool(args.xy) or (args.inverse and not args.xy):
        parser.error("supply --view and --xy together for mapping")
    print(
        json.dumps(
            read(args.file, args.sha256, args.series, args.view, args.xy, args.inverse),
            indent=2,
        )
    )
