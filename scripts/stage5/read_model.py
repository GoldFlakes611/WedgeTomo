"""Inspect a trusted job using the Python standard library alone.

This teaching example reads a named model, QC and evidence without native
software. Its numerical example evaluates a forward quadratic patch fit.
Use the full WedgeTomo validator for intake and other interpolation bases.
"""

import argparse
import hashlib
import json
import math
import sqlite3
import struct
import zlib
from contextlib import closing
from pathlib import Path
from typing import Any

Doc = dict[str, Any]


def require(condition: object, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def coefficients(db: sqlite3.Connection, identity: str) -> tuple[float, ...]:
    ((document, data),) = db.execute(
        "SELECT spec,data FROM block WHERE id=?", (identity,)
    )
    spec = json.loads(document)
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    require(
        digest(canonical) == identity and spec["format"] == "wedge.array/1",
        "wrong block",
    )
    require(
        spec["unit"] == "Å"
        and spec["axes"] == ["term", "xy"]
        and spec["shape"] == [6, 2],
        "expected six ordered XY terms in Å",
    )
    require(
        spec["dtype"] in ("<f8", "<f4") and spec["encoding"] in ("raw", "zlib"),
        "unsupported encoding",
    )
    if spec["encoding"] == "zlib":
        decoder = zlib.decompressobj()
        data = decoder.decompress(data, 97)
        require(
            decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,
            "bad compressed coefficients",
        )
    require(digest(data) == spec["sha256"], "coefficient checksum mismatch")
    values: tuple[float, ...] = struct.unpack(
        "<12d" if spec["dtype"] == "<f8" else "<12f", data
    )
    require(all(map(math.isfinite, values)), "nonfinite coefficient")
    return values


def metric(
    plane: Doc, point: tuple[float, float], inverse: bool
) -> tuple[float, float]:
    require(
        plane["convention"] == "column,row;R diag(pitch) R^T;center=(N-1)/2",
        "unknown sampling",
    )

    def origin(n: int) -> float:
        return (n - 1) / 2

    ox, oy = map(origin, plane["xy"])
    pitch = plane["principal_A"]
    x, y = point if inverse else (point[0] - ox, point[1] - oy)
    # At diagonal axes the projections onto x+y and x-y can be
    # combined before multiplying by 1/2, avoiding two rounded rotations.
    angle = plane["angle_deg"] % 180
    if angle in (45, 135):
        first, second = pitch if angle == 45 else pitch[::-1]
        if inverse:
            first, second = 1 / first, 1 / second
        plus = (x + y) * first / 2
        minus = (x - y) * second / 2
        return plus + minus + (ox if inverse else 0), plus - minus + (
            oy if inverse else 0
        )
    if angle == 90:
        pitch = pitch[::-1]
        angle = 0
    theta = math.radians(angle)
    c, s = math.cos(theta), math.sin(theta)
    a, b = c * x + s * y, c * y - s * x
    u, v = (a / pitch[0], b / pitch[1]) if inverse else (a * pitch[0], b * pitch[1])
    return (
        c * u - s * v + (ox if inverse else 0),
        s * u + c * v + (oy if inverse else 0),
    )


def forward(
    db: sqlite3.Connection, model: Doc, point: tuple[float, float]
) -> tuple[float, float]:
    require(
        (model["family"], model["revision"]) == ("alignment", 1),
        "example needs alignment/1",
    )
    f = model["parameters"]
    require(f["convention"] == "M(p-pivot)+pivot+offset+residual(p)", "unknown mapping")
    patch = f["residual"]
    require(
        patch and patch.get("basis") == "1,x,y,xx,xy,yy",
        "example needs a quadratic patch",
    )
    x, y = metric(f["source"], point, False)
    for coord, key in ((x, "x_domain_A"), (y, "y_domain_A")):
        lo, hi = patch[key]
        require(lo <= coord <= hi, "outside patch domain")
    h, k = patch["origin_A"]
    u = (x - float(h)) / float(patch["scale_A"][0])
    v = (y - float(k)) / float(patch["scale_A"][1])
    coeff = coefficients(db, patch["coefficients"])

    def field(i: int) -> float:
        a, b, c, d, e, g = coeff[i::2]
        return a + u * (b + d * u + e * v) + v * (c + g * v)

    a, b, c, d = f["matrix"]
    dx, dy = f["offset_A"]
    px, py = f["pivot_A"]
    qx = px + dx + a * (x - px) + b * (y - py) + field(0)
    qy = py + dy + c * (x - px) + d * (y - py) + field(1)
    return metric(f["target"], (qx, qy), True)


def read(
    path: Path,
    sha256: str,
    series: str,
    model_id: str | None = None,
    at: tuple[float, float] | None = None,
) -> Doc:
    with path.open("rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == sha256,
            "file checksum mismatch",
        )
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        require(
            db.execute("PRAGMA application_id").fetchone() == (0x57544D44,)
            and db.execute("PRAGMA user_version").fetchone() == (1,),
            "unknown snapshot",
        )
        ((text, key),) = db.execute("SELECT document,sha256 FROM header")
        require(digest(text.encode()) == key, "header mismatch")
        header = json.loads(text)
        require(header["format"] == "wedge.job-metadata/1", "unknown job format")
        (entry,) = [m for m in header["members"] if m["series"] == series]
        ((text,),) = db.execute("SELECT document FROM member WHERE series=?", (series,))
        require(digest(text.encode()) == entry["sha256"], "member checksum mismatch")
        member = json.loads(text)
        require(
            member["series"] == series
            and member["schema_id"] in ("wedge.series/1", "wedge.series/2"),
            "unsupported series",
        )
        extra = member.get("models", {})
        items = extra.get("items", [])
        result: Doc = dict(
            format="wedge.standalone-example/1",
            source=header["provenance"]["source"],
            origin=header["provenance"]["transferred_from"],
            series=series,
            stage=member["stage"],
            corrections=member["history"],
            metrics=member["metrics"],
            definitions=extra.get("definitions", []),
            relationships=extra.get("relationships", []),
            models=[m["id"] for m in items],
        )
        if model_id is not None:
            (model,) = [m for m in items if m["id"] == model_id]
            result["model"] = model
            result["evidence"] = [
                r for r in member["assets"] if r["role"] in model["evidence"]
            ]
            if at is not None:
                result["mapped_xy_px"] = forward(db, model, at)
        else:
            require(at is None, "choose a model for evaluation")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--series", required=True)
    parser.add_argument("--model")
    parser.add_argument("--at", type=float, nargs=2)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                read(args.file, args.sha256, args.series, args.model, args.at),
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.error(str(error))
