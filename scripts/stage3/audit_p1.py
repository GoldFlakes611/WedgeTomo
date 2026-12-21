"""Read-only independent P1 audit. Uses raw MRC bytes, project rows and frozen truth."""

import argparse
import hashlib
import itertools
import json
import math
import sqlite3
import struct
from pathlib import Path

import numpy as np

PITCH = 10.0
CENTER = np.array([79.5, 79.5, 31.5])
HISTORY = ["motion_corrected", "global_translation"]
EXCLUDED = {"e31": "superseded repeat"}
ANGLES = list(range(-60, 61, 4))
ORDER = [f"e{2 * abs(k) - (k < 0):02}" for k in range(-15, 16)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def image(data, kind):
    shape = {
        "imod": (160, 64, 160),
        "relion": (64, 160, 160),
        "raw": (32, 160, 160),
        "plane": (1, 160, 160),
        "aligned": (31, 160, 160),
    }[kind]
    nz, ny, nx = shape
    grid = nx, ny, nz if kind in ("imod", "relion") else 1
    origin = (0.0, -320.0, 0.0) if kind == "imod" else (0.0, 0.0, 0.0)
    require(
        len(data) == 1024 + math.prod(shape) * 4
        and struct.unpack_from("<10i", data) == (nx, ny, nz, 2, 0, 0, 0, *grid)
        and struct.unpack_from("<3i", data, 64) == (1, 2, 3)
        and struct.unpack_from("<3f", data, 196) == origin
        and struct.unpack_from("<i", data, 92) == (0,)
        and data[208:212] == b"MAP ",
        "wrong MRC geometry or origin",
    )
    scale = np.array(struct.unpack_from("<3f", data, 40)) / grid
    require(np.all(np.abs(scale - PITCH) <= 1e-4), "wrong voxel size")
    value = np.frombuffer(data, dtype="<f4", offset=1024).reshape(shape)
    require(np.isfinite(value).all(), "nonfinite MRC")
    return value


def differences(actual, expected):
    delta = np.abs(actual - expected)
    norm = np.sqrt(np.sum(delta**2, axis=1))
    require(np.all(delta <= [10.0, 10.0, 15.0]) and norm.max() <= 20, "landmark bounds")
    return {
        "max_axis_A": delta.max(axis=0).tolist(),
        "max_distance_A": float(norm.max()),
        "bead": int(np.argmax(norm)),
        "per_bead_A": norm.tolist(),
    }


def measure(volume, engine, truth):
    # Map physical XYZ into native column,row,section. Search in that native
    # order rather than using WedgeTomo's volume normalization.
    positions = []
    contrasts = []
    for x, y, z in truth / PITCH:
        center = (
            [79.5 + x, 31.5 - z, 79.5 + y] if engine == "imod" else CENTER + [x, y, z]
        )
        start = np.rint(center[::-1]).astype(int) - 5
        cube = volume[tuple(slice(k, k + 11) for k in start)].astype(float)
        require(cube.shape == (11, 11, 11), "cropped landmark neighborhood")
        depth, row, col = start + np.unravel_index(cube.argmin(), cube.shape)
        score = (cube.mean() - cube.min()) / cube.std()
        require(score >= 3, "weak landmark")
        contrasts.append(float(score))
        position = (
            [col - 79.5, depth - 79.5, 31.5 - row]
            if engine == "imod"
            else [col - 79.5, row - 79.5, depth - 31.5]
        )
        positions.append(position)
    result = np.array(positions) * PITCH

    def handedness(x):
        return np.linalg.det(x[-3:] - x[-4])

    require(handedness(result) * handedness(truth) > 0, "held-out orientation")
    return result, {
        "truth": differences(result, truth),
        "min_contrast": min(contrasts),
        "oriented_determinant_A3": float(handedness(result)),
        "positions_A": result.tolist(),
    }


def minima_error(plane, column, row):
    y, x = round(row), round(column)
    patch = plane[y - 3 : y + 4, x - 3 : x + 4]
    v, u = np.unravel_index(patch.argmin(), patch.shape)
    return max(abs(column - (x - 3 + u)), abs(row - (y - 3 + v)))


def source_control(source, prepared, stack, solution, alignment, db):
    require(
        source["selection"] == ORDER
        and source["history"] == ["motion_corrected"]
        and source["axis_deg"] == 0
        and source["frame"] == "right-handed-y-up"
        and source["pixel_A"] == 10,
        "source frame or selection",
    )
    require(
        solution["excluded"] == EXCLUDED
        and solution["history"] == HISTORY
        and solution["axis_deg"] == 0
        and solution["source"] == prepared
        and solution["frame"] == "fiducial-centroid"
        and solution["pixel_A"] == 10,
        "correction history",
    )
    require(
        [t["uid"] for t in solution["transforms"]] == ORDER,
        "swapped aligned associations",
    )
    raw = image(source["raw"], "raw")
    truth = np.array(source["landmarks_A"], dtype=float)
    require(truth.shape == (12, 3), "expected twelve P1 beads")
    errors = {"tracks_px": 0.0, "raw_px": 0.0, "aligned_px": 0.0, "translation_px": 0.0}
    xf = np.loadtxt(alignment / "canonical.xf")
    fit = np.loadtxt(alignment / "fit.xf")
    affine = float(np.max(np.abs(fit[:, :4] - [1, 0, 0, 1])))
    angle = float(np.max(np.abs(np.loadtxt(alignment / "fit.tlt") - ANGLES)))
    residuals = np.loadtxt(alignment / "fit.resid", skiprows=1)
    residual = float(np.sqrt((residuals[:, -2:] ** 2).sum(axis=1)).mean())
    require(
        xf.shape == fit.shape == (31, 6)
        and np.all(xf[:, :4] == [1, 0, 0, 1])
        and affine <= 2e-6
        and angle <= 0.011
        and len(residuals) == 248
        and residual <= 0.15
        and np.all(np.loadtxt(alignment / "fit.xtilt") == 0),
        "fit bounds",
    )
    exposures = db.execute(
        "SELECT * FROM exposures WHERE series=? ORDER BY section", (prepared,)
    ).fetchall()
    require(len(exposures) == 32, "missing acquisition")
    for slot, (view, row) in enumerate(zip(source["views"], exposures, strict=True)):
        uid = f"e{slot:02}"
        index = None if slot == 31 else ORDER.index(uid)
        angle_deg = 12 if index is None else ANGLES[index]
        require(
            (
                row["uid"],
                row["acquisition"],
                row["section"],
                row["angle_deg"],
                row["selected_index"],
                row["exclusion"],
                row["sha256"],
            )
            == (
                uid,
                slot,
                slot,
                angle_deg,
                index,
                EXCLUDED.get(uid),
                sha(raw[slot].tobytes()),
            ),
            "missing, swapped or stale exposure",
        )
        require(
            view["id"] == uid and json.loads(row["tracks"]) == view["tracks_px"],
            "tracks changed",
        )
        if index is None:
            continue
        k = angle_deg // 4
        dx = (0, 3, -3, 2, -2)[abs(k) % 5]
        dy = (0, 2, -1, -2, 1)[abs(k) % 5] * (1 if k > 0 else -1)
        transform = solution["transforms"][index]
        require(
            transform["source_section"] == slot
            and transform["angle_deg"] == angle_deg
            and transform["sha256"] == sha(stack[index].tobytes())
            and np.array_equal(xf[index, 4:], [transform["dx_px"], transform["dy_px"]]),
            "aligned view identity or transform",
        )
        errors["translation_px"] = max(
            errors["translation_px"], float(np.max(np.abs(xf[index, 4:] + [dx, dy])))
        )
        theta = math.radians(angle_deg)
        for bead, (x, y, z) in enumerate(truth / PITCH):
            col = 79.5 + x * math.cos(theta) + z * math.sin(theta)
            line = 79.5 + y
            if bead < 8:
                errors["tracks_px"] = max(
                    errors["tracks_px"],
                    float(
                        np.max(
                            np.abs(
                                np.array(view["tracks_px"][bead])
                                - [col + dx, line + dy]
                            )
                        )
                    ),
                )
            errors["raw_px"] = max(
                errors["raw_px"], float(minima_error(raw[slot], col + dx, line + dy))
            )
            errors["aligned_px"] = max(
                errors["aligned_px"], float(minima_error(stack[index], col, line))
            )
    require(
        errors["translation_px"] <= 0.2
        and errors["tracks_px"] <= 0.6
        and errors["raw_px"] <= 0.6
        and errors["aligned_px"] <= 0.8,
        "projection or registration bounds",
    )
    return truth, {
        **errors,
        "mean_residual_nm": residual,
        "max_angle_deg": angle,
        "max_affine_error": affine,
    }


def expect_rejection(check):
    try:
        check()
    except ValueError:
        return
    raise ValueError("negative control accepted")


def match_artifact(db, revision, role, data):
    row = db.execute(
        "SELECT * FROM artifacts WHERE revision=? AND role=?", (revision, role)
    ).fetchone()
    require(
        row is not None
        and row["path"] == f"objects/{revision}/{role}"
        and row["retention"] == "retained"
        and row["size"] == len(data)
        and row["sha256"] == sha(data),
        "stale product",
    )


def audit(root, db, scheduled):
    pins = Path(__file__).resolve().parents[2] / "evidence/M0/fixture.sha256"
    expected = {row.split()[1]: row.split()[0] for row in pins.read_text().splitlines()}
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    require(not db.execute("PRAGMA foreign_key_check").fetchall(), "bad foreign keys")
    require(
        db.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
        "bad project database",
    )
    (source_row,) = db.execute(
        "SELECT id FROM revisions WHERE kind='prepared'"
    ).fetchall()
    prepared = source_row["id"]
    (align,) = db.execute("SELECT * FROM revisions WHERE kind='alignment'").fetchall()
    require(align["parent"] == prepared, "wrong alignment parent")
    source_folder = root / "objects" / prepared
    for key in ("raw.mrc", "bundle.json"):
        require(
            sha((source_folder / key).read_bytes()) == expected[key],
            "P1 fixture mismatch",
        )
    source = json.loads((source_folder / "bundle.json").read_bytes())
    source["raw"] = (source_folder / "raw.mrc").read_bytes()
    folder = root / "objects" / align["id"]
    stack = image((folder / "aligned.mrc").read_bytes(), "aligned")
    solution = json.loads(align["metadata"])
    truth, errors = source_control(source, prepared, stack, solution, folder, db)
    aligned = {uid: sha(stack[i].tobytes()) for i, uid in enumerate(ORDER)}
    require(len(set(aligned.values())) == 31, "nonunique aligned planes")
    swapped = stack.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    expect_rejection(
        lambda: source_control(source, prepared, swapped, solution, folder, db)
    )
    repeated = {**solution, "history": [*HISTORY, "global_translation"]}
    expect_rejection(
        lambda: source_control(source, prepared, stack, repeated, folder, db)
    )
    fit_plan = json.loads(
        db.execute(
            "SELECT snapshot FROM attempts WHERE id=? AND state='succeeded'",
            (align["attempt"],),
        ).fetchone()[0]
    )
    require(
        fit_plan["attempt"] == align["attempt"]
        and fit_plan["ordered_ids"] == ORDER
        and set(fit_plan["software"]) == {"point2model", "tiltalign", "newstack"}
        and all(v["version"] == "5.1.12" for v in fit_plan["software"].values()),
        "missing alignment plan",
    )
    products = {}
    points = {}
    software = {}
    sql = """SELECT r.*,a.state,a.input,a.snapshot,l.content FROM revisions r
            JOIN attempts a ON a.id=r.attempt JOIN logs l ON l.attempt=a.id
            WHERE r.kind IN ('imod','relion') ORDER BY r.kind, a.number"""
    for entry in db.execute(sql):
        engine = entry["kind"]
        plan = json.loads(entry["snapshot"])
        lane = "slurm" if "slurm" in plan else "local"
        name = lane + "-" + engine
        metadata = json.loads(entry["metadata"])
        require(
            name not in points
            and entry["state"] == "succeeded"
            and entry["attempt"] == plan["attempt"]
            and entry["input"]
            == entry["parent"]
            == metadata["alignment"]
            == align["id"]
            == plan["inherited"]["revision"]
            and metadata["source"] == prepared
            and plan["ordered_ids"] == metadata["ordered_ids"] == ORDER
            and plan["history"] == metadata["history"] == HISTORY
            and metadata["excluded"] == EXCLUDED
            and metadata["aligned_planes"] == aligned
            and metadata["ctf_corrected"] is False
            and metadata["dose_weighted"] is False
            and metadata["pixel_A"] == 10
            and metadata["center_xyz"] == CENTER.tolist()
            and metadata["native_axes"]
            == (["x", "-z", "y"] if engine == "imod" else ["x", "y", "z"])
            and metadata["frame"] == "fiducial-centroid"
            and "Verified outputs" in entry["content"],
            "invalid lineage or corrections",
        )
        require(
            software.setdefault(engine, plan["software"]) == plan["software"],
            "lane executable mismatch",
        )
        require(
            len(plan["software"]) == 1
            and next(iter(plan["software"].values()))["version"]
            == ("5.1.12" if engine == "imod" else "5.1.1"),
            "unexpected CPU executable",
        )
        if lane == "slurm":
            result = json.loads(
                db.execute(
                    "SELECT evidence FROM outcomes WHERE attempt=?", (entry["attempt"],)
                ).fetchone()[0]
            )
            require(
                result["accounting"]["state"] == "COMPLETED"
                and result["accounting"]["exit"] == "0:0"
                and result["worker"]["attempt"] == entry["attempt"]
                and result["worker"]["input"] == align["id"]
                and not result["worker"]["devices"],
                "missing scheduled evidence",
            )
        product = root / "objects" / entry["id"]
        if engine == "imod":
            require(
                np.array_equal(np.loadtxt(product / "angles.tlt"), ANGLES)
                and "PERPENDICULAR" in (product / "tilt.in").read_text().splitlines(),
                "wrong Tilt reader",
            )
        else:
            rows = [
                s.split()
                for s in (product / "views.star").read_text().splitlines()
                if ".mrc " in s
            ]
            require(
                "P1 views.star 10 -1 300 2.7 0.1"
                in (product / "global.star").read_text().splitlines(),
                "RELION mapping",
            )
            for index, (uid, fields) in enumerate(zip(ORDER, rows, strict=True)):
                require(
                    fields[0] == uid + ".mrc"
                    and list(map(float, fields[5:])) == [0, ANGLES[index], 0, -5, -5]
                    and np.array_equal(
                        image((product / fields[0]).read_bytes(), "plane")[0],
                        stack[index],
                    ),
                    "RELION view mismatch",
                )
        original = (product / "volume.mrc").read_bytes()
        match_artifact(db, entry["id"], "volume.mrc", original)
        changed = bytearray(original)
        changed[-4] ^= 1
        expect_rejection(
            lambda data=changed, rid=entry["id"]: match_artifact(
                db, rid, "volume.mrc", data
            )
        )
        pixels = image(original, engine)
        position, measurements = measure(pixels, engine, truth)
        wrong = bytearray(original)
        struct.pack_into("<f", wrong, 40, 800.0)
        expect_rejection(lambda data=wrong, engine=engine: image(data, engine))
        expect_rejection(
            lambda volume=pixels, engine=engine: measure(
                volume[:, :, ::-1], engine, truth
            )
        )
        points[name] = position
        products[name] = {
            "attempt": entry["attempt"],
            "commands": plan["commands"],
            "revision": entry["id"],
            "volume_sha256": sha(original),
            **measurements,
        }
    require(
        set(points)
        == {
            lane + "-" + engine
            for lane in (("local", "slurm") if scheduled else ("local",))
            for engine in ("imod", "relion")
        },
        "missing lane comparison",
    )
    require(
        len(set(p["attempt"] for p in products.values())) == len(points),
        "reused attempt",
    )
    for row in db.execute("SELECT * FROM artifacts"):
        path = root / row["path"]
        require(
            row["retention"] == "retained"
            and path.is_file()
            and not path.is_symlink()
            and path.resolve().is_relative_to(root / "objects")
            and path.stat().st_size == row["size"]
            and sha(path.read_bytes()) == row["sha256"],
            "stale product",
        )
    pairs = {
        a + " vs " + b: differences(points[a], points[b])
        for a, b in itertools.combinations(points, 2)
    }
    return {
        "source": prepared,
        "alignment": align["id"],
        "ordered": ORDER,
        "excluded": EXCLUDED,
        "history": HISTORY,
        "alignment_errors": errors,
        "alignment_software": fit_plan["software"],
        "alignment_commands": fit_plan["commands"],
        "software": software,
        "products": products,
        "pairs": pairs,
        "controls": [
            "MRC scale",
            "reflection",
            "swapped aligned planes",
            "stale product",
            "repeated correction",
        ],
        "synthetic": True,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("project", type=Path)
    p.add_argument("--slurm", action="store_true")
    args = p.parse_args()
    root = args.project.resolve(strict=True)
    db = sqlite3.connect((root / "project.sqlite3").as_uri() + "?mode=ro", uri=True)
    try:
        print(json.dumps(audit(root, db, args.slurm), indent=2, allow_nan=False))
    finally:
        db.close()


if __name__ == "__main__":
    main()
