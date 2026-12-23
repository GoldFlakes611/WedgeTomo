"""Replay G3 with saved CLI documents, optionally using a completed CPU proof."""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import mrcfile
import numpy as np

from wedgetomo.geometry import require

ROOT = Path(__file__).resolve().parents[2]


def save(out, name, body):
    path = out / f"{name}.json"
    with path.open("x", encoding="utf8") as f:
        json.dump(body, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")
    return path


def invoke(out, name, *args):
    command = [sys.executable, "-m", "wedgetomo.cli", *map(str, args)]
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        env={**os.environ, "WEDGE_HOME": str(out / "home")},
    )
    require(
        result.returncode == 0,
        f"{name} exited {result.returncode}: {result.stderr} {result.stdout[:300]}",
    )
    doc = json.loads(result.stdout)
    save(out, name, doc)
    return doc


def folder(out, name):
    owned = out / "assets" / name
    owned.mkdir(parents=True, exist_ok=True)
    return owned


def ingest(out, name, doc):
    project = out / "project"
    source = save(folder(out, name), name, doc)
    preview = invoke(out, name + "-preview", "intake", "preview", project, source)
    result = invoke(
        out,
        name + "-result",
        "intake",
        "execute",
        project,
        source,
        "--expect",
        preview["receipt"],
    )
    require(result["state"] == "succeeded", f"{name} failed: {result}")
    return result["revision"]


def process(out, name, key, role, rid, series, **params):
    project = out / "project"
    req = save(
        out,
        name,
        dict(
            format="wedge.science-request/1",
            profile=key,
            inputs=[{"series": series, "pins": {role: rid}}],
            parameters=params,
        ),
    )
    result = invoke(out, name + "-preview", "science", "preview", project, req)
    require(
        result["eligible"] == [series],
        f"blocked {name}: {result['members'][0]['findings']}",
    )
    done = invoke(
        out,
        name + "-result",
        "science",
        "execute",
        project,
        req,
        "--expect",
        result["receipt"],
    )
    require(
        done["state"] == "succeeded" and done["publication"], f"{name} failed: {done}"
    )
    return done["publication"]


def inspect(out, name, rid, series):
    doc = invoke(
        out,
        name + "-metadata",
        "metadata",
        "project",
        out / "project",
        "--revision",
        rid,
        "--series",
        series,
    )
    m = doc["members"][series]
    return m, {a["role"]: out / "project" / a["path"] for a in m["assets"]}


def movie_demo(out, tiff):
    fx = runpy.run_path(str(ROOT / "tests/entry_fixtures.py"))
    which = "tiff" if tiff else "mrc"
    src = folder(out, which)
    doc = fx["document"](src, "movies", tiff=tiff)
    rid = ingest(out, which, doc)
    views = process(
        out, which + "-integrate", "wedge.integrate", "movies", rid, "setB", binning=2
    )
    stack = process(out, which + "-stack", "wedge.stack", "views", views, "setB")
    m, files = inspect(out, which, stack, "setB")
    require(
        m["stack_ids"] == list(fx["INCLUDED"]) and m["frame"]["angpix"] == 3.5,
        "stack identity or pitch mismatch",
    )
    xy = fx["XY"]
    gain = fx["gain"]()
    with mrcfile.open(files[m["stack"]]) as f:
        maximum = 0.0
        for plane, uid in zip(f.data, m["stack_ids"], strict=True):
            index = fx["IDS"].index(uid)
            expected = np.zeros((xy[1] // 2, xy[0] // 2), dtype=np.float64)
            for j in range(3):
                im = fx["frame"](index, j)
                for y, x in np.ndindex(im.shape):
                    value = float(im[y, x])
                    scale = float(gain[xy[0] - 1 - x, y])
                    expected[y // 2, x // 2] += value / scale if tiff else value * scale
            difference = float(np.abs(plane - expected).max())
            require(
                difference <= max(0.0001, 2.0e-5 * np.abs(expected).max()),
                "gain, sum or section order mismatch",
            )
            maximum = max(maximum, difference)
    return {"published": stack, "maximum_pixel_error": maximum}


def additional_inputs(out):
    fx = runpy.run_path(str(ROOT / "tests/entry_fixtures.py"))
    outcomes = {}
    for tag, kind, linked in (
        ("corrected", "views", False),
        ("raw-stack", "unaligned", False),
        ("linked", "volume", True),
        ("standalone", "volume", False),
    ):
        doc = fx["document"](folder(out, tag), kind, linked=linked)
        rid = ingest(out, tag, doc)
        if kind == "views":
            rid = process(out, "corrected-stack", "wedge.stack", "views", rid, "setB")
        m, paths = inspect(out, tag, rid, "setB")
        if kind == "volume":
            vol = m["volume"]
            require(
                bool(m["views"]) == linked
                and vol["producer"] is None
                and vol["algorithm"] is None
                and (folder(out, tag) / "volume.mrc").read_bytes()
                == paths[vol["asset"]].read_bytes(),
                "unknown map history or volume bytes changed",
            )
        else:
            require(m["stage"] == "unaligned" and not m["aligned"], "unexpected fit")
        outcomes[tag] = rid
    return outcomes


def sha(data):
    return hashlib.sha256(data).hexdigest()


def projection_document(out, proof, kind):
    """Use only the 31 selected views. The retake was acquired last."""
    summary = json.loads((proof / "summary.json").read_bytes())
    objects = proof / "project" / "objects"
    fixture = json.loads((proof / "input" / "bundle.json").read_bytes())
    with mrcfile.open(objects / summary["alignment"] / "aligned.mrc") as f:
        planes = f.data.copy().astype("<f4")
    ids = fixture["selection"]
    entries = {v["id"]: v for v in fixture["views"]}
    angles = np.loadtxt(objects / summary["imod"] / "angles.tlt")
    require(
        planes.shape == (31, 160, 160)
        and np.array_equal(angles, [entries[uid]["angle_deg"] for uid in ids]),
        "unexpected CPU proof grid or projection order",
    )
    views = [
        dict(
            id=uid,
            section=i,
            acquisition=entries[uid]["acquisition"] + 1,
            tilt_deg=float(angles[i]),
            exclusion=None,
            prior_e_A2=entries[uid]["pre_exposure_e_A2"],
            exposure_e_A2=1.5,
        )
        for i, uid in enumerate(ids)
    ]
    src = dict(
        kind=kind,
        encoding="mrc2014-f32",
        pitch_A=10.0,
        axis_deg=0.0,
        optics={"voltage_kV": 300.0, "cs_mm": 2.7, "amplitude_contrast": 0.1},
        sampling_note="Synthetic 31-view P1 calibration",
        preparation="Synthetic projections on the P1 grid",
        state="motion-corrected-unweighted-no-ctf",
        gain_applied=False,
        views=views,
        producer="P1 controlled shift experiment",
    )
    if kind == "fitted":
        canvas = np.zeros((31, 176, 176), dtype="<f4")
        transforms = []
        for i, uid in enumerate(ids):
            x, y = i % 9 - 4, (7 * i) % 13 - 6
            canvas[i, 8 - y : 168 - y, 8 - x : 168 - x] = planes[i]
            transforms.append(
                dict(
                    view=uid,
                    rigid=dict(
                        matrix=[1.0, 0.0, 0.0, 1.0], shift_px=[float(x), float(y)]
                    ),
                )
            )
        planes = canvas
        src.update(
            transforms=transforms,
            target_xy=[160, 160],
            direction="source-to-aligned-centered-px",
        )
    else:
        src.update(frame="aligned-y-axis")
    path = folder(out, kind) / (kind + "-input.mrc")
    with mrcfile.new(path) as f:
        f.set_data(planes)
        f.set_image_stack()
        f.voxel_size = 10.0
    src.update(
        xy=list(planes.shape[:0:-1]),
        file=dict(path=path.name, sha256=sha(path.read_bytes())),
        planes=[
            dict(view=uid, sha256=sha(plane.tobytes()))
            for uid, plane in zip(ids, planes, strict=True)
        ],
    )
    if kind == "fitted":
        src["source_sha256"] = src["file"]["sha256"]
    return dict(format="wedge.intake/1", series="calibration", source=src)


def landmarks(reconstruction, target):
    centers = np.array([79.5, 79.5, 31.5])
    observed = []
    for point in target:
        c = np.rint(point / 10 + centers).astype(int)[::-1]
        box = reconstruction[tuple(slice(i - 5, i + 6) for i in c)]
        require((box.mean() - box.min()) >= 3 * box.std() > 0, "unresolved landmark")
        peak = (np.unravel_index(box.argmin(), box.shape) + c - 5)[::-1]
        observed.append((peak - centers) * 10)
    delta = np.asarray(observed) - target
    require(
        np.all(np.abs(delta) <= [10, 10, 15])
        and np.linalg.norm(delta, axis=1).max() <= 20,
        "P1 landmark check failed",
    )

    def hand(points):
        return np.linalg.det(points[8:11] - points[11])

    require(hand(np.asarray(observed)) * hand(target) > 0, "inverted holdout geometry")
    return dict(
        errors_A=delta.tolist(), holdout_max_A=np.max(abs(delta[8:]), axis=0).tolist()
    )


def paired(out, proof):
    target = np.array(
        json.loads((proof / "input" / "bundle.json").read_bytes())["landmarks_A"]
    )
    results = {}
    for kind in ("fitted", "resampled"):
        rid = ingest(out, kind, projection_document(out, proof, kind))
        revision = process(
            out,
            "tilt-" + kind,
            "imod.tilt",
            "alignment",
            rid,
            "calibration",
            thickness_px=64,
            ctf=False,
            dose_weight=False,
        )
        member, paths = inspect(out, kind, revision, "calibration")
        volume = member["volume"]
        require(
            volume["origin_A"] == [-795.0, -795.0, -315.0]
            and volume["voxel_A"] == [10.0] * 3,
            "unexpected voxel center convention",
        )
        with mrcfile.open(paths[volume["asset"]]) as f:
            require(
                f.data.shape == (64, 160, 160) and np.isfinite(f.data).all(),
                "invalid map",
            )
            result = landmarks(f.data, target)
            result.update(
                sha256=sha(f.data.tobytes()),
                projection_sha256=sha(paths["tilt-input.mrc"].read_bytes()),
                revision=revision,
            )
            results[kind] = result
    for field in ("projection_sha256", "sha256"):
        require(
            results["fitted"][field] == results["resampled"][field],
            "paired reconstruction mismatch",
        )
    return results


def run(out, proof, detectors):
    out.mkdir()
    invoke(out, "created", "project", "create", out / "project")
    invoke(out, "schema", "intake", "schema")
    results = {}
    if proof:
        results["paired"] = paired(out, proof)
    results["mrc"] = movie_demo(out, False)
    if detectors:
        results["tiff"] = movie_demo(out, True)
    results.update(additional_inputs(out))
    invoke(out, "backup", "project", "backup", out / "project", out / "saved")
    invoke(out, "restore", "project", "restore", out / "saved", out / "relocated")
    for key in ("linked", "standalone"):
        prior = json.loads((out / (key + "-metadata.json")).read_bytes())
        now = invoke(
            out,
            key + "-reopened",
            "metadata",
            "project",
            out / "relocated",
            "--revision",
            results[key],
            "--series",
            "setB",
        )
        require(prior == now, "relocation changed canonical map history")
    print(save(out, "summary", results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out", type=Path, help="new directory for the project, requests and results"
    )
    parser.add_argument(
        "--cpu-proof",
        type=Path,
        help="existing output of scripts/demo.py with the native P1 proof",
    )
    parser.add_argument(
        "--detectors",
        action="store_true",
        help="also process LZW TIFFs with the optional readers",
    )
    args = parser.parse_args()
    run(args.out.absolute(), args.cpu_proof, args.detectors)
