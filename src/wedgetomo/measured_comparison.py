"""Recheck a measured pair from sealed project evidence without executing tools."""

import math
import sqlite3
from pathlib import Path

import numpy as np

from . import (
    adapter_io,
    adapters,
    alignment,
    catalog,
    diagnostics,
    measured_alignment,
    measured_density,
    measured_readers,
    patches,
    readers,
    ts1,
)
from .bundle import parse_json
from .geometry import Pixels, read_mrc, require
from .measured import Series
from .recipes import Recipe
from .storage import Record, artifact_path, encode, one, transaction, verified


def _attempt(db: sqlite3.Connection, rid: str) -> Record:
    row = one(
        db,
        """SELECT a.job,a.id,a.snapshot,l.content FROM attempts a JOIN revisions r
        ON a.id=r.attempt JOIN logs l ON l.attempt=a.id WHERE r.id=? AND a.state='succeeded'""",
        rid,
    )
    return {
        "job": row["job"],
        "attempt": row["id"],
        "revision": rid,
        "plan": parse_json(row["snapshot"]),
        "log": row["content"],
    }


def _native(
    root: Path,
    run: Record,
    data: Record,
    adapter: adapters.Adapter,
    parent: Record,
) -> Record:
    """Check original software identities and arguments. Never resolve paths on this host."""
    plan = run["plan"]
    request = Recipe.model_validate(plan["requested"])
    role = "series" if adapter.kind == adapters.FIT else "alignment"
    expected = adapter.plan(root, {role: parent}, launch=False)
    software = plan["software"]
    require(
        request.kind == adapter.kind
        and request.effective() == plan["effective"]
        and request.pins == data["pins"] == {role: parent["revision"]}
        and set(software) == set(adapter.programs)
        and all(
            diagnostics.recorded_program(
                name, software[name], adapter.version.split()[0]
            )
            for name in adapter.programs
        ),
        "unexpected measured engine, parameters or native dependencies",
    )
    expected["software"] = software
    for command in expected["commands"]:
        command[0] = software[command[0]]["path"]
    require(
        all(plan[k] == v for k, v in expected.items()), "inconsistent saved native plan"
    )
    hashes = data["digests"]
    body = ""
    logs = {}
    for index, step in enumerate(adapter.steps):
        text = artifact_path(root, data["revision"], step.log).read_bytes().decode()
        receipts = {
            name: hashes[
                name
                if adapter.kind == adapters.FIT
                else f"native-{adapter.backend}.mrc"
            ]
            for name in step.outputs
        }
        logs[step.log] = text
        body += adapter_io.transcript(plan, index, text, receipts)
    require(
        run["log"]
        == body + adapter_io.proof(plan, data["kind"], data["metadata"], hashes, body),
        "incomplete recorded native process or publication",
    )
    return logs


def _stack(path: Path, series: Series) -> Pixels:
    pixels = read_mrc(path, (41, *series.stack_xy[::-1]))
    alignment.check_stats(path, pixels)
    require(
        all(
            readers.fingerprint(plane) == view.plane_sha256
            for plane, view in zip(pixels, series.views, strict=True)
        ),
        "ordered measured images differ",
    )
    return pixels


def recheck_alignment(root: Path, parent: Record, series: Series) -> None:
    """Check a sealed solution before exporting native controls to either reader."""
    rid = parent["revision"]
    with transaction(root, reading=True) as db:
        require(catalog.history(db, rid) == parent, "alignment changed while planning")
        run = _attempt(db, rid)
    stack = _stack(artifact_path(root, rid, "aligned.mrc"), series)
    _fit(root, run, parent, series, stack)


def _same_measurements(saved: object, measured: object) -> bool:
    """Digest equality protects the saved values. Allow cross-CPU float64 roundoff."""
    if isinstance(measured, float):
        return isinstance(saved, float) and abs(saved - measured) <= 1e-9
    if isinstance(measured, dict):
        return (
            isinstance(saved, dict)
            and saved.keys() == measured.keys()
            and all(_same_measurements(saved[k], v) for k, v in measured.items())
        )
    if isinstance(measured, list):
        return (
            isinstance(saved, list)
            and len(saved) == len(measured)
            and all(
                _same_measurements(a, b) for a, b in zip(saved, measured, strict=True)
            )
        )
    return type(saved) is type(measured) and saved == measured


def _fit(
    root: Path, run: Record, parent: Record, series: Series, stack: Pixels
) -> Record:
    if parent["metadata"]["native_profile"] == ts1.EXTERNAL_PROFILE:
        require(
            run["plan"]["requested"]["kind"] == "import",
            "unexpected external alignment",
        )
        return {
            "source": "external alignment",
            "record_sha256": parent["record_sha256"],
        }
    adapter = adapters.ADAPTERS[adapters.FIT]
    previous = run["plan"]["inherited"]["series"]
    logs = _native(root, run, parent, adapter, previous)
    source = adapter.series(root, previous)
    folder = artifact_path(root, parent["revision"], "record.json").parent
    require(
        (folder / "fit.in").read_bytes() == measured_alignment.FIT.encode()
        and (folder / "angles.tlt").read_bytes() == adapter_io.angles(source).encode(),
        "wrong fit controls",
    )
    for name in ("pre.mrc", "registered.mrc"):
        alignment.check_title(folder / name, run["attempt"], b"NEWSTACK:")
    native = read_mrc(folder / "registered.mrc", (41, 474, 348), native="aligned")
    require(np.array_equal(native.view("u4"), stack.view("u4")), "wrong aligned export")
    raw = _stack(folder / "raw.mrc", source)
    tilt = np.array([v.nominal_deg for v in source.views])
    transforms, measured = patches.geometry(folder, tilt, logs["fit.log"])
    measured["correlation"] = patches.correlation(folder, tilt, logs["coarse.log"])
    require(
        transforms == tuple(v.transform for v in series.views)
        and parent["metadata"]["validation"]
        == parse_json((folder / "geometry.json").read_text())
        and math.isclose(
            measured["axis_deg"],
            parent["metadata"]["validation"]["axis_deg"],
            abs_tol=1e-9,
        ),
        "saved solution differs from the fitted geometry",
    )
    for before, after, xf in zip(source.views, series.views, transforms, strict=True):
        assert before.ctf is not None
        rotated = (
            before.ctf.astigmatism_deg
            + math.degrees(math.atan2(xf.matrix[2], xf.matrix[0]))
        ) % 180
        require(
            after.ctf is not None
            and math.isclose(rotated, after.ctf.astigmatism_deg, abs_tol=1e-9)
            and before.model_copy(
                update={
                    "transform": xf,
                    "plane_sha256": after.plane_sha256,
                    "ctf": before.ctf.model_copy(
                        update={"astigmatism_deg": after.ctf.astigmatism_deg}
                    ),
                }
            )
            == after,
            "changed measured association or CTF frame",
        )
    pre = read_mrc(folder / "pre.mrc", (41, 324, 454), native="aligned")
    reported = parent["metadata"]["reported_xf_directory"]
    directory = measured_alignment.reported_directory(logs, run["attempt"], reported)
    require(
        reported == (str(directory) if directory is not None else None),
        "unexpected original Newstack working directory",
    )
    measured_alignment.check_messages(
        logs, folder, run["attempt"], raw, pre, stack, directory
    )
    coarse = patches.sample_check(
        raw, pre, patches.coarse_transforms(folder)[0], coarse=True
    )
    reslice = patches.sample_check(raw, stack, transforms)
    saved = parent["metadata"]["validation"]
    require(
        _same_measurements(
            {
                k: v
                for k, v in saved.items()
                if k not in ("ctf_angle_rule", "physical_hand")
            },
            {**measured, "prealignment": coarse, "reslicing": reslice},
        ),
        "saved geometry measurements disagree",
    )
    return {
        "source": previous["revision"],
        **measured,
        "prealignment": {k: v for k, v in coarse.items() if k != "sections"},
        "reslicing": {k: v for k, v in reslice.items() if k != "sections"},
    }


def _reader(
    root: Path,
    engine: str,
    run: Record,
    data: Record,
    parent: Record,
    series: Series,
    stack: Pixels,
) -> Record:
    adapter = adapters.ADAPTERS[f"measured-{engine}"]
    logs = _native(root, run, data, adapter, parent)
    folder = artifact_path(root, data["revision"], "record.json").parent
    aligned = folder / "aligned.mrc"
    _stack(aligned, series)
    controls = {
        "angles.tlt": adapter_io.angles(series),
        "views.json": encode(measured_readers.views(series)) + "\n",
    }
    if engine == "imod":
        controls["tilt.in"] = measured_readers.TILT
    else:
        controls.update(
            {
                "global.star": measured_readers.GLOBAL,
                "views.star": measured_readers.star(series),
            }
        )
        for view in series.views:
            image = read_mrc(folder / f"{view.id}.mrc", (1, 474, 348))[0]
            require(
                readers.fingerprint(image) == view.plane_sha256,
                f"changed RELION export {view.id}",
            )
    for name, expected in controls.items():
        require(
            (folder / name).read_bytes() == expected.encode(),
            f"wrong native input {name}",
        )
    native = folder / f"native-{engine}.mrc"
    volume, rule, method = measured_readers.interpret(
        series, engine, native, aligned, logs[adapter.steps[0].log], run["attempt"]
    )
    canonical = folder / "volume.mrc"
    saved = parse_json((folder / "density.json").read_text())
    metadata = measured_readers.describe(
        series, engine, parent, native, aligned, canonical, rule, method, saved
    )
    require(
        data["metadata"] == metadata
        and parse_json((folder / "record.json").read_text())
        == {
            "format": catalog.PROFILE,
            "kind": "tomogram",
            "metadata": metadata,
            "pins": data["pins"],
        },
        "wrong recorded volume, geometry or corrections",
    )
    pixels = np.fromfile(canonical, dtype="<u4", offset=1024).reshape(volume.shape)
    require(
        np.array_equal(pixels, volume.view("<u4")), "wrong native to canonical mapping"
    )
    angles = np.array([v.effective_deg for v in series.views])
    report = measured_density.validate(engine, stack, angles, volume)
    require(_same_measurements(saved, report), "saved density measurements disagree")
    return {
        **report,
        "weighting": method,
        "conversion": rule,
        "sha256": metadata["volume_sha256"],
    }


def compare(root: Path, imod: str, relion: str) -> Record:
    with transaction(root, reading=True) as db:
        outputs = {
            engine: catalog.history(db, rid)
            for engine, rid in (("imod", imod), ("relion", relion))
        }
        runs = {
            engine: _attempt(db, data["revision"]) for engine, data in outputs.items()
        }
        require(
            all(
                data["kind"] == "tomogram"
                and set(data["pins"]) == {"alignment"}
                and catalog.current_input(data["kind"], data["metadata"])
                and runs[engine]["plan"]["requested"]["kind"] == f"measured-{engine}"
                for engine, data in outputs.items()
            ),
            "expected measured reconstruction jobs",
        )
        pin = outputs["imod"]["pins"]["alignment"]
        require(
            pin == outputs["relion"]["pins"]["alignment"],
            "two distinct alignment revisions",
        )
        recipe = Recipe(kind="measured-imod", pins={"alignment": pin})
        parent = catalog.inherit(root, db, recipe)["alignment"]
        runs["alignment"] = _attempt(db, pin)
        for data in outputs.values():
            for role in data["digests"]:
                verified(root, db, data["revision"], role)
    # The immutable inputs have been verified. Conduct the numerical work outside the project lock.
    series = adapters.resolve(recipe).series(root, parent)
    stack = _stack(artifact_path(root, pin, "aligned.mrc"), series)
    return {
        "series": series.series_id,
        "alignment": pin,
        "stack_sha256": series.stack.sha256,
        "ordered_ids": list(series.included),
        "excluded": {},
        "history": list(series.applied),
        "frame": series.coordinates,
        "pixel_A": series.sampling.angpix,
        "shape_xyz": [348, 474, 78],
        "center_xyz_px": [173.5, 236.5, 38.5],
        "physical_hand": None,
        "defocus_hand": None,
        "ctf_corrected": False,
        "dose_weighted": False,
        "lineage": {
            key: {
                "job": row["job"],
                "attempt": row["attempt"],
                "revision": row["revision"],
                "software": row["plan"]["software"],
            }
            for key, row in runs.items()
        },
        "geometry": _fit(root, runs["alignment"], parent, series, stack),
        **{
            name: _reader(root, name, runs[name], data, parent, series, stack)
            for name, data in outputs.items()
        },
    }
