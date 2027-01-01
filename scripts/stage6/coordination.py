"""Run calibrated Warp motion and two independent direct alignment recipes.

Use the installed Python environment, e.g. python -I scripts/stage6/coordination.py
NEW_DIRECTORY. The two alignment jobs consume the same 31 unweighted sums. The
native AreTomo3 fit includes CTF estimation and WBP, with CTF correction off.
Use --check DIRECTORY to repeat the readback without running any native programs.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from wedgetomo import (
    aretomo_fit,
    aretomo_products,
    backend_recipe,
    entry_contract,
    entry_derived,
    fit_contract,
    gpu_record,
    metadata,
    native_results,
    profiles,
    requests,
    science,
    snapshot,
    storage,
    warp_contract,
)
from wedgetomo.geometry import require

STAGE4 = Path(__file__).resolve().parents[1] / "stage4"
# Label, profile, input publication, explicitly requested settings.
STEPS: tuple[tuple[str, str, str, dict[str, JsonValue]], ...] = (
    ("motion", "warp.motion", "input", {"gain": "declared", "dose_weight": False}),
    ("stack", "wedge.stack", "motion", {}),
    (
        "patch",
        "imod.patch",
        "stack",
        {"tilt_axis_deg": 11.0, "correlation": "standard"},
    ),
    ("fit", "aretomo3.fit", "stack", {"patches": [0, 0], "correct_ctf": False}),
)
PROGRAMS: dict[str, tuple[str, ...]] = {
    "warp.motion": ("WarpTools", "WarpTools", "WarpWorker2"),
    "wedge.stack": (),
    "imod.patch": (
        "tiltxcorr",
        "xftoxg",
        "newstack",
        "tiltxcorr",
        "imodchopconts",
        "model2point",
        "tiltalign",
        "xfproduct",
    ),
    "aretomo3.fit": ("AreTomo3",),
}


class Exposure(TypedDict):
    id: str
    section: int
    acquisition: int
    tilt_deg: float


class Projection(Exposure):
    raw_beads: list[list[float]]


class Truth(TypedDict):
    pitch_A: float
    axis_deg: float
    beads_xyz_px: list[list[float]]
    views: list[Projection]
    excluded: list[Exposure]


def load(path: Path) -> storage.Record:
    value: storage.Record = json.loads(path.read_bytes())
    return value


def save(path: Path, value: object) -> Path:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return path


def cli(out: Path, label: str, *args: str | Path) -> storage.Record:
    """Journal each attempt before launch, preserving partial results on interruption."""
    cmd = [sys.executable, "-I", "-m", "wedgetomo.cli", *map(str, args)]
    env = {**os.environ, "WEDGE_HOME": str(out / "home")}
    env.pop("PYTHONPATH", None)
    print(label, flush=True, file=sys.stderr)
    output = out / f"{label}.json"
    err = out / f"{label}.stderr"
    with (
        (out / "commands.jsonl").open("a", encoding="utf8") as log,
        output.open("xb") as stdout,
        err.open("xb") as stderr,
    ):
        print(json.dumps(dict(label=label, argv=cmd)), file=log, flush=True)
        result = subprocess.run(cmd, env=env, cwd=out, stdout=stdout, stderr=stderr)
        print(json.dumps(dict(label=label, exit=result.returncode)), file=log)
    if not err.stat().st_size:
        err.unlink()
    require(
        result.returncode == 0,
        f"{label} exited {result.returncode}. See {out} for the captured CLI response.",
    )
    return load(output)


def request(key: str, parent: str, params: dict[str, JsonValue]) -> requests.Request:
    p = profiles.get(key)
    return requests.Request(
        format="wedge.science-request/1",
        profile=key,
        build=p.build,
        parameters=params,
        inputs=[requests.Target(series="asym", pins={p.role: parent})],
        timeout_s=1800 if key == "aretomo3.fit" else 900,
    )


def published(result: requests.Result, recipe: backend_recipe.Recipe) -> requests.Task:
    require(
        result.state == "succeeded"
        and result.publication
        and not result.omitted
        and result.profile == recipe.request.profile
        and result.preview == recipe.receipt,
        f"{result.profile} batch {result.batch} did not publish as previewed. {result.summary}",
    )
    (task,) = result.tasks
    require(
        task.state == "succeeded"
        and task.revision
        and task.attempt
        and task.series == "asym"
        and task.pins == recipe.request.inputs[0].pins
        and task.checks == dict.fromkeys(requests.POSTCHECKS, "passed"),
        f"unverified {result.profile} result",
    )
    return task


def run(out: Path) -> None:
    """Each replay re-resolves the exported settings and pins in a new CLI process."""
    root = out / "project"
    for label, key, _parent, _params in STEPS:
        (item,) = cli(
            out, label + "-discovery", "science", "discover", "--profile", key
        )["profiles"]
        runtime = profiles.Runtime.model_validate(item["runtime"])
        require(
            runtime.ready,
            f"{key} unavailable ({runtime.installation}, {runtime.device}). {runtime.device_detail or ''} Inspect {label}-discovery.json.",
        )
    # Six float32 planes per exposure plus the gain and their intake copies.
    require(
        shutil.disk_usage(out).free >= 2 * (32 * 6 + 1) * 512 * 512 * 4,
        "insufficient space for input movies and intake",
    )
    cli(out, "created", "project", "create", root)
    with contextlib.redirect_stdout(sys.stderr):
        source: Path = runpy.run_path(str(STAGE4 / "geometry_demo.py"))[
            "synthetic_source"
        ](out)
    preview = cli(out, "input-preview", "intake", "preview", root, source)
    raw = cli(
        out, "input", "intake", "execute", root, source, "--expect", preview["receipt"]
    )
    require(raw["state"] == "succeeded", "synthetic intake failed")
    revisions: dict[str, str] = {"input": raw["revision"]}
    for label, key, parent, params in STEPS:
        req = request(key, revisions[parent], params)
        path = save(out / f"{label}-request.json", req.model_dump(mode="json"))
        view = cli(out, label + "-preview", "science", "preview", root, path)
        require(view["eligible"] == ["asym"], f"{key} refused. {view['summary']}")
        recipe = backend_recipe.Recipe.model_validate(
            cli(out, label + "-recipe", "science", "recipe", root, path)
        )
        require(
            recipe.request == req and recipe.receipt == view["receipt"],
            "settings changed after preview",
        )
        result = requests.Result.model_validate(
            cli(out, label, "science", "replay", root, out / f"{label}-recipe.json")
        )
        published(result, recipe)
        assert result.publication is not None
        revisions[label] = result.publication
    cli(
        out,
        "fit-native",
        "science",
        "native-result",
        root,
        revisions["fit"],
        "asym",
        "aretomo3.fit",
    )


def programs(trace: science.Execution) -> None:
    """The Warp manager is scoped to frame motion. Neither alignment uses a wrapper."""
    key = trace.operation
    require(
        key in PROGRAMS
        and not trace.wrappers
        and trace.producer == profiles.get(key).producer
        and tuple(c.program for c in trace.commands) == PROGRAMS[key],
        "unexpected producer or delegated route",
    )
    if key == "warp.motion":
        setup, motion, _ = trace.commands
        require(
            setup.arguments[0] == "create_settings"
            and motion.arguments[0] == "fs_motion",
            "unexpected Warp commands",
        )
    if key == "aretomo3.fit":
        args = trace.commands[0].arguments
        for flag, expected in (
            ("-Cmd", (1,)),
            ("-kV", (300,)),
            ("-CorrCTF", (0,)),
            ("-TiltAxis", (11, -1)),
            ("-AtPatch", (0, 0)),
        ):
            require(args.count(flag) == 1, f"missing or ambiguous {flag}")
            i = args.index(flag) + 1
            require(
                tuple(map(float, args[i : i + len(expected)])) == expected,
                f"unexpected {flag}",
            )


def ledger(member: science.Member, truth: Truth) -> tuple[str, ...]:
    by_id = {v.id: v for v in member.views}
    ids = tuple(r["id"] for r in truth["views"])
    require(
        len(by_id) == 32
        and len(ids) == 31
        and member.included == ids
        and by_id["retake"].exclusion
        and by_id["retake"].acquisition == 5
        and member.frame is not None
        and member.frame.xy == (512, 512)
        and member.frame.angpix == truth["pitch_A"] == 4
        and member.axis_deg == truth["axis_deg"] == 11
        and member.optics.voltage_kV == 300
        and member.optics.cs_mm == 2.7
        and member.optics.amplitude_contrast == 0.07
        and member.gain is not None
        and member.gain.operation == "multiply"
        and member.gain.transpose
        and member.gain.flip_x
        and not member.gain.flip_y,
        "wrong exposure selection, calibration or sampling",
    )
    for row in truth["views"] + truth["excluded"]:
        v = by_id[row["id"]]
        require(
            (v.section, v.acquisition, v.nominal_deg, v.effective_deg)
            == (row["section"], row["acquisition"], row["tilt_deg"], row["tilt_deg"])
            and v.acquisition is not None
            and v.prior_e_A2 == 2 * (v.acquisition - 1)
            and v.dose_e_A2 == 2
            and v.frames is not None
            and v.frames.count == 6,
            f"exposure mismatch for {v.id}",
        )
    return ids


def probes(truth: Truth, predicted: NDArray[np.float64]) -> dict[str, float]:
    """Distances in raw detector pixels, without fitting any offset to the probes."""
    actual = np.array([r["raw_beads"] for r in truth["views"]])
    require(
        actual.shape == predicted.shape == (31, 4, 2) and np.isfinite(predicted).all(),
        "missing projections",
    )

    def errors(positions: NDArray[np.float64]) -> dict[str, float]:
        d = np.linalg.norm(positions - actual, axis=2)
        return dict(rms_px=float(np.sqrt(np.mean(d**2))), peak_px=float(d.max()))

    result = errors(predicted)
    require(
        result["rms_px"] <= 1.5 and result["peak_px"] <= 3,
        f"held-out detector errors {result}",
    )
    wrong = errors(predicted[::-1])
    require(
        wrong["rms_px"] > 1.5 and wrong["peak_px"] > 3,
        "ineffective reversed tilt control",
    )
    return {**result, "reversed_peak_px": wrong["peak_px"]}


def patch_projections(member: science.Member, truth: Truth) -> NDArray[np.float64]:
    """Invert IMOD's centered rigid transform to predict each raw detector position."""
    xyz = np.array(truth["beads_xyz_px"])
    views = {v.id: v for v in member.views}
    predicted = []
    for row in truth["views"]:
        v = views[row["id"]]
        angle = np.radians(row["tilt_deg"])
        uv = np.column_stack(
            (xyz[:, 0] * np.cos(angle) + xyz[:, 2] * np.sin(angle), xyz[:, 1])
        )
        assert v.transform is not None  # Required for each fitted, included view.
        rigid = v.transform.rigid
        predicted.append((uv - rigid.shift_px) @ np.array(rigid.matrix).reshape(2, 2))
    return np.array(predicted)


def patch_checks(root: Path, data: snapshot.Snapshot, truth: Truth) -> storage.Record:
    member = data.members["asym"]
    fit_contract.check(root, data, {a.path for a in member.assets}, None)
    checks: storage.Record = runpy.run_path(str(STAGE4 / "mixed_checks.py"))[
        "mappings"
    ](root, data, "asym")
    return dict(
        **probes(truth, patch_projections(member, truth)),
        mapping_error_px=checks["mapping_peak_px"],
        residual_nm=checks["residual_nm"],
        archive_sha256=member.resources()["global-native.zip"].sha256,
    )


def fit_projections(model: aretomo_fit.Model, truth: Truth) -> NDArray[np.float64]:
    """Use AreTomo3's signed native origin and SEC numbering, retaining Å at its API."""
    pitch = truth["pitch_A"]
    points = np.array(truth["beads_xyz_px"]) * pitch
    detector_A: NDArray[np.float64] = np.array(
        [[model.project_A(row.sec, tuple(x)) for x in points] for row in model.rows]
    )
    return detector_A / pitch


def fit_checks(
    out: Path, revision: str, parent: str, truth: Truth, ids: tuple[str, ...]
) -> storage.Record:
    result = native_results.inspect(
        out / "project", revision, "asym", "aretomo3.fit", audit=True
    )
    require(
        result
        == native_results.NativeResult.model_validate_json(
            (out / "fit-native.json").read_bytes()
        )
        and result.input_revision == parent
        and result.included == list(ids)
        and result.excluded == ["retake"],
        "native AreTomo3 identity changed",
    )
    report = result.report
    if not isinstance(report, aretomo_products.Report):
        raise ValueError("missing AreTomo3 diagnostics")
    model = report.geometry.model
    require(
        result.processed == list(ids) and not model.dark,
        f"expected all 31 original included views, processed {result.processed}, dark SEC {model.excluded_secs}",
    )
    require(
        model.num_patches == 0
        and model.inputs.pitch_A == 4
        and model.inputs.axis_deg == 11
        and all(abs(r.axis_deg - 11) <= 0.011 for r in model.rows)
        and tuple(v.id for v in model.inputs.sections) == ids
        and report.cmd == 1
        and report.optics.model.voltage_kv == 300
        and not report.optics.correction
        and report.geometry.primary == "WBP",
        "unexpected direct fit or correction",
    )
    return dict(
        **probes(truth, fit_projections(model, truth)),
        archive_sha256=result.archive_sha256,
        voltage_kV=report.optics.model.voltage_kv,
        ctf_estimates=len(report.optics.model.fit),
        ctf_corrected=False,
        volume=report.geometry.primary,
        gpu_kernels=report.gpu.kernel_count,
        native_excluded_sec=list(model.excluded_secs),
    )


def check(out: Path) -> storage.Record:
    """Read project metadata, the saved native reports and device traces offline."""
    root = out / "project"
    truth = cast(Truth, load(out / "synthetic/truth.json"))
    revisions: dict[str, str] = {"input": load(out / "input.json")["revision"]}
    data: dict[str, snapshot.Snapshot] = {}
    jobs: dict[str, storage.Record] = {}
    with storage.transaction(root, reading=True) as db:
        source = metadata.load(db, revisions["input"], "asym")
        ids = ledger(source.members["asym"], truth)
        for label, key, parent, params in STEPS:
            recipe = requests.read(out / f"{label}-recipe.json", backend_recipe.Recipe)
            result = requests.read(out / f"{label}.json", requests.Result)
            task = published(result, recipe)
            assert result.publication is not None and task.revision is not None
            req = request(key, revisions[parent], params)
            require(
                req
                == requests.read(out / f"{label}-request.json", requests.Request)
                == recipe.request
                and recipe.receipt == load(out / f"{label}-preview.json")["receipt"],
                "shared parent or requested settings changed",
            )
            revisions[label] = result.publication
            task_data = metadata.load(db, task.revision, "asym")
            pub = metadata.load(db, result.publication, "asym")
            m = task_data.members["asym"]
            prov = task_data.header.provenance
            trace = prov.execution
            (planned,) = recipe.members
            programs(trace)
            # The immutable project record and member seals are appended at
            # publication. Validate them separately from the preview settings.
            entry_derived.check_record(root, task_data, {a.path for a in prov.outputs})
            require(
                prov.source.project == recipe.project
                and prov.source.attempt == task.attempt
                and {p.role: p.revision for p in prov.pins} == task.pins == planned.pins
                and {p.role: p.sha256 for p in prov.pins} == planned.digests
                and trace.operation == key
                and trace.producer == recipe.engine
                and [c.model_dump(mode="json") for c in trace.commands]
                == planned.commands
                and [
                    s.model_dump(mode="json")
                    for s in trace.effective
                    if s.name not in entry_contract.SEALS
                ]
                == planned.effective
                and planned.included == list(ids)
                and pub.members["asym"] == m
                and ledger(m, truth) == ids,
                f"{key} provenance or published metadata changed",
            )
            data[label] = task_data
            jobs[label] = dict(
                profile=key,
                input=revisions[parent],
                publication=result.publication,
                batch=result.batch,
                attempt=task.attempt,
                producer=trace.producer,
                build=recipe.build,
                programs=[c.program for c in trace.commands],
            )
    require(len(set(revisions.values())) == 5, "expected two distinct sibling fits")
    motion = data["motion"].members["asym"]
    stack = data["stack"].members["asym"]
    files = stack.resources()
    require(
        stack.stack_ids == ids
        and stack.applied("unweighted") == ("gain", "motion", "integrate")
        and stack.views == motion.views
        and stack.stack == "stack.mrc"
        and storage.digest(root / files[stack.stack].path) == files[stack.stack].sha256,
        "wrong source stack or applied corrections",
    )
    assert stack.stack is not None
    for label in ("patch", "fit"):
        m = data[label].members["asym"]
        require(
            m.stack_ids == ids
            and m.stack == stack.stack
            and all(
                m.resources()[role] == files[role]
                for role in (stack.stack, "warp-motion.zip", "intake.json")
            ),
            "alignment did not retain the original stack and motion references",
        )
    warp_contract.check(root, data["motion"], {a.path for a in motion.assets}, None)
    (run,) = warp_contract.stored(motion, "warp.motion")
    gpu = load(root / motion.resources()[run.native[1]].path)

    def shift(v: science.Exposure) -> float:
        assert v.motion is not None  # Validated by warp_contract.check.
        return float(np.abs(data["motion"].blocks[v.motion.block].decode()).max())

    peak = max(shift(v) for v in motion.views) / 4
    require(peak <= 0.5, "excessive motion in static frames")
    jobs["motion"].update(
        gpu_kernels=gpu_record.summary(gpu)["kernel_count"],
        max_shift_px=peak,
        exposures=len(motion.views),
        dose_weighted=False,
    )
    jobs["stack"].update(sha256=files[stack.stack].sha256)
    jobs["patch"].update(patch_checks(root, data["patch"], truth))
    jobs["fit"].update(
        fit_checks(out, revisions["fit"], revisions["stack"], truth, ids)
    )
    return dict(
        format="wedge.coordination/1",
        verified=True,
        project=source.header.provenance.source.project,
        intake=revisions["input"],
        pitch_A=4,
        axis_deg=11,
        series="asym",
        views=list(ids),
        excluded=["retake"],
        alignment_wrappers=False,
        jobs=jobs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="only verify a completed run, offline"
    )
    args = parser.parse_args()
    out: Path = args.directory.absolute()
    created = False
    try:
        require(
            Path(profiles.__file__)
            .resolve()
            .is_relative_to(Path(sys.prefix).resolve()),
            "use the installed package with python -I",
        )
        if not args.check:
            out.mkdir()
            created = True
            run(out)
        summary = check(out)
        if created:
            save(out / "summary.json", summary)
        else:
            require(
                summary == load(out / "summary.json"), "saved results changed on reload"
            )
        print(json.dumps(summary, allow_nan=False))
    except (Exception, KeyboardInterrupt) as exc:
        failure = dict(
            verified=False, directory=str(out), error=str(exc) or type(exc).__name__
        )
        if created:
            save(out / "failure.json", failure)
        print(json.dumps(failure), file=sys.stderr)
        raise SystemExit(130 if isinstance(exc, KeyboardInterrupt) else 1) from None


if __name__ == "__main__":
    main()
