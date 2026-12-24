"""Run the two-series CLI demonstration in a new, disposable project."""

import argparse
import runpy
from pathlib import Path

from wedgetomo import metadata, storage
from wedgetomo.geometry import require

geometry = runpy.run_path(str(Path(__file__).with_name("geometry_demo.py")))
Demo = geometry["Demo"]
save = geometry["save"]
SERIES = ("asym", "L1T1")


def choose(demo, label, choices, previous=None):
    request = dict(
        format="wedge.science-selection/1",
        name="preferred",
        previous=previous,
        choices=[
            dict(series=series, revision=revision, reason=reason)
            for series, (revision, reason) in choices.items()
        ],
    )
    path = save(demo.out / f"{label}-choice.json", request)
    result = demo.invoke(label, "science", "select", demo.root, path)
    require(result["state"] == "succeeded" and result["revision"], "choice failed")
    return result["revision"]


def prepare_stacks(demo, frames):
    window = demo.out / "measured"
    runpy.run_path(str(Path(__file__).with_name("measured_window.py")))["prepare"](
        frames, window
    )
    raw = {
        "asym": demo.intake("synthetic-input", geometry["synthetic_source"](demo.out)),
        "L1T1": demo.intake("measured-input", window / "source.json"),
    }
    motion = demo.run("motion", "warp.motion", raw)
    optical = demo.run("ctf", "warp.ctf", {"asym": motion}, window_px=256)
    return demo.run("stack", "wedge.stack", {"asym": optical, "L1T1": motion})


def branches(demo, stack):
    fits = {}
    for series, axis, mode in (("asym", 11.0, "standard"), ("L1T1", -3.1, "low-dose")):
        patch = demo.run(
            series + "-patch",
            "imod.patch",
            {series: stack},
            tilt_axis_deg=axis,
            correlation=mode,
        )
        global_fit = demo.run(
            series + "-global", "aretomo3.global", {series: stack}, tilt_axis_deg=axis
        )
        compared = demo.invoke(
            series + "-compare",
            "science",
            "compare",
            demo.root,
            series,
            patch,
            global_fit,
        )
        coverage = compared["coverage"]
        require(
            coverage["left"] == coverage["right"] == coverage["common"]
            and len(coverage["common"]) == (31 if series == "asym" else 54),
            "different fit populations",
        )
        fits[series] = dict(patch=patch, global_fit=global_fit)
    return fits


def select_and_change(demo, fits):
    first = choose(
        demo,
        "first",
        {
            "asym": (
                fits["asym"]["patch"],
                "Use tracked interior patches on the asymmetric control",
            ),
            "L1T1": (
                fits["L1T1"]["global_fit"],
                "Compare a global fit with the measured low-dose patch alternative",
            ),
        },
    )
    path, preview = demo.prepare(
        "window", "wedge.lowpass", {}, selection={"name": "preferred"}
    )
    require(
        preview["selection"] == first and preview["eligible"] == list(SERIES),
        "selection cannot be aligned",
    )
    frozen = demo.execute("frozen", path, preview, "--save")
    require(
        frozen["state"] == "saved" and frozen["selection"] == first,
        "selection was not pinned",
    )
    excluded = demo.run(
        "exclude",
        "wedge.exclude",
        {"asym": fits["asym"]["global_fit"]},
        ids=["v01"],
        reason="Exclude the zero-degree exposure after fitting",
    )
    second = choose(
        demo,
        "second",
        {
            "asym": (
                excluded,
                "Retain the alternate fit without the first acquired exposure",
            ),
            "L1T1": (fits["L1T1"]["patch"], "Inspect the low-dose correlation branch"),
        },
        first,
    )
    stale = demo.execute("stale", path, preview, code=1)
    require(stale["code"] == "STALE_PREVIEW", "stale selection accepted")
    current = demo.invoke("current", "science", "preview", demo.root, path)
    require(
        current["selection"] == second and current["eligible"] == list(SERIES),
        "changed preferences not usable",
    )
    original = demo.invoke("window", "science", "resume", demo.root, frozen["batch"])
    require(
        original["state"] == "succeeded"
        and original["selection"] == first
        and all(t["pins"] == {"alignment": first} for t in original["tasks"]),
        "saved pins changed",
    )
    return dict(
        first=first, second=second, excluded=excluded, aligned=original["publication"]
    )


def finish(demo, label, batch, missing, expected):
    partial = demo.invoke(
        label + "-partial", "science", "resume", demo.root, batch, code=2
    )
    require(
        partial["state"] == "partial" and partial["publication"],
        "expected a partial publication",
    )
    successful, skipped = partial["tasks"]
    require(
        successful["state"] == "succeeded"
        and skipped["series"] == missing
        and skipped["state"] == expected
        and skipped["number"] == 0,
        "incorrect sibling status",
    )
    return partial


def retry(demo, label, partial):
    before = metadata.inspect(demo.root, partial["publication"])
    complete = demo.invoke(
        label, "science", "retry", demo.root, partial["batch"], "--only", "L1T1"
    )
    require(
        complete["state"] == "succeeded"
        and complete["publication"] != partial["publication"]
        and complete["tasks"][0] == partial["tasks"][0]
        and complete["tasks"][1]["number"] == 1
        and metadata.inspect(demo.root, partial["publication"]) == before,
        "retry changed a successful sibling or its partial set",
    )
    return complete["publication"]


def reconstruct(demo, aligned):
    bindings = dict.fromkeys(SERIES, aligned)
    params = dict(thickness_px=128)
    cpu = demo.run("cpu", "imod.tilt", bindings, **params)
    return finish_reconstructions(demo, aligned, cpu)


def finish_reconstructions(demo, aligned, cpu):
    bindings = dict.fromkeys(SERIES, aligned)
    params = dict(thickness_px=128)
    previous = metadata.inspect(demo.root, cpu)
    path, preview = demo.prepare("relion", "relion.cpu", bindings, params)
    require(
        preview["eligible"] == list(SERIES),
        "Inspect relion-preview.json and confirm relion_tomo_reconstruct_tomogram is on PATH",
    )
    saved = demo.execute("relion-saved", path, preview, "--save")
    # Only touch a generated derivative in this disposable project. No edits
    # to the deposit, user projects or the selected source revisions.
    with storage.transaction(demo.root, reading=True) as db:
        m = metadata.load(db, aligned, "L1T1").members["L1T1"]
        a = m.resources()[m.aligned]
    file = demo.root / a.path
    offline = demo.out / "offline.mrc"
    require(
        file.is_relative_to(demo.root / "objects")
        and not offline.exists()
        and storage.digest(file) == a.sha256,
        "unexpected aligned file",
    )
    file.rename(offline)
    try:
        partial = finish(demo, "relion", saved["batch"], "L1T1", "blocked")
    finally:
        offline.rename(file)
    relion = retry(demo, "relion", partial)
    path, preview = demo.prepare("gpu", "imod.tilt-gpu", bindings, params)
    require(
        preview["eligible"] == list(SERIES),
        "Inspect gpu-preview.json and verify device availability",
    )
    saved = demo.execute("gpu-saved", path, preview, "--save")
    demo.invoke(
        "cancel", "science", "cancel", demo.root, saved["batch"], "--only", "L1T1"
    )
    partial = finish(demo, "gpu", saved["batch"], "L1T1", "cancelled")
    gpu = retry(demo, "gpu", partial)
    require(metadata.inspect(demo.root, cpu) == previous, "earlier volume changed")
    return dict(cpu=cpu, relion=relion, gpu=gpu)


def run(out, frames):
    demo = Demo(out)
    fits = branches(demo, prepare_stacks(demo, frames))
    save(out / "fits.json", fits)
    pins = select_and_change(demo, fits)
    save(out / "pins.json", pins)
    volumes = reconstruct(demo, pins["aligned"])
    changed = demo.run("changed-window", "wedge.lowpass", {"asym": pins["second"]})
    alternate = demo.run(
        "changed-volume", "relion.cpu", {"asym": changed}, thickness_px=128
    )
    save(
        out / "summary.json",
        dict(
            fits=fits, pins=pins, volumes=volumes, changed=changed, alternate=alternate
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, help="EMPIAR-11198 dataset_1/frames")
    parser.add_argument("output", type=Path, help="new directory")
    args = parser.parse_args()
    run(args.output.absolute(), args.frames.resolve(strict=True))
