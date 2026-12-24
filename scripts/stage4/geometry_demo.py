"""Run the fixed 4 Å markerless and optical controls using the installed CLI.

Every input, request, preview and result is retained in a new directory.
Requires the qualified workstation and separately installed native producers.
"""

import argparse
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

from wedgetomo import profiles
from wedgetomo.geometry import require


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return path


class Demo:
    """Keep CLI requests and responses in execution order beside the project."""

    def __init__(self, out):
        out.mkdir()
        self.out = out
        self.root = out / "project"
        self.invoke("created", "project", "create", self.root)

    def invoke(self, label, *args, code=0):
        command = [sys.executable, "-m", "wedgetomo.cli", *map(str, args)]
        print(label, *command[3:], flush=True)
        with (self.out / "commands.jsonl").open("a", encoding="utf-8") as log:
            print(
                json.dumps(dict(label=label, argv=command, expected_exit=code)),
                file=log,
            )
        process = subprocess.run(
            command,
            env={**os.environ, "WEDGE_HOME": str(self.out / "home")},
            capture_output=True,
            text=True,
        )
        if process.stderr:
            (self.out / f"{label}.stderr").write_text(process.stderr, encoding="utf-8")
        raw = process.stderr if code == 1 else process.stdout
        if process.returncode != code:
            (self.out / f"{label}.stdout").write_text(process.stdout, encoding="utf-8")
            raise RuntimeError(
                f"{label} exited {process.returncode}. See {self.out}. "
                f"{process.stderr[-500:]} {process.stdout[-500:]}"
            )
        doc = json.loads(raw)
        save(self.out / f"{label}.json", doc)
        return doc

    def intake(self, name, source):
        preview = self.invoke(name + "-preview", "intake", "preview", self.root, source)
        result = self.invoke(
            name, "intake", "execute", self.root, source, "--expect", preview["receipt"]
        )
        require(result["state"] == "succeeded", f"{name} failed")
        return result["revision"]

    def prepare(self, name, key, bindings, parameters=None, *, selection=None):
        request = dict(
            format="wedge.science-request/1",
            profile=key,
            parameters=parameters or {},
            timeout_s=900,
        )
        if selection:
            require(not bindings, "only one source of input pins is allowed")
            request["selection"] = selection
        else:
            role = profiles.get(key).role
            request["inputs"] = [
                dict(series=series, pins={role: revision})
                for series, revision in bindings.items()
            ]
        path = save(self.out / f"{name}-request.json", request)
        # A preview cannot start an attempt. Keep every response, including
        # transient admission failures, and execute only the final receipt.
        deadline = time.monotonic() + 90
        label = name + "-preview"
        for index in range(20):
            preview = self.invoke(label, "science", "preview", self.root, path)
            runtime = preview["runtime"]
            remaining = deadline - time.monotonic()
            if runtime["device"] != "busy" or remaining <= 0:
                break
            print("Waiting for GPU admission.", runtime["device_detail"], flush=True)
            time.sleep(min(5, remaining))
            label = f"{name}-preview-{index + 2}"
        return path, preview

    def execute(self, name, path, preview, *args, code=0):
        return self.invoke(
            name,
            "science",
            "execute",
            self.root,
            path,
            "--expect",
            preview["receipt"],
            *args,
            code=code,
        )

    def run(self, name, key, bindings, **settings):
        path, preview = self.prepare(name, key, bindings, settings)
        require(
            preview["eligible"] == list(bindings),
            f"Inspect {name}-preview.json before dispatch. {preview['summary']}",
        )
        result = self.execute(name, path, preview)
        require(
            result["state"] == "succeeded"
            and result["publication"]
            and not result["omitted"]
            and all(set(t["checks"].values()) == {"passed"} for t in result["tasks"]),
            f"{name} did not publish all requested products",
        )
        return result["publication"]

    def blocked(self, name, key, bindings, **settings):
        _, preview = self.prepare(name, key, bindings, settings)
        require(
            not preview["eligible"]
            and preview["status"] in ("unsupported", "unverified"),
            f"{name} expected a scientific refusal",
        )

    def inspect(self, name, revision, series):
        return self.invoke(
            name,
            "metadata",
            "project",
            self.root,
            "--revision",
            revision,
            "--series",
            series,
        )["members"][series]


def synthetic_source(out):
    target = out / "synthetic"
    runpy.run_path(str(Path(__file__).with_name("synthetic_tilts.py")))["generate"](
        target
    )
    return target / "source.json"


def optical_branch(demo, patch, global_fit):
    """Always return to the unapplied fit for an independent corrected branch."""
    settings = dict(ctf=True, dose_weight=True)
    key = "warp.reconstruct"
    demo.blocked("missing-import", key, {"asym": patch}, **settings)
    results = {}
    for name, revision in (("patch", patch), ("global", global_fit)):
        imported = demo.run(name + "-import", "warp.import", {"asym": revision})
        if name == "patch":
            demo.blocked(
                "missing-dose", key, {"asym": imported}, ctf=True, dose_weight=False
            )
        volume = demo.run(name + "-corrected", key, {"asym": imported}, **settings)
        demo.blocked(name + "-repeat", key, {"asym": volume}, **settings)
        results[name] = volume
    return results


def run(out):
    demo = Demo(out)
    raw = demo.intake("input", synthetic_source(out))
    motion = demo.run("motion", "warp.motion", {"asym": raw})
    ctf = demo.run("ctf", "warp.ctf", {"asym": motion}, window_px=256)
    stack = demo.run("stack", "wedge.stack", {"asym": ctf})
    patch = demo.run("patch", "imod.patch", {"asym": stack}, tilt_axis_deg=11.0)
    other = demo.run(
        "low-dose",
        "imod.patch",
        {"asym": stack},
        tilt_axis_deg=11.0,
        correlation="low-dose",
    )
    global_fit = demo.run(
        "global", "aretomo3.global", {"asym": stack}, tilt_axis_deg=11.0
    )
    aligned = demo.run("window", "wedge.apodize", {"asym": patch})
    demo.blocked("twice", "wedge.apodize", {"asym": aligned})
    maps = {}
    for label, key in (
        ("cpu", "imod.tilt"),
        ("gpu", "imod.tilt-gpu"),
        ("relion", "relion.cpu"),
    ):
        maps[label] = demo.run(label, key, {"asym": aligned}, thickness_px=128)
    corrected = optical_branch(demo, patch, global_fit)
    save(
        out / "summary.json",
        dict(
            patch=patch,
            low_dose=other,
            global_fit=global_fit,
            common=aligned,
            uncorrected=maps,
            corrected=corrected,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory")
    run(parser.parse_args().output.absolute())
