"""Reproduce compatibility decisions and partial retry using only the installed CPU package."""

import argparse
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

from wedgetomo import (
    metadata,
    profiles,
    requests,
    services,
    snapshot,
    storage,
    transfer,
)
from wedgetomo.geometry import require

ROOT = Path(__file__).resolve().parents[2]


def save(out, key, body):
    path = out / (key + ".json")
    with path.open("x", encoding="utf8") as f:
        json.dump(body, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    return path


def invoke(out, name, *args, exit_code=0, model=requests.Result):
    p = subprocess.run(
        [sys.executable, "-m", "wedgetomo.cli", "science", *map(str, args)],
        env={**os.environ, "PATH": "", "WEDGE_HOME": str(out / "empty-home")},
        capture_output=True,
        text=True,
    )
    require(
        p.returncode == exit_code,
        f"unexpected exit {p.returncode} for {name} {p.stderr}",
    )
    doc = json.loads(p.stderr if exit_code == 1 else p.stdout)
    if model is not None:
        model.model_validate(doc)
    save(out, name, doc)
    return doc


def prepare(out, root, key, offset):
    # Identifiers and pixel digests in this exercise use small opaque marker
    # files. No image reader, acquisition qualification or native producer runs.
    fixture = runpy.run_path(str(ROOT / "tests/science_fixtures.py"))
    x, a = fixture["fitted"]("s1", offset, local=False)
    y, b = fixture["fitted"]("s2", offset, local=True)
    data = snapshot.Snapshot.freeze(fixture["provenance"](), (x, y), {**a, **b})
    for item in data.assets():
        file = out / "markers" / item.path
        file.parent.mkdir(exist_ok=True, parents=True)
        if not file.exists():
            file.write_text(item.path)
        require(storage.digest(file) == item.sha256, "marker digest mismatch")
    f = out / f"{key}.wtmd"
    digest = snapshot.write(f, data)
    return transfer.ingest(root, f, expected=digest, assets=out / "markers")["revision"]


def run(out):
    out.mkdir()
    root = out / "project"
    storage.initialize(root, "G2 service demonstration")
    a = prepare(out, root, "first", 0.0)
    b = prepare(out, root, "second", 0.125)
    config = save(
        out,
        "choice",
        {
            "format": "wedge.science-selection/1",
            "name": "current",
            "choices": [
                {"series": "s1", "revision": a, "reason": "global calibration"},
                {
                    "series": "s2",
                    "revision": b,
                    "reason": "retain nonuniform correction",
                },
            ],
        },
    )
    chosen = invoke(
        out, "selection", "select", root, config, model=requests.SelectionResult
    )
    invoke(out, "comparison", "compare", root, "s1", a, b, model=requests.Compared)
    invoke(out, "profiles", "discover", model=requests.Discovery)
    invoke(out, "schemas", "schemas", model=None)
    require(
        (ROOT / "docs/stages/stage-4/matrix.md").read_text() == profiles.matrix(),
        "matrix drift",
    )
    before = storage.digest(root / storage.DB)
    expected = {
        "forward": (
            "wedge.coordinates",
            {"points_px": [[6.0, 9.5], [32.0, 31.5]]},
            "fully-supported",
        ),
        "mixed": ("wedge.rigid-table", {}, "partially-supported"),
        "inverse": ("wedge.coordinates", {"direction": "inverse"}, "unsupported"),
        "unknown": ("wedge.rigid-table", {}, "unverified"),
    }
    cases = {}
    for key, (profile, params, status) in expected.items():
        doc = {
            "format": "wedge.science-request/1",
            "profile": profile,
            "selection": {"name": "current"},
            "parameters": params,
        }
        if key == "unknown":
            doc["build"] = "unqualified-development-version"
        f = save(out, key + "-request", doc)
        result = invoke(
            out, key + "-preview", "preview", root, f, model=requests.Preview
        )
        req = requests.read(f, requests.Request)
        require(
            result == services.preview(root, req).model_dump(mode="json"),
            "service disagreement",
        )
        require(
            result["status"] == status and result["selection"] == chosen["revision"],
            "wrong verdict",
        )
        print(key, result["summary"])
        cases[key] = (f, result["receipt"])
    f, token = cases["mixed"]
    refusal = invoke(
        out,
        "refused",
        "execute",
        root,
        f,
        "--expect",
        token,
        exit_code=1,
        model=requests.Error,
    )
    require(
        refusal["code"] == "INELIGIBLE_MEMBERS"
        and before == storage.digest(root / storage.DB),
        "implicit subset or preview write",
    )
    subset = invoke(
        out, "subset", "execute", root, f, "--expect", token, "--only", "s1"
    )
    require(subset["omitted"] == ["s2"], "unreported omission")
    f, token = cases["forward"]
    saved = invoke(out, "saved", "execute", root, f, "--expect", token, "--save")
    batch = saved["batch"]
    invoke(out, "submitted", "submission", root, batch, model=requests.Submission)
    invoke(out, "cancelled", "cancel", root, batch, "--only", "s2")
    partial = invoke(out, "partial", "resume", root, batch, exit_code=2)
    record = metadata.inspect(root, partial["publication"])
    require(
        list(record["members"]) == ["s1"]
        and record["header"]["provenance"]["missing"][0]["series"] == "s2",
        "invalid partial publication",
    )
    final = invoke(out, "complete", "retry", root, batch, "--only", "s2")
    require(
        final["publication"] != partial["publication"]
        and partial["tasks"][0] == final["tasks"][0]
        and metadata.inspect(root, partial["publication"]) == record,
        "retry changed a sibling",
    )
    require(
        all(set(t["checks"].values()) == {"passed"} for t in final["tasks"]),
        "unconfirmed product",
    )
    invoke(
        out, "lineage", "lineage", root, final["publication"], model=requests.Lineage
    )
    invoke(out, "attempt", "logs", root, batch, "s2", model=requests.Log)
    print(f"Batch {batch}  {final['summary']}")
    print(f"Results {final['publication']}")
    print(f"Inspect {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new local directory")
    run(parser.parse_args().directory.absolute())
