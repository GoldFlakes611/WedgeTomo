"""Physical Warp qualification on a private GPU. Never run during CPU-only checks."""

import json
import os
import runpy
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from wedgetomo import (
    metadata,
    storage,
    transfer,
    warp_contract,
    warp_plan,
    warp_products,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("WEDGE_WARP_INTEGRATION") != "1",
    reason="requires the qualified GPU, WarpTools and detector readers",
)
DEMO = Path(__file__).resolve().parents[1] / "scripts/stage4/warp_demo.py"


def _readback(project, revision, dst):
    with storage.transaction(project, reading=True) as db:
        data = metadata.load(db, revision)
        row = storage.one(db, "SELECT * FROM publications WHERE revision=?", revision)
        path = metadata.location(project, db, row)
    storage.initialize(dst, "Warp readback")
    result = transfer.ingest(dst, path, assets=project, expected=row["sha256"])
    assert result["state"] == "succeeded"
    with storage.transaction(dst, reading=True) as db:
        relocated = metadata.load(db, result["revision"])
    for name, member in data.members.items():
        copy = relocated.members[name]
        assert copy.views == member.views
        assert copy.included == member.included and copy.history == member.history
        assert {r.role: r.sha256 for r in copy.assets} == {
            r.role: r.sha256 for r in member.assets
        }
    return data


def _wrong_average(project, member, dst):
    # Reflect all three native products together. Mode, sampling, extrema,
    # half parity, ZIP integrity and fitting records must still agree.
    unweighted, dose = warp_contract.stored(member, warp_plan.MOTION)
    files = member.resources()
    present = {r.path for r in member.assets}
    report = json.loads((project / files[dose.native[1]].path).read_text())
    with (
        zipfile.ZipFile(project / files[dose.archive].path) as src,
        zipfile.ZipFile(dst, "x") as out,
    ):
        for name in src.namelist():
            raw = src.read(name)
            if name.startswith("proc/average/") and name.endswith("v0000.mrc"):
                values = np.frombuffer(raw, dtype="<f2", offset=1024).reshape(
                    dose.xy[::-1]
                )
                raw = raw[:1024] + values[::-1].tobytes()
            out.writestr(name, raw)
    with (
        zipfile.ZipFile(dst) as altered,
        zipfile.ZipFile(project / files[unweighted.archive].path) as base,
    ):
        frames, available = warp_contract._planes(
            project, member, dose, altered, present
        )
        inputs = warp_products.binding(member, dose, report, frames)
        with pytest.raises(ValueError, match="sum disagrees with calibrated frames"):
            list(
                warp_products.read(
                    altered, dose, report, inputs, available, control=base
                )
            )


@pytest.mark.parametrize("options", [("--extended",), ("--tiff", "--phase")])
def test_native_warp_calibrated_frames_dose_ctf_and_assembly(
    tmp_path, monkeypatch, options
):
    out = tmp_path / "demo"
    monkeypatch.setattr(sys, "argv", [str(DEMO), str(out), "--run", *options])
    monkeypatch.setenv("WEDGE_HOME", str(out / "home"))
    runpy.run_path(str(DEMO), run_name="__main__")
    project = out / "project"
    # The receiver must work without an available device.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for key in ("motion", "optics", "motion-stack", "optics-stack"):
        result = json.loads((out / f"{key}-result.json").read_text())
        assert result["state"] == "succeeded"
        for index, revision in enumerate(
            (result["tasks"][0]["revision"], result["publication"])
        ):
            data = _readback(project, revision, tmp_path / f"receive-{key}-{index}")
            if key == "motion" and index == 0:
                _wrong_average(
                    project, data.members["motion"], tmp_path / "reflected.zip"
                )
    motion = json.loads((out / "motion-checks.json").read_text())
    assert len(motion["static"]["ring_errors"]) == 8
    assert len(json.loads((out / "optics-checks.json").read_text())) == 2
