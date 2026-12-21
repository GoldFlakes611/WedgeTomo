"""Exercise the shipped examples in private directories, separately from the live lab."""

import json
import os
import re
import runpy
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from wedgetomo import batches
from wedgetomo.lane import Batch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "scripts/stage3"


def test_guest_wheel_manifest_matches_runtime_and_test_constraints():
    pins = {}
    for line in (EXAMPLES / "guest-wheels.sha256").read_text().splitlines():
        match = re.fullmatch(
            r"[0-9a-f]{64}  wheels/([a-zA-Z0-9_]+)-([0-9.]+)-([a-zA-Z0-9_.-]+)\.whl",
            line,
        )
        assert match, line
        package, version, platform = match.groups()
        assert package not in pins
        assert platform.endswith("none-any") or "x86_64" in platform
        pins[package.lower().replace("_", "-")] = version
    for line in (ROOT / "requirements-tested.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            package, version = line.split("==")
            assert pins[package.lower()] == version
    assert "setuptools" in pins


@pytest.mark.parametrize("mode", ["array", "one", "two"])
def test_probe_generator_order_and_static_preview(tmp_path, mode):
    dest = tmp_path / "batch"
    command = [
        sys.executable,
        EXAMPLES / "probe_batch.py",
        dest,
        "--seed",
        "71821",
        "--mode",
        mode,
        "--first-delay",
        "9",
    ]
    result = json.loads(subprocess.check_output(command))
    spec = Batch.model_validate_json((dest / "batch.json").read_bytes())
    plan = batches.inspect(dest / "project", spec)
    assert [r["job"] for r in plan["members"]] == result["order"] == [4, 3, 2, 1]
    assert [r["effective"]["delay_s"] for r in plan["members"]] == [9, 4, 4, 4]
    assert plan["settings"]["mode"] == ("array" if mode == "array" else "fixed")
    assert plan["settings"]["nodes_per_allocation"] == (2 if mode == "two" else 1)
    assert not list((dest / "project/runs").iterdir())
    # Reusing the same name can never replace the original project.
    assert subprocess.run(command, capture_output=True).returncode
    assert batches.inspect(dest / "project", spec)["digest"] == plan["digest"]


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_INTEGRATION") != "1",
    reason="P1 example requires both CPU engines",
)
def test_independent_p1_example_and_stale_volume(tmp_path):
    base = tmp_path / "p1"
    subprocess.run([sys.executable, EXAMPLES / "p1.py", base], check=True, timeout=900)
    root = base / "project"
    audit = runpy.run_path(str(EXAMPLES / "audit_p1.py"))["audit"]
    db = sqlite3.connect((root / "project.sqlite3").as_uri() + "?mode=ro", uri=True)
    try:
        good = audit(root, db, False)
        assert len(good["ordered"]) == 31 and len(good["pairs"]) == 1
        volume = (
            root
            / "objects"
            / good["products"]["local-relion"]["revision"]
            / "volume.mrc"
        )
        changed = bytearray(volume.read_bytes())
        changed[-4] ^= 1
        volume.write_bytes(changed)
        with pytest.raises(ValueError, match="stale product"):
            audit(root, db, False)
    finally:
        db.close()
