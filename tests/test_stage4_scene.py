"""Independent associations for the S4-native fixture."""

import json
import subprocess
import sys
from pathlib import Path

import mrcfile
import numpy as np


def test_native_fixture(tmp_path):
    script = Path(__file__).parents[1] / "scripts/stage4/scene.py"
    root = tmp_path / "scene"
    result = subprocess.run(
        [sys.executable, script, root], capture_output=True, check=True, text=True
    )
    assert len(result.stdout.splitlines()) == 7
    truth = json.loads((root / "truth.json").read_text())
    ledger = truth["views"]
    table = np.loadtxt(root / "raw/scene_TLT.txt")
    assert table.shape == (21, 3)
    assert table[:, 0].tolist() == list(range(-30, 31, 3))
    assert set(table[:, 1]) == set(range(1, 22))
    prior = 0.0
    for row in sorted(ledger, key=lambda v: v["acquisition"]):
        assert row["pre_e_A2"] == prior
        angle, acquisition, dose = table[row["section"]]
        assert (angle, acquisition, dose) == (
            row["tilt_deg"],
            row["acquisition"],
            row["dose_e_A2"],
        )
        prior += dose
    odd, even, full = (
        mrcfile.read(root / "raw" / f"scene{suffix}.mrc")
        for suffix in ("_ODD", "_EVN", "")
    )
    assert not np.array_equal(odd, even)
    assert np.array_equal(odd + even, full)
    movie = mrcfile.read(root / "movies/frame.mrc")
    for i, plane in enumerate(movie):
        assert np.array_equal(plane, np.roll(movie[3], (3 - i, i - 3), axis=(0, 1)))
    # A Y mirror preserves every scalar statistic, but misses an off-axis marker.
    x, y, _ = truth["beads_xyz_px"][0]
    x, y = int(x + 255.5 - 2), int(y + 255.5 - 1)
    assert movie[3, y, x] < movie[3, -1 - y, x] - 15
