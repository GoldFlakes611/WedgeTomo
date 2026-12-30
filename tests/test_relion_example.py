"""Offline RELION example generation and intake. No reconstruction jobs."""

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wedgetomo import entry, intake, relion_star, storage

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/stage6/relion_example.py"


def run(folder: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(folder)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


@pytest.fixture
def example(tmp_path: Path) -> Path:
    folder = tmp_path / "example"
    result = run(folder)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(folder / "source.json")
    return folder


def hashes(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): storage.digest(p)
        for p in folder.rglob("*")
        if p.is_file()
    }


def test_repeatable_new_directory_only(example: Path) -> None:
    first = hashes(example)
    assert len(first) == 68
    assert (
        first["global.star"]
        == "cd9fdf00b9357e378a6c20965b1d136a883adb2eb8fc6e7d08973548b676f98b"
    )
    assert (
        first["views.star"]
        == "f3aca3155e97bba2e9e89e803500f241652fb3a973e96a448973c9793c5249d1"
    )
    again = example.with_name("second")
    result = run(again)
    assert result.returncode == 0, result.stderr
    assert hashes(again) == first
    (example / "source.json").write_bytes(b"retain this file")
    failed = run(example)
    assert failed.returncode != 0 and str(example) in failed.stderr
    assert (example / "source.json").read_bytes() == b"retain this file"
    assert hashes(example) == {
        **first,
        "source.json": storage.digest(example / "source.json"),
    }


def test_parameters_and_ordered_intake(example: Path) -> None:
    common = dict(x0=0.5, y0=0.5, z0=0.5, no_weight=True)
    assert json.loads((example / "scalar.json").read_bytes()) == {
        **common,
        "keep_mean": True,
    }
    assert json.loads((example / "ctf.json").read_bytes()) == {
        **common,
        "ctf": True,
        "SNR": 6,
    }
    path = example / "source.json"
    doc = entry.Request.model_validate_json(path.read_bytes())
    assert doc.format == "wedge.intake/2" and doc.series == "WT_seriesA"
    assert doc.native and doc.native.profile == "relion-projections-5.1.1-e7823d2"
    src = doc.source
    assert isinstance(src, entry.Views)
    assert src.xy == (160, 160) and src.pitch_A == 4 and src.axis_deg == 13
    assert not src.gain_applied and src.state == "motion-corrected-unweighted-no-ctf"
    assert (
        src.optics.defocus_hand == "positive" and src.optics.specimen_hand == "unknown"
    )
    assert len(doc.native.files) == 44
    assert [a.path for a in doc.native.files[:2]] == ["global.star", "views.star"]
    order = [*range(19, 0, -2), *range(0, 21, 2)]
    ids = tuple(f"WT_seriesA_{i:02}" for i in order)
    assert doc.native.views == ids == src.ids
    rows = relion_star.read(example / "views.star")["WT_seriesA"]
    for section, (i, view, image, row) in enumerate(
        zip(order, src.views, src.images, rows, strict=True)
    ):
        assert view.section == section and view.acquisition == i + 1
        assert view.tilt_deg == float(row["TomoYTilt"]) == 6 * (section - 10)
        assert view.prior_e_A2 == float(row["MicrographPreExposure"]) == 2 * i
        assert view.exposure_e_A2 == 2 and view.exclusion is None
        assert row["MicrographName"] == image.file.path == f"full/{view.id}.mrc"
        assert image.view == view.id
        assert row["MicrographNameEven"] == f"even/{view.id}.mrc"
        assert row["MicrographNameOdd"] == f"odd/{view.id}.mrc"
    report = intake.inspect(path)
    assert report.status == "verified", report.issues
    assert report.selected == ids and report.estimated == ("ctf",)


def test_parity_images(example: Path) -> None:
    rng = np.random.default_rng(601205)
    for i in range(21):
        # All markers are far from (0,0). Its noiseless value rounds to exactly 64.
        samples = (64 + rng.normal(0, 0.5, (8, 160, 160))[:, 0, 0]).astype(np.float32)
        images = []
        for name, subset in (
            ("full", samples),
            ("even", samples[::2]),
            ("odd", samples[1::2]),
        ):
            # Read the little-endian header independently of the MRC writer.
            raw = (example / name / f"WT_seriesA_{i:02}.mrc").read_bytes()
            assert struct.unpack_from("<4i", raw) == (160, 160, 1, 2)
            assert struct.unpack_from("<3i", raw, 28) == (160, 160, 1)
            assert struct.unpack_from("<3f", raw, 40) == (640, 640, 4)
            assert struct.unpack_from("<3i", raw, 64) == (1, 2, 3)
            assert struct.unpack_from("<i", raw, 92) == (0,)
            plane = np.frombuffer(raw, dtype="<f4", offset=1024).reshape(160, 160)
            assert plane[0, 0] == np.float32(subset.sum(dtype=np.float64))
            images.append(plane)
        full, even, odd = images
        # Three separately rounded float32 sums incur at most half a ULP each.
        difference = full.astype(np.float64) - even - odd
        bound = (np.spacing(full) + np.spacing(even) + np.spacing(odd)) / 2
        assert np.all(np.abs(difference) <= bound)
