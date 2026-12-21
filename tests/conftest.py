import subprocess
import sys
from pathlib import Path

import pytest

from wedgetomo import projects, series


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "local project"
    projects.create(tmp_path / "home", root, "Synthetic test")
    return root


@pytest.fixture
def bundle(tmp_path):
    out = tmp_path / "input"
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts/phantom.py"),
            str(out),
        ],
        check=True,
    )
    return out


@pytest.fixture
def prepared(project, bundle):
    return series.import_bundle(project, bundle)["revision"]
