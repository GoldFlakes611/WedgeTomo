"""Project descriptions, worker failures and ordinary interruption cleanup."""

import json
import sys

import pytest

from wedgetomo import (
    cuda_events,
    job_workspace,
    native_profiles,
    profiles,
    relion_actor,
    relion_jobs,
)
from wedgetomo import relion_profiles as route


@pytest.mark.parametrize(
    ("key", "manager", "producer", "version"),
    [
        (
            route.MOTION,
            "relion_run_motioncorr",
            "relion_run_motioncorr",
            "5.1.1 e7823d2",
        ),
        (
            route.TOMO,
            "relion_tomo_reconstruct_tomogram",
            "relion_tomo_reconstruct_tomogram",
            "5.1.1 e7823d2",
        ),
        (
            route.SERIAL,
            "relion_python_tomo_import",
            "relion_python_tomo_import",
            "5.1.1 e7823d2",
        ),
        (route.CTF, "relion_run_ctffind", "ctffind", "4.1.14"),
        (route.CTF5, "relion_run_ctffind", "ctffind", "5.0.2"),
        (route.FID, "relion_align_tiltseries", "batchruntomo", "5.1.12"),
        (route.PATCH, "relion_align_tiltseries", "batchruntomo", "5.1.12"),
        (route.PYFID, "relion_python_tomo_align_tilt_series", "batchruntomo", "5.1.12"),
        (
            route.PYPATCH,
            "relion_python_tomo_align_tilt_series",
            "batchruntomo",
            "5.1.12",
        ),
        (route.AT2, "relion_align_tiltseries", "AreTomo2", "1.1.2"),
        (route.AT2_WBP, "relion_align_tiltseries", "AreTomo2", "1.1.2"),
    ],
)
def test_manager_and_worker_have_distinct_builds(key, manager, producer, version):
    profile = profiles.get(key)
    assert key in relion_jobs.Modules and profile.operation == "native-result"
    assert profile.build == "5.1.1 e7823d2"
    assert profile.binaries[0].name == manager
    assert profile.producer == producer and profile.producer_build == version
    assert bool(profile.wrappers) == (manager != producer)
    assert profile.products[:2] == native_profiles.products(key)
    builds = route.builds(key)
    assert builds[0].name == manager
    assert {b.name: b.version for b in builds}[producer] == version
    if key in route.AT2_ROUTES:
        assert profile.hardware == profiles.GPU
        assert profile.products[2:] == cuda_events.artifacts(key, 1)
        assert [b.name for b in builds[-2:]] == ["wedge-trace", "cupti"]
        assert profile.demand() == {
            "threads": 1,
            "memory_mib": 3072,
            "vram_mib": 3072,
            "gpus": 1,
        }
    else:
        assert profile.hardware == profiles.CPU and profile.demand()["gpus"] == 0
        assert len(profile.products) == 2


def test_weighting_is_visible_before_execution():
    notes = route.explanation(
        route.TOMO,
        {"ctf": True, "pre_weight": True, "do_proj": True, "thickness_proj": 4},
    )
    assert "Wiener" in notes and "Preweight" in notes and "5 Z planes" in notes
    assert "fixed at one below the first peak" in notes
    assert "No dose filtering" in notes
    assert "CTFFIND" in route.explanation(route.CTF, {})
    assert "MTF" in profiles.get(route.SERIAL).scope


def test_ctffind_profile_selects_one_specific_worker():
    a, b = (profiles.get(key).binaries[1] for key in route.CTF_ROUTES)
    assert a.name == b.name == "ctffind" and a.sha256 != b.sha256
    assert (a.variable, b.variable) == (
        "WEDGE_RELION_CTFFIND4",
        "WEDGE_RELION_CTFFIND5",
    )
    info = route.explanation(route.CTF5, {})
    assert "5.0.2" in info and "append one no" in info and "thickness" in info


def test_fourier_discloses_solver_only_when_it_is_used():
    fields = profiles.get(route.TOMO).declaration()["parameters"]["properties"]
    assert "--lambda" in fields["regularisation"]["description"]
    assert fields["regularisation"]["default"] is None

    def explain(**kwargs):
        return route.explanation(route.TOMO, kwargs)

    info = explain(fourier=True, ctf_intact_first_peak=True, do_proj=True)
    assert "Wiener" in info and "objective and gradient disagree" in info
    assert "2.95%" in info and "first CTF peak" in info
    assert "2.95%" not in explain(fourier=True, skip_fourier_wiener=True)
    assert "2.95%" not in explain()


@pytest.mark.parametrize(("exit_code", "expected"), [(0, 0), (9, 1)])
def test_manager_does_not_hide_child_failure(tmp_path, exit_code, expected):
    # These are two local test processes. There is no native processing or device.
    work = tmp_path / relion_jobs.PRIVATE
    work.mkdir()
    task = tmp_path / "task"
    task.mkdir()
    answer = task / "answer.txt"
    child = tmp_path / "save"
    child.write_text(
        "#!/bin/sh\nprintf '%s' \"$1\" > answer.txt\nexit " + str(exit_code) + "\n"
    )
    child.chmod(0o700)
    config = {
        "command": {
            "program": "write",
            "arguments": [
                "-I",
                "-c",
                "import subprocess; subprocess.run(['save','view 3'], check=False)",
            ],
        },
        "executables": {"save": str(child), "write": sys.executable},
        "children": {"save": {"PATH": "/usr/bin:/bin"}},
        "expected": ["save"],
        "image_links": [],
        "environment": {"PATH": str(work / "bin")},
    }
    (tmp_path / relion_jobs.RUN).write_text(json.dumps(config))
    assert relion_actor._manager(tmp_path, config) == expected
    assert answer.read_text() == "view 3"
    calls = json.loads((tmp_path / relion_jobs.TRACE).read_bytes())
    assert len(calls) == 1 and calls[0]["exit"] == exit_code
    assert calls[0]["arguments"] == ["view 3"] and calls[0]["pid"] > 0
    assert (tmp_path / relion_jobs.DONE).exists() == (exit_code == 0)


def test_missing_delegate_prevents_completion(tmp_path):
    (tmp_path / relion_jobs.PRIVATE).mkdir()
    (tmp_path / "task").mkdir()
    config = {
        "command": {"program": "write", "arguments": ["-I", "-c", "pass"]},
        "executables": {"write": sys.executable},
        "children": {},
        "expected": ["save"],
        "image_links": [],
        "environment": {},
    }
    with pytest.raises(ValueError, match="missing or unexpected"):
        relion_actor._manager(tmp_path, config)
    assert not (tmp_path / relion_jobs.DONE).exists()


def test_interrupted_ctffind_removes_owned_alias_and_retains_input(project, tmp_path):
    directory = tmp_path / "attempt"
    directory.mkdir()
    plan = {
        "work_owner": job_workspace.prepare(project, directory),
        "working_files": [relion_jobs.RUN, relion_jobs.DONE, relion_jobs.TRACE],
    }
    note = directory / "note"
    note.write_text("retain")
    original = tmp_path / "original.mrc"
    original.write_bytes(b"unchanged")
    images = directory / "task/ctf/images"
    images.mkdir(parents=True)
    (images / "v0001.mrc").symlink_to(original)
    (images / "v0001.ctf").write_bytes(b"partial")
    alias = directory / relion_jobs.PRIVATE / "bin/ctffind"
    alias.parent.mkdir(parents=True)
    alias.write_text("partial")
    job_workspace.retire(directory, plan)
    assert not (directory / "task").exists() and not alias.parent.parent.exists()
    assert note.read_text() == "retain" and original.read_bytes() == b"unchanged"
