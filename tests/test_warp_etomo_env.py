"""Portable CPU child boundaries using a local fixture and mocked invocations."""

import json
import os
import sys
from pathlib import Path

import pytest

from wedgetomo import warp_etomo as et
from wedgetomo import warp_etomo_env as env


def _operator(tmp_path):
    return {
        "WEDGE_ETOMO_IMOD": str(tmp_path / "imod"),
        "WEDGE_ETOMO_JAVA": str(tmp_path / "jdk"),
        "WEDGE_ETOMO_QT": str(tmp_path / "qt"),
        "WEDGE_ETOMO_LIB": str(tmp_path / "lib"),
    }


def _runtime(tmp_path, monkeypatch):
    # Synthetic prerequisites. No external Java or native IMOD installation.
    fields = _operator(tmp_path)
    runtime = env.discover(fields)
    python = tmp_path / "private-python/python"
    monkeypatch.setattr(env.sys, "executable", str(python))
    imod = Path(runtime.imod_dir)
    java = Path(runtime.java_home)
    files = (
        python,
        imod / "VERSION",
        imod / "bin/etomo.jar",
        *(imod / "bin" / s for s in env._BIN),
        *(imod / "autodoc" / f"{s}.adoc" for s in env._DOCS),
        *(imod / "pylib" / f"{s}.py" for s in env._PY),
        *(imod / "com" / s for s in env._COM),
        *(java / s for s in env._JAVA),
        *(Path(runtime.qt_lib) / s for s in env._QT),
        *(Path(runtime.native_lib) / s for s in env._NATIVE),
    )
    for file in files:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("5.1.12\n" if file.name == "VERSION" else "fixture\n")
        file.chmod(0o700)
    return runtime


def _job(tmp_path, monkeypatch, **limits):
    operator = _runtime(tmp_path, monkeypatch)
    worker = tmp_path / "worker"
    stage = worker / "proc/tiltstack/S4"
    stage.mkdir(parents=True)
    root = worker / "etomo"
    overlay = env.setup(root, worker, operator, "/parent/bin", **limits)
    return root, stage, overlay


def _plan():
    views = tuple(
        et.View(
            id=f"k{i}",
            source_section=i,
            acquisition=3 - i,
            angle_deg=a,
            dose_e_A2=1,
            prior_e_A2=2 - i,
            plane_sha256=str(i) * 64,
        )
        for i, a in enumerate([-40, 0, 48])
    )
    return et.plan(
        et.Inputs(xy=(512, 512), pitch_A=4, axis_deg=11, views=views),
        et.Options(method="patches"),
    )


def test_discovery_and_essential_dependencies(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="WEDGE_ETOMO"):
        env.discover({})
    with pytest.raises(ValueError, match="absolute"):
        env.discover({**_operator(tmp_path), "WEDGE_ETOMO_JAVA": "jdk"})
    runtime = _runtime(tmp_path, monkeypatch)
    pinned = dict(env.dependencies(runtime))
    jar = Path(runtime.imod_dir) / "bin/etomo.jar"
    assert str(jar) in pinned
    jar.write_text("updated\n")
    assert dict(env.dependencies(runtime))[str(jar)] != pinned[str(jar)]
    jar.unlink()
    with pytest.raises(ValueError, match="etomo.jar"):
        env.environment(tmp_path / "runtime", runtime)
    assert not (tmp_path / "runtime").exists()


def test_private_java_and_cpu_environment_only_in_children(tmp_path, monkeypatch):
    monkeypatch.setenv("WEDGE_TRACE_PATH", "worker")
    monkeypatch.setenv("CUDA_INJECTION64_PATH", "worker")
    root, stage, path = _job(tmp_path, monkeypatch)
    assert root == stage.parents[2] / "etomo"
    assert path == {"PATH": f"{root}/bin:/parent/bin"}
    settings = json.loads((root / "setup.json").read_text())
    child = settings["env"]
    assert child["CUDA_VISIBLE_DEVICES"] == ""
    assert "CUDA_INJECTION64_PATH" not in child and "WEDGE_TRACE_PATH" not in child
    assert os.environ["CUDA_INJECTION64_PATH"] == "worker"
    assert child["IMOD_USE_GPU"] == "-1" and child["IMOD_OMP_THREADS"] == "1"
    assert child["ETOMO_THREAD_LIM"] == "1"
    assert child["PATH"].split(":")[0] == f"{tmp_path}/imod/bin"
    for key in ("HOME", "TMPDIR", "IMOD_CALIB_DIR", "ETOMO_LOG_DIR", "XDG_CACHE_HOME"):
        assert Path(child[key]).is_relative_to(root) and Path(child[key]).is_dir()
    assert f"-Duser.home={child['HOME']}" in child["JAVA_TOOL_OPTIONS"]
    assert f"-Djava.io.tmpdir={child['TMPDIR']}" in child["JAVA_TOOL_OPTIONS"]
    for name in env._PROGRAMS:
        cmd = root / "bin" / name
        assert cmd.read_text().startswith(f"#!{sys.executable} -I")
        assert os.access(cmd, os.X_OK)


def test_bounded_capture_skips_large_images(tmp_path, monkeypatch):
    root, stage, _ = _job(tmp_path, monkeypatch, max_bytes=64, scratch_bytes=80)
    for name in ("S4.st", "S4_preali.mrc", "unrelated.log"):
        (stage / name).write_bytes(b"x" * 100)
    (stage / "S4.rawtlt").write_text("-2.00\n")
    out = root / "calls/01-batchruntomo/after"
    manifest = env._snapshot(stage, out, "S4", 64)
    assert set(manifest) == {"S4.rawtlt"} and list(out.iterdir()) == [out / "S4.rawtlt"]
    with pytest.raises(ValueError, match="budget"):
        env._snapshot(stage, root / "calls/02-submfg/after", "S4", 2)
    (root / "runtime/tmp/too-large").write_bytes(b"z" * 81)
    with pytest.raises(ValueError, match="budget"):
        env.check_space(root)


def _mock_children(monkeypatch, statuses):
    values = iter(statuses)

    class MockProcess:
        pid = 271

        def __init__(self, args, *, env):
            assert "CUDA_INJECTION64_PATH" not in env
            assert args[0].endswith("/batchruntomo") or args[0].endswith("/submfg")

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def wait(self):
            return next(values)

    monkeypatch.setattr(env.subprocess, "Popen", MockProcess)


def _invoke(root, stage, monkeypatch, p, n):
    monkeypatch.chdir(stage)
    step = p.steps_at(stage)[n]
    monkeypatch.setattr(env.sys, "argv", list(step.argv))
    return env._entry(str(root), step.argv[0])


def test_child_failure_retains_signed_status_and_rejects_partial(tmp_path, monkeypatch):
    root, stage, _ = _job(tmp_path, monkeypatch)
    p = _plan()
    (stage / p.control_name).write_text(p.directive)
    _mock_children(monkeypatch, [-15])
    with pytest.raises(ValueError, match="call sequence"):
        _invoke(root, stage, monkeypatch, p, 1)
    assert _invoke(root, stage, monkeypatch, p, 0) == 143
    folder = root / "calls/01-batchruntomo"
    assert json.loads((folder / "exit.json").read_text())["returncode"] == -15
    assert (folder / "directive.adoc").read_text() == p.directive
    with pytest.raises(ValueError, match="incomplete"):
        env.read_calls(root, (p,))


def test_native_zero_exit_does_not_override_failed_dataset(tmp_path, monkeypatch):
    root, stage, _ = _job(tmp_path, monkeypatch)
    p = _plan()
    (stage / p.control_name).write_text(p.directive)
    (stage / "batchruntomo.log").write_text(
        "Batchruntomo started on data set S4, fixture\nReached step 0\nABORT SET: An error occurred running xcorr_pt.com\n"
    )
    _mock_children(monkeypatch, [0, 0])
    assert _invoke(root, stage, monkeypatch, p, 0) == 0
    assert _invoke(root, stage, monkeypatch, p, 1) == 0
    with pytest.raises(ValueError, match="batchruntomo"):
        env.read_calls(root, (p,))


def test_only_planned_invocation(tmp_path):
    args = (
        "-DirectiveFile",
        "input.adoc",
        "-CurrentLocation",
        str(tmp_path),
        "-RootName",
        "S4",
        "-EndingStep",
        "5",
    )
    assert env._argv("batchruntomo", args, tmp_path, "S4") == Path("input.adoc")
    with pytest.raises(ValueError):
        env._argv("batchruntomo", (*args[:-1], "11"), tmp_path, "S4")
    with pytest.raises(ValueError):
        env._argv("submfg", ("tilt.com",), tmp_path, "S4")
