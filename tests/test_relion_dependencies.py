"""Companion discovery on disposable installations without launching workers."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from wedgetomo import relion_dependencies as deps
from wedgetomo import relion_profiles as keys
from wedgetomo import storage


def populate(paths: list[Path]) -> None:
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
        if path.parent.name == "bin":
            path.chmod(0o700)


def test_only_selected_components(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("LIB", "GS", "BATCH", "PYTHON", "SRC", "AT_LIB", "NVIDIA"):
        monkeypatch.delenv("WEDGE_RELION_" + var, raising=False)
    assert deps.identities("imod.tilt") == []
    assert deps.identities("relion.unavailable") == []
    for key, count in (
        (keys.TOMO, 1),
        (keys.MOTION, 2),
        (keys.CTF, 2),
        (keys.CTF5, 2),
        (keys.SERIAL, 1),
        (keys.FID, 3),
        (keys.PATCH, 3),
        (keys.PYFID, 3),
        (keys.AT2, 3),
        (keys.AT2_WBP, 3),
        (keys.PYPATCH, 3),
    ):
        records = deps.identities(key)
        assert len({r.name for r in records}) == count
        assert all(r.state == "missing" and r.sha256 is None for r in records)
    monkeypatch.setenv("WEDGE_RELION_LIB", "relative")
    assert deps.identities(keys.TOMO)[0].state == "unusable"


def test_libraries_read_once_and_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "lib"
    monkeypatch.setenv("WEDGE_RELION_LIB", str(root))
    paths = list(deps._libraries())
    populate(paths)
    original = hashlib.sha256(b"fixture").hexdigest().encode()
    expected = hashlib.sha256(original * len(paths)).hexdigest()
    monkeypatch.setattr(deps, "_CPP_ID", expected)
    reads: list[Path] = []
    digest = storage.digest

    def count(path: Path) -> str:
        reads.append(path)
        return digest(path)

    monkeypatch.setattr(storage, "digest", count)
    (first,) = deps.identities(keys.TOMO)
    assert first.state == "verified" and first.sha256 == expected
    assert deps.identities(keys.TOMO) == [first]
    assert reads == paths

    # Replacing a library can preserve its size and previous modification time.
    fft = root / "libfftw3.so.3"
    replacement = root / "new.so"
    replacement.write_bytes(b"updated")
    old = fft.stat()
    os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
    replacement.replace(fft)
    (changed,) = deps.identities(keys.TOMO)
    assert changed.state == "different-build" and changed.sha256 != expected
    assert reads == [*paths, fft]
    fft.unlink()
    assert deps.identities(keys.TOMO)[0].state == "missing"
    fft.mkdir()
    assert deps.identities(keys.TOMO)[0].state == "unusable"


def test_pdf_runtime_needs_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WEDGE_RELION_GS", str(tmp_path / "bin/gs"))
    paths = list(deps._ghostscript())
    populate(paths)
    marker = deps.identities(keys.MOTION)[1]
    assert "Ghostscript-10.06.0" in marker.name and marker.state == "different-build"
    (tmp_path / "share/ghostscript/10.06.0/Resource/Init/gs_init.ps").unlink()
    assert deps.identities(keys.CTF)[1].state == "missing"
    assert len(deps.identities(keys.TOMO)) == 1


def test_selected_python_code_and_wheel_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "src"
    env = tmp_path / "py"
    monkeypatch.setenv("WEDGE_RELION_SRC", str(source))
    monkeypatch.setenv("WEDGE_RELION_PYTHON", str(env / "bin/python"))
    monkeypatch.delenv("WEDGE_RELION_BATCH", raising=False)
    for key in (keys.SERIAL, keys.PYFID, keys.PYPATCH):
        populate(list(deps._python(key)))
    (serial,) = deps.identities(keys.SERIAL)
    align = deps.identities(keys.PYPATCH)[0]
    assert serial.state == align.state == "different-build"
    (source / "tomography_python_programs/import_tilt_series/serialem.py").unlink()
    assert deps.identities(keys.SERIAL)[0].state == "missing"
    assert deps.identities(keys.PYPATCH)[0] == align

    site = env / "lib/python3.12/site-packages"
    (site / "yet_another_imod_wrapper/batchruntomo_config/fiducials.adoc").unlink()
    assert deps.identities(keys.PYFID)[0].state == "missing"
    assert deps.identities(keys.PYPATCH)[0] == align
    wheel = site / "yet_another_imod_wrapper-0.1.2.dist-info"
    updated = wheel.with_name("yet_another_imod_wrapper-0.1.3.dist-info")
    wheel.rename(updated)
    (updated / "METADATA").write_text("Version: 0.1.3\n")
    new = deps.identities(keys.PYPATCH)[0]
    assert new.state == "different-build" and new.sha256 != align.sha256
    (site / "yet_another_imod_wrapper/utils/xf.py").unlink()
    assert deps.identities(keys.PYPATCH)[0].state == "missing"


def test_batch_root_and_discovery_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imod = tmp_path / "relion-imod"
    tools = imod / "bin"
    unused = str(tmp_path / "warp-imod")
    monkeypatch.setenv("WEDGE_ETOMO_IMOD", unused)
    monkeypatch.setenv("WEDGE_RELION_BATCH", str(tools / "batchruntomo"))
    monkeypatch.delenv("WEDGE_RELION_LIB", raising=False)
    monkeypatch.delenv("WEDGE_RELION_GS", raising=False)
    monkeypatch.delenv("WEDGE_RELION_SRC", raising=False)
    for var in ("JAVA", "LIB", "QT"):
        monkeypatch.setenv("WEDGE_ETOMO_" + var, str(tmp_path / var))
    monkeypatch.setattr(
        deps, "sys", SimpleNamespace(executable=str(tmp_path / "app/bin/python"))
    )
    paths = list(deps._headless())
    assert all(p.is_relative_to(tmp_path) for p in paths)
    assert tools / "tiltalign" in paths and tools / "beadtrack" in paths
    assert tools / "batchruntomo" in paths and imod / "bin/etomo.jar" in paths
    populate(paths)
    (imod / "VERSION").write_text("5.1.12\n")
    etomo = deps.identities(keys.PATCH)[-1]
    assert etomo.state == "different-build"
    assert os.environ["WEDGE_ETOMO_IMOD"] == unused
    assert deps.identities(keys.PYFID)[-1] == etomo
    assert deps.identities(keys.PYFID)[1].state == "missing"
    (tools / "imod").symlink_to("3dmod")
    populate([tools / "3dmod", *(imod / "qtlib" / name for name in deps._QT_LIBS)])
    assert deps.identities(keys.PYFID)[1].state == "different-build"
    (tools / "3dmod").chmod(0o600)
    assert deps.identities(keys.PYPATCH)[1].state == "unusable"
    assert deps.identities(keys.FID)[-1] == etomo
    (tools / "tiltalign").unlink()
    assert deps.identities(keys.PYFID)[-1].state == "missing"
    assert deps.identities(keys.PATCH)[-1].state == "missing"
