"""Portable tests for the optional, isolated Ubuntu development lab."""

import hashlib
import importlib.util
import lzma
import subprocess
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1] / "scripts" / "stage3"


def load(name):
    spec = importlib.util.spec_from_file_location(name, LAB / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guest = load("guest")
provision = load("provision")


def test_deny_unmarked_or_shared_lab(tmp_path):
    folder = tmp_path / "unknown"
    folder.mkdir(mode=0o700)
    for mode in (0o700, 0o755):
        folder.chmod(mode)
        result = subprocess.run(
            [sys.executable, "-I", str(LAB / "guest.py"), str(folder), "boot"],
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert not list(folder.iterdir())
    subprocess.run(["bash", "-n", str(LAB / "lab.sh")], check=True)


def test_guard_image_integrity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        guest, "FILES", {"test.img": hashlib.sha256(b"verified").hexdigest()}
    )
    target = tmp_path / "test.img"
    for value in (b"wrong", b"verified"):
        target.write_bytes(value)
        if value == b"wrong":
            with pytest.raises(ValueError):
                guest.verify_media()
        else:
            guest.verify_media()
    target.rename("other")
    target.symlink_to("other")
    with pytest.raises(ValueError):
        guest.verify_media()


@pytest.mark.parametrize(
    "path",
    [
        "relative",
        "/root/name;id",
        "/root/../tmp/x",
        "/root/path\n",
        "/root/$HOME",
        "/root/x y",
        "/root/$(echo who)",
    ],
)
def test_control_paths_are_data(path):
    with pytest.raises(ValueError):
        guest.quote_path(path)
    assert guest.quote_path("/srv/inputs-12.3.tar") == "/srv/inputs-12.3.tar"


@pytest.mark.parametrize(
    "line",
    [
        "",
        "'file:/srv/wt-mirror/../local'",
        "'file:/srv/wt-mirror/pool/main/%2e%2e/foo.deb'",
        "'file:/srv/wt-mirror/pool/main/a;id.deb'",
        "'https://www.example.com/package.deb'",
        "'file:/srv/wt-mirror/pool/main//file.deb'",
    ],
)
def test_mirror_rejects_ambiguous_paths(line):
    with pytest.raises(ValueError):
        provision.parse_requests(line)


def test_mirror_rejects_missing_and_conflicting_hashes(tmp_path):
    path = "pool/universe/s/slurm-wlm/slurmd_23.11.4-1.2ubuntu5_amd64.deb"
    parsed = provision.parse_requests(
        f"'file:/srv/wt-mirror/{path}' slurmd.deb 0 MD5Sum:other"
    )
    assert parsed == {path}
    index = tmp_path / "Packages.xz"
    body = f"Filename: {path}\nSHA256: {'1' * 64}\n\n"
    index.write_bytes(lzma.compress(body.encode()))
    assert provision.package_hashes(parsed, [index]) == {path: "1" * 64}
    with pytest.raises(ValueError):
        provision.package_hashes({"missing.deb"}, [index])
    index.write_bytes(
        lzma.compress((body + f"Filename: {path}\nSHA256: {'2' * 64}\n").encode())
    )
    with pytest.raises(ValueError):
        provision.package_hashes(parsed, [index])


def test_no_console_or_image_for_standalone_import():
    for name in ("guest", "check_lab", "provision"):
        assert load(name)
