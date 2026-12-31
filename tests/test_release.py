"""The transfer archive is assembled from named regular files and a sealed example."""

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tarfile
import tomllib
from copy import deepcopy
from pathlib import Path

import pytest

from wedgetomo import __version__

ROOT = Path(__file__).resolve().parents[1]


def script(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package = script("package_release")
transfer = script("verify_transfer")


def sha(body):
    return hashlib.sha256(body).hexdigest()


@pytest.mark.parametrize("preview", [True, False])
def test_mixed_entry_requires_the_original_patch_job(tmp_path, preview):
    mixed = script("stage5/mixed_entry")
    job = ROOT / "tests" / "fixtures" / "stage4-local.wtmd"
    dest = tmp_path / "native"
    with pytest.raises(ValueError, match="asym series"):
        mixed.prepare(job, sha(job.read_bytes()), tmp_path, dest, preview=preview)
    assert not list(tmp_path.iterdir())


def test_source_list():
    names = (ROOT / package.LIST).read_text().splitlines()
    assert names == sorted(set(names))
    assert "evidence/M0/fixture.sha256" in names  # scripts/probe.py reads the P1 pins.
    assert package.ROOT_FILES | {package.EXAMPLE} <= set(names)
    dictionaries = (ROOT / "src/wedgetomo/catalogs").glob("*.json")
    assert {p.relative_to(ROOT).as_posix() for p in dictionaries} <= set(names)
    assert {
        "scripts/stage6/coordination.py",
        "scripts/stage6/imod_example.py",
        "scripts/stage6/relion_example.py",
        "src/wedgetomo/catalogs/coverage.json",
        "src/wedgetomo/catalogs/quality.json",
    } <= set(names)
    assert package.EXAMPLE != "evidence/M5/example.sha256"
    assert all(package.permitted(n) for n in names)
    for base in (
        "src/wedgetomo",
        "scripts",
        "scripts/stage3",
        "scripts/stage4",
        "scripts/stage5",
        "scripts/stage7",
        "tests",
    ):
        paths = (ROOT / base).glob("*.py")
        assert {str(p.relative_to(ROOT)) for p in paths} <= set(names)
    for forbidden in [
        "MANIFEST.sha256",
        "evidence/M6/review.md",
        "evidence/M6/ubuntu.log",
        "evidence/M5/private.md",
        "evidence/real-data/10491/inputs.sha256",
        "evidence/stage-2/A1/TS_1.json",
        "evidence/stage-2/A7/review.md",
        "evidence/stage-2/A7/ubuntu.log",
        "docs/private.md",
        "scripts/secret.py",
        "scripts/build_other.sh",
        "scripts/stage3/install-other.sh",
        "scripts/stage3/lab.qcow2",
        "scripts/stage3/account.json",
        "evidence/stage-3/S7/review.md",
        "processed/stage-2/Project/project.sqlite3",
        "real_data/10491_TIFF/gain/gain_ref.mrc",
        "tests/.env.py",
        "evidence/M6/audit.py",
        "example/project.sqlite3",
        ".venv/bin/python",
        "src/wedgetomo/.env",
        "scripts/../secret.py",
        "reverse_engineer/external_source/source.cpp",
        "credentials.json",
        "dist/wedgetomo.tar.gz",
    ]:
        assert not package.permitted(forbidden)


def test_archive_identity_and_calibration_inventory():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["version"] == __version__
    guide = (ROOT / "STAGE_7_UBUNTU_QUICKSTART.md").read_text()
    assert f"sha256sum -c wedgetomo-{__version__}.tar.gz.sha256" in guide
    assert f"sha256sum --check --quiet {package.EXAMPLE}" in guide
    # Both releases use the same phantom and a distinct set of project IDs.
    inventories = []
    for pin in (package.EXAMPLE, "evidence/M5/example.sha256"):
        lines = (ROOT / pin).read_text().splitlines()
        items = {}
        for line in lines:
            digest, name = line.split("  ")
            assert re.fullmatch("[a-f0-9]{64}", digest) and name not in items
            items[name] = digest
        assert len(items) == 59
        inventories.append(items)
    current, previous = inventories
    for name in ("example/input/bundle.json", "example/input/raw.mrc"):
        assert current[name] == previous[name]
    assert current["example/summary.json"] != previous["example/summary.json"]


@pytest.fixture
def tiny_tree(tmp_path, monkeypatch):
    """Isolate packager mechanics from the scientific integration tests."""
    root = tmp_path / "mock-release"
    root.mkdir()
    names = package.ROOT_FILES | {package.EXAMPLE, "scripts/package_release.py"}
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    (root / package.LIST).write_text("".join(n + "\n" for n in sorted(names)))
    ids = {
        "prepared": "0" * 32,
        "alignment": "1" * 32,
        "imod": "2" * 32,
        "relion": "3" * 32,
        "max_pair_A": 0.0,
    }
    summary = json.dumps(ids).encode()
    listed = []
    for name in sorted(package.expected_example(summary)):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        body = summary if name == "example/summary.json" else name.encode()
        path.write_bytes(body)
        listed.append(f"{sha(body)}  {name}\n")
    assert len(listed) == 59
    (root / package.EXAMPLE).write_text("".join(listed))
    monkeypatch.setattr(package, "ROOT", root)
    return root


def test_corrupted_or_extra_example_files(tiny_tree):
    example = tiny_tree / "example"
    pinned = tiny_tree / package.EXAMPLE
    records = pinned.read_text().splitlines(keepends=True)
    assert len(package.collect(example)) == 59 + len(package.ROOT_FILES) + 3
    for changed in [
        records[:-1],
        records + [records[-1]],
        [*records[1:], f"{'0' * 64}  example/backup/runs/private.log\n"],
    ]:
        pinned.write_text("".join(changed))
        with pytest.raises(ValueError, match="missing pinned|invalid example"):
            package.collect(example)
    pinned.write_text("".join(records))
    path = example / "backup" / "project.sqlite3"
    path.write_bytes(path.read_bytes() + b"!")
    with pytest.raises(ValueError, match="digest mismatch"):
        package.collect(example)


def test_no_links_or_duplicate_entries(tiny_tree, tmp_path):
    example = tiny_tree / "example"
    source = tiny_tree / "README.md"
    target = tmp_path / "other"
    source.rename(target)
    source.symlink_to(target)
    with pytest.raises(ValueError, match="unsafe"):
        package.collect(example)
    source.unlink()
    os.link(target, source)
    with pytest.raises(ValueError, match="unsafe"):
        package.collect(example)
    source.unlink()
    target.rename(source)
    folder = example / "input"
    folder.rename(target)
    folder.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe"):
        package.collect(example)
    folder.unlink()
    target.rename(folder)
    with (tiny_tree / package.LIST).open("a") as stream:
        stream.write("README.md\n")
    with pytest.raises(ValueError, match="duplicate"):
        package.collect(example)


def test_reproducible_archive(tiny_tree, tmp_path):
    (tiny_tree / "unlisted.txt").write_text("never transfer")
    (tiny_tree / "example" / "other.txt").write_text("never transfer")
    files = package.collect(tiny_tree / "example")
    script_path = tiny_tree / "scripts" / "package_release.py"
    archives = []
    for dest in [tmp_path / "a", tmp_path / "b"]:
        args = [sys.executable, script_path, "--output", dest]
        subprocess.run(args, check=True)
        (archive,) = dest.glob("*.tar.gz")
        assert (dest / (archive.name + ".sha256")).read_text().strip() == (
            f"{sha(archive.read_bytes())}  {archive.name}"
        )
        archives.append(archive.read_bytes())
        assert subprocess.run(args, capture_output=True).returncode != 0
        assert archive.read_bytes() == archives[-1]
    assert archives[0] == archives[1]
    with tarfile.open(archive) as tar:
        assert len(tar.getmembers()) == len(files)
        for item in tar:
            assert item.isfile() and item.mode == 0o600 and item.mtime == 0
            stem, name = item.name.split("/", 1)
            assert stem + ".tar.gz" == archive.name
            assert tar.extractfile(item).read() == files[name]
        manifest = files.pop("MANIFEST.sha256").decode().splitlines()
        assert manifest == [f"{sha(b)}  {n}" for n, b in sorted(files.items())]


def test_reports_detect_changed_evidence(tmp_path):
    source = tmp_path.resolve()
    (source / "input").mkdir()
    files = {}
    for name in ("raw.mrc", "bundle.json"):
        (source / "input" / name).write_text(name)
        files["objects/prepared/" + name] = sha(name.encode())
    ids = {key: key for key in ("prepared", "alignment", "imod", "relion")}
    ids["max_pair_A"] = 0.0
    lineage = {
        key: {"revision": key, "software": {key: {"version": "1.0"}}}
        for key in ("alignment", "imod", "relion")
    }
    inventory = {key: {"version": "1.0"} for key in lineage}
    doctor = source / "doctor.json"
    doctor.write_text(json.dumps({"versions_match": True, "programs": inventory}))
    result = {
        "lineage": lineage,
        "source": "prepared",
        "alignment": "alignment",
        "pair": {"max_distance_A": 0.0},
        "limits_axes_A": [10, 10, 15],
        "imod": {
            "min_contrast": 8.2,
            "signal": {"max_abs_error": 1e-6, "limit": 0.004},
        },
        "relion": {"min_contrast": 5.8, "signal": {"max_abs_error": 1e-7}},
    }
    path = source / "comparison.json"
    path.write_text(json.dumps(result, sort_keys=True))
    transfer.verify_reports(source, ids, files, result)
    with pytest.raises(ValueError, match="summary"):
        transfer.verify_reports(source, {**ids, "max_pair_A": 1.0}, files, result)
    for fields, value in [
        (["imod", "signal", "limit"], 5.0),
        (["relion", "signal", "max_abs_error"], 1e-4),
        (["imod", "min_contrast"], 8.1),
        (["imod", "signal"], None),
        (["relion"], {}),
        (["limits_axes_A"], [10, 10, 20]),
        (["extra"], "unknown"),
    ]:
        report = deepcopy(result)
        dst = report
        for part in fields[:-1]:
            dst = dst[part]
        dst[fields[-1]] = value
        path.write_text(json.dumps(report))
        with pytest.raises(ValueError, match="comparison"):
            transfer.verify_reports(source, ids, files, result)
    path.write_text(json.dumps(result))
    doctor.write_text(doctor.read_text().replace("1.0", "1.1", 1))
    with pytest.raises(ValueError, match="diagnostic"):
        transfer.verify_reports(source, ids, files, result)
    (source / "input" / "raw.mrc").write_text("displaced")
    with pytest.raises(ValueError, match="input copy"):
        transfer.verify_reports(source, ids, files, result)


def test_transfer_rejects_incomplete_summary_before_restore(tmp_path):
    demo = tmp_path / "smoke"
    demo.mkdir()
    (demo / "summary.json").write_text('{"prepared":"first","probe":"second"}')
    dest = tmp_path / "inspection"
    result = subprocess.run(
        [sys.executable, ROOT / "scripts/verify_transfer.py", demo, dest],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert not result.stdout and "Traceback" not in result.stderr
    assert "complete two-engine demo" in result.stderr
    assert not dest.exists()


def test_offline_service_demo_reaches_retry(tmp_path):
    out = tmp_path / "services"
    result = subprocess.run(
        [sys.executable, ROOT / "scripts/stage4/service_demo.py", out],
        env={**os.environ, "WEDGE_HOME": str(tmp_path / "personal")},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    partial = json.loads((out / "partial.json").read_text())
    complete = json.loads((out / "complete.json").read_text())
    assert partial["publication"] != complete["publication"]
    assert complete["tasks"][0] == partial["tasks"][0]


def test_shipped_document_links():
    names = set((ROOT / package.LIST).read_text().splitlines())
    for name in sorted(names):
        if not name.endswith(".md"):
            continue
        doc = ROOT / name
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if link.startswith(("https://", "http://", "#")):
                continue
            target = (doc.parent / link.split("#")[0]).resolve(strict=True)
            assert target.relative_to(ROOT).as_posix() in names, (name, link)


@pytest.mark.parametrize("operation", ["create", "verify"])
def test_mixed_transfer_refuses_input_damage(tmp_path, operation):
    source = tmp_path / "source"
    source.mkdir()
    original = source / "original"
    original.write_text("keep this")
    alias = tmp_path / "source-link"
    alias.symlink_to(source, target_is_directory=True)
    dests = (source, original, alias, alias / "inside")
    for dest in dests:
        command = [sys.executable, ROOT / "scripts/transfer_demo.py", operation]
        if operation == "create":
            command += [dest, "--example", source]
        else:
            command += [source, dest]
        run = subprocess.run(command, text=True, capture_output=True)
        assert run.returncode != 0 and "choose a" in run.stderr
    assert list(source.iterdir()) == [original]
    assert original.read_text() == "keep this"


@pytest.mark.parametrize("operation", ["create", "verify"])
def test_mixed_transfer_reports_bad_database(tmp_path, operation):
    source = tmp_path / "source"
    backup = source / "backup"
    backup.mkdir(parents=True)
    db = backup / "project.sqlite3"
    db.write_bytes(b"not a project database")
    dest = tmp_path / "destination"
    cmd = [sys.executable, ROOT / "scripts/transfer_demo.py", operation]
    if operation == "create":
        cmd += [dest, "--example", source]
    else:
        cmd += [backup, dest]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 2 and not result.stdout
    assert "database" in result.stderr and "Traceback" not in result.stderr
    assert not dest.exists() and db.read_bytes() == b"not a project database"
