"""Pack only reviewed source paths and the hash-pinned synthetic P1 backup."""

import argparse
import gzip
import hashlib
import io
import json
import re
import tarfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = "release-files.txt"
EXAMPLE = "docs/stages/stage-4/example.sha256"
ROOT_FILES = {
    LIST,
    "pyproject.toml",
    "requirements-tested.txt",
    "README.md",
    "STAGE_2_UBUNTU_QUICKSTART.md",
    "STAGE_3_UBUNTU_QUICKSTART.md",
    "STAGE_4_UBUNTU_QUICKSTART.md",
    "STAGE_5_UBUNTU_QUICKSTART.md",
    "STAGE_6_UBUNTU_QUICKSTART.md",
    "STAGE_7_UBUNTU_QUICKSTART.md",
    "docs/stages/stage-6/aretomo.md",
    "docs/stages/stage-6/backends.md",
    "docs/stages/stage-6/imod.md",
    "docs/stages/stage-6/matrix.md",
    "docs/stages/stage-6/qualification.md",
    "docs/stages/stage-6/relion.md",
    "docs/stages/stage-6/warp.md",
    "docs/stages/stage-7/averaging.md",
    "docs/stages/stage-7/backend-inventory.md",
    "docs/stages/stage-7/m-refinement.md",
    "docs/stages/stage-7/matrix.md",
    "docs/stages/stage-7/particles.md",
    "docs/stages/stage-7/qualification.md",
    "docs/stages/stage-7/reconstruction.md",
    "docs/stages/stage-7/replay.md",
    "docs/stages/stage-7/tutorials.md",
    "scripts/stage6/coordination.py",
    "scripts/stage6/imod_example.py",
    "scripts/stage6/relion_example.py",
    "scripts/stage7/m_refinement.py",
    "scripts/stage7/m_runtime.py",
    "scripts/stage7/recipe_steps.py",
    "scripts/stage7/relion.json",
    "scripts/stage7/tutorial.py",
    "scripts/stage7/tutorial_choices.py",
    "scripts/stage7/warp.json",
    "src/wedgetomo/catalogs/aretomo.json",
    "src/wedgetomo/catalogs/coverage.json",
    "src/wedgetomo/catalogs/imod.json",
    "src/wedgetomo/catalogs/quality.json",
    "src/wedgetomo/catalogs/relion.json",
    "src/wedgetomo/catalogs/sta.json",
    "src/wedgetomo/catalogs/warp.json",
    "docs/stages/stage-5/matrix.md",
    "docs/stages/stage-5/fields.md",
    "docs/stages/stage-5/models.md",
    "docs/stages/stage-5/detectors.md",
    "docs/stages/stage-5/entries.md",
    "tests/sensor_fixtures.py",
    "docs/stages/stage-5/migration.md",
    "docs/stages/stage-5/mixed-entry.md",
    "docs/stages/stage-5/qualification.md",
    "docs/stages/stage-5/transfer.md",
    "docs/stages/SCIENTIFIC_REVIEW_BOUNDARIES.md",
    "docs/stages/stage-4/qualification.md",
    "tests/scientific.txt",
    "evidence/M5/example.sha256",
    "docs/adapters.md",
    "docs/catalog.md",
    "docs/imports.md",
    "docs/input.md",
    "docs/jobs.md",
    "docs/measured.md",
    "docs/projects.md",
    "docs/science.md",
    "docs/ubuntu-cpu.md",
    "scripts/build_ubuntu_cpu.sh",
    "scripts/stage5/check_scale.py",
    "scripts/stage5/entry_demo.py",
    "scripts/stage5/inventory.py",
    "scripts/stage5/mixed_entry.py",
    "scripts/stage5/read_model.py",
    "scripts/stage5/transfer_demo.py",
    "tests/fixtures/stage5-refined.wtmd",
    "tests/fixtures/stage4-local.wtmd",
    "scripts/stage4/branch_scale.py",
    "scripts/stage4/mixed_checks.py",
    "scripts/stage4/mixed_demo.py",
    "scripts/stage4/native_repeat.py",
    "scripts/stage4/build_profiler.sh",
    "scripts/stage4/cuda_trace.cpp",
    "scripts/stage4/geometry_checks.py",
    "scripts/stage4/geometry_demo.py",
    "scripts/stage4/measured_window.py",
    "scripts/stage4/synthetic_tilts.py",
    "docs/stages/stage-4/geometry.md",
    "docs/stages/stage-4/mixed.md",
    "docs/stages/stage-4/gpu.md",
    "docs/stages/stage-4/warp.md",
    "scripts/stage4/scene.py",
    "scripts/stage4/intake_demo.py",
    "docs/stages/stage-4/intake.md",
    "tests/entry_fixtures.py",
    "scripts/stage4/service_demo.py",
    "scripts/stage4/warp_demo.py",
    "docs/stages/stage-4/services.md",
    "docs/stages/stage-4/matrix.md",
    "docs/stages/stage-4/baseline.md",
    "docs/stages/stage-4/verification.md",
    "scripts/stage4/read_wtmd.py",
    "tests/model_fixtures.py",
    "tests/science_fixtures.py",
    "docs/stages/stage-4/metadata.md",
    "scripts/stage3/probe_batch.py",
    "scripts/stage3/researchers.py",
    "scripts/stage3/p1.py",
    "scripts/stage3/audit_p1.py",
    "scripts/stage3/audit_probes.py",
    "scripts/stage3/guest.py",
    "scripts/stage3/guest-wheels.sha256",
    "scripts/stage3/install.sh",
    "scripts/stage3/lab.sh",
    "scripts/stage3/provision.py",
    "scripts/stage3/check_lab.py",
    "docs/stages/stage-3/slurm-lab.md",
    "docs/stages/stage-3/execution-contracts.md",
    "docs/stages/stage-3/local-master.md",
    "docs/stages/stage-3/operator.md",
    "evidence/M0/bounds.md",
    "evidence/M0/fixture.sha256",
    "evidence/M4/protocol.md",
    "evidence/M4/consistency.md",
    "evidence/M4/weighted-plan.md",
    "evidence/M5/landmarks.png",
    "evidence/M5/lineage.md",
    "evidence/M5/signal-plan.md",
    "evidence/stage-2/A7/qualification.md",
}


def permitted(name: str) -> bool:
    """Constrain the paths that the explicit release list can authorize."""
    return name in ROOT_FILES | {EXAMPLE} or bool(
        re.fullmatch(
            r"scripts/(?:demo|miniature|package_release|phantom|prepare_ts1|probe|transfer_demo|verify_transfer)\.py"
            r"|tests/(?:conftest|test_[a-z0-9_]+)\.py"
            r"|src/wedgetomo/(?:[a-z_][a-z0-9_]*\.py|py\.typed)",
            name,
        )
    )


def expected_example(summary: bytes) -> set[str]:
    """Constrain the hash list to the exact synthetic job roles and four revisions."""
    ids = json.loads(summary)
    roles = {
        "prepared": ["bundle.json", "raw.mrc"],
        "alignment": (
            "selected.mrc aligned.mrc tracks.fid angles.tlt points.txt canonical.xf "
            "fit.3dmod fit.in fit.resid fit.tlt fit.xf fit.xtilt fit.xyz"
        ).split(),
        "imod": ["volume.mrc", "angles.tlt", "tilt.in"],
        "relion": ["volume.mrc", "views.star", "global.star"]
        + [f"e{i:02}.mrc" for i in range(31)],
    }
    if (
        set(ids) != {*roles, "max_pair_A"}
        or any(not re.fullmatch(r"[a-f0-9]{32}", ids[k]) for k in roles)
        or len({ids[k] for k in roles}) != len(roles)
    ):
        raise ValueError("unexpected P1 revision IDs")
    return {
        "example/summary.json",
        "example/doctor.json",
        "example/comparison.json",
        "example/input/bundle.json",
        "example/input/raw.mrc",
        "example/backup/snapshot.json",
        "example/backup/project.sqlite3",
    } | {
        f"example/backup/objects/{ids[k]}/{role}"
        for k, names in roles.items()
        for role in names
    }


def read(base: Path, name: str) -> bytes:
    # Require canonical relative components and no links, even in a parent.
    path = base / name
    if (
        not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*", name
        )
        or path.resolve(strict=True) != path
        or not path.is_file()
        or path.stat().st_nlink != 1
    ):
        raise ValueError(f"unsafe file {name}")
    return path.read_bytes()


def collect(example: Path) -> dict[str, bytes]:
    files = {}
    for name in read(ROOT, LIST).decode().splitlines():
        if name in files or not permitted(name):
            raise ValueError(f"invalid or duplicate release entry {name}")
        files[name] = read(ROOT, name)
    for name in sorted(ROOT_FILES | {EXAMPLE}):
        if name not in files:
            raise ValueError(f"missing {name}")
    records = files[EXAMPLE].decode().splitlines()
    remaining = expected_example(read(example, "summary.json"))
    for line in records:
        sha, name = line.split("  ")
        if name not in remaining:
            raise ValueError(f"invalid example entry {name}")
        remaining.remove(name)
        data = read(example, name.removeprefix("example/"))
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"example digest mismatch {name}")
        files[name] = data
    if remaining:
        raise ValueError(f"missing pinned P1 files: {sorted(remaining)}")
    manifest = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in sorted(files.items())
    )
    files["MANIFEST.sha256"] = manifest.encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", type=Path, default=ROOT / "example")
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    files = collect(args.example.resolve(strict=True))
    version = tomllib.loads(files["pyproject.toml"].decode())["project"]["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("invalid release version")
    stem = "wedgetomo-" + version
    dist = args.output.resolve()
    dist.mkdir(parents=True, exist_ok=True)
    archive = dist / (stem + ".tar.gz")
    checksum = dist / (archive.name + ".sha256")
    if checksum.exists() or checksum.is_symlink():
        raise FileExistsError(checksum)
    with (
        archive.open("xb") as output,
        gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as payload,
        tarfile.open(fileobj=payload, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        for name, data in sorted(files.items()):
            entry = tarfile.TarInfo(f"{stem}/{name}")
            entry.size = len(data)
            entry.mode = 0o600
            tar.addfile(entry, io.BytesIO(data))
    with archive.open("rb") as data_stream:
        sha = hashlib.file_digest(data_stream, "sha256").hexdigest()
    with checksum.open("x") as result:
        result.write(f"{sha}  {archive.name}\n")
    print(f"{len(files)} files, {archive.stat().st_size} bytes, SHA-256 {sha}")


if __name__ == "__main__":
    main()
