# WedgeTomo 0.4.0 on Ubuntu

Use this source archive to try the portable CLI, inspect the supplied synthetic project, or run the measured and synthetic demonstrations with separately installed backends. Qualification covers Ubuntu 26.04.1 under WSL 2 on the [documented workstation](docs/stages/stage-4/baseline.md). The GPU setup uses a single RTX 2080, driver 610.88 and the exact builds in the [operation matrix](docs/stages/stage-4/matrix.md). No other GPU, platform, scheduler or backend build inherits those results.

## Install a clean copy

In Bash, start in the directory containing the archive and the separate SHA-256 file. Use a local Linux filesystem, Python 3.12 with venv support and a regular user account. Check the host's available space as well as the guest filesystem on WSL. Keep personal registries, disposable examples and scientific projects in separate directories.

~~~bash
set -eu
sha256sum -c wedgetomo-0.4.0.tar.gz.sha256
D=$(mktemp -d)
df -h "$D"
tar -xzf wedgetomo-0.4.0.tar.gz -C "$D"
cd "$D/wedgetomo-0.4.0"
sha256sum --check --quiet MANIFEST.sha256
sha256sum --check --quiet docs/stages/stage-4/example.sha256
python3.12 -m venv "$D/venv"
source "$D/venv/bin/activate"
python -m pip install -c requirements-tested.txt '.[test,detectors]'
python -m pip check
wedge --version
export WEDGE_HOME="$D/home"
python scripts/demo.py "$D/smoke" --smoke
python scripts/stage4/service_demo.py "$D/services"
wedge science matrix | diff -u docs/stages/stage-4/matrix.md -
~~~

Expect version 0.4.0 and no differences from the matrix. The first demo imports a synthetic series, refuses an incomplete result and retries the same job. The second compares two mappings and exercises selective retry. For a minimal Python installation omit the optional extras. TIFF and EER processing require detector readers. A CPU-only user can inspect completed products without installing the GPU software.

~~~bash
(
  unset IMOD_DIR WEDGE_TILT_LAUNCHER WEDGE_TILT_WORKER WEDGE_GPU_PROFILER
  unset WEDGE_WARP_LAUNCHER WEDGE_WARP_TOOLS WEDGE_WARP_WORKER
  unset WEDGE_AT_LAUNCHER WEDGE_AT_WORKER
  export PATH="$D/venv/bin:/usr/bin:/bin" CUDA_VISIBLE_DEVICES=''
  python scripts/verify_transfer.py example "$D/receiver" --offline
  wedge science discover --profile warp.motion
  wedge science discover --profile relion.cpu
)
~~~

Each discovery result should report `runtime.installation` as `missing` when the producer is absent. The example is a separately generated, checksum-pinned 0.3.0 synthetic P1 backup. The offline check restores a copy, verifies database and file identity, and remeasures its saved volumes. Expect 52 verified files, 50 retained after cleanup and zero separation between corresponding landmark peaks. The unavailable external original in that exercise is intentional. The P1 inventory for this archive is [the Stage 4 list](docs/stages/stage-4/example.sha256). If native programs are installed in system directories, use a clean inspection environment for this absence test.

## Trace a projection without a producer

From the extracted directory, restore the example again into a new folder. This rehearsal keeps the supplied backup and the first receiver intact. It needs only Python, NumPy and the installed CLI.

~~~bash
copy="$D/upgrade"
wedge project restore example/backup "$copy"
wedge metadata migrate "$copy" --preview
wedge metadata migrate "$copy"
wedge metadata project "$copy" > "$D/publications.json"
read -r fit digest < <(python - "$D/publications.json" <<'PYCODE'
import json, sys
from pathlib import Path
revision = json.loads(Path("example/summary.json").read_text())["alignment"]
rows = json.loads(Path(sys.argv[1]).read_text())["publications"]
item, = (row for row in rows if row["revision"] == revision)
print(item["path"], item["sha256"])
PYCODE
)
python scripts/stage4/read_wtmd.py "$copy/$fit" --sha256 "$digest" --series P1 --view e02 --xy 17.25 112.75
wedge metadata recover "$copy"
~~~

Expect a preview from schema 3 to 6 and three verified job snapshots after migration. The standalone reader uses the saved transform for the +4° view e02. Detector position (17.25, 112.75) maps to about (14.24973, 110.75) pixels. The angle-ordered list keeps 31 views and leaves out the superseded e31. The reader needs no producer or WedgeTomo import. The [format guide](docs/stages/stage-4/metadata.md) also shows how to import a snapshot with its files into another project.

## Run with native tools

1. Set up the separately installed CPU tools and [GPU observer](docs/stages/stage-4/gpu.md). On the qualified workstation the local helper sources a Python environment. After any tool setup, prepend the new environment with `export PATH="$D/venv/bin:$PATH"`. Confirm `command -v wedge` points into that directory and `wedge --version` prints 0.4.0. Keep the native tool directories on PATH.
2. Follow the [Warp setup](docs/stages/stage-4/warp.md) and [geometry recipe](docs/stages/stage-4/geometry.md) to set the absolute launcher and worker paths. Confirm their discovery results. If a required file is absent or its build does not match, stop and resolve the installation. A busy board needs free resources before a new preview.
3. Run the [fixed synthetic control](docs/stages/stage-4/geometry.md#run-the-two-controls) for the bead fit, two global methods, CTF and dose correction and same-selection CPU/GPU comparison. Run the [mixed demonstration](docs/stages/stage-4/mixed.md) with the specified original EMPIAR-11198 deposit for per-series choices, stale preferences, cancellation and partial recovery. Measured data, native executables, CUDA libraries and virtual environments are external.
4. Inspect the [entry contracts](docs/stages/stage-4/intake.md), [selection and recovery commands](docs/stages/stage-4/services.md), [metadata format](docs/stages/stage-4/metadata.md) and [verification limits](docs/stages/stage-4/verification.md) before applying a profile to a different acquisition. Each adapter has a bounded scope. Do not infer absolute specimen hand, resolution or alignment accuracy from a measured reconstruction.

See the [qualification record and test selection](docs/stages/stage-4/qualification.md) for numerical evidence, known failed profiles, resource needs and commands for portable, CPU and GPU checks. Test only disposable copies. The two native examples each need about 20 GiB of free working space in addition to the installed tools and original data. Run them sequentially and monitor free space.

## Keep the original project recoverable

Stop active work and make a [consistent backup](docs/projects.md) with the previous installation. Restore into a fresh local directory before using the new CLI. Inspect the [migration preview](docs/stages/stage-4/metadata.md#project-upgrade-and-recovery). An upgrade is local to that project. Older clients refuse newer schemas. Keep the old sealed backup for rollback. A new implementation can invalidate saved execution receipts. Inspect the status, reconcile abandoned attempts and preview fresh requests before dispatch. Do not replace a successful revision or rerun unrelated siblings.

When finished, retain the desired reports, projects, source data and sealed backups. Delete only the disposable directories created for this trial once you no longer need them.
