# WedgeTomo 0.2.0 on Ubuntu

Use Bash on **Ubuntu 24.04 amd64** with Python 3.12, venv, pip, GNU tar and coreutils. Keep the package, environment, registry and projects on a private local Linux filesystem outside sync services. The tests use a single CPU worker per command. This guide covers CPU-only operation. WSL, workstation hardware, shared drives and GPU operation remain unverified.

Use one shell throughout. Start in the directory containing the archive and its sibling SHA-256 file. Obtain those files from the same trusted release. If the trusted digest is available separately, compare it to the sibling checksum first. The archive contains a synthetic P1 backup. Transfer any measured project separately and privately.

## Verify and install

```bash
set -eu
umask 077
unset PYTHONPATH IMOD_USE_GPU IMOD_USE_GPU2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c wedgetomo-0.2.0.tar.gz.sha256
D=$(mktemp -d "$HOME/wedge-stage2.XXXXXXXX")
tar -xzf wedgetomo-0.2.0.tar.gz --no-same-owner -C "$D"
PKG="$D/wedgetomo-0.2.0"
cd "$PKG"
sha256sum -c MANIFEST.sha256
python3 -m venv "$D/venv"
. "$D/venv/bin/activate"
export WEDGE_HOME="$D/personal"
python -m pip install -c requirements-tested.txt '.[test]'
python -m pip check
python -I -c 'import sys,wedgetomo; print(sys.version, wedgetomo.__file__); assert wedgetomo.__version__ == "0.2.0"'
printf 'Work directory %s\n' "$D"
```

Stop on a checksum or dependency failure. The printed module should be inside the new environment. The first installation needs a Python package index or a compatible local wheel directory with runtime, development and build requirements, including setuptools. For an offline wheel directory set PIP_NO_INDEX=1 and PIP_FIND_LINKS to its absolute path in the environment before the pip command. Keep all such wheels separate from the Wedge archive.

## Smoke test without native tools

```bash
(
  unset IMOD_DIR LD_LIBRARY_PATH DYLD_LIBRARY_PATH
  export PATH="$D/venv/bin"
  python scripts/demo.py "$D/smoke" --smoke
  python scripts/verify_transfer.py example "$D/legacy" --offline
  python scripts/miniature.py "$D/files"
  wedge inspect-measured "$D/files/aligned/series.json" --assets "$D/files/aligned"
  wedge project create "$D/Project"
  cd "$D/Project"
  wedge job import --type acquisition --input ../files/raw --track-source
  wedge job import --type tilt-series --input ../files/prepared.json --acquisition 1
  wedge job list
  wedge compatibility --input 2
)
```

Expect a successful smoke retry, a legacy comparison with 52 verified files and zero paired landmark distance, a four-view inspection with eight checked assets and two successful import jobs. The miniature has no eligible native reconstruction. The [complete import tutorial](docs/imports.md) uses another new directory. Run independent tutorials in a subshell to preserve the variables here.

## Rehearse a populated transfer

Create a new snapshot combining a restored copy of the supplied calibration with generated acquisition, prepared, external, mask, reference, selection and collection revisions. Save two reconstruction jobs for the receiver. No registry or native program is required.

```bash
python scripts/transfer_demo.py create "$D/Mixed"
(
  unset IMOD_DIR LD_LIBRARY_PATH DYLD_LIBRARY_PATH
  export PATH="$D/venv/bin" WEDGE_HOME="$D/absent"
  python scripts/transfer_demo.py verify "$D/Mixed" "$D/Incoming"
  cd "$D/Incoming/Restored"
  wedge job list
  wedge job info 13 --json
)
```

Expect 15 jobs, 14 attempts, six missing external originals and 94 intact managed files. The originals were deliberately created in private temporary storage. A new attempt for job 11 leaves job 13 pinned to its earlier selection. Verification compares all SQL rows, including IDs, revisions, input roles, parameters, snapshots, logs and counters, and every retained file digest. Jobs 14 and 15 are saved for continuation. For a machine-to-machine rehearsal, copy the whole Mixed directory to the receiver and use that path for both verify commands. Supply a fresh target to each verification.

## Activate the supported CPU tools

Use the [Ubuntu source build](docs/ubuntu-cpu.md) in this shell. It describes prerequisite packages, separate downloads, source hashes and the required image-reference initialization in the private IMOD copy. The recipe writes `$D/cpu/cpu-env.sh`. If the same qualified build already exists, set CPU to its absolute location instead. No third-party program is included here. Other builds require independent verification.

```bash
CPU=${CPU:-"$D/cpu"}
. "$CPU/cpu-env.sh"
(cd "$CPU" && sha256sum -c binaries.sha256)
cd "$PKG"
wedge doctor --measured > "$D/doctor.json"
cat "$D/doctor.json"
python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["versions_match"] else "Check the CPU programs")' "$D/doctor.json"
wedge compatibility --json
```

The doctor checks nine IMOD commands and RELION's double-precision tomography reader. It reports executable paths and hashes. A successful version check is only a prerequisite for the following numerical checks.

## Integration and continuation

```bash
cd "$PKG"
python -m pip check
mypy src
ruff check src tests scripts
ruff format --check src tests scripts
WEDGE_INTEGRATION=1 pytest -q
python scripts/demo.py "$D/Full"
cat "$D/Full/comparison.json"
python scripts/verify_transfer.py "$D/Full" "$D/FullTransfer"
python scripts/transfer_demo.py verify "$D/Mixed" "$D/Continued" --with-tools
(cd "$D/Continued/Restored" && wedge compare . 14 15)
```

Require all tests to pass without skips. The synthetic P1 workflow uses 31 selected views, one immutable alignment, two distinct native readers and 12 landmarks. Check the individual density screens, held-out landmarks and pair report. In this calibration the maximum paired distance is 0 Å. Continuation runs both saved jobs against the original restored alignment, verifies 16 total attempts and preserves the previous records and files. See [calibration and limits](docs/science.md) and [tested scope](evidence/stage-2/A7/qualification.md).

## Transfer a local project

On the sender set PROJECT to the absolute project directory and SNAPSHOT to a **new** directory outside that project. Keep backups private. They include original execution paths, logs, metadata and any recorded external references.

```bash
wedge project backup "$PROJECT" "$SNAPSHOT"
```

Copy the complete snapshot directory, including snapshot.json, project.sqlite3 and objects, using a trusted transfer method. Retain the original. On the receiver set SNAPSHOT to the copied directory. This example uses the four-job measured project from the [TS_1 walkthrough](docs/adapters.md). Use the corresponding job numbers for other projects.

```bash
(
  unset IMOD_DIR LD_LIBRARY_PATH DYLD_LIBRARY_PATH
  export PATH="$D/venv/bin" WEDGE_HOME="$D/new-registry"
  wedge project restore "$SNAPSHOT" "$D/Measured"
  wedge project open "$D/Measured"
  cd "$D/Measured"
  wedge job list
  wedge job info 2 --json
  wedge compare . 3 4
)
```

Inspect the project ID, revision pins, ordered views and artifact statuses. The four-job TS_1 run retained 140 files. It used `--track-source` on the import, so a receiver without the sender's preparation should see 51 missing external paths. Without that flag the import does not track those paths. Resolve missing managed assets before processing. The retained project can continue with only the managed copies if all required attempts and evidence are still present. Register the project separately if you want it listed in your personal registry. Keep only one active copy per ID.

With the verified programs available, continue the four-job project in a new branch. The folder or job number must resolve to the desired immutable revision. The active receiver should have no job numbered 5 yet.

```bash
(
  cd "$D/Measured"
  wedge job reconstruct --input 2@1 --backend relion --check
  wedge job reconstruct --input 2@1 --backend relion --timeout-s 1800
  wedge compare . 3 5
)
```

A fresh fit from the separate TS_1 preparation uses the [measured commands](docs/adapters.md). On slow emulation add `--timeout-s 1800` to the import, alignment and reconstruction commands. The supplied synthetic fixtures cannot serve as this dataset. No CTF correction, dose weighting or absolute physical hand determination is qualified.

## Restore after an interruption

Use `wedge job list`, `wedge job info NUMBER` and `wedge job logs NUMBER` in the project. Follow the [recovery procedure](docs/jobs.md) to resolve an uncertain attempt before retrying. Use new destinations for all tutorials and keep the original snapshot until verification succeeds.
