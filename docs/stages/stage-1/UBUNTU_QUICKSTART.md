# WedgeTomo 0.1.0 on Ubuntu

Run a **synthetic CPU calibration** on a private local disk. You can verify the saved two-engine result before installing either native package. The full run generates new images and reconstructs them with IMOD and RELION. This release requires known fiducial tracks and ground truth. It has no GPU, GUI or microscope-data qualification.

## Install and smoke test

Use Ubuntu amd64, Python 3.12 with venv and pip, and a package index or local wheelhouse for the Python dependencies. Reserve about 2 GiB for the checks, more for any native builds. Use an unsynced local home directory or change the working directory below to a private local path. Start in the folder containing the archive **and its sibling checksum**. Compare the checksum to the one in the release report.

Open a fresh Bash shell with `bash` and run the blocks in order there. The shell will exit on a failed check. If that happens, resolve the error before continuing.

```bash
set -eo pipefail
umask 077
D=$(mktemp -d "$HOME/wedge-test.XXXXXXXX")
printf 'Working directory %s\n' "$D"
sha256sum -c wedgetomo-0.1.0.tar.gz.sha256
tar -xzf wedgetomo-0.1.0.tar.gz -C "$D"
cd "$D/wedgetomo-0.1.0"
sha256sum --quiet -c MANIFEST.sha256
python3 -m venv "$D/venv"
. "$D/venv/bin/activate"
python -m pip install -c requirements-tested.txt '.[test]'
python -m pip check
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export WEDGE_HOME="$D/personal"
wedge --version
wedge doctor
python scripts/demo.py "$D/smoke" --smoke
wedge job status "$D/smoke/project" 1
```

Expect an archive `OK`, a silent manifest check, version 0.1.0 and two revision IDs named `prepared` and `probe`. The smoke run deliberately creates an incomplete zero-exit result. Job 1 shows a failed first attempt with no result, then a successful retry under a new attempt ID. Missing native tools give diagnostic errors and `versions_match: false` in doctor. The smoke and transfer checks still work.

## Inspect the supplied reconstruction

```bash
python scripts/verify_transfer.py example "$D/transfer"
wedge --home "$D/transfer/registry" project list
wedge job status "$D/transfer/restored"
wedge revisions "$D/transfer/restored"
cat example/summary.json
cat example/comparison.json
```

The verifier restores the sealed backup to a new project, checks every row and all **52 retained files**, replays the comparison from saved bytes and tests detachment. Expect PASS, four revisions, three successful attempts and `pair_max_A` within 20 Å. On a separate scratch copy it archives a volume, removes another and moves the external copy away. The expected report there is 50 retained files and one missing external file. It leaves the primary restore and supplied backup intact. In an environment with IMOD_DIR unset and no native binaries on PATH, append `--offline` to the verifier command with a new destination to assert this condition.

The example input is under `example/input`. See [input fields and coordinate conventions](../../input.md), [project transfer](../../projects.md) and [job configuration and recovery](../../jobs.md). The example IDs persist when restored. New jobs and imports receive new IDs.

## Full run

For a fresh reconstruction use **IMOD 5.1.12** and **RELION 5.1.1 double precision**. See [native setup and pinned CPU build](ubuntu-backends.md) for commands. The archive contains neither tool. Set IMOD_DIR to the IMOD installation directory, add its bin and the directory containing relion_tomo_reconstruct_tomogram to PATH, and make the runtime libraries available. Check that doctor finds all five programs and reports `versions_match` true.

```bash
wedge doctor
python scripts/demo.py "$D/full"
cat "$D/full/comparison.json"
wedge job status "$D/full/project"
python scripts/verify_transfer.py "$D/full" "$D/full-transfer"
mypy src
ruff check src tests scripts
ruff format --check src tests scripts
WEDGE_INTEGRATION=1 pytest -q
```

The demo prints prepared, alignment, imod and relion revision IDs and `max_pair_A`. Both jobs must cite the exact same alignment, 31 selected identities and one exclusion. For each volume and their pair, maximum absolute XYZ errors must be at most (10, 10, 15) Å and maximum spatial error at most 20 Å. The supplied example has 0 Å measured offsets at 10 Å sampling. Both native densities are also checked separately. Timestamps, IDs and native file hashes can change on a new run. See the [scientific replay](../../science.md) for individual commands, frames, filters and accuracy limits.

## Troubleshooting

- If a checksum fails, stop and get an intact copy from a trusted source. A checksum detects damage. It does not authenticate whoever supplied it.
- If the transfer verifier requests a complete two-engine demo, use `example` or the directory of a successful full run. The smoke and IMOD-only directories contain fewer revisions. For a damaged file or mismatched report, keep the original, check the manifest and retry from a verified backup in a new directory.
- If venv creation fails, use a Python installation with the matching venv component. If dependencies cannot be downloaded, use a compatible local wheelhouse with pip's PIP_NO_INDEX and PIP_FIND_LINKS. Direct version constraints are in requirements-tested.txt. Use `python -m pip install -c requirements-tested.txt .` for an inspection-only environment.
- With the tested NumPy 2.5.5 and mrcfile 1.5.4, pytest reports repeated warnings about setting an array's dtype. They come from the MRC header reader. Check the pass and failure counts independently of these warnings. The pinned NumPy requires Python 3.12 or newer.
- Use new destination names for reruns. Wedge refuses to overwrite projects. On an unsupported mount, use a private local ext4 disk. Do not move a live SQLite file alone. Restore from a sealed backup, then register under a fresh home.
- For Python-only regression checks use `pytest -q -m 'not integration'`. With only IMOD, try `python scripts/demo.py "$D/first" --imod-only` and `WEDGE_INTEGRATION=imod pytest -q tests/test_native.py`. Neither run establishes two-engine support.
- For a failed native job inspect `wedge job status "$D/full/project" 1` and `wedge job logs "$D/full/project" 1`. Substitute 2 for Tilt and 3 for RELION. Check /dev/shm, available memory, shared libraries and the runtime version. A preflight rejection may have no attempt log. Follow [recovery instructions](../../jobs.md#inspect-and-recover) before retrying an interrupted job.
- If an external archive copy fails, for example due to a full disk, the primary remains retained. A partial destination file may remain. Inspect status and retry to a new path. Never use an unverified partial copy as the archive.
