# WedgeTomo 0.3.0

WedgeTomo is a local Python CLI for tilt-series processing. In a Wedge project you can import a measured series, fit a global alignment with IMOD and use that same alignment for separate IMOD and RELION CPU reconstructions. The measured processing commands are qualified only for the documented **41-view TS_1 preparation** and its eligible external result. You can use a wider range of files for inspection, cataloging and association.

[Local CPU queue](docs/stages/stage-3/local-master.md) · [Slurm and recovery](docs/stages/stage-3/operator.md) · [Earlier Ubuntu CPU walkthrough](STAGE_2_UBUNTU_QUICKSTART.md) · [Jobs and recovery](docs/jobs.md) · [Project transfer](docs/projects.md) · [Tested scope](evidence/stage-2/A7/qualification.md)

From a Git clone, start with [the smoke test](#try-it-without-backends) below. See the [project summary on GitHub](https://github.com/GoldFlakes611/WedgeTomo/blob/main/SUMMARY.md) for validation results and a guide to the documentation. If you have the separate release archive, use the [Stage 3 Ubuntu quickstart](STAGE_3_UBUNTU_QUICKSTART.md). Queue saved jobs under a private master, disconnect and check results later. Slurm execution is restricted to two disposable test users in an offline Ubuntu guest. Simulated devices only test scheduling. Back up an existing project before enrollment. Earlier CLIs refuse projects enrolled in the new schemas.

## Try it without backends

From the source root on a local disk, use Python 3.12 or 3.13 with the tested pins. The project also declares Python 3.11 compatible version ranges. See [local installation](docs/projects.md) before using a different interpreter.

```bash
D=$(mktemp -d)
export WEDGE_HOME="$D/personal"
python3 -m venv "$D/venv"
. "$D/venv/bin/activate"
python -m pip install -c requirements-tested.txt '.[test]'
python -m pip check
python scripts/demo.py "$D/smoke" --smoke
python scripts/miniature.py "$D/files"
wedge project create "$D/Project"
(
  cd "$D/Project"
  wedge job import --type acquisition --input ../files/raw --track-source
  wedge job import --type tilt-series --input ../files/prepared.json --acquisition 1
  wedge job list
  wedge job info 2 --json
)
```

The smoke test rejects an incomplete result and retries the same job. The second example creates a four-view synthetic acquisition and records which input revision was used to prepare its tilt series. Follow the [import tutorial](docs/imports.md) for an external alignment, reference, mask and extraction. The tiny images test metadata and project behavior only.

## Choose a workflow

| Goal | Guide |
|---|---|
| Review measured records and corrections | [Field dictionary](docs/measured.md) and [supported inputs](docs/imports.md) |
| Pin named inputs, exclude a view or create a collection | [Scientific revisions](docs/catalog.md) |
| Estimate a TS_1 alignment, reconstruct twice and compare offline | [Measured CPU walkthrough](docs/adapters.md) |
| Test two real engines on known asymmetric geometry | [P1 prepared inputs](docs/input.md) and [manual run](docs/science.md) |
| Install the specific native CPU tools on Ubuntu amd64 | [Source build](docs/ubuntu-cpu.md) |
| Restore a populated example or continue saved jobs elsewhere | [Transfer rehearsal](STAGE_2_UBUNTU_QUICKSTART.md#rehearse-a-populated-transfer) |

## Check your installation against ground truth

Use IMOD 5.1.12 and RELION 5.1.1 BASE double, CPU only. Activate the binaries described in the quickstart, then run the following from the source root with the same environment and D as above.

```bash
wedge doctor --measured
WEDGE_INTEGRATION=1 pytest -q
python scripts/demo.py "$D/full"
python scripts/verify_transfer.py "$D/full" "$D/moved"
```

![Minimum projections and four held-out cross sections of the two synthetic P1 tomograms](evidence/M5/landmarks.png)

The synthetic P1 comparison measures 12 landmarks at 10 Å sampling, including four held out of the alignment. Display contrast is independent for each reader. The scientific checks compare positions and predict each native density separately. The measured demonstration has no known ground truth for absolute hand, accuracy or resolution.

Use trusted local projects and backups. Keep the originals separate. Work in a restored copy when exploring changes. Inspect paths and metadata before sharing any project. Raw movie motion estimation, CTF correction, dose weighting, local distortions, additional measured reconstruction profiles, GPU operation and network storage are outside this release. No measured images or third-party applications are bundled.
