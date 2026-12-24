# WedgeTomo 0.4.0

WedgeTomo is a local Python CLI for electron tomography. Keep multiple tilt series in one project, compare alignment methods, choose a different fit for each series and reconstruct a batch. The project records which images, views, corrections and alignment each attempt used. You can retry one failed series and inspect earlier results on a computer without the original processing tools.

Start with the [Ubuntu quickstart](STAGE_4_UBUNTU_QUICKSTART.md) for the archive or the [smoke test](#try-it-without-backends) for a source checkout. See the [operation matrix](docs/stages/stage-4/matrix.md) for supported builds and the [qualification record](docs/stages/stage-4/qualification.md) for scientific controls and limits.

**Back up existing projects before writing new scientific results.** Restore a separate copy and review the [migration preview](docs/stages/stage-4/metadata.md#project-upgrade-and-recovery). Earlier clients refuse upgraded projects.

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
| Compare two branches without native programs | [Two-series walkthrough](docs/stages/stage-4/services.md) |
| Start from movies, views, stacks or a finished map | [Entry contracts and detector readers](docs/stages/stage-4/intake.md) |
| Trace a result or import it on another computer | [Standalone job snapshots](docs/stages/stage-4/metadata.md) and [project backup](docs/projects.md) |
| Run Warp motion and dose processing | [Motion and CTF estimation](docs/stages/stage-4/warp.md) |
| Fit beads, compare patch and global fits or reconstruct with CTF and dose enabled | [Geometry controls](docs/stages/stage-4/geometry.md) |
| Select two fits and reconstruct the same views on CPU and GPU | [Mixed measured and synthetic run](docs/stages/stage-4/mixed.md) |
| Diagnose local GPU jobs | [Device evidence, scheduling and recovery](docs/stages/stage-4/gpu.md) |
| Queue jobs or inspect the earlier Slurm exercise | [Local master](docs/stages/stage-3/local-master.md) and [operator guide](docs/stages/stage-3/operator.md) |
| Review measured records and corrections | [Field dictionary](docs/measured.md) and [supported inputs](docs/imports.md) |
| Pin named inputs, exclude a view or create a collection | [Scientific revisions](docs/catalog.md) |
| Estimate a TS_1 alignment, reconstruct twice and compare offline | [Measured CPU walkthrough](docs/adapters.md) |
| Test two real engines on known asymmetric geometry | [P1 prepared inputs](docs/input.md) and [manual run](docs/science.md) |
| Install the specific native CPU tools on Ubuntu amd64 | [Source build](docs/ubuntu-cpu.md) |
| Restore a populated example or continue saved jobs elsewhere | [Transfer rehearsal](STAGE_2_UBUNTU_QUICKSTART.md#rehearse-a-populated-transfer) |

## Check your installation against ground truth

For the CPU calibration use IMOD 5.1.12 and RELION 5.1.1 BASE double. Follow the [scientific review boundaries](docs/stages/SCIENTIFIC_REVIEW_BOUNDARIES.md) and the [native setup](STAGE_4_UBUNTU_QUICKSTART.md#run-with-native-tools). Run from the source root with the same environment and D as above.

```bash
wedge doctor --measured
WEDGE_INTEGRATION=1 python -m pytest -q -rs @tests/scientific.txt
python scripts/demo.py "$D/full"
python scripts/verify_transfer.py "$D/full" "$D/moved"
```

![Minimum projections and four held-out cross sections of the two synthetic P1 tomograms](evidence/M5/landmarks.png)

The synthetic P1 comparison measures 12 landmarks at 10 Å sampling, including four held out of the alignment. Display contrast is independent for each reader. The scientific checks compare positions and predict each native density separately. The measured demonstration has no known ground truth for absolute hand, accuracy or resolution.

Use trusted local projects and backups. Inspect paths and metadata before sharing any project. The earlier measured CPU workflow is limited to the documented 41-view TS_1 preparation and eligible external result. The mixed run uses a separate, reduced-bandwidth L1T1 window. GPU support covers specific local operations on the qualified workstation. The earlier Slurm guest used simulated devices. Network storage, production cluster GPU execution, measured absolute hand and generalization to other preparations remain outside these qualifications. Measured images and third-party applications are external.
