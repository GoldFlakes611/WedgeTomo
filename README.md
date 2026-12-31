# WedgeTomo 0.7.0

WedgeTomo is a local Python CLI for electron tomography. Start with detector movies, corrected views, a fitted alignment, an aligned stack or a finished tomogram. Inspect what the files establish, see which steps remain possible and bring a verified result into a project without rerunning its producer. Keep competing fits for each tilt series and trace every reconstruction to its inputs.

With **0.7.0** you can follow a particle from its original observation through selection, extraction and averaging. The [two runnable tutorials](docs/stages/stage-7/replay.md) follow one complete tilt series each. TS_01 uses RELION 5 through polishing and the ModelAngelo input handoff. TS_1 uses WarpTools, RELION and M. The [qualification guide](docs/stages/stage-7/qualification.md) distinguishes the experimental results, small controls and outstanding limitations.

Start with the [Ubuntu quickstart](STAGE_7_UBUNTU_QUICKSTART.md) or the [source smoke test](#try-it-without-backends). The [ingestion guide](docs/stages/stage-5/entries.md) lists required files. For preprocessing see the [operation matrix](docs/stages/stage-7/matrix.md) and [measurement limits](docs/stages/stage-6/qualification.md).

**Back up existing projects before saving an STA job.** Follow the [upgrade and rollback procedure](STAGE_7_UBUNTU_QUICKSTART.md#upgrade-from-060). An older client cannot open a project after the schema change.

## Try it without backends

From the source root on a local disk, use Python 3.12 or 3.13 with the tested pins. The project also declares Python 3.11 compatible version ranges. See [local installation](docs/projects.md) before using a different interpreter.

```bash
D=$(mktemp -d)
export WEDGE_HOME="$D/personal"
python3 -m venv "$D/venv"
. "$D/venv/bin/activate"
python -m pip install -c requirements-tested.txt '.[test,detectors]'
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
| Trace observations and share particle images | [Particle workflow and cleanup](docs/stages/stage-7/particles.md) |
| Recover a reconstruction and its metadata | [Reconstruction guide](docs/stages/stage-7/reconstruction.md) |
| Look up RELION options or continue a refinement | [STA inventory](docs/stages/stage-7/backend-inventory.md) · [Averaging guide](docs/stages/stage-7/averaging.md) |
| Transfer between RELION and M | [M refinement and return](docs/stages/stage-7/m-refinement.md) |
| Find a native setting, preview a request or replay a recipe | [Backend guide](docs/stages/stage-6/backends.md) |
| Check what a control does, which program ran and how to read its QC | [Coverage and limits](docs/stages/stage-6/qualification.md) |
| Track seeded beads and reapply a local fit | [IMOD example](docs/stages/stage-6/imod.md#track-beads-and-apply-a-retained-local-model) |
| Fit an unaligned stack or reconstruct again with saved coefficients | [AreTomo3 example](docs/stages/stage-6/aretomo.md) |
| Compare Warp's own alignment wrappers with independent calls | [Warp routes](docs/stages/stage-6/warp.md) |
| Reconstruct a calibrated series, inspect STAR or identify a delegated program | [RELION example](docs/stages/stage-6/relion.md) |
| Compare two branches without native programs | [Two-series walkthrough](docs/stages/stage-4/services.md) |
| Inspect a detector file, gain orientation or electron counts | [MRC, TIFF and EER readers](docs/stages/stage-5/detectors.md) |
| Import a native result, corrected images, a stack or a map | [Eight entry points and worked example](docs/stages/stage-5/entries.md) |
| Find dose, geometry, QC, provenance or missing evidence | [Field dictionary](docs/stages/stage-5/fields.md) and [standalone model reader](docs/stages/stage-5/models.md) |
| Move one job, reconnect renamed files or revise an input | [Offline transfer](docs/stages/stage-5/transfer.md) and [whole-project backup](docs/projects.md) |
| Reuse the synthetic IMOD fit from the Stage 4 mixed study | [Import the original files on a restored copy](docs/stages/stage-5/mixed-entry.md) |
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
