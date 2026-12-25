# WedgeTomo project summary

WedgeTomo is a Python command-line tool for electron tomography. It tracks the input images, selected views, alignment and reconstruction jobs in a local project. You can fit one global alignment with IMOD, then give **the same alignment and views** to IMOD and RELION for separate CPU reconstructions. The project records which input revisions each attempt used.

**Start with a fresh checkout.** Follow the [README smoke test](README.md#try-it-without-backends) to try imports and retries with synthetic data. Then try the [local queue](docs/stages/stage-3/local-master.md) to disconnect and inspect results later. Both exercises work without native reconstruction software. Back up existing projects before starting the master because older clients cannot open upgraded projects.

## Release status

| Stage | Result | Limits |
|---|---|---|
| [1 · Synthetic reconstruction](#stage-1) | Both CPU engines recovered 12 known landmarks, including four held out of the alignment fit. | The synthetic P1 test checks geometry under controlled conditions. |
| [2 · Measured data and transfer](#stage-2) | The team tested a 41-view preparation of EMPIAR-10491 TS_1 and project transfer. | [Measured processing](evidence/stage-2/A7/qualification.md) is limited to the documented preparation and eligible external result. The data lack ground truth for absolute hand, accuracy and resolution. |
| [3 · Persistent execution](#stage-3) | Version 0.3.0 supports a local queue, batch jobs, partial results and selective retries. | Slurm tests used an offline Ubuntu guest with two test users and simulated GPU slots. Stage 3 did not qualify a physical GPU or production cluster. |
| [4 · Tomogram construction](#stage-4) | Version 0.4.0 compares two fits per series, saves the chosen geometries and retries failed members independently. | G0–G8 passed. GPU qualification covers [specific builds](docs/stages/stage-4/matrix.md) on one RTX 2080 under WSL 2. |

**Before upgrading**, back up your project with the older CLI and restore it to a new directory. Use the [migration preview](docs/stages/stage-4/metadata.md#project-upgrade-and-recovery) there. Older clients refuse schema 6. Keep the sealed backup for rollback.

## Find a guide

| Task | Documentation |
|---|---|
| Install and run | [Source checkout](README.md) · [Ubuntu 0.4.0 quickstart](STAGE_4_UBUNTU_QUICKSTART.md) · [CPU dependencies](docs/ubuntu-cpu.md) |
| Work with data | [Import files](docs/imports.md) · [Measured fields and corrections](docs/measured.md) · [Revisions and selections](docs/catalog.md) · [Measured CPU workflow](docs/adapters.md) |
| Manage work | [Projects and backups](docs/projects.md) · [Jobs and recovery](docs/jobs.md) · [Resource requests](docs/stages/stage-3/execution-contracts.md) |
| Test scheduling | [Private Slurm lab](docs/stages/stage-3/slurm-lab.md) · [Operator guide](docs/stages/stage-3/operator.md) |
| Check a reconstruction | [Prepared inputs](docs/input.md) · [Numerical checks](docs/science.md) · [Recheck a saved result](evidence/M5/lineage.md) |
| Review the synthetic test design | [Fixture bounds](evidence/M0/bounds.md) · [Direct path](evidence/M4/protocol.md) · [Consistency](evidence/M4/consistency.md) · [IMOD signal](evidence/M4/weighted-plan.md) · [Density](evidence/M5/signal-plan.md) |
| Revisit earlier releases | [Stage 3 installation](STAGE_3_UBUNTU_QUICKSTART.md) · [Stage 2 walkthrough](STAGE_2_UBUNTU_QUICKSTART.md) · [Stage 1 installation](docs/stages/stage-1/UBUNTU_QUICKSTART.md) · [Stage 1 backends](docs/stages/stage-1/ubuntu-backends.md) |

## Development and research

The [technical index](docs/README.md) covers workflows. The [development library](docs/stages/README.md) groups each stage's plan, checklist, overnight instructions and report. See the [contribution guide](CONTRIBUTING.md) and [repository instructions](AGENTS.md) for test procedures. Before any milestone review, read the [Scientific Review Boundaries](docs/stages/SCIENTIFIC_REVIEW_BOUNDARIES.md).

- **Design** · [Original vision](docs/design/initial_description.md) · [Architecture decisions](docs/design/ARCHITECTURE_DISCUSSIONS.md) · [Implementation readiness](docs/design/IMPLEMENTATION_READINESS.md)
- **Alignment research** · [Compatibility assessment](reverse_engineer/compatibility/README.md) · [IMOD](#imod) · [RELION](reverse_engineer/RELION_ALIGNMENT.md) · [Warp](#warp) · [AreTomo3](reverse_engineer/ARETOMO_ALIGNMENT.md)
- **Related tools and metadata** · [PyTom](reverse_engineer/PYTOM_MATCH_PICK.md) · [Relay](reverse_engineer/RELAY_ARCHITECTURE.md) · [nextPYP](reverse_engineer/NEXTPYP_ARCHITECTURE.md) · [ScipionTomo](reverse_engineer/SCIPIONTOMO_METADATA.md)

## Stage 1

The synthetic P1 series has 32 exposures. After excluding one, both engines reconstructed the same 31 views at 10 Å sampling. Eight landmarks contributed to the fit and four tested it independently. All 12 landed at the expected voxels in both volumes. The checks compare positions in a common physical frame and test each engine's density against its own prediction. See the [calibration results](evidence/stage-2/A7/qualification.md#reproducible-synthetic-checks).

## Stage 2

The [TS_1 run](evidence/stage-2/A7/qualification.md#measured-check-on-macos-arm64) used all 41 views and 24 patches per view. IMOD reported a mean residual of 0.305 nm. Each output contained 12,866,256 samples and stayed within its own numerical bounds. A separate project reused an external alignment without fitting it again. The [transfer walkthrough](STAGE_2_UBUNTU_QUICKSTART.md#rehearse-a-populated-transfer) shows how to move a synthetic project and check the restored records.

## Stage 3

The 0.3.0 review covered S0–S7. Two test users exercised competing Slurm jobs, cancellation, partial exports and a selective retry. The final macOS run passed 649 tests with both CPU engines. The final emulated Ubuntu install passed 17 selected tests after a test timeout adjustment. These counts describe the original release verification. The [portable checks](CONTRIBUTING.md#local-checks) cover a smaller scope.

Keep a verified backup before enrollment. Starting the master upgrades a project to schema 4. The first batch or applied reset upgrades it to schema 5. To return to an older CLI, restore the pre-enrollment backup into a new directory. See [recovery procedures](docs/stages/stage-3/operator.md).

## Stage 4

**0.4.0 passed independent release review on 25 December 2026 UTC.** Follow the [Ubuntu quickstart](STAGE_4_UBUNTU_QUICKSTART.md) with the separately supplied archive and checksum. Verification covered 1,130 tests across the CPU and physical GPU suites. The reviewer reproduced the archive byte for byte and verified 20 offline transfers, including partial results.

The [mixed workflow](docs/stages/stage-4/mixed.md) starts with 54 measured L1T1 movies and a synthetic series with known geometry. After [Warp motion correction](docs/stages/stage-4/warp.md), it selects IMOD patches for the synthetic series and AreTomo3 global alignment for L1T1. IMOD on CPU and GPU and RELION on CPU reconstruct the same selected images. The [batch example](docs/stages/stage-4/services.md) shows how to preserve a successful sibling during retry.

**The measured comparison requires an explicit low-pass filter.** The unfiltered result exceeded the IMOD whole-volume error limit. The filtered comparison tests structure and gives no absolute resolution, hand or alignment accuracy for L1T1. The [separate synthetic controls](docs/stages/stage-4/geometry.md) cover fiducial fitting and Warp reconstruction with CTF correction and dose weighting.

Use the [input guide](docs/stages/stage-4/intake.md) to choose an entry point and the [snapshot reader](docs/stages/stage-4/metadata.md) to inspect a job without the original producers. See [physical execution](docs/stages/stage-4/gpu.md), [numerical limits](docs/stages/stage-4/qualification.md) and the [review ledger](docs/stages/stage-4/STAGE_4_DEVELOPMENT_PLAN.md#6-review-ledger) for the scope of each result.

## IMOD

The IMOD 5.1.12 research tests showed why transform order matters. On a 512 × 512 image, translating pixel (45, 20) by (12, −8) and then rotating +90° about the image center moved it to (499, 57). Reversing the operations gives (503, 37). The first result matched Newstack. Preserve the ordered view identities, exclusions, final angles and binning alongside the aligned stack. Check the effective geometry before invoking Tilt and apply the composed transform only once. See the [measured workflow](docs/adapters.md).

## Warp

WarpTools can read a valid XF/TLT pair yet assign rows to the wrong movies if the ordering or exclusions differ. A failed import can overwrite XML. Work on a staged copy and record movie order, enabled views, image dimensions and pixel scale first. Verify the saved XML after a fresh load against the original movie identities and geometry. Warp already converts shifts to physical units. Applying the scale twice changes the result. This finding comes from standalone import tests. See the [compatibility assessment](reverse_engineer/compatibility/README.md) for the boundaries of the tested workflow.

## What stays local

This summary draws on the development handoff, stage reports and the IMOD and Warp research notes. The originals contain workstation paths and stay outside the public repository. Historical plans may refer to those files and to local evidence. Release archives, full review logs, private images, processed projects, virtual machines and third-party source trees are also excluded. The Ubuntu archive walkthrough requires a separately supplied release and checksum.
