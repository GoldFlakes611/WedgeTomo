# WedgeTomo project summary

WedgeTomo is a Python command-line tool for electron tomography. It tracks input images, selected views, alignment and reconstruction jobs in a local project. You can inspect an existing alignment without its producer or fit one with IMOD. IMOD and RELION can then reconstruct **the same alignment and views** on CPU. The project records which input revisions each attempt used.

**Start with a fresh checkout.** Follow the [README smoke test](README.md#try-it-without-backends) to try imports and retries with synthetic data. Then try the [local queue](docs/stages/stage-3/local-master.md) to disconnect and inspect results later. Both exercises work without native reconstruction software. Back up existing projects before starting the master because older clients cannot open upgraded projects.

## Release status

**0.6.0 remains the last approved release.** Independent reviewers approved 7A–7D. [7E is blocked](evidence/stage-7/7E/round-1/review.md) on two incomplete tutorial replays. Workstation limits stopped TS_01 at resampling after 4 of 45 jobs and TS_1 at frame correction after 1 of 34 jobs. Both used their one permitted lower-demand retry. Preserve the completed jobs. Resume the affected steps only after a material improvement in resources. See the [review ledger](docs/stages/stage-7/STAGE_7_DEVELOPMENT_PLAN.md#review-ledger).

| Stage | Result | Limits |
|---|---|---|
| [1 · Synthetic reconstruction](#stage-1) | Both CPU engines recovered 12 known landmarks, including four held out of the alignment fit. | The synthetic P1 test checks geometry under controlled conditions. |
| [2 · Measured data and transfer](#stage-2) | The team tested a 41-view preparation of EMPIAR-10491 TS_1 and project transfer. | [Measured processing](evidence/stage-2/A7/qualification.md) is limited to the documented preparation and eligible external result. The data lack ground truth for absolute hand, accuracy and resolution. |
| [3 · Persistent execution](#stage-3) | Version 0.3.0 supports a local queue, batch jobs, partial results and selective retries. | Slurm tests used an offline Ubuntu guest with two test users and simulated GPU slots. Stage 3 did not qualify a physical GPU or production cluster. |
| [4 · Tomogram construction](#stage-4) | Version 0.4.0 compares two fits per series, saves the chosen geometries and retries failed members independently. | G0–G8 passed. GPU qualification covers [specific builds](docs/stages/stage-4/matrix.md) on one RTX 2080 under WSL 2. |
| [5 · Metadata and ingestion](#stage-5) | Version 0.5.0 inspects detector data and native results, evaluates saved models and transfers jobs to other projects. | H0–H5 passed. [Qualification](docs/stages/stage-5/qualification.md) covers named profiles and inputs. Some results can be inspected with missing assets or incomplete history. |
| [6 · Backend settings and replay](#stage-6) | Version 0.6.0 adds a build-specific catalog, reusable recipes, quality definitions and 29 operation profiles. | [6A–6F passed](docs/stages/stage-6/STAGE_6_DEVELOPMENT_PLAN.md#review-ledger). [Limits](docs/stages/stage-6/qualification.md) depend on worker, build, preparation and hardware. |
| [7 · Subtomogram averaging](#stage-7) | Candidate 0.7.0 adds linked particle observations, extraction, RELION refinement, M refinement and native continuation. | The [component measurements](docs/stages/stage-7/qualification.md) use one complete series per tutorial on one RTX 2080. Both clean release runs remain incomplete. |

**Before upgrading**, back up your project with the older CLI and restore it to a new directory. Use the [migration preview](docs/stages/stage-5/migration.md#upgrade-a-project) there. Publishing a named model can also upgrade the project. Version 0.4.0 refuses schemas 9–11. Keep the sealed backup and external originals for rollback.

## Find a guide

| Task | Documentation |
|---|---|
| Install and run | [Source checkout](README.md) · [Ubuntu 0.7.0 quickstart](STAGE_7_UBUNTU_QUICKSTART.md) · [CPU dependencies](docs/ubuntu-cpu.md) |
| Average particles | [Raw movie walkthroughs](docs/stages/stage-7/replay.md) · [RELION inventory](docs/stages/stage-7/backend-inventory.md) · [M refinement and return](docs/stages/stage-7/m-refinement.md) |
| Run native jobs | [Settings and recipes](docs/stages/stage-6/backends.md) · [Operation profiles](docs/stages/stage-7/matrix.md) · [Measurement limits](docs/stages/stage-6/qualification.md) |
| Inspect existing work | [Detector readers](docs/stages/stage-5/detectors.md) · [Native inputs](docs/stages/stage-5/entries.md) · [Field dictionary](docs/stages/stage-5/fields.md) · [Models](docs/stages/stage-5/models.md) · [Job transfer](docs/stages/stage-5/transfer.md) |
| Work with data | [Import files](docs/imports.md) · [Measured fields and corrections](docs/measured.md) · [Revisions and selections](docs/catalog.md) · [Measured CPU workflow](docs/adapters.md) |
| Manage work | [Projects and backups](docs/projects.md) · [Jobs and recovery](docs/jobs.md) · [Resource requests](docs/stages/stage-3/execution-contracts.md) |
| Test scheduling | [Private Slurm lab](docs/stages/stage-3/slurm-lab.md) · [Operator guide](docs/stages/stage-3/operator.md) |
| Check a reconstruction | [Prepared inputs](docs/input.md) · [Numerical checks](docs/science.md) · [Recheck a saved result](evidence/M5/lineage.md) |
| Review the synthetic test design | [Fixture bounds](evidence/M0/bounds.md) · [Direct path](evidence/M4/protocol.md) · [Consistency](evidence/M4/consistency.md) · [IMOD signal](evidence/M4/weighted-plan.md) · [Density](evidence/M5/signal-plan.md) |
| Revisit earlier releases | [Stage 5 installation](STAGE_5_UBUNTU_QUICKSTART.md) · [Stage 4 installation](STAGE_4_UBUNTU_QUICKSTART.md) · [Stage 3 installation](STAGE_3_UBUNTU_QUICKSTART.md) · [Stage 2 walkthrough](STAGE_2_UBUNTU_QUICKSTART.md) · [Stage 1 installation](docs/stages/stage-1/UBUNTU_QUICKSTART.md) · [Stage 1 backends](docs/stages/stage-1/ubuntu-backends.md) |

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

## Stage 5

**0.5.0 passed independent release review on 29 December 2026 UTC.** The portable, native CPU and physical GPU runs covered 1,457 distinct applicable tests. Start with the [Ubuntu guide](STAGE_5_UBUNTU_QUICKSTART.md) and its offline nine-view transfer. The [eight entry points](docs/stages/stage-5/entries.md) distinguish the processing already established by the files from the steps that remain eligible. The [model guide](docs/stages/stage-5/models.md) includes an independent Python reader.

The release preserved 69 previous job files byte for byte through a JSON round trip. The [mixed study](docs/stages/stage-5/mixed-entry.md) reused a synthetic IMOD fit and exposed all 496 patch observations without running IMOD again. Moving the result preserved the signed coordinates, prior dose and excluded retake. A metadata-only receiver can inspect records before [relinking the images](docs/stages/stage-5/transfer.md).

The [detector controls](docs/stages/stage-5/qualification.md#detector-controls) include 273,368,090 events from one measured Falcon 4 movie. Only L1T1 supplied the measured branch of the mixed reconstruction. In the [reduced-bandwidth comparison](docs/stages/stage-4/mixed.md#what-the-structural-control-changes), the IMOD GPU difference reached 0.0978% of the CPU peak on the RTX 2080. The limit is 0.1%. The [operation matrix](docs/stages/stage-5/matrix.md) lists the qualified configurations. General bead alignment remains unverified and native RELION GPU reconstruction remains unsupported. See the [review ledger](docs/stages/stage-5/STAGE_5_DEVELOPMENT_PLAN.md#review-ledger).

## Stage 6

**0.6.0 passed independent release review on 30 December 2026 UTC.** Follow the [Ubuntu quickstart](STAGE_6_UBUNTU_QUICKSTART.md) with the separately supplied archive and checksum. The clean Ubuntu build reproduced all 487 archive members byte for byte. All 2,664 applicable tests passed across the portable, native CPU and physical GPU configurations. Both previous projects recovered through upgrade, relocation and rollback on copies. [Back up and restore a copy](docs/stages/stage-6/backends.md#upgrade-from-050) before upgrading a working project.

The [backend guide](docs/stages/stage-6/backends.md) covers 1,453 named settings across four packages. Read the per-engine evidence and [qualification limits](docs/stages/stage-6/qualification.md) for individual parameters. Delivery to a manager alone cannot establish a worker's execution or accuracy. The reports cover 919 quality fields. Read missing values and disabled branches separately from measured zeros. External MotionCor2 remains unverified. Use the [RELION CPU implementation](docs/stages/stage-6/relion.md) within its measured limits.

The [direct comparison](docs/stages/stage-6/warp.md#compare-direct-alignments) uses Warp motion correction once and fits IMOD and AreTomo3 independently on the same 31-view synthetic stack. Both fits passed on 124 projected landmarks each, with 0.290 px RMS error for IMOD and 0.435 px for AreTomo3. Warp's [native wrappers](docs/stages/stage-6/warp.md#run-a-wrapper-on-the-same-stack) preserve separate results. On measured L1T1 only the explicit reduced-bandwidth preparation passed the IMOD CPU/GPU limit. A controlled demonstration does not authorize general interchange between programs.

## Stage 7

The [0.7.0 candidate](STAGE_7_UBUNTU_QUICKSTART.md) passed [2,828 eligible installed tests](evidence/stage-7/7E/matrix5.json) and the separate RELION continuation through Python and the CLI. The two runs produced identical voxels in the joined map and both half-maps. The [qualification record](evidence/stage-7/7E/README.md) distinguishes the earlier pilot studies from the stopped clean runs. A release still requires both tutorials from empty projects through final products on suitable hardware and fresh independent sign-off.

Start with the [upgrade procedure](STAGE_7_UBUNTU_QUICKSTART.md#upgrade-from-060) before saving an STA job in a previous project. The [particle guide](docs/stages/stage-7/particles.md) explains how observations, half assignments, selections and pose edits reference earlier revisions. The [reconstruction guide](docs/stages/stage-7/reconstruction.md) describes how to recover an existing density and its usable metadata.

The [two tutorials](docs/stages/stage-7/replay.md) exercise RELION 5 on EMPIAR-10164 TS_01 and WarpTools, RELION and M on EMPIAR-10491 TS_1. The first ends with inputs for ModelAngelo. The second preserves a two-sample trajectory through the final map. See the [qualification guide](docs/stages/stage-7/qualification.md) for the 732-entry RELION inventory, measured workflows, fixture coverage and deferred modes. Keep physical multi-GPU qualification for a separate HPC run.

## IMOD

The IMOD 5.1.12 research tests showed why transform order matters. On a 512 × 512 image, translating pixel (45, 20) by (12, −8) and then rotating +90° about the image center moved it to (499, 57). Reversing the operations gives (503, 37). The first result matched Newstack. Preserve the ordered view identities, exclusions, final angles and binning alongside the aligned stack. Check the effective geometry before invoking Tilt and apply the composed transform only once. See the [measured workflow](docs/adapters.md).

## Warp

WarpTools can read a valid XF/TLT pair yet assign rows to the wrong movies if the ordering or exclusions differ. A failed import can overwrite XML. Work on a staged copy and record movie order, enabled views, image dimensions and pixel scale first. Verify the saved XML after a fresh load against the original movie identities and geometry. Warp already converts shifts to physical units. Applying the scale twice changes the result. This finding comes from standalone import tests. See the [compatibility assessment](reverse_engineer/compatibility/README.md) for the boundaries of the tested workflow.

## What stays local

This summary draws on the development handoff, stage reports and the IMOD and Warp research notes. The originals contain workstation paths and stay outside the public repository. Historical plans may refer to those files and to local evidence. Release archives, full review logs, private images, processed projects, virtual machines and third-party source trees are also excluded. The Ubuntu archive walkthrough requires a separately supplied release and checksum.
