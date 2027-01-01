# Stage 4 delivery report

**Local 0.4.0 delivery · 25 December 2026 UTC · G0–G8 passed.** No publishing or remote Git operations. See the [review ledger](STAGE_4_DEVELOPMENT_PLAN.md#6-review-ledger) for historical decisions, the one G3/G4 reset and all counts. The [previous progress report](../../../evidence/stage-4/G8/resume-20261224T2215Z/pre-resume-report.md) is preserved as a snapshot. Its links are relative to this directory.

## Install and recover

Use the [Ubuntu quickstart](../../../STAGE_4_UBUNTU_QUICKSTART.md) with the [local archive](../../../dist/wedgetomo-0.4.0.tar.gz) and [separate checksum](../../../dist/wedgetomo-0.4.0.tar.gz.sha256). Source `32f373e8af22a7bb1e99a232936e4fcf3a0a7666`, 18,101,244 bytes, SHA-256 `ffcae410308d25c37cc96c8c6df11f6d5435e3e4ecfe6e97f8cf57ffcc740924`. The [build](../../../evidence/stage-4/G8/resume-20261224T2036Z/pack1.log) includes 245 allowlisted files, 59 synthetic files and the manifest. No measured movies, dependencies or private projects are bundled.

Stop active jobs. Back up with the old CLI, restore into a fresh directory and [preview the upgrade](metadata.md#project-upgrade-and-recovery). Older clients cannot open schema 6. Keep the pre-upgrade backup. The [offline exercise](../../../evidence/stage-4/G8/resume-20261224T2215Z/clean1-offline.json) verified 52 files and retained 50, with the expected missing external original and zero separation between landmark peaks. The [migration](../../../evidence/stage-4/G8/resume-20261224T2036Z/migrate-archive1.log) preserved all three revisions and the same 31 views. Use the [reader](metadata.md) to inspect a snapshot on a machine without its producers.

## What the experiment covers

1. Use the [entry guide](intake.md) and [Warp settings](warp.md) for the exact inputs. The [mixed recipe](mixed.md) starts with synthetic movies and 54 L1T1 movies from EMPIAR-11198. It fits IMOD patches and AreTomo3 global geometry on each series. The original selection pins IMOD for the synthetic series and AreTomo3 for L1T1. The [second selection](mixed.md#saved-choices-and-recovery) switches both and drops the first synthetic view while retaining its dose.
2. The old preview becomes stale but the saved job keeps its original pins. IMOD on CPU and GPU and RELION on CPU consume identical images from that choice. Removing a generated input and cancelling one member exercise [partial results and selective retry](services.md#validation-and-recovery). The successful sibling stays intact.
3. Run the [separate controls](geometry.md#run-the-two-controls) for IMOD P1 fiducials and for Warp CTF correction and dose weighting on original movie sums. The general bead service is unverified. AreTomo3 produces its own coupled reconstruction. It does not demonstrate reuse of an external fit.

## Tests on the extracted archive

All commands used Ubuntu 26.04.1 under WSL 2 with Python 3.12.16. The [working record](../../../evidence/stage-4/G8/resume-20261224T2215Z/README.md) includes commands, scratch locations, storage samples, worker evidence and numerical limits. Initial discovery reported a busy board due to host headroom or pressure. The [repeat](../../../evidence/stage-4/G8/resume-20261224T2215Z/ready2.log) cleared all 19 profiles with unchanged settings.

| Check | Result |
|---|---|
| [Static checks](../../../evidence/stage-4/G8/resume-20261224T2036Z/release-core1.log) and [minimal install](../../../evidence/stage-4/G8/resume-20261224T2036Z/minimal1.log) | Ruff and formatting passed. Mypy passed 124 source files. The installed matrix matched. |
| [Portable](../../../evidence/stage-4/G8/resume-20261224T2036Z/portable-archive1.log) and [CPU](../../../evidence/stage-4/G8/resume-20261224T2215Z/cpu1.log) | 1,090 passed with 40 skips, then 1,122 passed with eight physical skips. Both excluded 145 cases under the scientific policy. CPU warnings concern a NumPy dtype deprecation. |
| [IMOD GPU](../../../evidence/stage-4/G8/resume-20261224T2215Z/p1release1.log) and [Warp](../../../evidence/stage-4/G8/resume-20261224T2215Z/warp1.log) | All eight physical cases passed, bringing the total to 1,130 distinct scoped tests. The CPU control skipped in GPU mode passed in CPU mode. |
| [Synthetic P1](../../../evidence/stage-4/G8/resume-20261224T2215Z/p1release1/points.log) and [4 Å control](../../../evidence/stage-4/G8/resume-20261224T2215Z/geometry1/volumes.log) | All 12 P1 landmarks at expected voxels. The 4 Å IMOD CPU/GPU peak and RMS ratios were 0.0003674 and 0.0000511. [Corrected Warp](../../../evidence/stage-4/G8/resume-20261224T2215Z/geometry1/optical.log) held-out landmarks within one voxel on both fits. [Ten offline transfers](../../../evidence/stage-4/G8/resume-20261224T2215Z/geometry1/relocation.log) passed. |
| [Mixed replay](../../../evidence/stage-4/G8/resume-20261224T2215Z/mixed1/physical.json) | All [540 measured frames](../../../evidence/stage-4/G8/resume-20261224T2215Z/mixed1/detector.log) matched. [Seven GPU operations](../../../evidence/stage-4/G8/resume-20261224T2215Z/mixed1/device.jsonl) had distinct workers. [Four direct CPU repeats](../../../evidence/stage-4/G8/resume-20261224T2215Z/mixed1/native.json) matched every voxel. The measured IMOD GPU/CPU peak was 0.000977668 and RMS was 0.0000999114 relative to CPU peak, within 0.001 and 0.0002. |

The [disk monitor](../../../evidence/stage-4/G8/resume-20261224T2215Z/README.md#transfer-monitor-interruption) exited 1 during receiver cleanup. The transfer worker continued. Separate monitoring and [receipt checks](../../../evidence/stage-4/G8/resume-20261224T2215Z/receipts.log) confirmed all 20 mixed transfers and removal of the disposable project.

## Independent release decision

[Review 1/5](../../../evidence/stage-4/G8/round-1/review.md) passed at 00:08:13 UTC on 25 December. The [independent mixed replay](../../../evidence/stage-4/G8/round-1/mixed.status) and [20 offline relocations](../../../evidence/stage-4/G8/round-1/transfers.status) each returned zero for both the child and monitor. The reviewer reconciled 26 members and 2,563 asset references. All [104 review receipts](../../../evidence/stage-4/G8/round-1/receipts.sha256) verified. The initial [restore check](../../../evidence/stage-4/G8/round-1/p1.log) assumed an incomplete directory could contain no database. The [corrected check](../../../evidence/stage-4/G8/round-1/p1retry.log) confirmed the documented behavior. An incomplete copy had no live marker or seal and registration was refused.

The [voxel calculation](../../../evidence/stage-4/G8/round-1/voxel.log) traces L1T1 sample XYZ (198, 385, 17) to approximately (1994.45, 1916.37) px on frame 0 of M053. The offline metadata and native geometry agree. This is one contributing ray in a filtered reconstruction. See the [reviewer cleanup](../../../evidence/stage-4/G8/round-1/cleanup.log), [installation cleanup](../../../evidence/stage-4/G8/resume-20261224T2215Z/cleanup-install.log) and [wheel cleanup](../../../evidence/stage-4/G8/resume-20261224T2215Z/cleanup-wheels.log).

## Limits and continuation

- [Build matrix](matrix.md) and [physical device checks](gpu.md) apply to the qualified Ubuntu 26.04.1 WSL 2 installation with an RTX 2080, driver 610.88. RELION 5.1.1 tomography uses CPU. The Slurm experiments used simulated devices. Other boards, builds and production schedulers need separate verification.
- [L1T1](mixed.md#what-the-structural-control-changes) passed G7 only with the explicit reduced-bandwidth profile. The unfiltered and narrower-taper controls exceeded the 0.001 peak limit and remain rejected. No absolute hand, resolution, defocus hand or alignment accuracy follows from this measured comparison. The 2.19 electrons/Å² per tilt comes from deposit metadata, with an equal allocation across frames.
- [Scale measurements](mixed.md#storage-and-timing-on-the-qualification-workstation) cover generated metadata at 5, 30 and 100 series. Single-member access read three blocks at each size. The separate native project required about 8.89 GB. Repeated view and asset descriptions drove database plus snapshot storage above 1 MB per series. Treat this as a planning advisory.
- For a separately authorized [Stage 5](../stage-5/STAGE_5_DEVELOPMENT_PLAN.md), start from the accepted profiles and [qualification limits](qualification.md). Investigate metadata cost, broader parameter ranges, additional detector preparations, local mappings and conversion routes separately. Keep automatic lossy dispatch disabled and retain the original numerical bounds. No Stage 5 work started.

## Checklist copy

The [reusable original](STAGE_4_DELIVERABLES.md) stays blank. The [scientific boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) govern all rounds. See [verified prerequisite hashes](../../../evidence/stage-4/G8/resume-20261224T2215Z/prerequisites.log) and [prior release receipts](../../../evidence/stage-4/G8/resume-20261224T2215Z/previous.log).

### Common checks

- [x] Apply the [dependency procedure](STAGE_4_DEVELOPMENT_PLAN.md#dependency-setup-and-verification) to newly discovered requirements. Download, build and install missing tools, documenting any binary-only exceptions. [PASS](../../../evidence/stage-4/G8/resume-20261224T2215Z/wheels.sha256)
- [x] Verify each prerequisite with a functional test before dependent work. Retain source and build details, expected and observed outputs and GPU evidence where applicable. Recheck changed dependencies. [PASS](../../../evidence/stage-4/G8/resume-20261224T2215Z/ready2.log)
- [x] Identify the exact candidate, input digests, builds, hardware, commands and disposable test location. [PASS](../../../evidence/stage-4/G8/resume-20261224T2215Z/start.log)
- [x] Record prerequisites, expected results, conventions and tolerances before measuring. Include negative controls and skipped checks. [PASS](../../../evidence/stage-4/G8/resume-20261224T2036Z/protocol.md)
- [x] Preserve source files, immutable revisions, prior consumers, native evidence and earlier releases. [PASS](../../../evidence/stage-4/G8/resume-20261224T2215Z/clean1.log)
- [x] Obtain fresh independent verification for each gate and focused re-review after material fixes within its remaining rounds. Update plan section 6. [PASS](STAGE_4_DEVELOPMENT_PLAN.md#6-review-ledger)

### G0 · Baseline

- [x] Reproduce portable and CPU controls. Inventory missing datasets and verify baseline dependencies with reproducible setup and test logs. [PASS](../../../evidence/stage-4/G0/r4/review.md)
- [x] Record operation ownership, actual installed versions and source discrepancies. Resolve the in-scope RELION CUDA question with evidence. [PASS](../../../evidence/stage-4/G0/r4/review.md)
- [x] Freeze asymmetric, measured, EER and failure protocols with independent expectations. [PASS](../../../evidence/stage-4/G0/r4/review.md)

### G1 · Metadata

- [x] Benchmark SQLite (.wtmd) and JSON + NPZ under section 3. Record both results, independent review and the decision before freezing the format. [PASS](../../../evidence/stage-4/G1/production-r10/review.md)
- [x] Publish one standalone snapshot per published scientific job revision. Check immutable retries, partial results, interruption recovery and digest agreement. [PASS](../../../evidence/stage-4/G1/production-r10/review.md)
- [x] Independently inspect, validate, export JSON and transfer a multi-series alignment without its source project. Check missing assets, corruption and incompatible versions. [PASS](../../../evidence/stage-4/G1/production-r10/review.md)
- [x] Document and round-trip every applicable record in plan section 3. Evaluate global and nonuniform local mappings without producer software. [PASS](../../../evidence/stage-4/G1/production-r10/review.md)
- [x] Demonstrate migration rollback, backup, relocation, old-client behavior, missing assets and corrupt-block detection. [PASS](../../../evidence/stage-4/G1/production-r10/review.md)
- [x] Prove native edits cannot change canonical history and unrelated arrays remain unloaded. [PASS](../../../evidence/stage-4/G1/production-r10/review.md)

### G2 · Services

- [x] Verify discovery, resolved parameters, versioned JSON and read-only preview via Python and CLI. [PASS](../../../evidence/stage-4/G2/r15/review.md)
- [x] Exercise all four statuses, per-field consequences, mixed batches and late checks. Match generated matrix entries. [PASS](../../../evidence/stage-4/G2/r15/review.md)
- [x] Block stale, ambiguous and incompatible requests before dispatch. Detect cycles and missing roles. [PASS](../../../evidence/stage-4/G2/r15/review.md)

### G3 · Entry points

- [x] Verify MRC and TIFF movies separately, including gain orientation, frame identity and malformed inputs. [PASS](../../../evidence/stage-4/G3/post-reset/round-1/review.md)
- [x] Decode real EER with independently checked grouping, sampling, exposure and remainder behavior. [PASS](../../../evidence/stage-4/G3/post-reset/round-1/review.md)
- [x] Validate corrected views, unaligned stacks and global aligned inputs with explicit identities and no repeated transform. [PASS](../../../evidence/stage-4/G3/post-reset/round-1/review.md)
- [x] Inspect, export and relocate standalone and linked tomograms. Reject unsupported provenance assumptions. [PASS](../../../evidence/stage-4/G3/post-reset/round-1/review.md)

### G4 · Physical execution

- [x] Verify device assignment, visibility, memory accounting and independent activity traces. Detect CPU fallback. [PASS](../../../evidence/stage-4/G4/verification-136cbf7/review.md)
- [x] Exercise two-project contention, CPU coexistence, hidden devices, pressure, telemetry loss, cancellation and restart. [PASS](../../../evidence/stage-4/G4/verification-136cbf7/review.md)
- [x] Confirm cleanup before reuse. Keep Slurm simulations distinct from physical evidence. [PASS](../../../evidence/stage-4/G4/verification-136cbf7/review.md)

### G5 · Preprocessing

- [x] Verify Warp motion and assembly against known shifts, independent sums and measured controls. [PASS](../../../evidence/stage-4/G5/round-1/review.md)
- [x] Check CTF estimates, hand, units, exposure and weighting. Preserve unweighted results and reject repeated corrections. [PASS](../../../evidence/stage-4/G5/round-1/review.md)
- [x] Verify applicable GPU preprocessing and distinguish the wrapper from its worker. [PASS](../../../evidence/stage-4/G5/round-1/review.md)

### G6 · Geometry and volumes

- [x] Verify IMOD bead and patch fits, AreTomo3 global fits and exact stack partners, exclusions and ordering. [PASS](../../../evidence/stage-4/G6/round-1/review.md)
- [x] Reload staged Warp metadata and test original identities, physical offsets and sampling. Demonstrate Warp and AreTomo3 reconstruction. [PASS](../../../evidence/stage-4/G6/round-1/review.md)
- [x] Compare RELION CPU and qualified GPU reconstruction from identical geometry and views. Check IMOD tilt-gpu and applicable RELION GPU capabilities. [PASS](../../../evidence/stage-4/G6/round-1/review.md)
- [x] Verify corrected and uncorrected paths, landmarks, orientation and physical bounds. Detect refits and double application. [PASS](../../../evidence/stage-4/G6/round-1/review.md)

### G7 · Combined workflows

- [x] Reproduce the section 1 demonstration with distinct per-series choices, measured data and synthetic round trips. [PASS](../../../evidence/stage-4/G7/round-1/review.md)
- [x] Test changed preferences, old pins, failed siblings, partial results, cancellation, retries and successful result reuse. [PASS](../../../evidence/stage-4/G7/round-1/review.md)
- [x] Report independent native and measured checks, negative controls and 5/30/100-series scale results. [PASS](../../../evidence/stage-4/G7/round-1/review.md)

### G8 · Delivery

- [x] Pass applicable typing, portable, CPU, GPU and integration checks with each environment identified. [PASS](../../../evidence/stage-4/G8/resume-20261224T2215Z/README.md)
- [x] Verify archive checksum, clean installation, CPU-only diagnostics and mixed CLI replay outside the checkout. [PASS](../../../evidence/stage-4/G8/resume-20261224T2215Z/README.md)
- [x] Deliver guides, recipes, matrix, evidence, remaining limitations, independent release review and Stage 5 handoff. [PASS](../../../evidence/stage-4/G8/round-1/review.md)
