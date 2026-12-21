# What the CPU checks establish

This summary accompanies WedgeTomo 0.2.0. Use the [quickstart](../../../STAGE_2_UBUNTU_QUICKSTART.md) to test a new installation. The final release digest, archive audit and independent review records are kept outside this archive. The full development record is in the original research checkout under evidence/stage-2. Only the synthetic calibration and miniature are included here.

## Reproducible synthetic checks

The [P1 contract](../../../docs/input.md) defines asymmetric geometry at 10 Å sampling. One of 32 exposures is excluded. One global IMOD fit drives two different CPU reconstructions of the remaining 31 images. The landmark check uses 12 objects and holds four out of the fit. Both the archived example and the development Mac calibration recovered all 12 at the expected voxels, with maximum paired distance 0 Å. Inspect example/comparison.json for per-object values and reader bounds. The [numerical guide](../../../docs/science.md) describes independent predictions and deliberate wrong answers.

The pinned 0.1.0 example originated on macOS. Saved absolute program paths record the original launch. They are never used to locate programs for a new launch. The backup contains 52 retained objects. Schema 3 adds empty role, catalog and folder tables to the restored schema 2 example. A separate generated transfer extends that copy with four-view metadata, another series, a selection with two attempts, a pinned collection, a linked volume, reference and mask, and two saved reconstruction definitions. This creates 15 jobs with 14 attempts and 94 retained files. Six temporary original paths should be missing on restore. No measured images are needed to exercise this transfer.

## Measured check on macOS arm64

In the separate research checkout, the EMPIAR-10491 TS_1 preparation contained 41 three-frame movies with evidence for gain correction, motion, prior resampling and calibration. All 44 original source hashes passed. The [measured guide](../../../docs/adapters.md) gives provenance, optical metadata attribution and the supported input fingerprints. No alignment or volume was supplied to the project fit. Both programs consumed the same immutable alignment of 41 views with zero exclusions. A second project imported the earlier external alignment and ran both readers without fitting.

| Check | Observed on the Mac | Acceptance |
|---|---:|---:|
| Signed projection agreement | 0.014847 px or less | 0.020 px |
| Aligned pixels in the interior | 0.000215 or less | 0.004 |
| IMOD maximum absolute error at ZYX (51, 238, 315) | 0.00113661 or less | 0.004 |
| RELION maximum absolute error at ZYX (74, 82, 11) | 1.288 × 10⁻⁷ or less | 0.00002 |
| Samples outside limits per reconstruction | 0 of 12,866,256 | 0 |
| Canonical exports against separate native controls | 3 identical SHA-256 values | 3 matches |

The IMOD 5.1.12 patch fit used 24 patches on each of 41 tilts, giving 984 signed observations and a reported mean residual of 0.305 nm. The fitted axis was −85.479392° from +Y. These are descriptive measurements. Each reconstruction uses 348 × 474 × 78 XYZ samples at 10 Å and center indices (173.5, 236.5, 38.5). Native IMOD perpendicular output undergoes a depth reversal and transpose. RELION 5.1.1 BASE double uses its real-space no-weight path. Each filter is tested against its own prediction. There is no adjustment to match the output and no compensation for CTF or dose. No absolute alignment accuracy, resolution or physical handedness is inferred. Other measured series can be inspected and cataloged within the [documented input contracts](../../../docs/imports.md).

## Platform boundaries

The development host ran macOS 26.2 arm64 with CPython 3.13.9. The Linux test environment used Ubuntu 24.04 amd64 under isolated QEMU software emulation on the Mac, CPython 3.12 and separate [CPU builds](../../../docs/ubuntu-cpu.md). The Linux compiler required explicit zero initialization of unused previous-reference fields in IMOD's binary models. Compiler-dependent fitted values can differ across platforms. Numerical limits are unchanged. Run the integration suite on every new installation and retain the report. The verification covers neither a physical Ubuntu workstation nor WSL. GPU paths remain unverified.
