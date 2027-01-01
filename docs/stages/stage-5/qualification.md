# What the 0.5.0 profiles cover

Use the [Ubuntu guide](../../../STAGE_5_UBUNTU_QUICKSTART.md) for installation. Choose a [detector reader](detectors.md) to inspect pixels or a [scientific entry](entries.md) to verify a processing state. A native file can establish an alignment while leaving the earlier optical estimates unknown. Run the relevant operation preview before using it.

## Records and transfer

* The [94-field dictionary](fields.md) covers ten groups. Each field request identifies the source, scope, units, convention and validity. Keep uncertainty, rejection and missing information with the values. A selective lookup skips unrelated arrays. Use `wedge metadata validate` for a complete file check.
* The [format and independent reader](models.md) cover legacy and named models, including spatial and temporal grids, trajectories, sparse observations, defocus and weighting. Unknown revisions can be preserved. Evaluation and dependent operations require a supported model. A coordinate transformation in one direction need not have a supported inverse.
* The two small examples in `tests/fixtures` are synthetic. The compatibility study also used 29 closed geometry jobs and 40 mixed jobs from 0.4.0. The legacy reader and the new installation preserved the original file bytes, full exports and projection identities. The mixed project had 298 managed artifacts, two declared omissions and 1,438 view mappings. [Upgrade a copy](migration.md) to keep original IDs or [transfer one result](transfer.md) to create new local IDs with the original lineage.
* The [nine-view exercise](../../../STAGE_5_UBUNTU_QUICKSTART.md#transfer-a-native-result-to-a-second-project) uses an exact quarter turn and one excluded exposure. The [mixed example](mixed-entry.md) uses a separate synthetic 31-section alignment with 496 patch observations. The mixed study also contains measured images. Neither project history nor a transfer implies an unknown optical correction or allows alignment to be applied twice.

## Detector controls

| Material | Check | Boundary |
|---|---|---|
| Synthetic MRC and TIFF | 120 volume cases across modes, byte orders and axes, 24 TIFF combinations and 16 gain controls. Separate tests exercise assembly, missing calibration and invalid files. | Only the [listed layouts](detectors.md#interpretation) and explicit calibration conventions. |
| EMPIAR-11198 L1T1 | Two ten-frame TIFF movies with independent [gain and pixel checks](detectors.md#l1t1-gain-in-stored-tiff-coordinates). The [mixed workflow](../stage-4/mixed.md) uses the center 512² of each of 540 frames in one 54-exposure series, 4.265 Å/px. | Transpose the original gain and reverse both axes for stored TIFF rows. Keep the nominal 2.19 e⁻/Å² per tilt separate from the MDOC zeroes. No absolute hand, accuracy or resolution claim. |
| EMPIAR-10814 TS_43 | Ten original TIFF pages, dose and acquisition evidence. | 2.75 Å/px for the raw movie. Do not use the MDOC value of 9.92 Å as the raw pitch. No DM4 gain application or reconstruction claim. |
| EMPIAR-12454 TS_025 | All 61 original corrected MRC sections and section identities at 2.414 Å/px. | The available 51-row alignment belongs to a different preparation. No substitution or inferred exposure history. |
| EMPIAR-13353 Falcon 4 | One compression 65001 movie. 1,148 frames, 273,368,090 electrons. Fixed groups of 40 end with 28 frames. The native, 2× and 4× controls matched 87 RELION group images and ten sampled IMOD images. | No tilt-series, calibrated exposure or Warp detector claim. The supplied gain has a different date and 86 zero pixels. A nominal 60 e⁻/Å² and a recorded 19.212915 e⁻/pixel are different observations. |

The measured files and third-party executables are external. Only L1T1 was used for the measured branch of the mixed reconstruction. An EER count image alone cannot supply tilt geometry or application history.

## Native results and execution

The [eight starting points](entries.md#eight-starting-points) each have verified, incomplete and conflicting examples. The native checks below cover seven pinned third-party layouts. A separate `wedge-applied-1` record describes already applied geometry. Counts include each supplied or generated intake ledger. Reopening an export with its producer or native reader is a separate qualification step. Ordinary import does not launch those programs.

| Original package | File count | Evidence and limits |
|---|---:|---|
| IMOD 5.1.12 XF and TLT | 4 | Stack and one forward rigid row and angle per exposure. Preserve the original order and origin. |
| IMOD 5.1.12 patch fit | 25 | Original stack, controls, composed transforms, logs and tracks. Patch observations constrain a global fit. |
| AreTomo3 2.2.2 | 16 | Command 1 global layout with exact odd and even partners, ALN, acquisition ranks and sign convention. Excludes local coefficients and recovery of the coupled WBP from the fit alone. |
| WarpTools 2.0.0dev41 CTF | 68 | Settings, per-view XML and corresponding corrected sums. Estimates retain principal values, azimuth and phase. |
| WarpTools 2.0.0dev41 motion | 229 | Three-knot global trajectory, per-frame samples, calibrated movies and parity images. No reconstruction of raw pixels from a sum. |
| WarpTools 2.0.0dev41 tilts | 71 | Matching TOMOSTAR, XML, settings, alignment and named images. Check enabled views and the half-pixel offset convention. |
| RELION 5.1.1 e7823d2 | 36 | CPU aligned-stack profile, original section ledger, optics, ordered projection rows and each view file. The continuation used 33,554,432 volume samples with no second resampling. |

The [operation matrix](matrix.md) distinguishes 17 fully supported configurations, one unverified general bead fit and one unsupported native RELION GPU route. The inventory of 1,331 tool-scoped option names from 54 help, source and manual references is a discovery aid. Only the explicit operation configurations have execution evidence. Preserve the [Stage 4 build and device limits](../stage-4/qualification.md), including the rejected L1T1 unfiltered and narrow-taper trials. GPU measurements used one 8 GiB RTX 2080 under Ubuntu on WSL 2. No production cluster qualification is implied.

## Cost of inspection

For four revisions of 5, 30 and 100 generated series, routine publication listings read zero model-array blocks. A one-series lookup reads three. Full audits read 28, 128 and 408 blocks respectively, with 12, 62 and 202 distinct blocks. During development on the reference workstation the median warm list for 100 series took 3.44 ms, one lookup 6.55 ms and peak RSS reached 111.6 MiB. The earlier 0.4.0 list included a full model audit. Times cover lightweight metadata only. A full integrity check, native processing and reconstruction throughput are different workloads.

To measure the same workload, choose a fresh local directory with sufficient capacity. Use the installed package with one math thread.

~~~bash
work=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python scripts/stage4/branch_scale.py > "$work/branches.jsonl"
python scripts/stage5/check_scale.py "$work/branches.jsonl"
~~~

Keep the results while investigating an overrun. [Space estimates and recovery](../../../STAGE_5_UBUNTU_QUICKSTART.md#import-capacity-and-recovery) distinguish immutable managed files, writable analysis copies and temporary native working data.
