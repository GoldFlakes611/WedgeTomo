# Measured single-axis data · v1

Use a four-view synthetic example to inspect a measured-format record without creating a project or launching a reconstruction. Run this from the installed source tree.

```bash
M=$(mktemp -d)
python scripts/miniature.py "$M/sample"
wedge inspect-measured "$M/sample/aligned/series.json" --assets "$M/sample/aligned"
```

Expect `wedge.measured/1`, four view IDs in section order and eight verified dependencies. Without `--assets`, the command checks the record alone. With it, the command checks file hashes, stack and volume headers, finite samples and ordered plane digests on a stable local disk. Use a trusted `--sha256` to detect changes to metadata including plausible substitutions of angle signs, shifts, identities or history. An internally consistent new assertion cannot be authenticated from the record itself. Inspection cannot establish the accuracy of an estimator or eligibility for a new job.

The [typed model](../src/wedgetomo/measured.py) defines the schema. For experimental data see [TS_1 processing and starting records](adapters.md) and the [qualification summary](../evidence/stage-2/A7/qualification.md). The full research checkout retains the separate experimental example under `evidence/stage-2/A1/TS_1.json`. It requires the original checkout's files. Its JSON digest is `e533187538a1ccb72c99315fe189c9d736a007f7f23e690a911bbafca4779dfd`.

## Field dictionary

All fields must be supplied. Nullable measurements use JSON null for unknown or unavailable. Zero is a value. Reject extra fields, duplicate keys, nonfinite numbers and unsupported versions. A file reference always has a canonical root-relative path and lowercase SHA-256 of original bytes. Keep the JSON under 16 MiB. Source movies, gain and stack require distinct file paths and content hashes. No volume can reuse those files or their renamed copies. Independent volumes can agree byte for byte at different paths.

| Record | Interpretation |
|---|---|
| profile, series_id | Literal wedge.measured/1 and series identity. View IDs are scoped to that series. P1 retains its original parser and serialized bytes. |
| acquisition | Original detector width and height, calibrated sampling, voltage in kV if known, nominal tilt axis in degrees counterclockwise from +Y and native metadata. |
| sampling | Å/px with origin measured, derived, assumed or override and a source asset. Explain derived values and assumptions. Overrides require prior sampling and reason. The original source remains available. |
| binning, binned_angpix, prepared_xy | Integer bin from detector to summed pixels, intermediate pitch, then width and height after optional centered resampling to the series sampling. Preserve field of view to within one output sample per axis for even-size rounding. No off-center crop. |
| stack, stack_xy | Ordered full stack and final width and height including any centered reframe during alignment. Little-endian float32 MRC, orthogonal XYZ axis mapping, zero starts and origin, no extended header. Stack sections are views, never specimen depth. |
| views | One row per plane including excluded rows. Unique id, zero-based dense section, one-based dense acquisition, unique movie and frame count. Nominal and effective degrees are equal in v1. Repeated angles allowed. Null exclusion means included, otherwise record a reason. plane_sha256 hashes row-major little-endian float32 samples. |
| pre_exposure_e_A2, dose_evidence | Cumulative electrons per Å² before exposure, nondecreasing in acquisition order. Require evidence together with a value. |
| ctf | Optional estimated defocus U and V in Å and astigmatism angle in degrees modulo 180 in the current image frame, with evidence. Estimates do not imply correction. |
| fit, transform | Optional global rigid fixed-tilt estimate with fitted axis, method, producer, observation count, mean residual in nm, tracks, native transforms and diagnostics. Require a transform per view if estimated. Reject local, scale, shear, reflection and varying-axis models. |
| applied, gain, motion | Ordered subset of gain, motion, resample, alignment. Include gain file and motion evidence exactly when applied. Multi-frame movies require motion history. An estimated alignment can be unapplied. A baked alignment must never be applied again. dose_weighted and ctf_corrected must both be false. |
| coordinates, defocus_hand, physical_hand | Right-handed numerical coordinates by definition. Separate optional defocus-gradient sign and physical hand assessments require method, sign relative to that method's reference, evidence and correction. Only uncorrected assessments supported. Unknowns remain null. |
| volumes | File, XYZ dimensions, Å per voxel, producer, weighting, exact parent stack digest and ordered included IDs. Same XY dimensions and sampling as aligned stack. Stored ZYX. |
| provenance | Additional native inputs, commands, settings and evidence by digest. Preserve external files separately. |

## Coordinate calculations

Increasing columns, stored rows and depth are +X, +Y and +Z. Zero-based center is (N−1)/2 on each axis. For an input index p subtract the prepared center, apply the row-major 2×2 matrix, add shift_px, then add the output center. Positive rotations take +X toward +Y. The matrix rotates by minus the fitted axis angle. Transform.forward and inverse operate on centered pixels. View.project_A maps centered specimen Å to aligned detector Å using (x cos θ + z sin θ, y). Divide by sampling and add output center for detector indices. No display flip.

TS_1 uses gain operation 6, motion-corrected sums at bin 6, cosine low-pass, centered interpolation and normalization at 10 Å/px, then one composed transform with zero fill and taper 8. [Processing details](adapters.md) include filtering, residual limits and source attribution. MDOC dose zeros were uninformative. Pre-exposure and defocus are derived reader metadata from [Alister Burt 2024, CC BY 4.0](https://zenodo.org/records/11398168), converted to Å and rotated into the aligned frame. The STAR hand field does not establish physical hand.

## Extension boundaries

This record represents one measured series and its associated scientific evidence. Versioned datasets, alternate selections and independent role relationships belong in the project catalog. References, masks, particles, poses and refinement half-sets require their own revisions and frame relationships. They cannot be added as arbitrary extension keys. Other future profiles must explicitly represent tilt adjustments, local fields, crops, corrected pixels and other supported frames. The original [P1 import](input.md) remains separate.
