# Prepared calibration series v1

This release is a synthetic interoperability experiment. It requires known landmark geometry and prepared global fiducial tracks. Do not substitute a microscope dataset. No automatic tracking or motion correction is performed.

```sh
work=$(mktemp -d)
export WEDGE_HOME="$work/home"
python scripts/phantom.py "$work/input"
wedge project create "$work/project"
wedge import "$work/project" "$work/input"
wedge revisions "$work/project"
# Substitute the revision printed by import
wedge revisions "$work/project" REVISION
```

The generated directory is the example. Only two ordinary private files are read. Both are copied byte-for-byte. Add --track-source to record optional absolute external pointers for subsequent availability checks in project open. By default these paths are omitted for portability and privacy. Evidence is retained under objects/REVISION. An import always creates a new immutable revision. An exposure's project identity is (prepared revision, supplied id). Connections preserve that identity across jobs. The series label is not a key. A backend's local name P1 never supplies identity. Unrelated sidecars are ignored.

## Required fields

- raw.mrc is a little-endian mode 2 image stack, 32 sections × 160 rows × 160 columns, MRC2014 version 20141, no extension, zero reserved fields and IMOD flags, finite values. Orthogonal axes 1/2/3, zero starts, origin and rotation, ispg 0, grid 160/160/1, 10 Å spacing. Third axis enumerates views, not physical specimen depth. Statistics are informational. A per-plane SHA-256 covers 160 × 160 float32 values in row-major order.
- bundle.json is UTF-8 up to 1 MB. Strict JSON numbers, no numeric strings, duplicate keys, nonfinite values, unknown fields or guessed defaults. schema_version 1, series label, pixel_A 10, axis_deg 0, frame right-handed-y-up. Series and exposure identifiers start with an ASCII letter, then up to 47 letters, digits, underscores or hyphens. Exposure IDs must be distinct ignoring case and avoid STAR control prefixes, aligned and volume.
- history must be exactly ["motion_corrected"]. The phantom represents prepared pixels. No prior alignment, CTF correction, dose weighting, deformation, binning or crop. optics gives voltage_kV 300, cs_mm 2.7, amplitude_contrast 0.1, hand −1 (defocus slope, independent of coordinate handedness). Values describe a synthetic instrument and are required for the shared two-reader profile. No CTF estimation or correction. Only instrument and note are optional nonblank text fields, up to 512 characters each. Null or absent means unknown. The original distinguishes omission from explicit null.
- views contains 32 objects in arbitrary order. Each gives id, section and acquisition (independent zero-based permutations), angle_deg, pre_exposure_e_A2 (0…10000 electrons/Å² increasing strictly by acquisition), defocus_A (positive isotropic underfocus up to 10⁶ Å), sha256 (distinct lowercase digest), tracks_px, exclusion. Specify null exclusion for kept views and a nonblank reason for the excluded repeat. Nominal angles can repeat. Never join on angle or row number.
- selection gives exactly 31 included IDs in increasing angle order −60° through +60° every 4°. The other exposure repeats a nominal angle. Every companion file uses this order. This is a separate role from acquisition and from section.
- landmarks_A contains twelve known specimen XYZ triples in Å. First eight define a zero-centroid fiducial set, last four are noncoplanar holdouts. Keep absolute coordinates within (620,700,250) Å, distinct y bands ≥110 Å apart, holdout scalar triple product magnitude >10⁶ Å³. Provide eight corresponding detector (column,row) pairs per exposure in tracks_px, zero-based sample centers. They must agree to 0.00001 pixel with the known projection plus one integer translation up to ±5 pixels on each axis. Raw minima for all twelve beads must agree within 0.6 pixel per axis. This target requires unambiguous, dark isolated markers. The solver receives only the prepared tracks, images and angles.
- x increases with detector column, y with detector row (physical up), positive z completes the right-handed frame. Detector center (79.5,79.5) px, specimen zero at sample indices (79.5,79.5,31.5). At tilt θ the aligned detector coordinates equal (79.5 + (x cos θ + z sin θ)/10, 79.5 + y/10). [Predeclared bounds](../evidence/M0/bounds.md) cover native decoding and cross-engine measurements.

For an invalid import, correct the source or obtain an unambiguous export and import again. A failed import cannot publish a subset. A digest verifies identity against the supplied manifest. It cannot authenticate an intentionally rewritten, internally consistent manifest. Geometry checks are additional independent constraints.

## Verification on reopen

The Python service `series.import_bundle(project, folder, track_source=False)` requires a Boolean for its optional source audit. The CLI flag is opt-in. When inspecting a prepared revision, Wedge checks the catalog against the managed manifest if available. A conflict is an error. If that file is unavailable, the display carries a warning and lists artifact states. A fresh alignment, reconstruction or numerical comparison requires both verified originals. Missing optional external paths do not prevent use of retained managed copies.
