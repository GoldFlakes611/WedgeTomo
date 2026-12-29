# Bring existing results into a project

Start with the files a researcher still has. WedgeTomo can inspect them before creating a project. It stores a verified entry as a new intake job without running the original producer. The same reader checks files copied back out. Use [detector inspection](detectors.md) for a detector header, event group or gain calculation. Use [snapshot transfer](migration.md) for an existing WedgeTomo result.

## Try the small example

Run these commands from the extracted distribution with the [Stage 5 environment](../../../STAGE_5_UBUNTU_QUICKSTART.md) active. Use a fresh directory. This example needs no external tomography programs or GPU.

~~~bash
work=$(mktemp -d)
export WEDGE_HOME="$work/registry"
wedge project create "$work/project"
python scripts/stage5/entry_demo.py "$work/example" --project "$work/project"
wedge intake inspect "$work/example/restored/intake.json"
wedge intake schema > "$work/schema.json"
~~~

The script writes nine asymmetric projections, IMOD XF and TLT files and the complete acquisition ledger. It previews and publishes the entry, exports it, then compares both assessments. The result has eight selected views. The first acquisition at 0° was retaken. Its 1.5 e⁻/Å² still contributes to all later priors. On the first stored section, the marker at (41,25) moves to (28,20) px. Apply a clockwise quarter turn in the declared X,Y coordinate system about (31.5,31.5), then add (3,−2) px. Coordinates count from pixel center zero, X toward increasing column and Y toward increasing stored row.

For your own files, replace the example path below. The file digest covers the complete file, including its header. The plane digest covers contiguous little-endian float32 samples in stored row order. Enter the measured calibration, detector convention, producer profile and exact exposure identities. Never pair projections by sorted angle alone.

~~~bash
request="$work/example/original/intake.json"
wedge intake inspect "$request"
wedge intake preview "$work/project" "$request" > "$work/preview.json"
receipt=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$work/preview.json")
wedge intake execute "$work/project" "$request" --expect "$receipt" > "$work/result.json"
file="$work/project/$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata_snapshot"]["path"])' "$work/result.json")"
wedge intake export "$file" "$work/out" --assets "$work/project" --preview
wedge intake export "$file" "$work/out" --assets "$work/project"
wedge metadata field "$file" alignment.transform --series signed-angles --view v09
~~~

Each execution assigns a new revision. For a ledger kept separately, use the same `--assets DIRECTORY` on inspect, preview and execute. The `--expect` receipt identifies the selected project, inputs and current reader. Save with `--save` for later execution. A change to an input requires an updated ledger and a new import. Keep the earlier revision.

The Python equivalents are `intake.inspect(file, assets=directory)`, `intake.preview(project, file, assets=directory)` and `intake.ingest(project, file, assets=directory, expected=preview["receipt"])`. They take `pathlib.Path` arguments. For export use `intake.export_native(snapshot.read(file), project, destination, series=series)`. Specify the series for a multi-series result.

## Read the decision

`wedge.entry-report/1` separates selected views, measurements, applied operations, history and limits. The report is an offline scientific assessment. A named engine's preview checks the actual capabilities, shape, settings, runtime and free space before use.

| Status | Meaning and next step |
|---|---|
| verified | Inspect `stage`, `eligible`, `blocked` and `issues`. The latter can identify historical information that remains unavailable. |
| incomplete | Supply missing fields or locate the named partners. A readable request is retained under `submitted` for inspection. |
| contradictory | Correct a conflicting field, section identity, sampling, setting or file. Recheck digests against the original files. |
| unavailable | Resolve the reported read or codec problem, or use detector inspection for standalone EER. |

The CLI emits JSON and returns a nonzero status for all but verified entries. An incomplete report never creates an executable product. A complete entry can still have no supported continuation. A rejected request cannot advance by changing its stage label.

## Eight starting points

The [original intake guide](../stage-4/intake.md) describes `wedge.intake/1` and portable image layouts. Its ordinary stacks require every original section. `wedge.intake/2` adds a required `native` object for the profiles below. Both versions use an explicit `source` and `series` ID. Each original exposure has its own ID, zero-based section, one-based acquisition rank, tilt in degrees, exclusion or null, pre-exposure and exposure in e⁻/Å² or null. Keep the full exposure ledger even when a native file contains only the selected sections.

| What you have | Required evidence | Verified use and limit |
|---|---|---|
| Raw movies | Ordered frame IDs, detector pitch, orientation, gain operation and dose allocation | Preview motion with a calibrated movie and frame doses. An isolated EER stream can establish event totals, without establishing tilt geometry. |
| Corrected images | Distinct view files and plane hashes, declared gain and motion history, unweighted and no CTF applied | Assemble selected images. Supply optics and exposure evidence for CTF estimation. |
| CTF estimates | Warp per-view fit, settings and the exact corrected averages | Attach the estimates. The measured underfocus does not establish correction, a defocus gradient or specimen hand. |
| Unaligned stack | Ordered planes, angles, axes and prior preparation | Fit once with a compatible profile. The stack alone establishes no alignment. |
| Alignment results | Original stack and source-bound forward transforms. Supply the package companions for tracks and native models | Apply global geometry once. Preserve local models with the exact coefficients and domain. Refuse any unsupported global reduction. |
| Already aligned stack | Aligned Y frame, resampling evidence, signed angles, weighting and CTF history | Use eligible aligned samples directly. No refit, second alignment or inverse recovery of original pixels. |
| Tomogram | MRC2014 float32 XYZ map, sampling, first-voxel center and any known filter, producer, algorithm and weighting | Inspect a standalone map or compare matching grids. Linked maps identify their resampled stack, selection and digest. Historical labels do not prove replayability. |
| Native project | Exact pinned profile and file set, calibration, enabled rows, original identifiers and sidecars | Recover only the supported result at the verified state. Use the original producer for unsupported layouts. |

For a resampled source, `state` is `motion-corrected-unweighted-no-ctf` or `motion-corrected-unweighted-ctf-applied`. Only the latter takes a required `ctf_correction` name. The latter stays inspectable and is blocked from the uncorrected linear recipes. Weighted-only stacks cannot stand in for their unweighted partners. For a historical volume, optional `filter` records the reported description. The exact built-in IMOD radial and RELION DC treatment identifiers require the corresponding job history. Use the original snapshot to preserve that proof. The stored grid must match the MRC header. A perpendicular X,−Z,Y native tilt output needs its original native job and axis record. Do not relabel it XYZ.

## Supply the native partners

`native.profile` selects a pinned format. `native.files` lists relative path and SHA-256 pairs once each. Omit the primary source files from this list. `native.views` gives ordered IDs. For stack profiles, `native.source_sha256` must equal `source.file.sha256`. For separate Warp images omit it. Version 2 uses the selected subset in the exact ledger order, except the simple IMOD pair and Warp frame motion which cover every exposure. A common directory prefix may precede the file names in each profile. Up to 256 companion records and an 8 MiB ledger are accepted. Larger format families and changes of native convention require separate qualification.

### IMOD 5.1.12

* `imod-xf-5.1.12` takes an unaligned stack, then a matching basename pair `.xf` and `.tlt` in that order. Use one forward total rigid transform and one angle per source plane. Each row gives the row-major 2 × 2 rotation by minus the declared axis followed by X,Y shifts in centered pixels. The total XF defines its own origin. The importer does not refit or recenter it. Sequential transforms, scale, shear and local residuals are outside this pair. For an unlabeled pair, the researcher's original ordered file-to-stack assignment is essential.
* `imod-patch-5.1.12` takes the [G6 fixed-axis package](../stage-4/geometry.md) with source `raw.mrc`. Supply `sections.json`, `angles.tlt`, `fit.in`, `coarse.prexf`, `coarse.xg`, `patches.fid`, `tracks.fid`, `tracks.txt`, `fit.3dmod`, `fit.resid`, `fit.xyz`, `fit.tlt`, `fit.xtilt`, `fit.xf`, `total.xf` and the logs for coarse, shifts, pre, patches, chop, points, fit and product. The intermediate prealigned image is unnecessary. The reader compares binary contours, zero-based sections, text, residuals and composed rigid geometry. The 16 patch tracks are observations of the global fit.

### AreTomo3 2.2.2

`aretomo3-global-2.2.2` uses the [G6 global command 1 layout](../stage-4/geometry.md). Supply `input/scene.mrc` as the source, its matching `scene_ODD.mrc`, `scene_EVN.mrc` and `scene_TLT.txt` in the same directory, `sections.json`, `aretomo.log`, and the following partners under `out/`.

* `scene.aln`, `AreTomo3_Session.json` and `TiltSeries_Metrics.csv`
* `scene_Imod/scene_st.xf`, `scene_st.tlt`, `scene_st.xtilt`, `scene_order_list.csv`, `newst.com` and `tilt.com` together under `scene_Imod/`

Separate section identity from the dense acquisition rank. A positive native displacement is subtracted before rotation. Both G6 fitted packages remove the unobservable three-dimensional translation using the minimum squared translation convention. Keep the native tables for their original reference. The profile recovers the alignment only. Local patches and the coupled native WBP are outside this import. For native readback the command 2 reader needs the ALN **beside the input stack** on a disposable working copy, and a fresh output directory. It runs processing. An exit code of zero alone does not establish that an alignment was loaded.

### WarpTools 2.0.0dev41

Frame profiles retain `frame.settings`, `inputs.json` (`wedge.warp-input/1`), `proc/processed_items.json`, resolved settings and `proc/vNNNN.xml` per entry. Use zero-based, four-digit numbers. Absolute paths embedded by Warp are historical evidence. Asset reads use the explicit project root. The importer checks both the settings and actual XML treatment options.

* `warp-motion-2.0.0dev41` takes separate corrected views and `proc/motion_frameseries.settings`. For every exposure supply the calibrated 512-square `movies/vNNNN.mrc` (3–32 frames), `proc/average/vNNNN_motion.json`, and the mode 12 `vNNNN.mrc` in `proc/average/`, `proc/average/odd/` and `proc/average/even/`. Preserve the earlier gain identity. WedgeTomo validates the global three-knot trajectory against exact frame samples in Å, both parity images and the normalized full average. It retains the XML knots and exact per-frame arrays. Original uncalibrated pixels and a weighted pass cannot be inferred from these files.
* `warp-ctf-2.0.0dev41` takes `proc/ctf_movies.settings`. Name each selected corrected source image `movies/vNNNN.mrc` with dense indices after exclusions. Keep rejected images separately. The positive underfocus in µm becomes ordered principal values in Å. A negative signed difference rotates the major axis by 90° modulo 180°. Multiply phase in units of π by π for radians. Use the [G5 global optics limits](../stage-4/warp.md).
* `warp-tilts-2.0.0dev41` takes a selected 512-square unaligned stack and `tilt.settings`, `data/S4.tomostar`, `align/S4/S4.xf`, `align/S4/S4.tlt`, `proc/S4.xml`, `proc/processed_items.json`, `inputs.json` and the corresponding `data/vNNNN.mrc` movies and `data/average/vNNNN.mrc` averages. Here NNNN is the **original section** including gaps. The `wedge.warp-tilts/2` JSON binding carries `series`, `pitch_A`, `stack_sha256`, `fit_sha256` of the XF and `views`. Each view supplies `view`, `exposure`, `section`, `acquisition`, `prior_e_A2`, `dose_e_A2`, `alias`, `average`, `frames`, `movie_sha256`, `image_sha256` and `plane_sha256`. The reader reverses the tilt sign and half-pixel center change, then verifies the physical XML offsets within 0.0005 Å. All selected movies must be enabled. Local warps and prior optical treatments are excluded from this geometry profile.

### RELION 5.1.1 e7823d2

`relion-aligned-5.1.1-e7823d2` takes the [G6 CPU profile](../stage-4/geometry.md) with a resampled stack. Supply the `global.star` and `views.star` loops, `relion-sections.json` and each named `viewNNNN.mrc` together. The ledger gives inactive optics and per-row file, ID, exposure, acquisition, original section, angle, prior dose and aligned plane digest. Verify both the supplied stack and each individual view before use. The registered layout uses 11–61 increasing angles on a 512-square, 128-deep target at 1–4.5 Å, zero sentinels for inactive CTF and hand, and detector offsets of −half the pitch in Å. Leave unsupported STAR loops and numerical conventions in their original files.

### Already applied geometry

Use `wedge-applied-1` with an aligned stack plus `applied.json` to retain a reported mapping without the original stack. The [typed table](../../../src/wedgetomo/applied_geometry.py) has `format` equal to `wedge.applied/1`, the series, distinct `original_sha256` and `aligned_sha256`, unchanged `xy` and `pitch_A`, `interpolation`, `direction` equal to `source-to-aligned-centered-px` and `order` equal to `rotate-then-shift-plus-source-field`. Each ordered row in `views` gives `view`, `plane_sha256`, `angle_deg`, a rigid matrix and shift (`rigid.matrix`, `rigid.shift_px`) and `local` or null.

For a local field supply `basis` equal to `bilinear`, `domain` equal to `source-centered-A`, `start_A`, positive `step_A` and a rectangular `values_A` in Y, X, XY order. The displacement is in Å evaluated at the original coordinate and added after the rigid transform. Only the closed grid is defined. Keep the forward mapping for coordinate inspection. A local inverse and global-only reconstruction are blocked. For nonuniform or refined geometry use a [complete snapshot](models.md). The [worked test](../../../tests/test_stage5_native.py) includes both a global mapping and a nonuniform local example.

## Export and recovery

A successful intake stores original pixels and companions under the new revision. Use the job’s `reports/result.json` to find the managed paths, sizes and hashes. Do not edit the files under `objects/`. The attempt folder includes the ledger and an independent writable copy of an imported volume or generated event counts. Other inputs appear by reference. Preview shows the extra copy in `storage.browsing_asset_bytes` and includes it in `storage.peak_growth_bytes`.

If a job reports a folder warning after publication, the managed result remains usable. Recheck free space and reconcile the last attempt with the [job recovery command](../../../docs/jobs.md#inspect-and-recover). This can finish an interrupted browsing copy without re-importing the data. It leaves an existing attempt directory and any edits inside it alone.

Export writes an independent copy of the original ledger as `intake.json` and all original files in their relative layout. If the revision has later operations, export still restores the **entry**. Export the complete job snapshot separately to retain later products, exclusions and internal histories. The original native files can contain paths or instrument metadata. Review them before sharing.

The destination parent must exist and the final directory must be new. Preview reports retained and peak growth, the configurable reserve and any shortfall. Staging and publication use the same filesystem. A failed or cancelled copy is removed. After an interruption, repeat the same export to the same destination. Recovery checks the ledger identity, destination and file inventory. An unexpected file stops cleanup and identifies the path to preserve. A completed destination is never overwritten. No native computation is run during intake or export.

## Changed packages

Use [explicit lineage](transfer.md#revise-a-native-package) to record a corrected file or setting in a new intake. Pass the same `--previous REVISION` to preview and execute. If the bytes are unchanged and only their location has changed, [relink the snapshot](transfer.md#link-moved-assets).
