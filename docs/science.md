# P1 numerical contract and replay

The supported claim is synthetic, fixed-angle single-axis calibration on the tested CPU versions. Absolute specimen polarity for microscope material is unresolved. Source units and exclusions are specified in [input.md](input.md). [Bounds](../evidence/M0/bounds.md) and [the direct adapter checks](../evidence/M4/protocol.md) give limits and precision. Run from an installed distribution. Supply IMOD_DIR for 5.1.12, put its bin and the double precision RELION 5.1.1 executable on PATH. Check `wedge doctor` for exact paths and hashes. Matching the version is only a preflight.

```sh
D=$(mktemp -d)
python scripts/demo.py "$D/one" --imod-only
python scripts/demo.py "$D/both"
cat "$D/both/comparison.json"
wedge job status "$D/both/project" 1
wedge job logs "$D/both/project" 1
wedge revisions "$D/both/project"
WEDGE_INTEGRATION=imod pytest -q tests/test_native.py
WEDGE_INTEGRATION=1 pytest -q tests/test_native.py
```

The demo without a mode flag is the full run. It creates **one** alignment. Each demo creates a private registry and project under the new directory and runs successive CLI processes. summary.json lists the resulting IDs. Supply these IDs to `wedge revisions PROJECT ID` or `wedge compare PROJECT IMOD_REVISION RELION_REVISION`. Comparison reopens the common parent and both volumes, checks lineage, replays native input checks and repeats the measurements without invoking a backend. The executable paths in attempt snapshots are provenance only. Repeating compare requires retained aligned pixels, volumes and associated evidence. Once cleared, revision and job inspection remain available.

## Run the jobs yourself

After the [import procedure](input.md), set RID to the prepared revision from the import JSON. The job numbers below assume a new project. Each service takes a config or a revision ID. No edits to native files are needed.

```sh
p="$work/project"
wedge job template align > "$work/align.json"
wedge job create "$p" "$work/align.json"
wedge job connect "$p" 1 "$RID"
A=$(wedge job run "$p" 1 | python -c 'import sys,json; print(json.load(sys.stdin)["revision"])')
wedge revisions "$p" "$A"
wedge job template imod > "$work/imod.json"
wedge job create "$p" "$work/imod.json"
wedge job connect "$p" 2 "$A"
I=$(wedge job run "$p" 2 | python -c 'import sys,json; print(json.load(sys.stdin)["revision"])')
wedge job template relion > "$work/relion.json"
wedge job create "$p" "$work/relion.json"
wedge job connect "$p" 3 "$A"
R=$(wedge job run "$p" 3 | python -c 'import sys,json; print(json.load(sys.stdin)["revision"])')
wedge compare "$p" "$I" "$R"
```

## Alignment

The prepared profile includes motion-corrected projections and eight fiducial contours. Use Point2model, Tiltalign and Newstack directly. R4 tracked its own beads via Batchruntomo. The prepared contours take the place of tracking only. Tiltalign solves translations and 3D locations with zero free angular, magnification, skew or local geometry parameters. No second method or automatic fallback.

1. Copy selected planes in canonical order to selected.mrc, bin 1, 10 Å. Write point2model rows with one-based contours, X and Y indices plus 0.5 and zero-based selected section. Check all 248 points in tracks.fid. The holdout coordinates are never supplied as tracks.
2. Fit with tiltalign -StandardInput using fit.in. Set CrossValidate 0 explicitly to disable leave-out searches. See the [version-specific reason](../evidence/M4/consistency.md#one-global-solve). Decode fixed angles, zero X tilt, affine rows, XYZ, native models and residuals. Reproject the eight fitted points, check 248 individual signed residuals, and reconcile their mean and sample standard deviation with the log. See [component bounds](../evidence/M4/consistency.md). Tiltalign prints an advisory surface fit. It is not applied. Wedge uses the solved positions from fit.3dmod. Subtract (80,80,0) from their centroid to recover native offset c in pixels. For each view subtract (cx cos θ + cz sin θ, cy) from the native XF translation. The canonical map is aligned index = raw index + corrected XY. The difference between native and canonical XF is recorded explicitly. The transformation is determined before reconstruction. No landmark matching on reconstructed images enters this conversion.
3. Apply canonical.xf once to selected.mrc with Newstack, float32, cubic interpolation, fill zero. Preserve original and fitted geometry. Validate the attempt title, header statistics, every pixel including zero-filled edges and all dark spots before publishing. The revision records ordered transforms, source sections, excluded identity, physical scale and plane digests. Only aligned.mrc feeds the readers. The remaining translations are historical and must not be applied again.

Under objects/ALIGNMENT_ID find selected.mrc, points.txt, tracks.fid, angles.tlt, fit.in, fit.3dmod, fit.tlt, fit.xtilt, fit.resid, fit.xyz, fit.xf, canonical.xf and aligned.mrc. Access all native commands, versions and logs via job status and logs. Runs under runs/ are private working directories. Published copies and database records remain authoritative.

## Volume frames and effects

| Quantity | IMOD 5.1.12 Tilt | RELION 5.1.1 double |
|---|---|---|
| Input | Aligned stack, native list angles.tlt, tilt.in, copied header with attempt label | Bit-identical split pixel planes, one per ID, global.star and views.star |
| Reconstruction | CPU weighted backprojection, radial cutoff 0.35, sigma 0.035 | CPU linear real-space backprojection, no weighting, per-frame DC removed |
| Origin | PERPENDICULAR, no shift, file origin (0,−320,0) Å and 90° X tilt as metadata | --x0, --y0 and --z0 each 0.5 sample and XY shift −5 Å compensate integer-half centers |
| Native columns, rows, sections | 160 × 64 × 160 along (x,−z,y) | 160 × 160 × 64 along (x,y,z) |
| Conversion to specimen [z,y,x] array | native.transpose(1,0,2)[::-1] | native as stored |

Both native volumes reside under objects/VOLUME_ID/volume.mrc. Read only. The 10 Å common grid has zero-based center XYZ (79.5,79.5,31.5). Subtract the center from XYZ indices and multiply by 10 to obtain physical Å. Do not apply header origins a second time. IMOD carries the attempt label. RELION names its output tomograms/rec_P1.mrc in the work directory. Wedge preserves the bytes under the common volume role. The STAR name P1 is local to a fresh attempt. Existing isotropic defocus, dose and optical parameters remain associated with each exposure. Neither engine applies CTF correction or dose weighting. Intensities, filter behavior, polarity and noise are not interchangeable. The demonstrated agreement is geometric and evaluated at voxel resolution.

Each engine must recover 12 dark landmarks including four asymmetric holdouts. Report per-axis and Euclidean maxima, zero-based worst indices and minimum local contrast. Tied maxima report the first index. Orientation is checked by signed tetrahedron and strongest peaks across complete XZ slabs. Evaluate every voxel independently from the aligned pixels. Both engines have 1,638,400 samples each, including edges. [Tilt](../evidence/M4/weighted-plan.md) must agree within 0.004 absolute density units, [RELION](../evidence/M5/signal-plan.md) within 0.00002. Neither check rescales the volume. No alignment or intensity fit is performed during comparison.

### Troubleshooting

- An empty IMOD_DIR or wrong VERSION fails preflight. Use the complete 5.1.12 distribution, including libraries and bin scripts. The direct path uses neither Java nor a GUI. Other IMOD layouts and versions require qualification.
- A missing relion_tomo_reconstruct_tomogram, single precision, missing MPI/FFTW/OpenMP libraries or an incompatible version requires a separate install or rebuild. Do not use the MPI variant. If a native process starts, its log remains available. A version or missing-input error during preflight can return before an attempt exists. The adapter gives RELION an isolated HOME because its theme logger dereferences that variable.
- A missing input, wrong view, incompatible frame, correction flag, stale file, incomplete output, insufficient contrast or excessive discrepancy blocks publication. Inspect job logs, job status and revisions before retrying. Never repair a revision in place. Use a corrected new import and explicit connections. Keep the same version and fixture when reproducing.

### Native headers

The prepared stack, selected stack and STAR images use the unextended Python MRC2014 profile (version 20141, clear reserved bytes). Newstack and Tilt use IMOD 5.1.12 headers stamped IMOD with version 20140 and flags 1, 4 and 8. This excludes the CTF-corrected, external-pixel and packed flags, and fixes how IMOD interprets origin. Tilt's stored Y origin is −320 Å and the IMOD header utility reports +320 Å. RELION writes zero version and reserved bytes. The profile requires these specific encodings, canonical axis maps and known rotations. Re-encoding a file can invalidate the calibration contract.


The native runner uses UTC and the C locale. Newstack and Tilt carry a unique attempt label through their work files. Newstack, Tilt and RELION write their own UTC timestamps to one-second precision. Wedge checks each timestamp against the command interval and checks input/output file identities after the command. A replacement after receipt is rejected even if the payload is unchanged. Identical results written within one clock second can share a RELION header. Use a trusted project with exclusive private staging and a stable system clock. Receipts and checksums cannot authenticate a malicious process with write access.

## Publication and replay checks

Before accepting a native run Wedge compares the complete transcript with its frozen commands and output receipts. The Tiltalign report must give a fixed mapping and a consistent setting for every view. Check the eight bead means and 31 view means against the reported global mean, native vectors and reprojection. The [rounding allowances](../evidence/M4/consistency.md) account for the different printed precision. The Newstack log must describe the requested transform, sampling, axis order, section count and section statistics. Tilt must report the requested radial filter, ordered angles, alpha, mode and geometry. Check its input and output statistics against the MRC headers and its reported title against the native volume. RELION must identify exactly one P1 tomogram and the expected real-space algorithm, weighting, cropping and CTF settings. RELION's default doWiener flag has no effect with both applyCtf and applyWeight off.

The final line of each successful native log records a SHA-256 over the attempt, frozen snapshot, native transcript, role digests and result metadata. The [integrity protocol](../evidence/M5/lineage.md) describes these checks. Reusing an alignment and comparing volumes both require matching original images, exposure metadata, selected identities and logs. Comparison also remeasures both volumes. Use the complete 0.1.0 example. Development snapshots from before this integrity format require a new run. These digests detect accidental damage within a trusted project.

Tiltalign's global residual, RMS and rounded group means must admit consistent bounds. A separate calculation projects all eight fitted model points onto the coordinates read from the binary fiducial model. Removing the common offset on each view avoids using rounded translations. To reproduce only this internal IMOD diagnostic, the calculation uses the pinned reader's single-precision angle multiplier of 0.0174532. The physical angles and stored solution stay unchanged.

The [report checks](../evidence/M4/consistency.md) test score order and variance. Each large residual must also correspond to its own bead and view. The rounded scores, the threshold for unlisted points and the reported RMS must permit a common mean and sample deviation. Publication rechecks the complete source, input and result inside the final transaction. A lost original invalidates either reconstruction even if the aligned image remains readable.
