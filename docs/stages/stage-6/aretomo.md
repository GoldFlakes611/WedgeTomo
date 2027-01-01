# Fit and inspect an AreTomo3 series

These examples use the CUDA build of AreTomo3 2.2.2 on the processing host. Start from an installed WedgeTomo environment with the [qualified launcher and GPU](../stage-4/qualification.md). Run `wedge science discover --profile aretomo3.fit` to see the local requirements. Check the requested device, disk reserve, memory and log estimates in the preview before execution. The worker uses one GPU. Keep one writer active at a time.

## Choose a starting point

| Project operation | Input revision | What the worker does |
|---|---|---|
| `aretomo3.fit` | `wedge.stack` from unweighted Warp motion, with full, odd and even data | Cmd 1 fits geometry and CTF, then reconstructs. The grid controls global or local fitting. |
| `aretomo3.reconstruct` | An `aretomo3.fit` result with original images and native archive | Cmd 2 reuses the exact ALN, CTF table, three stack partners and tilt list. The recorded model supplies local patches. |
| `aretomo3.movies` | Original TIFF movie intake with oriented gain | Cmd 0 runs global frame alignment, stack formation, fitting and reconstruction together. |
| `aretomo3.global` | The unweighted Warp stack | Historical fixed stack comparison. Its voltage flag deliberately bypasses CTF processing. It has its own output roles. |

The three new operations leave correction off by default. Both fresh fits estimate CTF at the recorded voltage, even when correction is off. To apply correction, add `"correct_ctf": true` to `parameters`. AreTomo3 2.2.2 includes a **low-pass filter with an undocumented setting of 15** that attenuates fine detail. The preview, execution and batch status summaries warn about this effect. Look for `report.correction_lowpass`, `report.correction_note` and each volume’s `corrected` field in the result. The first two are null when disabled. This setting is specific to the pinned build. Review the fitted optics before using corrected volumes. A weak fit can worsen landmark positions. In a synthetic stack with 21,000 Å mean defocus at 4 Å/px, below this build’s initial search interval, correction increased the largest X and Y errors from 1.53 and 0.64 pixels to 2.53 and 2.64 pixels, beyond the 2.5-pixel check on both axes. For a stack, you can inspect the first fit, then enable correction in a separate reconstruction.

Each new operation adds a native result to the project and keeps the original selection and corrections. Inspect `processed` and `excluded` to see which images the worker actually used. A new fit requires the original input revision. A WedgeTomo alignment produced by another engine cannot stand in for the saved native fit.

Use 11–61 distinct views, 512 × 512 unbinned pixels at 1–4.5 Å/px. Nominal signed tilts must span zero, be at most 70° in magnitude and increase by at least 0.1° per view. Supply a fixed, nonzero axis within ±40° at 0.0001° precision. Preserve original acquisition indices, per-view exposure in e⁻/Å², integral physical kV, spherical aberration in mm and amplitude contrast as a fraction. Supply unfiltered detector pixels before dose weighting and CTF correction.

For movies use LZW-compressed unsigned 16-bit TIFF, an already oriented multiplicative gain and the full consecutive exposure ledger. Use a common 3–32 frames per movie with equal frame dose and grouping one. Set `frame_reference` within the available frames, counting from one. The private TIFF writer reverses rows to compensate for the native reader. The source stays unchanged. The movie profile requires all split products.

## Save, review and run a fit

Work in a new directory and set `PROJECT` to the project path, `SERIES` to the series ID and `STACK` to its immutable stack revision ID. The following example keeps the signed axis and asks for a global fit, a 128-pixel volume and a native IMOD export. Use `[4, 4]` in place of `[0, 0]` for local fitting. A 16-patch fit can take many minutes.

```bash
set -eu
export PROJECT SERIES STACK
wedge science catalog --package AreTomo3 --tool AreTomo3 --option AtPatch --human
python - <<'PY'
import json, os
with open("fit.json", "x") as stream:
    json.dump({
        "format": "wedge.science-request/1",
        "profile": "aretomo3.fit",
        "parameters": {"patches": [0, 0], "thickness_px": 128, "export_imod": 1},
        "inputs": [{"series": os.environ["SERIES"], "pins": {"series": os.environ["STACK"]}}],
    }, stream)
PY
wedge science preview "$PROJECT" fit.json --human
wedge science recipe "$PROJECT" fit.json > fit-recipe.json
```

Inspect `fit-recipe.json` for resolved defaults, actual arguments and required files. Run the saved recipe once. Each new replay creates a fresh batch. For an interrupted batch, use the existing batch ID and the [recovery commands](../stage-4/services.md).

```bash
wedge science replay "$PROJECT" fit-recipe.json > fit-result.json
FIT=$(python -c 'import json; print(json.load(open("fit-result.json"))["publication"])')
export FIT
wedge science native-result "$PROJECT" "$FIT" "$SERIES" aretomo3.fit > fit-native.json
```

The Python service can read the same result and explicitly audit the attached evidence. Routine reading uses the compact stored report.

```python
import os
from pathlib import Path
from wedgetomo import aretomo_fit, native_results

result = native_results.inspect(
    Path(os.environ["PROJECT"]), os.environ["FIT"], os.environ["SERIES"],
    "aretomo3.fit", audit=True,
)
report = result.report
geometry = report.geometry
print(result.processed, result.excluded)
print(geometry.model.dark, geometry.qc.maximum_shift_px)
for row, obs in zip(geometry.model.rows, geometry.qc.observations, strict=True):
    print(row.sec, obs.reliable_patches, obs.local_rms_px)
    print(aretomo_fit.project_A(geometry, row.sec, (40.0, -28.0, 16.0)))
print(report.optics.qc.hand_scores, report.optics.qc.metrics_hand)
for fit in report.optics.model.fit:
    print(fit.section, fit.minimum_A, fit.maximum_A, fit.azimuth_deg, fit.score)
for volume in report.volumes:
    print(volume.path, volume.shape_xyz, volume.pitch_A, volume.first_voxel_A)
```

## Reconstruct again from the saved fit

Start this branch at `FIT`. Keep its archive, motion data, detector pixels, calibration and view identities attached. An edited stack or missing sidecar invalidates reuse. The example changes reconstruction to two SART iterations using updates of five projections. The initial backprojection includes every retained view. A requested angular range limits iterative updates only.

```bash
python - <<'PY'
import json, os
with open("reuse.json", "x") as stream:
    json.dump({
        "format": "wedge.science-request/1",
        "profile": "aretomo3.reconstruct",
        "parameters": {"algorithm": "SART", "iterations": 2,
                       "projections_per_update": 5, "recon_range_deg": [-52, 52]},
        "inputs": [{"series": os.environ["SERIES"], "pins": {"series": os.environ["FIT"]}}],
    }, stream)
PY
wedge science preview "$PROJECT" reuse.json --human
wedge science recipe "$PROJECT" reuse.json > reuse-recipe.json
wedge science replay "$PROJECT" reuse-recipe.json > reuse-result.json
REUSE=$(python -c 'import json; print(json.load(open("reuse-result.json"))["publication"])')
wedge science native-result "$PROJECT" "$REUSE" "$SERIES" aretomo3.reconstruct > reuse-native.json
```

A fresh fit and a reconstruction from saved coefficients can give different intensities. The native worker rounds the saved tables and follows a different processing sequence on reload. In a calibrated 512 × 512 × 128 test with correction enabled, all four landmarks passed in both modes, yet the largest difference at the volume edge reached 34% of the fresh map’s peak. The contribution of each processing difference is unresolved. To check repeatability, compare runs using the same mode, inputs and saved coefficients.

## Start from TIFF movies

For a movie intake, set the input pin to `movies`. Replace the example series name and 32-character intake revision with the values from your project. Save this as `movies.json`. This example opts into the build’s CTF correction and its extra filter. Omit `correct_ctf` or set it to `false` to keep the default uncorrected reconstruction.

```json
{
  "format": "wedge.science-request/1",
  "profile": "aretomo3.movies",
  "parameters": {"correct_ctf": true},
  "timeout_s": 900,
  "inputs": [
    {"series": "tiff-cal", "pins": {"movies": "0123456789abcdef0123456789abcdef"}}
  ]
}
```

Run `wedge science preview "$PROJECT" movies.json --human`. Look for the warning about filter setting 15. Save and replay the recipe as for the stack fit, using `movies.json` and a new recipe filename. Read the published record with `wedge science native-result "$PROJECT" "$PUBLICATION" "$SERIES" aretomo3.movies`. Keep the original movies and gain attached. The calibrated stack and the three volumes are products of this same job. The reconstruction-only profile accepts a stack fit as its parent.

### Check space before starting

The preview separates shared input bytes, published products, independent editable copies, temporary work and the reserve. For example, an uncorrected 31-view test with 12 frames per movie, 512 × 512 pixels and three 128-slice maps reused 186,236,407 input bytes. Its published products occupied 562,788,398 bytes plus the same amount for the editable copies. The preview allowed 10,006,495,232 bytes of peak growth, including room for uncompressed images, the archive, device traces, logs and metadata. This allowance is a conservative upper estimate. Actual bytes vary with compression, local fitting and output depth.

## Read the results

* **Geometry.** Native SEC counts from one in the staged stack. `inputs.sections` links it back to source ID, section and acquisition. `compact` starts at zero among retained views. A dark frame also has a zero-based original index. Consult the recorded rank base before using native acquisition ranks. `project_A` uses the signed detector geometry and the fitted common origin. Evaluate local displacement at the actual point. A global XF file alone loses local information.
* **Quality.** Inspect surviving patches per view, validity flags, shifts in original pixels, projection passes, refinement history, peak shift and bad-patch fractions. A publication confirms internal consistency. It cannot establish alignment accuracy. Removal of one middle view in a synthetic test preserved identities but spoiled the fit. Recheck the specimen and rejected sections before interpreting the map.
* **Exports.** `export_imod` values 0, 1, 2 and 3 request no export, the original stack reference, preprocessed pixels or aligned pixels respectively. Local shifts are already applied to mode 3 pixels. With exclusions this build can write inconsistent order lists in modes 2 and 3. The reader refuses those results. Retain all original ranks with mode 1 for inspection. Treat native command files as evidence.
* **CTF.** Fresh fits specify the physical voltage explicitly. The native default on this build can be zero despite the help text. The [2.2.2 release notes](https://github.com/czimaginginstitute/AreTomo3/releases/tag/v2.2.2) document `-kV 0` as disabling estimation and correction. `-CorrCTF 0` leaves fitting active. Inspect defocus in Å, azimuth in degrees, phase in radians, correlation score and ring spacing in Å per original section. The spectral display has its own sampling. Keep both hand scores and the separate file and metrics signs. Ties leave handedness unresolved. Fitting can be poor when the specimen defocus falls outside the native search window.
* **Motion and dose.** TIFF shifts describe relative motion. Use `source_from_reference_px` with the recorded staging reversal to recover detector displacements. A requested reference frame does not establish the absolute origin of the summed image. Keep full, ODD and EVN products separate. Independent clipping can break linear addition of halves. Check correction history per branch.
* **Maps.** The project requests native XYZ order with `FlipVol 1`. Read each map's original shape, pitch, first voxel, algorithm, correction state and digest. WBP uses every retained view. For SART compare `initial_backprojection_secs` with `sart_secs`. Output binning accepts 1 or 2. Use even unbinned thicknesses from 100 through 256 pixels. The worker divides by the binning factor, rounds down to even and then enforces at least 100 output slices. A 128-pixel request with binning 2 therefore produces 100 slices at twice the input pitch. Fourier cropping preserves detector sample zero. The reported map frame uses the nominal volume center. For each axis, `first_voxel_A` is minus the fitted common shift in Å minus half the first-to-last sample span. At zero-based index `i` the coordinate is `first_voxel_A + i × pitch_A`. For example, a 256-sample axis at 8 Å/px spans 2,040 Å between outer sample centers. Subpixel registration of binned pixels to the original detector needs a separate check. Fit grids may be global or 2–4 patches per direction. The default fit and movie timeout is 1,800 seconds. Reconstruction defaults to 120 seconds.
* **Portability.** A metadata-only transfer preserves relationships and identifies unresolved archives. Use an attached transfer to inspect or reuse native bytes. A saved recipe remains tied to its source project, catalog, build and exact inputs. See the [recipe guide](backends.md) for migration, errors and revalidation.

## QC reference for the pinned build

Read paths from the JSON `report` object. For Cmd 2 the original fit carries the alignment diagnostics. A missing fresh QC block is expected during saved reuse. The links point to the tagged 2.2.2 implementation used to interpret the files.

| Field | Meaning and units | Definition |
|---|---|---|
| `geometry.qc.maximum_shift_px` | Largest raw global shift magnitude in detector pixels across retained views. A large value deserves a visual check. | [CTsMetrics](https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/AreTomo/CTsMetrics.cpp#L112-L133) |
| `bad_low_fraction`, `bad_all_fraction` in geometry QC | Failed patches divided by patch count across all qualifying views. The two absolute tilt limits are 30.9° and 90°, inclusive. Both fractions are zero for a fit without patches. Check `geometry.model.num_patches` first. | [Denominator and validity](https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/AreTomo/MrcUtil/CLocalAlignParam.cpp#L139-L165) |
| `geometry.qc.observations` | Per retained row, `reliable_patches` counts good flags and `local_rms_px` is the square root of the mean squared length of these local vectors. It is null when none are reliable. Absolute alignment error needs a separate reference. | [Native patch weighting](https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/AreTomo/Correct/GCorrPatchShift.cu#L18-L45) |
| `optics.model.fit` | `score` is the dimensionless 2D spectrum correlation. `ring_spacing_A` is the transform width times pitch divided by the selected shell. It describes the spectral fit. Keep it separate from tomogram resolution. | [Correlation and shell calculation](https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/AreTomo/FindCtf/CFindDefocus2D.cpp#L357-L394) |
| `geometry.initial_backprojection_secs`, `geometry.sart_secs` | Original one-based sections contributing to the initial sum and subsequent SART updates, respectively. | [SART initialization](https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/AreTomo/Recon/CTomoSart.cpp#L60-L88) |
| `volumes` | Ordered full and optional ODD and EVN records, each with XYZ shape, pitch and first-voxel coordinates in Å, density range, algorithm and digest. Phase, clipping, filtering and binning can change density values. | [Binning and minimum output depth](https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/AreTomo/CAreTomoMain.cpp#L708-L768) |
| `correction_lowpass` and `correction_note` | A value of 15 identifies the built-in low-pass parameter used with primary CTF correction. It is a version-specific setting. Keep it separate from physical resolution estimates. | [Default pair and parser](https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/CAtInput.cpp#L77-L78) |

## Limits observed on this build

* **Detector diagnostics.** The project movie input above accepts TIFF. The separate EER tests used seven readouts, a final three-readout group and an independently checked gain. In a 2× stationary test the largest reported motion was 1.35 rendered pixels, beyond the 0.5-pixel limit. At both sampling factors separate clipping made linear addition of split sums inaccurate. Do not infer a linear intensity scale from the presence of EVN and ODD files.
* **Intensity and orientation.** Do not depend on `FlipInt` to reverse contrast. With a saved alignment, both values gave identical WBP intensities across 33,554,432 samples in the pinned build. The project requests `FlipVol 1` for XYZ storage. For a diagnostic `FlipVol 0` array in section, row, column order, `data.transpose(1, 0, 2)[::-1]` reproduced the `FlipVol 1` array in Z, Y, X order. Check the array convention before interpreting coordinates. SART and WBP also produce different baselines and intensity scales. Use physical landmarks to compare the methods.
* **Additional bins.** The offline setting `AtBin 1 2 2` gave an extra WBP and an extra SART map of 256 × 256 × 64 at 8 Å/px alongside the primary volume of 512 × 512 × 128 at 4 Å/px. The primary 100-slice minimum does not apply to those two additional maps. The project profiles use one requested bin per reconstruction.
* **Alternative commands.** The offline checker describes Cmd 3 and Cmd 4. These modes have separate effects. Cmd 3 re-estimates optics. Cmd 4 can reverse the tilt axis by 180°, preserve the detector shifts and reverse all three model coordinates. The saved hand flag can change even when fitted defocus is identical. Use `aretomo3.reconstruct` for the checked Cmd 2 route.
* **Unusable GPU record.** A worker can exit successfully while one recorded launch has an end time earlier than its start. If WedgeTomo reports an invalid CUDA duration, there is no publishable result from that attempt. Inspect the batch with `wedge science status "$PROJECT" "$BATCH" --human`. For a terminal failed task, use `wedge science retry "$PROJECT" "$BATCH" --only "$SERIES"`. The retry keeps the original job and input revisions and records a new attempt. If the problem persists, keep the attempt information for diagnosis.
* **Resource pressure.** A completed native process still needs memory for checking, archival and publication. A failed attempt without a publication has no usable result. Let unrelated processing subside before using the ordinary retry command. The service verifies the original inputs and retains the failed attempt. Preserve the worker files needed for recovery.
