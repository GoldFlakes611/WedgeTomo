# Refining a Warp series in M and returning it to RELION

This walkthrough uses [EMPIAR-10491](https://www.ebi.ac.uk/empiar/EMPIAR-10491/) TS_1 from the [WarpTools tutorial](tutorials.md#warptools-and-m). It starts at the joined O refinement in [RELION](averaging.md) and its binary mask. It includes a static return to RELION, a return with changed poses and CTF, and a selected subset going back into M. Each branch preserves the preceding revisions.

Use [m_refinement.py](../../../scripts/stage7/m_refinement.py) from the extracted source directory with the installed `wedge` on PATH. The examples process one source and one species per population. The workstation run used 41 tilts and 326 apoferritin particles. IDs, GUIDs, fitted scores and voxel counts below are examples from that reduced run.

## Choose a route

| Available input | Next useful action |
|---|---|
| Registered Warp detector averages, tilt model and full-tilt `warp-stack2d` export, joined RELION fit, halves and binary mask | `m-source` and `m-species`. M reads the calibrated tilt images again. |
| Warp 3D export, RELION pseudo-subtomograms, RELION stacks or a standalone classification | Continue in RELION using the matching observations. To enter this M workflow return to a matched Warp source, export 2D stacks and obtain a joined fit and mask. |
| Static M revision with unchanged source and original observations still linked | `m-to-relion` makes a new optimisation set. Follow with `relion-refine`. |
| Rigid pose or defocus, split or astigmatism direction updated in M | `m-warp-source`, then `warp-extract` with the matching M particles. Select that observation set for RELION. |
| Fitted deformation field, magnification, stage corrections, phase, higher aberrations, weights or temporal tracks | Continue in M with the native model. Choose an earlier representable revision for a separate RELION branch. |

### Files and builds

Keep the project and original inputs available. A bare STAR file cannot identify a Warp source. Preserve the MDOC and movie bindings, first raw movie, gain and orientation, tilt settings, TOMOSTAR, tilt XML, motion-corrected averages and their per-movie XML. Keep the linked RELION optimisation set, virtual tomogram, optics, fitted particle table, stack identities, combined map, labelled unfiltered halves and the mask derivative. Use the same physical frame, specimen, population and sampling on all three map inputs. The TS_1 input is 64³ at 4 Å with O symmetry and a binary mask at threshold 0.04. A refined shift is relative to the existing extraction centre.

Use the [RELION worker configuration](averaging.md#configure-the-workers), Warp dev41 and M 2.0.0 at `9984e1ec1b825d5c9f87c6a104239ad63f0cae4e`. Set `WEDGE_STA_WARP` to a prefix with `bin/{WarpTools,WarpWorker2,MTools,MCore,EstimateWeights}` and `lib/dotnet`, the CUDA 12.9 libraries and the corresponding Warp libraries. See the [backend inventory](backend-inventory.md). Confirm the build IDs before processing.

```sh
python - <<'PY'
from wedgetomo import sta_native
for name in ("WarpTools", "WarpWorker2", "MTools", "MCore", "EstimateWeights"):
    path, build = sta_native.executable(name)
    print(name, path, build.sha256)
PY
```

The tested Linux build `warp-2.0.0dev41-py311ha998128_0` needs the matching TorchSharp library and `libtorch-2.13.0-cuda129_mkl_h546cc0b_302` even with neural denoising off. A solver-selected libtorch 2.14.1 failed at species commit with an unresolved cholesky symbol. Help and empty population creation alone miss this failure.

If your installation already matches, skip this optional setup. Otherwise keep the existing installation in place. With permission to install software, obtain the [conda-forge linux-64 package](https://conda.anaconda.org/conda-forge/linux-64/libtorch-2.13.0-cuda129_mkl_h546cc0b_302.conda) and provide a fresh output path. Allow 8 GiB free beyond normal reserves. `cph` comes with Miniforge. The [local helper](../../../scripts/stage7/m_runtime.py) checks the executables and extracted library digests. It only writes the new prefix. Its links require the base Warp installation to remain available.

```bash
base_warp="$WEDGE_STA_WARP"
archive="$PWD/libtorch-2.13.0-cuda129_mkl_h546cc0b_302.conda"
new_prefix="$PWD/m-warp"
(
  set -eu
  printf '%s  %s\n' a05d4ff057bfe85262d395f8dca895d3c6cdbcb7f3334cb72adda3a0bf101e93 "$archive" | sha256sum -c -
  tmp=$(mktemp -d)
  trap 'rm -rf -- "$tmp"' EXIT
  "$(conda info --base)/bin/cph" extract "$archive" --dest "$tmp/unpacked"
  python scripts/stage7/m_runtime.py "$base_warp" "$tmp/unpacked" "$new_prefix"
) && export WEDGE_STA_WARP="$new_prefix"
```

## Run the import and tutorial

Set `project` to the closed or idle local project directory, `fit` to the joined TS_1 RELION refinement revision and `binary` to the matching `map-prepare` revision. Use the printed revision IDs from your own project. The script resolves the original reconstruction through the fit and derives each subsequent path from the pinned result. `WarpM` is a job folder prefix. Choose a different `--group` for a new branch with different inputs.

```bash
script=scripts/stage7/m_refinement.py
python "$script" "$project" "$fit" "$binary" --compare
python "$script" "$project" "$fit" "$binary" --compare --through check --execute
wedge job status "$project" WarpM/check
```

The first command previews the pending job without submitting it. `--compare` requires the CLI and Python plans to agree, including the native commands and storage budget. `--interface cli` uses `wedge sta run` and the default Python path uses `sta_jobs.submit` with the same typed recipe. `--one` executes just the next missing job. The script uses the existing job service, checks the saved recipe and pins, and prints one JSON event per step. Keep the `revision` from a `published` or `reused` event for inspection. Run the next command only after inspecting the import.

```bash
wedge sta inspect "$project" "$check"
wedge sta particles "$project" "$check"
python "$script" "$project" "$fit" "$binary" --interface cli --compare --through first --execute
python "$script" "$project" "$fit" "$binary" --compare --through optics --execute
python "$script" "$project" "$fit" "$binary" --compare --through poses --execute
python "$script" "$project" "$fit" "$binary" --compare --through final --execute
```

Before each expensive job check the [resource table](tutorials.md#workstation-preflight-by-step), free filesystem and backing space, host memory and device availability. Run one GPU job at a time. This example uses board 0 and a single M worker at a time. The measured run admitted MCore with at least 5.4 GiB host and 6.3 GiB board free and stopped on a 1 GiB floor. Use `--one` where a fresh manual check is needed at each boundary. Scale the input first if those limits cannot be met.

| Step | Native action and receipt to inspect | Reduced TS_1 result |
|---|---|---|
| `population`, `source` | MTools `create_population` pilot, `create_source` tomography. Check the population GUID links, source key, tilt paths and calibration. | 1 item, 41 tilts, 0.7894 Å/px, 4400 × 6000 × 1000 |
| `species` | MTools `create_species` apo. O, diameter 130 Å, one time sample, labelled halves and binary mask, nominal 10 Å. | 163 + 163, 104³ at 2.5 Å/px |
| `check` | MCore `--iter 0`. Reconstruct without fitting and compare the poses and map sections. | GlobalResolution 10.48738 Å |
| `first` | One MCore iteration with image warp 6×4, particle poses, defocus and initial exhaustive grid search. | 9.510494 Å, separate native control 9.519012 Å |
| `second` | Update the reference from the preceding fitted maps and FSC. Repeat without exhaustive search. | 10.11273 Å |
| `angles` | Image warp, particle poses and stage angles. Inspect the fitted grids separately from the immutable base geometry. | 10.13341 Å |
| `optics` | Image warp, particle poses, magnification, defocus, Cs and odd Zernike terms through order 3. | 10.34873 Å |
| `items`, `reweight` | EstimateWeights for items, then reconstruct to refresh correlations without a geometry update. | One item normalizes to 1 and 0 Å². 10.34871 Å |
| `frames`, `poses` | EstimateWeights for frames, then fit poses. Inspect individual tilt scales, B factors and dose sequence. | Scales about 0.058–1, B about −0.354–0 Å². 10.30694 Å |
| `samples`, `final` | MTools `resample_trajectories`, two initially coincident endpoints. MCore combines warp, poses, angles, magnification and optical terms. | 326 changed trajectories, 10.43681 Å |

This run reduced the guide's full detector sampling to 2.5 Å for M, one iteration per fit and a CTF batch of four with a 30 Å eligibility limit. Coordinates remain on the original detector grid. The species side is twice the rounded diameter in pixels. The pinned MTools calls its band-pass filter with `lowpass / angpix / 2`. Treat `--lowpass 10` as a nominal starting resolution. Use the MCore reconstruction for the first real FSC. The `_denoised.mrc` filename also exists with `--dont_use_denoiser`. No neural denoising claim follows from it.

## Reopen and inspect

The following tree shows selected names inside the project file bindings. Logical names can resolve to artifacts owned by earlier revisions. Do not edit the browsing copies.

```text
WarpM/check/job.json
WarpM/final/revisions/<revision>/job.wtmd

tilt.settings
tilt/TS_1.xml
tilt/tomography.source
m/pilot.population
m/species/apo_<guid8>/apo.species
m/species/apo_<guid8>/apo_particles.star
m/species/apo_<guid8>/apo_{half1,half2,mask,filt,filtsharp}.mrc
m/species/apo_<guid8>/apo_{fsc,localres}.star
m/refinement_temp/tomography/TS_1_{fsc,fscparticles,phaseresiduals}.mrc
Reports/<revision>/worker-logs/
Activity/<revision>/1/summary.json
```

Set `final` to the revision from the last event. Choose an unused PNG path.

```bash
python - "$project" "$final" <<'PY'
from pathlib import Path
from sys import argv
from wedgetomo import sta_m_state, sta_views
root, revision = Path(argv[1]), argv[2]
m = sta_m_state.load(root, revision)
s = m.species
print(s.name, s.grid, s.symmetry, s.resolution_A, m.provenance["half_counts"])
print(s.samples, len(m.trajectories), m.dose_fraction_by_tilt)
print(m.source.corrections, m.provenance["effective"])
for curve in m.curves:
    print(curve.criterion, len(curve.fsc), curve.resolution_A, curve.mask)
names = [s.prefix + "_" + k + ".mrc" for k in ("filt","half1","half2","mask")]
sta_views.render(root, revision, Path("apo.png"), names=names, z=[32,52,72], columns=3)
PY
```

Check a hollow shell closing away from the centre, consistent diameters, and agreement of the two independent halves with the mask. The stored final curves contain 52 samples, with frequency `i / (104 × 2.5 Å)`. M reports the corrected FSC at 0.143. Independent unmasked FSC recomputation differed by at most 1.25 × 10⁻⁷ in this run. A raw half in the import control and one in the returned subset had their absolute radial maximum at the single central voxel. The shell still exceeds the core in the band average and is visible in both sets of filtered sections. Inspect both profiles and sections. This symmetric specimen cannot establish absolute hand on its own. The asymmetric landmark tests check handedness, rotations and shifts independently.

Verify the requested settings in the native worker tasks under `Reports` and in `provenance.effective`. The population XML can retain stale defaults. The stage-angle X grid spanned −12.89° to +11.42° on this small sample. The optics step also changed Cs from 2.7 to about 2.305 mm. Treat large fitted adjustments and fluctuating resolution as reasons for scientific review before using the model. These values establish execution and transfer on this subset. They do not establish an optimal fit or a biological resolution.

### Physical conventions

For a RELION centred position `p`, local subtomogram rotation `L`, alignment rotation `R` and origin `o` in Å, the effective point is `p − L o` and orientation `L R`. Convert that point to zero-based unbinned XYZ by dividing by source pitch and adding the registered centre. MTools reads this legacy coordinate triplet with `--angpix_coords 0.7894`. Omit a second origin. A stable particle ID survives next to the M source key and random subset. The first raw movie is staged as a regular file for the native file-length-dependent key. WedgeTomo verifies the full file independently.

The tilt table must match the Warp camera, tilt order, dose, defocus hand, phase and scale. Warp mean and split in µm give U and V in Å via `10000 mean ± 5000 split` before the signed depth contribution. Phase in units of π becomes degrees by multiplying by 180. The average is the original calibrated motion sum. M computes its own CTF and weights from that source. With default grids its scale is the cosine of tilt and B is −4 times prior dose. With fitted frame grids, use the stored scale and the smaller of fitted B and −3 times dose, plus applicable location terms. With two samples M interpolates each component at `(dose − min) / (max − min)` in source tilt order. Preserve both endpoints and the native grids.

In the 41-view check, the largest projected component error across four landmarks per particle was 0.000557 Å and the largest U,V difference was 0.05212 Å, within the 0.1 Å propagated bound. A reflected basis, a half-voxel shift or reapplying the origin fails the independent check.

## Return A · reuse unchanged observations

Use the same `project`, `fit`, `binary` and group. This branch starts again at `check`. It reuses the completed setup even if the full tutorial has finished.

```bash
python "$script" "$project" "$fit" "$binary" --route unchanged --compare --through same --execute
wedge sta inspect "$project" "$same"
python "$script" "$project" "$fit" "$binary" --route unchanged --compare --interface cli --execute
wedge sta inspect "$project" "$fixed"
```

Here `same` and `fixed` are the respective printed revision IDs. `same` links the original observations, optics and virtual projection geometry. Check `result.reuse` for 326 shared stacks, 109,828,096 shared bytes and zero additional image bytes. The tilt dose, origin, visibility and the two 163-particle halves stay attached to the same IDs. `fixed` runs one RELION classification iteration with the original combined reference, one class, O, 40 Å initial cutoff, `--skip_align` and seed 77104. RELION disables GPU expectation in this mode. The largest map difference from a separately launched native control was about 4.66 × 10⁻¹⁰.

## Return B · regenerate observations and return a subset to M

This branch also starts at `check`. The rich temporal `final` model has no lossless static representation in this workflow.

```bash
python "$script" "$project" "$fit" "$binary" --route return --compare --through rigid --execute
wedge sta inspect "$project" "$rigid"
python "$script" "$project" "$fit" "$binary" --route return --compare --through fresh --execute
wedge sta inspect "$project" "$fresh"
python "$script" "$project" "$fit" "$binary" --route return --compare --through regenerated --execute
python "$script" "$project" "$fit" "$binary" --route return --compare --through back-fit --execute
python "$script" "$project" "$fit" "$binary" --route return --compare --through back-join --execute
wedge sta inspect "$project" "$joined"
python "$script" "$project" "$fit" "$binary" --route return --compare --interface cli --execute
wedge sta inspect "$project" "$returned"
wedge sta trace "$project" "$returned" "$particle"
```

Use `rigid`, `fresh`, `joined` and `returned` for the printed revisions of `rigid`, `fresh`, `back-join` and `back-check`. Choose `particle` from `wedge sta particles "$project" "$returned"`. Check the following boundaries.

1. `rigid` fits static poses and defocus, including astigmatism, with image warp off. Confirm the changed fields in the source XML and the poses in the species STAR. The reduced branch changed mean defocus by −0.789 to +0.111 µm. The size of these updates warrants inspection.
2. `updated` publishes the new rigid tilt model with unchanged calibrated averages. The old reconstruction stays with its original model. `rigid-pick` interleaves the first 32 stable IDs in lexical order from each half. `fresh` uses that selection and the updated source to write 64 new normalized CTF-premultiplied 2D stacks, box 104, 2.5 Å, 41 views. Check 56,827,904 bytes for the measured set. A compatible second extraction shares all 64. Keep CTF and dose application with the chosen native path.
3. `m-reference` explicitly low-passes the M filtered map to 40 Å. `regenerated` consumes it with the M mask and new observation set in the same fixed-pose classification as return A. The native and tracked class maps matched exactly on this branch.
4. `back-fit` starts a separate split refinement using both named density and mask from `rigid`, 40 Å initial cutoff, O, seed 77105, two iterations and three MPI ranks with the two followers on board 0. `back-join` continues the exact iteration-2 optimiser to a forced join at iteration 3. Verify 32 + 32, unfiltered halves, a combined map and stored model resolution (about 17.33 Å).
5. `back-mask` prepares a binary mask from the new joint map at 0.01 with no extension or softening. Inspect the threshold against your own density before reusing this decision. The measured result retained 40,752 voxels. `back-pick` interleaves the first 16 IDs per half. The reference pair still represents 32 particles per half. `back-source` attaches the updated source as `returned` to a fresh branch of the empty population. The native data key stays the same while the source GUID changes.
6. `back-species` imports `subset`, 130 Å, O, 2.5 Å, nominal 18 Å. `back-check` reconstructs with zero iterations. Expect 16 + 16, 262 exclusions at the first selection, another 32 at the second and no new identities. The largest projected landmark error was 0.000446 Å and the corrected FSC crossed 0.143 at about 16.83 Å.

## Refusals and recovery

Use this check on the two-sample `final` revision. It must stop before native work. Supply `check` instead to preview return A.

```bash
python - "$project" "$final" <<'PY'
from pathlib import Path
from sys import argv
from wedgetomo import sta_jobs
from wedgetomo.measured import Record
r = sta_jobs.request("m-to-relion","TS_1",{"population":argv[2]},Record())
try:
    sta_jobs.preview(Path(argv[1]),r)
except ValueError as exc:
    if "trajectories" not in str(exc):
        raise
    print(exc)
else:
    raise RuntimeError("unexpected static transfer")
PY
```

| Symptom or prerequisite | Action |
|---|---|
| Missing build, native library, worker, CUDA activity or usable memory | Check the prefix and device mapping, the native task and activity logs, available memory and temporary storage. Resolve the dependency first. Reduce demands for a resource failure. A failed trace leaves no accepted result. |
| Absent first movie, gain, average, source settings, XML or unknown path | Restore or explicitly relink the exact original content, verify checksums and reopen the registered series. Preserve the first movie even if you only intend to use averages. |
| Ambiguous series or source key, wrong project, changed GUID or stale population | Return to the specific population and source revision. Reattach the matching Warp series to the empty population if necessary. A shared filename cannot prove association. |
| Incomplete, dose-limited or reordered tilt list, per-particle missing views, disabled source view, incompatible phase, hand, dose or projection | Restore the matched full-tilt branch or select fully visible particles on that branch. A disabled tilt receives a small nonzero native weight. Preserve intentional exclusions by staying with the original workflow. |
| Motion model, local symmetry copy, missing pose, mixed optics, changed half, particle ID or image assignment | Pin the compatible pre-motion fit with original particles, one calibrated optics group and both halves. Make a new selection from that fit. Keep later corrections on their own branch. |
| Missing unfiltered halves, wrong class, shifted origin, sampling, axes, symmetry or mask mismatch | Select one joined fit, verify its frame and prepare a new binary mask from that exact combined map. Refit if the registration is inconsistent. A previous mask remains available to previous jobs. |
| Skipped CTF terms, insufficient particles or stale correlation file | Check the current resolution and batch, the minimum particle count and latest MCore report. Fit weights against that species revision. Regenerate correlations with an MCore reconstruction after the item update. |
| Changed coordinates, defocus or stale stack | Use return B with the source and selected particles from the same M revision. Let extraction evaluate per-particle reuse and inspect the preview cost. |
| Image or volume warp, stage angles, magnification, weights, aberrations or trajectories | Retain native M state and its correction history. Fork from `check` or another compatible static model for the requested experiment. |
| Different recipe in an existing step folder | Inspect the saved job. Use its original inputs to resume, or choose a fresh `--group` for the new branch. |

### Restart and relocation

Resume at a completed job boundary with the same command. The script reopens successful jobs with identical pins and parameters, then launches the first missing step. It stops on a pending, failed, interrupted or cancelled job. Check the number from `wedge job list --project "$project"` and use the following commands as appropriate.

```bash
wedge job status "$project" "$job"
wedge job logs "$project" "$job"
wedge job cancel "$project" "$job"
wedge job reconcile "$project" "$job"
wedge job retry "$project" "$job"
```

Cancel only your active job. Wait for workers to release their inputs and GPU. Reconcile an uncertain attempt once the owner has stopped. Use `run` for a saved new job and `retry` after resolving a failed, interrupted or cancelled attempt. On this workstation, never repeat an unchanged resource failure. Allow at most one lower-demand retry for the affected step. A new MCore step starts with the selected completed population, source XML, species, particle table, maps and diagnostics. Keep the optimiser and linked native checkpoint files for RELION continuation.

Move a closed project intact. Preserve external inputs and relink them explicitly if paths change. Verify `inspect`, `particles` and `trace` again. `wedge sta export` can copy selected registered files to a fresh directory for examination. A map or FSC can be inspected alone. To resume or re-extract keep the full original project, its source observations and the matching software environment. Use `wedge sta cleanup "$project" "$revision"` for a preview. The registered M maps, mask, restart files, source models and shared observations are protected.
