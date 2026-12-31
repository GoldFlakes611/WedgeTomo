# RELION averaging and refinement

Start with a [particle population and its observations](particles.md). A WedgeTomo project, native RELION installation and the matching launcher profile are sufficient for the direct route. The [backend inventory](backend-inventory.md) explains the pinned serial, MPI and GPU programs. The [tutorials](tutorials.md) give the two experimental paths and workstation limits. Use the original data and software only with the applicable permissions.

## Configure the workers

After the [CPU installation](../stage-6/relion.md#set-up-the-pinned-programs), provide the matching STA executables and libraries on the worker. The release includes [executable identities](../../../src/wedgetomo/sta_builds.py). The separate native installations stay outside the project. Set these variables to the actual absolute paths on the worker.

| Variable | Value |
|---|---|
| `WEDGE_STA_RELION` | Directory of qualified STA tools including `relion_tomo_subtomo`, the reconstruction programs and `relion_refine_mpi` |
| `WEDGE_STA_CUDA` | Directory containing the qualified serial `relion_refine` |
| `WEDGE_STA_MPI` | Full path to MPICH `mpiexec` with the matching `hydra_pmi_proxy` beside it |
| `WEDGE_STA_RELION_LIB` | Colon-separated CPU library directories, including MPI and the RELION dependencies |
| `WEDGE_STA_GPU_LIB` | Colon-separated library directories for both refinement programs, including their CUDA runtime, MPI, CPU dependencies, cuRAND and cuBLAS |
| `WEDGE_RELION_GS` | Full path to the qualified Ghostscript program with its fonts and resources for postprocessing |

The two refinement binaries support CPU work and still link their CUDA dependencies. A CPU-only job hides the devices and omits the GPU flag. Keep the two library paths separate. WedgeTomo passes each path to the relevant native process. To check the executables used by the separate continuation example, run the following from the installed environment.

```sh
python - <<'PY'
from wedgetomo import sta_native
for name in ("relion_tomo_subtomo", "relion_refine", "relion_refine_mpi",
             "mpiexec", "hydra_pmi_proxy"):
    path, build = sta_native.executable(name)
    print(path, build.version, build.sha256)
PY
```

An unavailable dependency blocks its own job. You can still inspect a stored particle table or choose a different valid parent.

## Run one step

The Python and CLI entry points share the versioned recipe. A pin is a published revision ID. Use the exact revision shown by the result inspection, including after a project move. Paths below the project are resolved from its current root. A recipe with one parent holding both data and particles pins that parent once.

```python
from pathlib import Path
from wedgetomo import sta_average, sta_jobs, sta_particles, sta_relion

def plan_average(project, series, observations, output):
    spec = sta_average.Average(
        box=192, crop=128, binning=1.0, symmetry="C6",
        options={"SNR": 0.0},
    )
    recipe = sta_jobs.request(
        "relion-average", series, {"series": observations}, spec,
        timeout_s=1200,
    )
    preview = sta_jobs.preview(Path(project), recipe)
    print(preview["product"]["metadata"]["preview"])
    print(preview["storage"])
    with Path(output).open("x") as out:
        out.write(recipe.model_dump_json(indent=2))
    return recipe
```

The numerical choices describe a reduced TS_01 reconstruction at detector pitch. Choose the size, point group and sampling for your specimen. A wrong symmetry can produce plausible repeated features. Check the reference registration and particle half membership before the first fit.

```sh
wedge sta preview "$project" average.json
wedge sta run "$project" average.json
wedge sta inspect "$project" "$revision"
wedge sta particles "$project" "$revision"
wedge sta trace "$project" "$revision" "$id"
wedge sta export "$project" "$revision" "$destination"
```

For Python execution use `sta_jobs.submit(project, recipe)`. Check `state == "succeeded"` and use the returned `revision`. A saved job or a successful native exit alone does not establish scientific publication. `sta_relion.load(project, revision)` exposes maps by native name, optimisation set, effective metadata, provenance, associated curves where available and storage reuse. `sta_particles.load(project, revision).trace(id)` follows the same physical observation through import and selection. Use `sta_files.export` or the CLI above for an independent, editable export outside the project. Keep its working directory as the base of relative STAR paths. Export is an explicit full copy of the selected files.

### Pin and setting reference

Each settings class lives in the named module under `wedgetomo`. Pass settings through `sta_jobs.request(operation, series, pins, settings)`. Use `options` for eligible native keys without the leading dashes. Inspect `wedge sta options --tool refine --mode resume --mpi` to distinguish flags, lists, units and defaults. The job selects its own file names and checks supported modes. The [option inventory](backend-inventory.md) also includes variants outside the project workflow.

| Operation | Settings | Parents, decisions and product |
|---|---|---|
| `map-sphere` | `sta_assets.Sphere` | No parents. Supply `frame` equal to the target population, even `box`, `pixel_A` and `diameter_A`. Unit density within a radius of half the diameter, zero elsewhere, origin at N/2. |
| `map-prepare` | `sta_assets.Prepare` | Pin `map` and choose `name` for a multi-map result. Use `image_handler` for a density transform or `mask_create` for a threshold or geometric mask. Record the reason, operation, values and requested symmetry. |
| `relion-average` | `sta_average.Average` | Pin `series` with calibrated detector images and geometry. A separate `particles` selection can supply updated poses. Choose reconstruction size, sampling, crop, symmetry, weighting and taper. Inspect the merged result and two labelled halves. |
| `relion-refine` | `sta_refine.Refine` | Pin `data` holding the extracted observations. Optionally select `particles` with a compatible subset or new pose priors. Choose `initial`, `classification` or `auto`. Both non-initial modes require a `reference`. Masks use `mask` and optional `mask2`. Use `names` keyed by the pin for multi-map assets. |
| `relion-spa-refine` | `sta_refine.Refine` | Use this separate 3D input path for Warp volumes and paired Fourier weights. Do not submit a Warp 2D stack here. |
| `relion-continue` | `sta_refine.Restart` | Pin only `checkpoint`, the selected refinement revision. An optional `checkpoint` setting must match its optimiser path. Choose a later absolute iteration. Inspect the effective state before continuing. |
| `relion-expand` | `sta_expand.Expand` | Pin `data` and optionally `particles`. Choose the point group. Expanded identities, parent rotations, half assignments and observations remain linked for focused classification. |
| `select` | `selections.Edit` | Pin `particles`. Choose `classes` or an explicit ID selection, give a reason and check both halves before refinement. See [duplicate and overlap rules](particles.md). |
| `relion-postprocess` | `sta_postprocess.Postprocess` | Pin `halves` or individual `half1` and `half2` revisions plus optional `mask`. Use `names` for explicit member selection. Set the sharpening, phase randomisation, filtering and seed. Keep native STAR, FSC, resolution criterion and maps. |
| `relion-ctf-refine`, `relion-polish` | `sta_tomofit.Fit` | Pin `average`, `post` for that same unfiltered pair, and a registered alignment `mask`. Choose an even estimation `box` at least as large as the reference, ranks, threads and native options. Preserve the revised tomogram, optics, particle and motion records. |
| `modelangelo-input` | `sta_modelangelo.Handoff` | Pin `post` with masked and unmasked densities. Set `protein` for a named FASTA with absolute input path, SHA-256 and source. Select launcher and external GPU indices. See the handoff procedure below. |

For a de novo fit use a serial gradient worker, explicit subset sizes, seed, iteration and write interval. For a C1 start followed by native point-group alignment select `align` and the desired `symmetry`. Inspect the original and aligned derivatives separately. Sparse gradient sampling can leave a row at native class zero. This means unassigned. WedgeTomo keeps that row's original pose and half with no new class. Check `provenance.unassigned` before a class selection.

For auto-refinement use K=1, at least three ranks with an odd total and a positive `ini_high` cutoff in Å. Use the broad alignment mask for alignment, and a separately justified tight solvent mask for final postprocessing. The solvent-corrected refinement option needs the bound mask. To create an off-centre geometric mask, set `denovo=true` with `outer_radius`, optional `inner_radius`, `center_x`, `center_y`, `center_z` and `width_soft_edge` in grid samples. The parent supplies the grid. The geometric shape is independent of its voxel values. An output with fractional edge values has the soft-mask role.

The reference frame must match the named particle population. A centered, right-handed XYZ map has a zero MRC start and origin under this convention. Compare physical pitch and extent, applied and declared symmetry, mask range and half group. Prepare a separate derivative on the right grid before use. A header pitch correction cannot repair a spatial misregistration. Keep the original and transformed records.

## Select a class and restart

To continue an external job, use `relion-result` with `sta_import.Import`. Supply an absolute `directory` and the relative `entry` for the selected optimisation set or table. Set `kind="classification"`, `population` and an explicit `source`. Supply `settings` for the chosen optimiser and model STARs if available. Pin `data` to link a return to its original WedgeTomo observations. An unpinned import starts a new source. A neighbouring incomplete job or absent pipeline is irrelevant. Inspect the missing dependency report and supply `relink` for changed locations. An import can support inspection while a requested refinement remains blocked by an offline image. Only use a subset if its remaining observations are complete and the scientific selection is justified.

```python
from wedgetomo import selections, sta_devices, sta_jobs, sta_refine

def choose_class(project, series, imported, number, reference, map_name):
    decision = sta_jobs.request(
        "select", series, {"particles": imported},
        selections.Edit(classes=(number,), reason="Reviewed both half populations"),
    )
    result = sta_jobs.submit(project, decision)
    if result["state"] != "succeeded":
        raise RuntimeError(result["detail"])
    fit = sta_refine.Refine(
        mode="auto", symmetry="C1", diameter_A=100.0, iterations=3,
        ranks=3, threads=1, devices=sta_devices.Request(),
        names={"reference": map_name},
        options=dict(ini_high=24.0, random_seed=741, flatten_solvent=True,
                     zero_mask=True, oversampling=1, healpix_order=2,
                     offset_range=2.0, offset_step=2.0),
    )
    return sta_jobs.request(
        "relion-refine", series,
        {"data": imported, "particles": result["revision"], "reference": reference},
        fit, timeout_s=1800,
    )
```

These settings illustrate a small single-class search with a separate reference revision. If the reference belongs to the pinned data revision, omit the duplicate `reference` pin and specify the member in `names`. Reopen the returned class assignment and half counts before use. The [bidirectional fixture](../../../tests/test_sta_return.py) uses the CPU route with a known-pose volume. It creates a real classification in RELION, imports the result, selects a populated class, moves the project, runs a split fit and a joined continuation, returns the exported set to a second native job and traces one ID. It requires no Warp, M or PyTom environment.

A new refinement can use selected particles without the old sampling files. A restart requires a complete WedgeTomo refinement checkpoint with optimiser, sampling, models, applicable moments, masks, data and observation dependencies. The job keeps the last selected state. It does not replay every iteration. Recover a failed attempt from the last complete published state, or start a new job from usable particles and maps. Restore a missing project artifact from its known backup. Never replace a sampling file with another iteration's file.

For a manual classification checkpoint, change angular sampling using `healpix_order` and translations using `offset_range` and `offset_step`. These two options are in samples, and the native sampling STAR records Å. The pinned continuation parser keeps its existing automatic grid when auto-refinement or auto-sampling is active. Manual grid overrides are refused for that checkpoint. Use `force_converge=True` only for an explicit terminal joined pass from a split refinement. This closes the optimiser and supplies unfiltered halves. It does not demonstrate convergence. The previous split checkpoint remains available.

## Resources and reuse

Use the [launcher profile](#configure-the-workers) and [MPI conventions](backend-inventory.md). `devices=None` chooses CPU. `sta_devices.Request()` assigns visible devices automatically. A layout such as `((0, 1), (1, 0))` selects devices for two threads in each of two followers, with a separate coordinator. An explicit layout can also use full UUIDs. For one board with two single-thread followers use `((0,), (0,))`. Record actual UUIDs, worker commands, driver, kernel activity and memory from the result. A generated command gives no physical scaling evidence.

`vram_mib` is the admission request. A different flag, `free_gpu_memory` in decimal MB, tells RELION how much to leave free per share. Large pools and finer angular sampling increase memory requirements. Stage jobs should leave headroom for unrelated work. The native optimiser disables norm correction for tomography and 3D volumes and disables scale correction for a single group. Inspect `provenance.effective.optimiser`, `sampling` and `models` alongside requested options.

A refinement reads linked stacks or native weight pairs. Check `reuse.shared`, `shared_bytes` and `incremental_image_bytes`. A change of class, order or compatible pose prior can reuse images. Re-extract from detector observations after changing box, sample spacing, extraction centre, applied corrections, geometry or motion. Use `relion-extract` with a pinned new `series` and the applicable selection. The preview reports reuse by physical extraction key. Keep older revisions until no retained or queued consumer needs them.

## Map pairs, CTF and motion

Start from the selected half populations. The job checks the original observation lineage, coincident centres and duplicate image identities across halves. Keep the half number and pair ID for each map. An iteration model, an unfiltered terminal map and a sharpened derivative have different roles. A shared initial reference, low-frequency joining or imposed symmetry limits what can be inferred from apparent agreement.

The native model STAR reports the current limit used to form a map and an estimated resolution for each class. A separate postprocessing run computes its own FSC with a specific mask, randomisation threshold, Fourier grid and crossing convention. Inspect the shell indices, frequencies in Å⁻¹, unmasked, masked, phase-randomised and corrected values. Record the first contiguous crossing as well as the native estimate. Do not interpret a discontinuous crossing or a high randomised correlation at the cutoff as evidence of detail. The [synthetic check](../../../tests/test_sta_postprocess.py) uses the real half-space FFT convention of the pinned implementation and independently bins nearest-integer shell radii.

For the detector fit use an average at bin 1. For example, on the reduced TS_01 grid a `sta_tomofit.Fit` request has `box=192` and the following `options`.

```json
{
  "do_defocus": true,
  "d0": -3000.0,
  "d1": 3000.0,
  "do_reg_defocus": true,
  "lambda": 0.1,
  "do_scale": true,
  "per_frame_scale": true,
  "kmin": 60.0
}
```

The defocus scan interval is in Å. Regularised astigmatic fitting can move the final values outside the original interval. Inspect `provenance.geometry` for angle and shift changes, the fitted scale range and any nonpositive scales. Preserve per-view values. Signed scale enters the native CTF. The minimum frequency is entered as a length in Å, so increasing `kmin` includes lower spatial frequencies. Check overlap with the usable corrected FSC band before submitting. Reconstruct the updated particles and compute a new postprocess with the matching half pair before polishing.

For particle motion, use `{"motion": true, "r": 5, "it": 35, "s_vel": 0.2, "s_div": 5000.0}` as a bounded example. Check the fitted trajectories and the convergence log separately. In the pinned implementation both sigmas are multiplied by the dose per view and divided by detector pitch. With `abs_params` the multiplier is one. RELION reads the fractional dose if present, otherwise it uses the difference of the two lowest pre-exposures. `motion_prior` records the effective values. The trajectories are indexed by the original view order. The first exposure may be in the middle of the stack. A successful bounded fit can still reach its iteration limit. Review the result before using it as a correction. Re-extract, refine with the new observations and repeat reconstruction and postprocessing.

### External model handoff

The [RELION STA handoff](https://relion.readthedocs.io/en/latest/STA_tutorial/ModelAngelo.html) uses the masked sharpened map with the [5L93 sequence](https://www.rcsb.org/structure/5L93). Supply the local FASTA file with its digest. The `modelangelo-input` job exports the named masked density, the companion full density, the sequence when supplied and `handoff.json`. Inspect `external_argv`, expected CIF name, input hashes and availability of the launcher and model dependencies. The no-sequence mode records `build_no_seq`. A launcher may be present in an environment without the model package or weights. WedgeTomo performs the handoff only. `executed` remains false. No GPU is reserved and no coordinates are claimed. Check experimental resolution and external model prerequisites before considering a separate inference.

## Reduced tutorial checkpoints

The two [tutorial baselines](tutorials.md) use different data and coordinate conventions. The following observations are from one complete series per workflow. They are useful checks when deciding whether to continue a branch. Scores, class labels and threshold voxel counts can change on a fresh fit. Reassess any selection that no longer matches its inputs.

| Step | Input and decision | Observed result and limit |
|---|---|---|
| TS_01 start | Reconstruct 128 particles with C6 on a 96³ grid at 8.1 Å. Separately exercise the gradient path on a balanced set of 32. | The direct reconstruction provided the staged reference. The separate initial model had 29 assignments and three untouched rows. On the 8 GiB board the larger gradient attempt exhausted the available margin. Avoid replaying it. |
| TS_01 second sampling | Follow the split fit with an explicit join, then extract at 4.05 Å. Search for duplicates within 30 Å. Run C1 classification with two classes on the retained stack. | All 128 survived. Classification shared 40,239,104 image bytes. Both classes contained 32 particles from each half. The recorded decision selected class 1 in the tie. |
| TS_01 detector sampling | Extract a 128³ field at 2.7 Å from a 192-sample box. Use two geometric masks, radius 34 and edge 8 for alignment, radius 12 and edge 9 for FSC. Fit C6 and review duplicates at 50 Å. | All 64 survived. Review the weaker outer views after CTF fitting. Four fitted scales were nonpositive. Polishing reached the 35-iteration limit. |
| TS_01 renewal | Reconstruct and postprocess between detector fits. Regenerate observations after polishing. Repeat masked refinement, join, reconstruct and postprocess. | The 64 new stacks occupied 35,717,120 bytes. The final average shows a central opening and six lobes under imposed symmetry. Phase randomisation and discontinuous FSC make the reported 31.4 Å an unreliable resolution claim. The sequence handoff stops before inference. |
| TS_1 orientation | Start with a sphere 130 Å in diameter, sampled on 64³ at 4 Å, filtered to 60 Å. Refine with O symmetry, an initial 40 Å cutoff and 326 stacked particles. Join at iteration 8. | Half membership remained 163 and 163. Check the hollow shell and both unfiltered maps. The radial density maximum was at 48 Å on the combined map. Thresholding at 0.04 selected 7,314 voxels. Use the resulting binary mask and the two unfiltered maps with their original Warp source. |

The joins were requested explicitly for these bounded demonstrations. Keep the immediately preceding split checkpoint when planning a longer run. A display threshold and an imposed symmetry do not independently validate molecular identity or handedness.

## Replay the separate continuation demonstration

Use the unpacked source release with the test extra and the pinned [RELION profile](backend-inventory.md). Set the RELION library, executable and MPI paths as in [Configure the workers](#configure-the-workers). The synthetic example needs the serial and MPI programs and can run on CPU. Run from the unpacked root, with enough free temporary space for a disposable project and the configured disk reserve. Keep the two cases sequential.

```sh
WEDGE_INTEGRATION=1 python -m pytest -qs @tests/scientific.txt tests/test_sta_return.py
```

The test generates nine signed detector projections of 24 asymmetric particles, exports a linked optimisation set and reference, and starts a separate native classification. The chosen input is `Class/run_it002_optimisation_set.star`. An unfinished sibling job has no role. The negative controls disconnect one stack, supply a different image, and choose an optimiser from the wrong iteration. These checks run on disposable files only.

Each interface starts with a fresh fixture. The Python service and `wedge sta` each import the selected classification, select the class with the largest minimum half count, refine after a project move, continue the selected split checkpoint, inspect the joined result and export it. The test reports a particle trace and map digests. Expect two unfiltered halves and one combined map, each 32³ at 4 Å. In the reference run the populated class contained 12 particles in each half. The seed is fixed but classes can exchange labels. The final native `Next/run` reads the exported optimisation set with no STAR edits. Pytest skips these controls when the integration environment is disabled. A skipped demonstration leaves native consumption unverified.
