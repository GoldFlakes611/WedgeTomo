# WarpTools 2.0.0dev41

Use [the profile table](matrix.md) for runnable operations and [the command catalog](backends.md) for individual settings. This guide covers the pinned Linux build. A different launcher, native library, plugin or delegated executable can change the result. Check the installation before scheduling work.

## Choose the route

| Goal | Profile | What you get |
|---|---|---|
| Correct a selected series of original movies | `warp.motion` | Calibrated, motion-corrected unweighted projections for `wedge.stack` and optional weighted images in a separate branch |
| Inspect one calibrated movie or refine its motion and optics together | `warp.film` | Native motion grids, CTF fits or both and the requested averages |
| Export the same movie at a new sampling | `warp.export` | New native sums using the existing fit |
| Fit unaligned tilt optics jointly | `warp.tilt-ctf` | Individual CTF initialization and a distinct joint estimate for nine tilts |
| Assemble a native stack or estimate the sample inclination | `warp.stack` or `warp.level` | Original view associations, stack and angle partner or inclination angles |
| Use the native IMOD wrapper | `warp.etomo-patches` or `warp.etomo-fiducials` | Warp stack, CPU Etomo alignment, IMOD files and the actual Warp import |
| Use the native AreTomo3 wrapper | `warp.aretomo3` | Alignment only, per-view model, ALN including requested local fits, imported global transforms |
| Reconstruct with the existing Warp import | `warp.tomogram` | Native volume, original metadata and optional halves, CTF volume or deconvolved products |

Keep the [Stage 4 operations](../stage-4/warp.md), `warp.import` and `warp.reconstruct` for their original contracts. The nine new profiles store **separate native results** alongside a pinned input. Reading a result leaves the source selection and correction history intact. An optical fit does not apply a CTF correction to the input. A wrapper result does not replace a project alignment. There is no general conversion of these models between engines in Stage 6.

### Compare direct alignments

From an installed environment in the extracted source tree, choose a new destination on a filesystem with room for the inputs, private work and retained results.

```bash
wedge science discover --profile warp.motion
wedge science discover --profile imod.patch
wedge science discover --profile aretomo3.fit
python -I scripts/stage6/coordination.py "$PWD/direct-demo"
python -I scripts/stage6/coordination.py --check "$PWD/direct-demo"
```

The example writes 32 synthetic six-frame exposures at 4 Å per pixel, including an excluded repeat at +12°. It calibrates the gain once, uses Warp motion correction and assembles the 31 selected **unweighted** images with WedgeTomo. The IMOD patch fit and the AreTomo3 fit both refer to that stack revision. Neither calls a Warp alignment wrapper. IMOD runs directly on CPU. AreTomo3 uses CUDA, estimates CTF at 300 kV and produces a coupled WBP volume with CTF correction off. The direct routes test geometry. The synthetic defocus of 21,000 Å is below this AreTomo3 search's starting range at 4 Å. Use the calibrated optical controls described in [AreTomo3](aretomo.md) to assess its optical results.

Inspect `summary.json` for the two input revision IDs, actual programs, GPU kernel counts and marker residuals. The example checks known signed coordinates, the rejected exposure, the original correction order, stack hashes and the actual programs on reload. Keep `commands.jsonl`, the requests, recipes and per-job results. A failed attempt stays recorded. Use `wedge science status` and the [recovery steps](#check-a-result-and-recover) before retrying it.

During the initial intake, transfers require exclusive use of the project filesystem's WedgeTomo reservation. Let other jobs finish before launching this example. If admission fails here, the project can have a new intake job with no attempts or published assets. The demonstration creates a fresh directory each time. Use a different destination to repeat it, and keep the original record. `--check` reads an already completed demonstration offline.

## Inspect an individual command

```bash
wedge science catalog --package WarpTools --tool ts_aretomo3 --human
wedge science catalog --package WarpTools --tool fs_motion_and_ctf --coverage advanced --human
wedge science catalog --package WarpTools --tool ts_reconstruct --option halfmap_frames --human
```

Save the following as `motion-options.json`.

```json
{
  "format": "wedge.native-settings/1",
  "package": "WarpTools",
  "tool": "fs_motion",
  "build": "2.0.0dev41",
  "parameters": {
    "settings": "frame.settings",
    "grid": [2, 2, 6],
    "range_min": 400,
    "range_max": 12,
    "bfac": -350,
    "averages": true,
    "average_halves": true,
    "skip_first": 1,
    "skip_last": 1
  }
}
```

```bash
wedge science settings motion-options.json
wedge science command motion-options.json
```

`settings` validates a draft. `command` requires the arguments for a complete invocation. The resulting `wedge.warp-invocation/1` includes defaults, derived values, options with no effect, argument spelling and aliases. A false switch is omitted. No files are processed. Use a qualified job profile to run the computation under resource limits. Setting a different value in a rendered command does not change a saved job.

```python
from pathlib import Path
from wedgetomo.backend_settings import Settings
from wedgetomo import warp_options

settings = Settings.model_validate_json(Path("motion-options.json").read_bytes())
invocation = warp_options.compile(settings)
print(invocation.program, invocation.argv, invocation.derived)
```

The catalog spans 411 keys on 22 interfaces. The 359 stable options have measured native delivery, including 199 common and 160 advanced. Delivery confirms what the installed parser received. It does not show that a solver used the option, that every combination works, or that a physical model can be transferred. Twenty-four options had no independent effect in these profiles. Check `derived.inactive` and the individual restrictions. The working subset is described below.

## Run a job

Replace the series and pin with an intake that meets the chosen profile. Use a new output directory. For one calibrated film, save the following as `film.json`.

```json
{
  "format": "wedge.science-request/1",
  "profile": "warp.film",
  "inputs": [
    {"series": "sample", "pins": {"movies": "0123456789abcdef0123456789abcdef"}}
  ],
  "parameters": {
    "view_id": "target",
    "command": "fs_motion",
    "exposure": "movie",
    "skip_first": 1,
    "skip_last": 1
  },
  "timeout_s": 900
}
```

```bash
wedge science discover --profile warp.film
wedge science preview "$PROJECT" film.json --human
wedge science recipe "$PROJECT" film.json > film-recipe.json
wedge science replay "$PROJECT" film-recipe.json > film-result.json
FILM=$(python -c 'import json; print(json.load(open("film-result.json"))["publication"])')
wedge science native-result "$PROJECT" "$FILM" sample warp.film --audit > film-native.json
```

Always inspect the status, runtime, eligibility, resource estimate and effective settings first. A saved recipe binds project, revisions, settings, executable and dependency identities. Re-preview when a dependency changes. Use the `movies` pin for `warp.film`, `warp.export` and `warp.tilt-ctf`. Use `series` for the other six new profiles. An export needs the revision containing the motion fit for the **same** view. The parent native evidence must be available.

### Film and exposure conventions

Select calibrated MRC2014 float32 movies with an oriented gain map, unbinned detector and complete frame doses. Both detector dimensions must be even and in 512–4096, pitch 0.5–4.5 Å per pixel, 3–32 frames and at most 150 million samples per movie. Apply the recorded gain exactly once in float64 and stage float32 samples. Supply the original view ID. Choose `fs_motion`, `fs_ctf` or `fs_motion_and_ctf`. Use only settings for the selected steps.

* Motion defaults to a 1×1×3 grid, 500–10 Å and B factor −500. The physical 2×2×6 control used `grid`, `bfac`, `range_min` and `range_max` as in the draft above. A 2×2×3 fit on the same nonuniform field missed the 0.5 px endpoint bound. Inspect spatial and temporal knots and off-grid positions. Do not infer accuracy from a completed fit.
* `exposure` defaults to `unweighted`. `movie` uses the positive total in e⁻/Å². `frame` sends a negative value per frame. The weighting origin is the start of this movie. Earlier tilts remain in the acquisition ledger. Skips affect the averages, with weight times from the acquired frames and parity from the retained order. The first retained frame is in the even image. A weighted sum cannot stand in for the ordinary unweighted stack.
* `warp.export` takes `view_id`, `averages`, `average_halves`, `skip_first`, `skip_last` and optional `bin_angpix`. The native rate and twice the original Å per pixel are supported. Re-export retains the original solution and weighting. A new motion grid requires another film fit.
* Set film CTF fields using `c_grid`, `c_window`, `c_range_min`, `c_range_max`, `c_defocus_min`, `c_defocus_max` and `c_fit_phase`. Defaults use 1×1×1, 512 px, 30–10 Å, 0.5–5 µm and no phase search. Voltage, Cs and amplitude fraction come from intake. No time-varying CTF fit. On the tested asymmetric fields 30–10 Å recovered defocus and azimuth more reliably than 30–5 Å. Inspect the original fit band, two principal values and the signed phase convention. The extrapolated display background can vary outside the fitted band.
* The EER settings can be rendered. Native Warp grouping can discard a last incomplete group. The tested detector also exceeds this workstation's safe memory budget. There is no Warp EER processing claim from parser delivery.

Keep the original gain file and its orientation flags together. A direct native test encoded the same gain as a column reversal followed by transpose, then as a row reversal on the transposed reference. The two preparations differed by one half-precision step at 5,755 of 786,432 output samples. Direct and typed runs agreed for each fixed preparation. Do not assume both encodings give interchangeable native pixels.

### Tilt optics and inclination

`warp.tilt-ctf` takes exactly nine selected single-frame calibrated 2304 × 2304 exposures at 2 Å, a complete original chronology, `hand` set to `positive`, the ordered `view_ids` and a corresponding `axes_deg` array. Use a 512 px window, 30 Å low-frequency limit, `range_high` of 10 or 8 Å, 0.5–5 µm defocus interval and phase fitting enabled. Inspect the nine individual seeds separately from the joint fit. `report.details.report.at` in the Python model evaluates the joint estimate for a view at fractional detector coordinates. A center estimate alone cannot establish the spatial gradient. The supplied optical direction does not establish specimen handedness.

`warp.level` estimates two inclination angles from a textured plane and at least three low-tilt images. Use the stack restrictions below. `patch_size` is in Å, default 500. The raw axis is unchanged. In the test at true inclination (+2.5°, −4°), the 4 Å fit returned (+2.7445°, −3.7556°). The 8 Å fit with a 384 Å patch returned (+2.1927°, −4.5264°). Do not treat leveling as a global alignment or a local displacement field.

## Run a wrapper on the same stack

Finish the [direct example](#compare-direct-alignments) first. Set `direct` to that example's output directory. Choose **one** route per run. Use `profile=warp.etomo-patches` for IMOD or `profile=warp.aretomo3` for AreTomo3. Configure the additional [IMOD](#imod-5112) or [AreTomo3](#aretomo3-222) dependencies first. Each run needs a fresh recipe and a free device.

~~~bash
direct=${direct:-"$PWD/direct-demo"}
profile=warp.etomo-patches
out=$(mktemp -d)
echo "$out"
export WEDGE_HOME="$direct/home"
project="$direct/project"
wedge science discover --profile "$profile"
python - "$direct/summary.json" "$profile" > "$out/request.json" <<'PY'
import json, sys
with open(sys.argv[1]) as source:
    study = json.load(source)
assert study["verified"] and study["alignment_wrappers"] is False
stack = study["jobs"]["stack"]["publication"]
assert stack == study["jobs"]["patch"]["input"] == study["jobs"]["fit"]["input"]
json.dump(dict(format="wedge.science-request/1", profile=sys.argv[2],
               inputs=[dict(series="asym", pins=dict(series=stack))],
               parameters={}, timeout_s=900), sys.stdout)
PY
wedge science preview "$project" "$out/request.json" --human
wedge science recipe "$project" "$out/request.json" > "$out/recipe.json"
~~~

Check that `asym` is eligible, that the pin matches the stack publication and that the workers, assumptions and defaults match your intention. For example, Warp's AreTomo3 wrapper omits voltage and skips CTF estimation. Run only after checking the preview.

~~~bash
wedge science replay "$project" "$out/recipe.json" > "$out/batch.json"
rev=$(python -c 'import json,sys; b=json.load(sys.stdin); assert b["state"]=="succeeded"; print(b["publication"])' < "$out/batch.json")
wedge science native-result "$project" "$rev" asym "$profile" --audit > "$out/result.json"
~~~

Keep the batch, audited report and original child files. Compare the ordered fit rows with the stack and the subsequent selection in the Warp XML. Each wrapper has its own publication. Rerunning the direct example's `--check` command still checks the two original fits.

## Understand the two wrappers

The stack and delegated project profiles take an unaligned, unweighted series of 3–64 selected 512 × 512 projections at 4 Å per pixel. Preserve the original axis, section number, view ID, signed tilt and dose history. Some alignment methods need more observations. For Warp names `vNNNN.mrc` the digits denote the **original zero-based section**. Staging keeps the original movie for its header and a separate prepared average. A calibrated stack-only source supplies a single image per view. Only the selected views enter `S4.tomostar`. A skipped exposure still contributes to the prior dose. The 4 Å stage copies each normalized float32 projection. At 8 Å the pinned worker uses Fourier cropping on a 256 × 256 grid. Original full Warp images can be unnormalized sums. The six-frame example divides the promoted samples by six to obtain the reference averages.

The project records the manager command, queue, working directory, actual calls and native files. The CPU manager uses an external queue. One measured GPU worker consumes it. Assembly at the original sampling uses GPU thumbnail work even when no resampling is required. Inspect `proc/tiltstack/S4/S4.st` and `S4.rawtlt` together. Both wrappers import tilt angles and global XF values into `proc/S4.xml`. In the native Warp convention the offset is −Rᵀt times the alignment pitch in Å. The model origin is half the box length. To use sample-center coordinates, subtract half the pitch on all three input axes and add it back on detector X and Y. A different tilt-sign convention can reverse the recovered depth.

Set `min_fov` between zero and one to filter views **after** alignment import. Zero is the default. Warp estimates visible area on a 100 × 100 plane. Review the individual `enabled` and `fov` fields. The input stack and the native fit retain their original rows. The projector refuses disabled IDs. A sparse or ambiguous registration can give a misleading solution even if the task finishes.

The standalone importer kept a view exactly at the requested fraction. Raising the threshold from 0.8406 to 0.8407 dropped that view. A cutoff of 1 removed every view in the test series, even though Warp returned success. WedgeTomo refuses to publish an empty alignment. Both project wrappers retained all 31 fitted rows and enabled 28 views at 0.913 on the example stack.

Native `ts_stack --mask` replaces masked regions with noise and can change pixels up to eight pixels outside them. In the controlled TIFF example the row order was reversed relative to MRC. The project profiles stage unmasked inputs. A standalone stack test does not establish the quality of a masked alignment.

### IMOD 5.1.12

Use the [Warp runtime](../stage-4/warp.md) and the [IMOD runtime](imod.md). The two wrapper profiles additionally require the pinned headless Etomo installation, its versioned scripts, Java 17, Qt5 Core and native libraries. Set these four absolute directory paths in the invoking shell. Keep the environments separate.

| Variable | Required location |
|---|---|
| `WEDGE_ETOMO_IMOD` | IMOD 5.1.12 root with `VERSION`, `bin`, `pylib` and the Etomo resources |
| `WEDGE_ETOMO_JAVA` | Java home with the headless runtime |
| `WEDGE_ETOMO_QT` | Directory with the measured Qt5 Core, ICU and related libraries |
| `WEDGE_ETOMO_LIB` | Directory with the pinned FFTW, image and compiler support libraries |

Check `wedge science discover --profile warp.etomo-patches`. The adapter checks the dependency set and runs headlessly in an isolated attempt. Missing dependencies block only affected profiles.

* `warp.etomo-patches` uses a 500 Å patch by default. For another tested sampling use `{"angpix": 8, "patch_size": 500}`. Inspect tracks, selected tracks, selected segments, observations, robust weighting and per-view residuals. The +11° case used 98 of 196 tracks and 294 of 588 segments. The 0.1429 nm residual is different from a per-view pixel residual.
* `warp.etomo-fiducials` requires `fiducial_size` in nm. Try `{"fiducial_size": 4, "n_beads_target": 50}` only on a suitable dense marker series. Read candidate and accepted counts, diameter in pixels, surfaces, missing points and observation residuals. The sparse input in the direct comparison cannot establish this workflow.
* The worker calls `batchruntomo` with the actual temporary directive and `-EndingStep 5` then `submfg align.com`. Inspect `etomo/calls` for the arguments, directive, file changes and exit codes. A zero batch exit can accompany an abort. WedgeTomo also checks the actual model, command files and final result.
* Project jobs use one fixed-axis fit. The measured axis-search control used a separate pass. Patch tracking repeated, while fiducials reused tracking. The two cases have different directives. `warp_etomo.plan`, `prepare`, `read` and `compare_import` support analysis of the native products.

### AreTomo3 2.2.2

Use `warp.aretomo3`, supply the [pinned AreTomo3 runtime](aretomo.md), and use the same strictly increasing signed angles with a nonzero fixed axis. Set `patches` to `[0, 0]` for global alignment or `[2, 2]` for local. The pitch is 4 Å and `alignz` is 512 Å, hence 128 pixels. The other argument values come from this specific Warp worker. The controlled +11° child ran the following vector in its stack directory.

```text
AreTomo3 -InPrefix S4 -InSuffix .st -OutDir <stack-directory> -TiltAxis 11 -1
  -AlignZ 128 -AtPatch 0 0 -VolZ 0 -ExtZ 0 -OutImod 2 -TiltCor 1
  -Cmd 1 -Serial 1 -CorrCTF 0 0 -DarkTol 0 -Gpu 0
```

The wrapper forces the extra correction operand and zero dark threshold and omits pitch and voltage. The session reports 1 Å and 0 kV. The MRC and measured alignment retain 4 Å. This route skips both CTF estimation and correction. For physical CTF estimation choose the independent `aretomo3.fit` profile. Do not infer a microscope voltage from the wrapper command. These specific overrides have approval only on this pinned combination.

* AreTomo3 removes spikes and performs linear mass normalization. Despite the native success message, `OutImod 2` writes an **unaligned** preprocessed detector stack, with separate transforms. `unaligned_stack_sha256` identifies that copy. Do not interchange it with the original stack.
* The order CSV can be incomplete. Use the project acquisition ledger. Every child ALN section, TLT and XF row must correspond to the original selected views. The ALN includes all requested local records. Only the global transform survives in the imported Warp XML. Keep the ALN and the XML as separate models. No downstream local transfer is implied.
* Inspect both `steps[0].worker.kernel_count` and `steps[0].delegated_kernel_count` inside `report`. They measure different processes. The adapter also checks their launch relationship and device reservation. The older `ts_aretomo` selects AreTomo2. Its angle export and accuracy on this control did not qualify it for project execution. Axis search on the tested AreTomo3 subset also missed the physical alignment bounds.

## Reconstruct and check the output

Use an unapplied fitted revision with its verified Warp import, original motion, average images, CTF models and complete exposure ledger. The [Stage 4 geometry example](../stage-4/geometry.md) supplies this kind of source. Use `warp.tomogram` with `{}` for the ordinary full map. It uses the stored optical model and accumulated doses. The project does not stage dirt masks. In this build `dont_mask` alone did not prevent replacement of masked pixels.

* Choose native sampling or twice that pitch with `angpix`. Defaults are 64-pixel subvolumes and padding factor 1. The other measured combination is 32 and 2. The grid affects the result. `normalize` defaults on and `invert` off. Changing either can change the scale or sign. The full-visibility trim `keep_full_voxels` is restricted to 8 Å and at most 31 views due to host memory pressure.
* `halfmap` accepts `none`, `frames` or `tilts`. Frame splitting uses the genuine frame halves. Tilt splitting sends zero-based even ordinals to the half labelled odd. Inspect the source rows. The CTF companion is a Fourier-space product with no density origin.
* `deconv` adds a second full map and **replaces** the split maps when requested. The optional strength, falloff and high-pass controls have distinct effects. Defaults are 1, 1 and 300 Å. Treat the native response as its own filter. The movie filter formula did not reproduce it. No promise of physical resolution restoration.
* Native density is float16. `shape_xyz`, `header_pitch_A`, `origin_A`, `promoted_sha256`, mean, SD, extrema and zero count refer to the reported role. Promotion to float32 preserves existing values. It cannot restore prior precision.

## Check a result and recover

```bash
wedge science status "$PROJECT" "$BATCH" --human
wedge science cancel "$PROJECT" "$BATCH"
wedge science status "$PROJECT" "$BATCH"
```

Cancel only your own active batch. Wait for the attempt to finish. For an abandoned job use `wedge science reconcile "$PROJECT" "$BATCH" "$SERIES"` as described in [the services guide](../stage-4/services.md). When resources are available and any failure has been resolved, `wedge science retry "$PROJECT" "$BATCH" --only "$SERIES"` reuses its request and creates a new attempt. Inspect the new publication. Keep all original records. Never clear an active device reservation manually.

For an existing result, `wedge science native-result "$PROJECT" "$REVISION" "$SERIES" "$PROFILE"` reads the compact record. Add `--audit` to check the archived bytes and GPU evidence. Use `native_results.inspect(root, revision, series, profile, audit=True)` from `wedgetomo` for the same checks in Python. The `wedge.native-result/1` record includes `included`, `processed`, `excluded`, original digests, commands, file inventory and a `wedge.warp-job/1` report. Inspect the actual enabled views as well as the submitted ones.

The project shares the unchanged inputs across revisions. It retains a native archive, typed result and compressed activity per worker, plus an independent editable job copy and the process records. Each attempt needs space for private staging, a new queue and sealed products before publication. Review peak and retained bytes in preview. The attempt removes temporary data when it finishes. A metadata-only export cannot provide the native archive or the original detector images. Transfer the bound assets for numerical reload or model reuse.
