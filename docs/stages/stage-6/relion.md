# RELION 5.1.1 tomography

Use [the command catalog](backends.md) for individual settings and [the operation table](matrix.md) for runnable profiles. These jobs use RELION commit `e7823d2650c1ee752f819f27ab173c1839a05b47` and the named workers below. The manager version alone cannot identify the engine that computed the pixels.

## Choose an operation

| Profile | Input | Actual computation |
|---|---|---|
| `relion.serialem` | SerialEM MDOC plus movies or corrected views | RELION Python builds an optics and exposure ledger and STAR tables |
| `relion.motion` | Original MRC movies and gain | RELION on CPU estimates motion and writes sums and optional spectra |
| `relion.ctffind` | Unweighted corrected images | RELION calls CTFFIND 4.1.14 once per selected image |
| `relion.ctffind5` | Unweighted corrected images | RELION calls CTFFIND 5.0.2 with a checked prompt adapter |
| `relion.imod-patches`, `relion.imod-fiducials` | Unweighted views and a nominal axis | RELION C++ calls IMOD 5.1.12 for patch or bead alignment |
| `relion.python-imod-patches`, `relion.python-imod-fiducials` | The same view contract | RELION Python calls IMOD with its own directives |
| `relion.aretomo2` | A complete single-axis series | RELION C++ calls AreTomo2 1.1.2 on one GPU for alignment |
| `relion.aretomo2-wbp` | The 31-view geometry below | The same pair fits the series and reconstructs it by weighted backprojection |
| `relion.tomogram` | Unweighted projections, optics and measured STAR geometry | RELION reconstructs directly on CPU with no refit |

These profiles add native results to a pinned project revision. Original views, corrections, exclusions and selection stay intact. Use `science native-result` for typed values, provenance, diagnostics and archive paths. A successful fit does not guarantee accurate coordinates, acceptable resolution or the correct specimen hand. Inspect the fit before interpreting the result. These jobs do not chain arbitrary backend models. The existing `relion.cpu` profile keeps its original contract for a frozen alignment.

## Try a reconstruction

From an installed environment in the extracted source tree, set up the CPU executable and libraries below. Use a new directory with room for 21 projections, 42 half images, a private working copy and a 160 × 160 × 64 float32 volume. The example uses four asymmetric markers, a +13° axis, 4 Å pixels and alternating acquisition about zero. Its static, unweighted frames have known zero motion. The mean-preserving example deliberately omits weighting and CTF correction.

```bash
wedge science discover --profile relion.tomogram
demo=$(mktemp -d)
export WEDGE_HOME="$demo/home"
project="$demo/project"
python -I scripts/stage6/relion_example.py "$demo/inputs"
wedge project create "$project"
wedge intake preview "$project" "$demo/inputs/source.json" > "$demo/check.json"
receipt=$(python -c 'import json,sys; print(json.load(sys.stdin)["receipt"])' < "$demo/check.json")
wedge intake execute "$project" "$demo/inputs/source.json" --expect "$receipt" > "$demo/intake.json"
python - "$demo" <<'PY'
from pathlib import Path
import json
import sys
d = Path(sys.argv[1])
parent = json.loads((d / "intake.json").read_text())
assert parent["state"] == "succeeded"
request = {
    "format": "wedge.science-request/1",
    "profile": "relion.tomogram",
    "inputs": [{"series": "WT_seriesA", "pins": {"series": parent["revision"]}}],
    "parameters": json.loads((d / "inputs/scalar.json").read_text()),
    "timeout_s": 900,
}
(d / "request.json").write_text(json.dumps(request))
PY
wedge science preview "$project" "$demo/request.json"
```

Check the input revision, selected series, adjustments, software identities, memory and space. Once `WT_seriesA` is eligible, save and replay the recipe.

```bash
wedge science recipe "$project" "$demo/request.json" > "$demo/recipe.json"
wedge science replay "$project" "$demo/recipe.json" > "$demo/status.json"
revision=$(python -c 'import json,sys; print(json.load(sys.stdin)["publication"])' < "$demo/status.json")
wedge science native-result "$project" "$revision" WT_seriesA relion.tomogram --audit > "$demo/result.json"
```

The `engine` field names `relion_tomo_reconstruct_tomogram`. Inspect `report.details` and `contents`. Use `wedgetomo.native_results.inspect(project, revision, "WT_seriesA", "relion.tomogram", audit=True)` with a `Path` for the same check from Python. Audit reads retained evidence and can take longer than routine status. Replaying a recipe creates a fresh attempt. Preserve the project and recipe together.

To try a different calculation on the same inputs, save a separate request with the same `inputs`. For the optional real-space CTF example, use the contents of `inputs/ctf.json` as the parameters. For the optional Fourier Wiener control use `{"fourier":true,"binned_angpix":8,"regularisation":7,"ctf_intact_first_peak":true}`. Read the [weighting limitations](#weighting-and-sampling) and check the preview before saving a new recipe. Use distinct filenames for the new request, recipe, status and result.

## How to read the result

The top-level `sections` and `processed` fields use **source section order**. Read `report.details.view_ids` for the native result order in import, alignment and reconstruction. Motion and CTFFIND store that order in `report.details.calibration.views` with the exposure and section indices. Relate them by ID. For instance, the +11° example used chronological sections with alternating exposure about zero. The aligned stack begins with `v30` at −60°, whose zero-based source section is 29. It reaches `v01` at the middle. A section number and an exposure rank are different quantities.

The archive keeps the control files, worker calls, native outputs and diagnostics. WedgeTomo shares the original managed images between attempts and puts private working copies in disposable storage. The wrapper may create more working stacks or links. The manager's staged input stack and temporary prealignment are checked and released. Use the preview for shared, additional and temporary bytes including reservations for concurrent jobs. Wait for competing transfers to finish if admission fails. A clean retry does not ask RELION to reuse files from an earlier attempt.

### SerialEM and film

Attach the original `.mdoc` as the first native asset of `relion-serialem-5.1.1-e7823d2`. Keep every ZValue, unique date and time, stage position in µm, calibrated dose, image identity and exclusion. State the defocus hand even when the absolute specimen hand is unknown. Use original movies or `images_are_motion_corrected=true` for corrected views. State `dose_per_tilt_image` or `dose_per_movie_frame` in e⁻/Å² as appropriate. Excluded exposures still contribute to pre-exposure. An optional second detector MTF STAR needs `use_mtf=true` and a uniform frequency grid from 0 to 0.5 inverse pixel. The import records the reference without filtering pixels.

For motion, bind the `movies` role. Supply a declared gain and original exposure ledger. Global alignment uses a 1 × 1 grid. Local fits need at least three patches on each axis. `group_frames` controls local trajectories. Dose weighting can save both branches with `save_noDW=true`. Half sums require the unweighted branch. Keep early binning for unweighted images. In this build delayed binning gave wrong unweighted pixels. The only late-binning profile requires a weighted-only 2× result. `preexposure` adds to the supplied priors. Do not count the same exposure twice. The manager's accumulated motion label says Å but the value is in input pixels. Read both scales in the result. EER partial groups can lose events. This movie job accepts MRC. MotionCor2 is a separate delegated path with no qualified worker run here.

The external manager was checked for gain orientation and 42 outgoing calls. MotionCor2 worker pixels, patch estimates and GPU activity await a licensed executable. Keep that path out of project execution. Do not substitute MotionCor3 in an existing recipe. In a separate MotionCor3 1.2.4 control, the RELION manager lost patch records and the worker ignored the starting dose in its selected-frame sum. Half sums contained dose weighting. An extra CTF image appeared even though the request concerned motion.

### Optical estimates

Choose a worker explicitly. Use `ResMin=30` and `ResMax=7` in Å for the default project interval. The RELION 100 Å lower-frequency default fails on 4.1.14. Both profiles limit `ResMin` to 50 Å. Specify positive search bounds in Å. The nominal-defocus alternative takes unique `nominal_view_ids` paired with **negative µm** values and a positive search range. Optional phase-search controls are in degrees. Distinguish the worker's phase in radians from the STAR angle in degrees.

* `relion.ctffind` runs CTFFIND 4.1.14. This worker skips the sample tilt question, consumes the first of the two final “no” answers at the expert prompt and ignores the last answer.
* `relion.ctffind5` runs CTFFIND 5.0.2. Without a phase search, RELION sends 19 answers. The worker uses the final two to disable tilt and thickness estimation. WedgeTomo **appends one “no”** to disable expert mode. During a phase search the tilt prompt disappears. The 22 answers already cover thickness and expert mode, so the adapter sends the stream unchanged.

The project checks each question and echoed answer before publication. See `manager_input` and `worker_input` on each estimate for the original and delivered streams. Neither profile runs a tilt search. In the 5.0.2 result, the raw zeros for tilt axis, tilt and thickness are unused columns. They do not establish the actual angle or thickness. Select the profile matching the worker. Changing the binary behind a profile invalidates the preview.

The worker's printed search header says µm for numerical bounds in Å. A fitted limit finer than the axial Nyquist period does not demonstrate resolution beyond that limit. The separate ice-statistics diagnostic has a frequency-indexing discrepancy in this build. No fitted values are applied to the source. Keep the project path short because this manager uses a 180-byte buffer for the working directory including the generated attempt suffix.

### Alignment through IMOD

Supply distinct active angles precise to 0.01°, one fractional dose, calibrated unweighted images and a defocus hand. For the tested 2× prealignment, use even detector dimensions at least 128 px and a pitch strictly between 10/3 and 20/3 Å. The sample patch parameters were `patch_size_nm=24` and `patch_overlap_percent=20`. Add `thickness_nm=25.6` for C++. The Python manager truncates a nonintegral patch width and C++ rounds it. For 4 nm beads set `fiducial_diameter_nm=4`. The C++ profile also requires `fiducial_template="bin2"`. Its default 8× prealignment missed the landmark bound on the small series.

Inspect the alignment log and retain the native XF and offset-corrected TLT. The wrapper stack can carry a placeholder pitch of 1 Å or 0. Use the recorded calibration. The STAR projection is diagnostic if its full-field difference from native geometry exceeds 0.001 px. The STAR leave-out error can be zero even when the IMOD log reports a nonzero value in nm. A manager exit code alone is insufficient to establish a fit. Selecting one series with the Python manager's `--tomogram-name` failed before alignment in all three tested subcommands. Each project attempt stages one complete series.


### AreTomo2 delegation and physical GPU use

These two profiles fit anew. They do not use the separate [AreTomo3](aretomo.md) worker. Supply consecutive exposures at uniform dose with no omissions or prior-dose gaps. Use a nonzero axis, an odd count from 21 to 31 symmetric 512 × 512 views including 0°, a tilt extent from ±40° through ±60°, and 2–4 Å sampling. Tilt, dose and axis must be representable to two decimal places. Set `thickness_nm` to the physical extent of 64 unbinned pixels. Direct controls covered 21, 25 and 31 views at 2, 3 and 4 Å respectively.

The worker refines the axis without a tilt-offset search. It prints zero pitch before loading the calibrated stack. It receives no accelerating voltage and applies neither dose filtering nor CTF correction. Reject any change in view membership or exposure rank. Use `report.details.model.aln` for shifts in unbinned pixels and zero-based tilt section and chronological rank. STAR translations are in Å. Read the axis scores as fit diagnostics. A poor fit can retain every view.

To fit and reconstruct together use the `relion.aretomo2-wbp` profile with the following parameters.

```json
{"thickness_nm": 25.6, "wbp_depth_px": 128, "wbp_bin": 2}
```

Use exactly 31 views, −60° to +60° in 4° increments and 4 Å pixels. The manager requests WBP and flips the output to XYZ. The native completion line incorrectly says SART. RELION also prints the wrong STAR filename. Read `out/tomograms.star` and `out/tomograms/rec_S4.mrc`. STAR gives unbinned dimensions. The stored grid is 256 × 256 × 64 at 8 Å. The header origin is zero. The physical coordinate of the first voxel relative to the centre of this grid is (−1020, −1020, −252) Å. The optional XY and XZ sidecars have placeholder 1 Å headers and use the pre-flip order. Do not use them to set the volume scale.

The GPU request is for one physical device, a 3 GiB device reservation, 3 GiB host memory and one CPU thread. The manager runs outside the CUDA worker. The audit checks the worker PID against the logged delegation and reads the allocation and kernel records. WBP requires additional measured projection filtering and backprojection. Missing evidence or an incomplete allocation interval can fail an otherwise successful computation. WSL can omit the per-process memory count. The trace and driver observations remain mandatory. Wait for the release record after cancellation. Acknowledging the request can be much faster than draining the worker.

The Python AreTomo wrapper, nonzero tilt corrections, reconstruct-only reuse, SART and delegated CTF output remain diagnostic. On one trial the reconstruct-only path dropped a 1.5° X tilt from every view. The CTF path treated a phase in radians as degrees. Do not reuse those STAR tables as calibrated corrections.

### Projecting and reconstructing from STAR

Use `wedge.intake/2` with native profile `relion-projections-5.1.1-e7823d2`. Follow the [example generator](../../../scripts/stage6/relion_example.py) for the exact file order. Supply `global.star`, `views.star` and optional even and odd partners. Keep full images in the source. List every selected view once. Use one consistent optics group, kV, Cs in mm, amplitude fraction, pitch in Å, defocus U and V in Å and astigmatism angle in degrees. The defocus gradient hand is independent of specimen hand. Half images must be distinct partners with the calibrated full sum. Sum agreement alone cannot establish the original frame parity.

The forward calculation rotates a point about X, then Y, then Z and adds the two STAR shifts. An explicit tilt offset changes the Y rotation. `relion_geometry.Series.detector_px` takes a specimen position in Å relative to the tomogram centre. The zero-based detector centre is at integer half-width and half-height. Ignore neither the origin offsets nor the physical pitch.

### Weighting and sampling

The default CPU job uses real-space reconstruction and 3D Wiener weighting without CTF correction. There is no dose weighting. `no_weight` selects plain backprojection and `pre_weight` weights 2D slices. Use `keep_mean` for the retained-mean control. The input origin `x0,y0,z0` and depth `d` are in unbinned pixels. Use `bin` or `binned_angpix`, with the original pitch or 2× sampling. The output grid must be even. `Fc` requires 2× sampling. The CPU profile limits a volume to 24 × 2²⁰ voxels and the input series to 32 × 2²⁰ pixels. The optional `do_proj` sums a Z interval in **output** pixels including both endpoints. A requested thickness of 8 sums 9 planes. A clipped sum is refused.

**Real-space CTF is optional.** Set `ctf=true` for Wiener division even when `no_weight` is set. `skip_wiener=true` activates CTF premultiplication without division. This build **fixes the CTF factor at one below the first peak**, then applies the STAR scale or the cosine of the adjusted Y tilt. The control with a sine throughout the band differed by 26.6% of peak. Every CTF path requires per-view phase in degrees. Supply zero only if established.

For Fourier inversion use `fourier=true`, `binned_angpix`, a square input and an even padded output box at most 224 pixels wide. Defocus U and V must each be at least 100 Å. The worker resets CTF scale to one. `ctf_intact_first_peak` preserves the low frequencies. Rotation rounding affects frequencies at the support boundary. The Fourier projection adds values before the stored volume is rounded to float32, so summing the saved slices can differ slightly.

* **Fourier Wiener** uses matched even and odd images to estimate signal-to-noise ratios and combines them into one result. `regularisation` sets the native `--lambda` penalty, which defaults to 10. Requests also accept `lambda`. Supply only one spelling. The saved request preserves your spelling. An explicit value, even 10, stays out of `defaults_applied`. If you omit both keys, `defaults_applied.regularisation` is null and the worker uses 10. Zero disables smoothing. Avoid interpreting unsmoothed estimates near CTF zeros. In this build the solver's objective and gradient disagree. On the 21-view control with a penalty of 7, the native volume differed from the mathematical solution by 2.95% of peak. The same-engine checks establish reproducibility. They do not establish optimal weighting.
* Set `skip_fourier_wiener=true` to use the full sums for CTF premultiplication without the Wiener solver. Leave `regularisation` unset.


## Inspect individual settings

To check option names and native defaults without executing RELION, save the following as `relion-options.json`.

```json
{
  "format": "wedge.native-settings/1",
  "package": "RELION",
  "build": "5.1.1 e7823d2",
  "tool": "reconstruct_tomogram",
  "parameters": {
    "t": "global.star", "tn": "WT_seriesA", "o": "out/",
    "w": 160, "h": 160, "d": 64,
    "x0": 0.5, "y0": 0.5, "z0": 0.5,
    "no_weight": true, "keep_mean": true, "j": 1
  }
}
```

```bash
wedge science catalog --package RELION --tool reconstruct_tomogram --human
wedge science catalog --package RELION --tool motioncorr_runner --coverage advanced --human
wedge science catalog --package RELION --tool "relion_python_tomo_import SerialEM" --human
wedge science settings relion-options.json
wedge science command relion-options.json
```

```python
from pathlib import Path
from wedgetomo import relion_options
from wedgetomo.backend_settings import Settings

settings = Settings.model_validate_json(Path("relion-options.json").read_bytes())
invocation = relion_options.compile(settings)
print(invocation.program, invocation.argv)
```

The `wedge.relion-invocation/1` record distinguishes requested arguments, defaults, inactive settings, precision changes and derived effects. For example, this CTFFIND manager reads `j` without forwarding it to the worker, the legacy `early_binning` switch has no independent effect, and `bfactor_per_edose` leaves reconstruction unweighted by dose. The inventory includes settings tested at the parser and in standalone controls. Rendering a command does not start a job or qualify that combination for project execution.

## Set up the pinned programs

Use absolute paths in the invoking shell. Keep the project and the vendor installations separate. `science discover --profile` reports the required build, component hashes, worker and hardware. Review any missing or changed files before processing. An executable with the same name can use different libraries, STAR conventions, wrapper defaults or prompts.

| Applies to | Locations |
|---|---|
| CPU reconstruction | Put `relion_tomo_reconstruct_tomogram` on PATH. Set `WEDGE_RELION_LIB` to the build's FFTW, image and C++ runtime library directory. |
| Other C++ managers | Use the same library directory. Set `WEDGE_RELION_MOTION`, `WEDGE_RELION_CTF` or `WEDGE_RELION_ALIGN` to `relion_run_motioncorr`, `relion_run_ctffind` or `relion_align_tiltseries` respectively. Set `WEDGE_RELION_GS` to `bin/gs` in the Ghostscript 10.06.0 prefix with its libraries, fonts and profiles. |
| Optical fitting | Set `WEDGE_RELION_CTFFIND4` for 4.1.14 or `WEDGE_RELION_CTFFIND5` for 5.0.2. Each variable points to the corresponding `ctffind` executable. |
| Python import and IMOD | Set `WEDGE_RELION_PYTHON` to the pinned environment's `bin/python`, `WEDGE_RELION_SRC` to the RELION `src` directory containing `tomography_python_programs` and `WEDGE_RELION_IMPORT` or `WEDGE_RELION_PYALIGN` to the corresponding RELION launcher. |
| Both IMOD managers | Set `WEDGE_RELION_BATCH` to IMOD 5.1.12 `bin/batchruntomo` and `WEDGE_RELION_ALIGNLOG` to `alignlog`. Use the [Etomo runtime paths](warp.md#imod-5112) for Java, Qt and native libraries. IMOD's standard discovery link, directive files and runtime must be present. |
| Both AreTomo2 jobs | Set `WEDGE_RELION_AT2` to AreTomo2 1.1.2 built for CUDA 12.1, `WEDGE_RELION_AT_LIB` to its C++ and GCC runtime libraries and `WEDGE_RELION_NVIDIA` to the parent of `cufft`, `cuda_runtime`, `nvtx` and `nvjitlink`. Install the [qualified observer](../stage-4/gpu.md) as for other supervised jobs. |

WedgeTomo builds separate child environments and selects a single thread. The combination of instrument, controls, programs and tested geometry bounds each claim. The installation does not bundle RELION, model weights, vendor software, CUDA or any measured data. The research workspace keeps the measurements and raw controls separately under `evidence/stage-6/6E/README.md`.
