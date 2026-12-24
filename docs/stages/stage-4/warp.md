# Motion correction and CTF estimation in Warp

Use an immutable [intake revision](intake.md) for each series. Keep the original movies, gain, calibration, frame order and acquisition order together. Motion correction creates one unweighted image per exposure. An optional second pass creates separate dose-weighted images. The CTF step estimates a global fit for each included unweighted view. It leaves pixels and the defocus hand unchanged.

## Check the worker

Follow [local GPU setup](gpu.md#check-this-installation) to build the observer. On the test workstation the launcher, manager and CUDA worker are separate files. Inspect the installation in an active WedgeTomo environment.

~~~bash
export WEDGE_WARP_LAUNCHER="$HOME/wedge-bin/WarpTools"
export WEDGE_WARP_TOOLS="$HOME/miniforge3/envs/wedge-warp/bin/WarpTools"
export WEDGE_WARP_WORKER="$HOME/miniforge3/envs/wedge-warp/bin/WarpWorker2"
wedge science discover --profile warp.motion
wedge science discover --profile warp.ctf
~~~

The profile expects the pinned Warp 2.0.0dev41 installation and one local GPU. WarpTools manages a private queue. A single WarpWorker2 processes all files and exits when the queue empties. Device admission, cancellation and recovery follow the [GPU workflow](gpu.md). A successful manager exit alone cannot establish processing. Publication also requires complete task records, the matching CUDA trace and verified products.

## Correct original movies

Preview checks free scratch space for the full calibrated movie stack, native results, archive, publication copies and a memory allowance. The motion profile reserves 3 GiB of host memory and 4 GiB of GPU memory. CTF fitting reserves 2 GiB on each. A second motion pass stages the original frames again. The first pass's staging copies are removed only after the processed images, frame hashes, native records and original file receipts have been checked.

Use the original unbinned gain-calibrated series with a declared detector transform, 3–32 frames per exposure and one frame per group. One series can contain 1–256 exposures. The supported detector dimensions are even, from 512 to 4096 pixels, with 0.5–4.5 Å per pixel and at most 150 million samples in one movie. The reader preserves stored rows, applies the gain in the declared orientation and writes calibrated float32 frames in that same grid. Warp receives no further gain correction.

Set P to the project directory, SERIES to the member ID and MOVIES to its intake or exclusion revision. Run from a fresh working folder.

~~~bash
python - "$SERIES" "$MOVIES" > motion.json <<'PY'
import json, sys
print(json.dumps(dict(
    format="wedge.science-request/1", profile="warp.motion",
    inputs=[dict(series=sys.argv[1], pins=dict(movies=sys.argv[2]))],
    parameters=dict(gain="declared", binning=1, dose_weight=False),
    timeout_s=900,
)))
PY
wedge science preview "$P" motion.json > motion-preview.json
python -m json.tool motion-preview.json
~~~

Review the ordered inputs, findings and runtime. Execute with the receipt from that preview.

~~~bash
receipt=$(python -c 'import json; print(json.load(open("motion-preview.json"))["receipt"])')
wedge science execute "$P" motion.json --expect "$receipt" > motion-result.json
python -m json.tool motion-result.json
~~~

The motion model has one spatial cell and three temporal knots. Warp uses the 500–10 Å range and a B factor of −500 Å². Every native frame is retained. Each exposure keeps its sampled trajectory in Å and the native grid in the archive. To read a shift in detector pixels, divide by the original pitch. Motion is already applied to the new views.

For **dose_weight** set to true, exposures must have the same positive total dose and uniform dose per frame within each movie. The launcher passes the positive total to create_settings. Warp records the negative total in the import settings, which identifies a movie total. Applying that total to each frame would overstate the dose. This branch accounts only for dose within the movie. The series ledger still carries earlier exposures, including excluded tilts. Assembly selects the unweighted branch.

## Estimate the CTF

Warp extracts a region twice the requested window size. A 512-pixel fit needs at least 1024 pixels on both axes. For the [512-square optical demonstration](geometry.md), use `"window_px": 256` explicitly at 2 or 4 Å per sample, amplitude contrast 0.07, zero phase and a 5 µm upper defocus limit. The preview refuses unsupported combinations before a worker starts.

Use separate unweighted views from intake or the preceding motion job with 300 kV, spherical aberration 2.7 mm and amplitude contrast 0.07 or 0.10. Use the recorded contrast and supply each view's exposure. Set VIEWS to the selected revision. A second estimate on the same output is refused. To compare parameters, start a new job from the unchanged parent.

~~~bash
python - "$SERIES" "$VIEWS" > ctf.json <<'PY'
import json, sys
print(json.dumps(dict(
    format="wedge.science-request/1", profile="warp.ctf",
    inputs=[dict(series=sys.argv[1], pins=dict(views=sys.argv[2]))],
    parameters=dict(fit_phase=False, voltage_kV=300, cs_mm=2.7,
                    amplitude_contrast=0.07),
    timeout_s=900,
)))
PY
wedge science preview "$P" ctf.json > ctf-preview.json
python -m json.tool ctf-preview.json
receipt=$(python -c 'import json; print(json.load(open("ctf-preview.json"))["receipt"])')
wedge science execute "$P" ctf.json --expect "$receipt" > ctf-result.json
python -m json.tool ctf-result.json
~~~

The fit uses one spatial and temporal cell, a 512-pixel window, 30–10 Å frequencies and a 0.5–5 µm defocus search by default. For a wider search set **defocus_max_um** to 8. Set **fit_phase** to true only when fitting phase is appropriate. Principal defocus values are positive underfocus in Å. The direction of the larger value is axial in the stored detector plane, modulo 180°. A negative signed difference swaps the principal axes and changes the angle by 90°. Phase is recorded in radians. The fit supplies no tilt-dependent gradient or evidence for the depth hand. Check the native spectrum and the estimated fit resolution for every view before using it.

## Inspect and reuse results

Each pass keeps the Warp settings, completed tasks, worker logs, XML, native image products and the input ledger in a ZIP archive. Keep these files private because native records may contain local paths. Portable import reads the entries without executing commands or following the original paths. Separate JSON and compressed CUDA files identify the worker, physical device, sample interval and operations.

The corrected image is the full native sum divided by its frame count. Readback compares it with the independently written odd and even groups. The complete image uses both groups. Keep the unweighted images for **wedge.stack** and use the [science workflow](services.md) to change exclusions, inspect profiles and retry only failed series. A new stack retains the original view and acquisition identities.

When the calibrated sources are available the reader independently interpolates the original frames along the recorded trajectory and applies any per-frame Fourier weighting. It checks the full image and each half. Where the predicted dose effect exceeds the rounding and contrast limits, the measured change between paired exports must recover 80–120% of that predicted change. Weak contrast limits the ability of this check to distinguish weighting. Keep the native inputs and settings even when the sums look identical.

Metadata-only import leaves all image and native locations unresolved. With an asset root, preserve the job record and all three native files per pass together. Incomplete GPU evidence prevents verification of a supplied processing result. A missing movie or gain cannot be used for independent replay. The original source is required to process that exposure again.

## Reproduce the synthetic controls

Use new directories with the detector and test dependencies installed. The first command creates the inputs without accessing the GPU. The other commands need the qualified local installation.

~~~bash
python scripts/stage4/warp_demo.py controls
python scripts/stage4/warp_demo.py control-mrc --extended --run
python scripts/stage4/warp_demo.py control-tiff --tiff --phase --run
WEDGE_WARP_INTEGRATION=1 python -m pytest -q @tests/scientific.txt tests/test_warp_integration.py
~~~

The demo allows up to a minute for a transient busy device or memory pressure to clear before each job. The checks cover the oriented gain, reversed acquisition order, an excluded exposure, known shifts, image scale, eight frequency bands, opposite astigmatism directions, phase and assembled sections. Read **motion-checks.json** and **optics-checks.json** alongside the saved requests, previews and results. The integration tests also import the individual and collected outputs with the GPU hidden and check that a reflected set of full and half images fails readback.

## Interpreting the measurements

The two synthetic controls test different detector encodings and different optics. The moving and stationary movies have known shifts. For the optical checks the demo creates separate anisotropic spectra on a larger grid. Both must recover the larger and smaller defocus within 1,000 Å and the principal direction within 10° modulo 180°. The phase test allows 0.1π radians. Check the off-axis values against the reflected and swapped-axis controls as well. A fit within its search range can still be inaccurate.

A separate measured trial used four complete ten-frame EMPIAR-11198 TIFF exposures, 3710 × 3838 pixels at 4.265 Å. Independent detector checks for this series identified transpose followed by reversal of both axes for the multiplicative gain. The calibration header and original gain file were retained separately. The trial used the nominal 2.19 electrons/Å² per exposure. The microscope log contained zeroes for exposure and prior dose. Do not infer a measured dose from this trial or use its gain orientation for another detector without a separate check.

The installed adapter reproduced the direct Warp trajectories and all output samples in both passes on these four movies. The largest component difference from the independent IMOD alignframes trajectories was 0.219 pixel. Three included tilt images had fitted resolutions from 9.3 to 10.4 Å. These are fit diagnostics. Absolute placement, specimen resolution and defocus hand remain unknown. Warp's single-view estimate does not perform CTF correction.

Import with the original movies and calibration replays the numerical checks. Plan for CPU and temporary storage even on a receiver with no GPU. At detector resolution this can take several minutes per series. A metadata-only transfer remains available when full replay is unnecessary.
