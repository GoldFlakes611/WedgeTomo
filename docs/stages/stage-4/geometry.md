# Align and reconstruct a tilt series

Use the same unweighted projection stack for competing fits. Each fit produces a new revision. The [operation matrix](matrix.md) identifies the supported builds. A successful preview checks the selected inputs, installation and settings. Publication still requires the native output and physical checks to pass.

## Run the two controls

Follow the [Ubuntu CPU setup](../../ubuntu-cpu.md), [local GPU setup](gpu.md) and [Warp setup](warp.md) first. On the qualified workstation the AreTomo3 wrapper sets library paths and runs a separate 2.2.2 binary. Set both absolute paths for your installation. Run from the source root in the installed environment. Keep space for staging, native files and checked copies. Use a local disk with at least 20 GiB free for this example.

~~~bash
export WEDGE_AT_LAUNCHER="$HOME/wedge-bin/AreTomo3"
export WEDGE_AT_WORKER="$HOME/at/AreTomo3"
for profile in imod.patch aretomo3.global warp.import warp.reconstruct relion.cpu imod.tilt imod.tilt-gpu
do
  wedge science discover --profile "$profile"
done
trial=$(mktemp -d)
WEDGE_HOME="$trial/home" python scripts/demo.py "$trial/beads"
python scripts/stage4/geometry_demo.py "$trial/geometry"
CUDA_VISIBLE_DEVICES='' python scripts/stage4/geometry_checks.py "$trial/geometry" > "$trial/checks.json"
~~~

The first command after setup fits eight supplied bead trajectories with IMOD and reconstructs 31 projections in IMOD and RELION. Four additional beads are held out. Inspect `beads/comparison.json` and `beads/summary.json`. This is the calibrated P1 workflow. The generic `imod.bead` service remains unverified for arbitrary tracks. There is no automatic bead picking.

The second control starts with 32 synthetic MRC movies at 4 Å per pixel. It retains a rejected +12° retake acquired fifth, including its dose. Six stationary frames per movie, asymmetric gain, directional CTF and four off-center points test the combined processing path. Only the checker reads the point coordinates. The demo writes every CLI invocation to `commands.jsonl`, including the source directory, exact revision IDs and preview receipts. Use a fresh directory to reproduce it. The demo repeats read-only previews for up to 90 seconds while the device is busy. A stale receipt stops execution. Inspect the last preview before repeating a run. Keep the JSON reports and required evidence, then remove disposable projects when the checks are complete. A different project or executable requires a new preview.

## Choose an operation

The following requests are saved in the geometry directory. Each stage consumes the preceding **publication** under the given input role. Branches start from the same immutable source where indicated.

| Request file | Input | Operation and result |
|---|---|---|
| `motion-request.json` | `movies` from intake | Warp calibrates the frames and estimates shifts. It preserves the full and parity sums. |
| `ctf-request.json` | `views` from motion | Warp estimates defocus with a 256-pixel window. The unweighted pixels stay available. |
| `stack-request.json` | `views` from CTF | Assemble the included sums in signed tilt order. Keep the complete acquisition ledger. |
| `patch-request.json`, `low-dose-request.json` | `series` from stack | IMOD tracks 16 patches and fits the supplied +11° axis. Low-dose correlation is an explicit alternative. |
| `global-request.json` | `series` from that same stack | AreTomo3 fits the fixed axis and builds a coupled WBP volume. |
| `window-request.json` | `alignment` from patch | Subtract the mean, taper the margins and resample each plane once. |
| `cpu-request.json`, `gpu-request.json`, `relion-request.json` | `alignment` from window | Reconstruct 128 slices from identical images and poses without CTF or dose treatment. |
| `patch-import-request.json`, `global-import-request.json` | Original `alignment` from each fit | WarpTools imports the fit on a staged copy and loads it again. |
| `patch-corrected-request.json`, `global-corrected-request.json` | `alignment` from the corresponding import | WarpWorker2 reconstructs with CTF and dose treatment together. |

For a single step, inspect the saved request and the preview before running it. For example, use a new output file for a repeat of the uncorrected RELION job.

~~~bash
cd "$trial/geometry"
wedge science preview project relion-request.json > repeat-preview.json
receipt=$(python -c 'import json; print(json.load(open("repeat-preview.json"))["receipt"])')
wedge science execute project relion-request.json --expect "$receipt" > repeat-result.json
~~~

The preview-only cases in the demo must refuse another alignment of resampled images, reconstruction without the import, disabling a required correction and repeated treatment of a volume. For changed exclusions start with the fit, exclude the view by ID and import that new selection. A prior Warp import remains tied to its original views.

## Read the fit

The fixed global profiles take an original, unweighted 512 × 512 stack, 1–4.5 Å per pixel, with 11–61 selected tilts in increasing order from negative to positive. The tilt range is ±70°, minimum separation 0.1°, with a nonzero nominal axis within ±40° specified to at most four decimals. The axis in the request must match the intake. The angular span must constrain all three origin coordinates. Very narrow ranges are refused. A blank projection must be explicitly excluded.

IMOD runs coarse alignment, interior patch tracking and Tiltalign with fixed angles and a fixed axis. Standard patches are 100 pixels wide. Low-dose tracking uses 164 pixels, a lower high-frequency cutoff and separate coarse and fine shift bounds. Both require 16 complete trajectories. Read the raw detector observations from the typed track block, signed residuals in pixels from `global-fit.json` and summaries in nm from the member metrics. The archive retains the coarse and final transforms separately.

AreTomo3 command 1 needs the matching Warp full, odd and even sections. It receives a dense acquisition rank for the selected views plus exposure and signed tilt, while the original rank and skipped doses stay in WedgeTomo. Global fitting, mode 1 export and weighted backprojection run together. Local fitting, automatic dark removal, tilt correction and internal CTF processing are disabled. The stack-mode switch `-kV 0` suppresses internal optical estimation. Physical voltage stays in the intake. A changed native view set, a local model or a disagreement between the ALN and exported XF prevents publication. The associated map uses the original reconstruction lattice. The supported command always fits the series. External fit reuse in AreTomo3 remains unverified. Use one of the other consumers to reuse a fit.

Pixel coordinates increase along columns and stored rows. Depth increases with the canonical section index. With centered pixels at (N−1)/2, let P(X,Y,Z) = (X cos θ + Z sin θ,Y). The detector mapping rotates by the negative nominal axis before adding its fitted translation. Markerless fitting leaves the specimen origin undetermined. Solve for the three-vector g minimizing the squared lengths of t − Pg across the fitted views. Store those centered translations and keep all native values. The coupled WBP's first voxel center in Å is (−(N−1)/2 − g) times pitch along each dimension. Centered reconstructions use −(N−1)/2 times pitch. The calculation never registers density to landmarks.

## Interpret the volumes

* **Common uncorrected branch.** `wedge.apodize` subtracts each original mean and applies a separable raised cosine on both source and target grids. With d the nearer edge distance capped at 32 pixels, each axis weight is sin²(πd/64). One bilinear pull with zero extension maps the original to the aligned detector. The outer 32 pixels are attenuated. This is an explicit choice. Ordinary resampling can leave a hard boundary, which failed the GPU agreement test on a bright background. The validation bounds remain unchanged.
* **IMOD.** Both Tilt profiles use the same linear interpolation and ramp. The GPU profile requires real filtering and backprojection kernels. Compare every canonical voxel. The maximum difference divided by CPU peak absolute density must be at most 0.001, with RMS at most 0.0002 on the same scale.
* **RELION.** The pinned CPU implementation uses a per-image mean subtraction and unweighted linear real-space rays. It consumes one image per selected row, with half-pixel center conversion and inactive optical STAR columns. Actual prior exposures and acquisition optics remain in the ledger. Check the signed ray prediction across the entire volume. Its native CUDA classification code supplies no tomogram reconstruction. See [build evidence](baseline.md).
* **Warp.** `ts_import_alignments` reads an XF/TLT pair and TOMOSTAR on a disposable copy. Section aliases bind the selected movie and its unweighted sum. For B = R(−axis), convert the centered translation to d = t − P(½,½,½) + B(½,½). The XML offset is −Bᵀd times pitch in Å. Warp tilt signs are reversed. Read the saved XML and verify offsets, signs, dose, selected IDs and sampling again before `ts_reconstruct`. It uses the original averages and performs the alignment internally. The two optical controls require 2 or 4 Å per sample, 300 kV, Cs 2.7 mm, amplitude contrast 0.07, zero phase, per-view underfocus estimates and an independently specified positive depth hand. The defocus reference moves by half a sample times (cos θ − sin θ) in the depth direction. Local phase treatment and weighting by tilt and prior exposure are mandatory. Prior exposure includes every earlier rejected view. The physical worker is WarpWorker2.

The checker evaluates all four withheld points in fixed 15³ neighborhoods. The signed tetrahedron must keep its hand. The per-axis limits are 2.5, 2.5 and 4.5 samples with a five-sample total limit and minimum contrast of 2.5 local standard deviations. Swapped views, reversed depth, omitted rotation and duplicate transforms fail their corresponding synthetic checks. Compare locations across engines in physical coordinates. Different weighting and filters give different intensities. At 2 Å the untreated optical trial failed the point contrast requirement even though its ray geometry passed. Keep that distinction when interpreting a successful calculation. The 4 Å trial tests both branches. No synthetic result establishes the hand or resolution of measured material.
