# Compare two alignment branches and reconstruct a batch

Use this demonstration to trace a measured and a synthetic series from movies through two competing fits and into three reconstructions. It creates an isolated project and records the commands, requests, previews and results. The intentional interruption tests temporarily move a generated aligned image in that project. Use a new directory. Keep the original measured files outside it.

## Prepare the workstation

Use the [GPU setup](gpu.md), [Warp setup](warp.md) and [alignment guide](geometry.md) on the qualified Ubuntu workstation with the detector extras installed. Check the builds with `wedge science discover`. Keep one GPU worker active at a time. Allow 5 GiB free VRAM for the largest profile including headroom. Run from the extracted source directory. Plan for 20 GiB of free local disk for this example, plus the original deposit. Check both the host disk and the guest filesystem on WSL. Stop before either fills.

Supply the original EMPIAR-11198 dataset_1 frames directory containing the 54 L1T1 TIFF movies, matching calibration, MDOC, TOMOSTAR and previous.settings. The preparation step verifies the pinned files before processing. A different series or another preparation needs its own qualification. No measured images are included in the release.

~~~bash
export FRAMES=/path/to/11198/data/dataset_1/frames
trial=$(mktemp -d)
export WEDGE_HOME="$trial/home"
df -h "$trial"
python scripts/stage4/mixed_demo.py "$FRAMES" "$trial/mixed"
CUDA_VISIBLE_DEVICES='' python scripts/stage4/mixed_checks.py "$trial/mixed" > "$trial/physical.json"
CUDA_VISIBLE_DEVICES='' python scripts/stage4/native_repeat.py "$trial/mixed" > "$trial/repeats.json"
~~~

Read the reports and inspect the project before removing any disposable data. A failed check exits with an error. Review the last invocation in commands.jsonl, the matching preview, stdout or stderr and the task status. An interrupted execution may already have published members. Use [status and recovery](services.md#validation-and-recovery) before retrying. Avoid starting another copy with the same paths.

Run the [separate geometry controls](geometry.md#run-the-two-controls) for the IMOD fiducial fit and the synthetic Warp route with CTF correction and dose weighting enabled. They use their own projects. Do not substitute the low-pass images for the original movie sums required by Warp.

## Follow a projection

The synthetic input uses [the 4 Å control](geometry.md). For L1T1 the 512-square window is a centered crop of the 3710 × 3838 raw detector. The MDOC sum is two pixels narrower. After rotation, window column u and row v correspond to detector column 1599 + v and row 2174 − u. The gain receives its own transpose and both reversals before the same window transform. All ten frames retain their native pixel values. In measured/acquisition.json inspect the raw and derived hashes, observed angles, original file names and chronological ranks. The nominal tilts span −54° to +52° in 2° steps with the opposite sign to TOMOSTAR. The pitch is 4.265 Å. The recorded dose of 2.19 electrons/Å² per tilt is a depositor assumption, distributed equally across frames. The MDOC fields are zero.

The motion request uses both series. The CTF estimate uses only the synthetic branch. No defocus hand is inferred for L1T1. See the [separate full-detector checks](warp.md#interpreting-the-measurements) for measured optical diagnostics. Neither the window nor the deposited material establishes absolute specimen hand or resolution.

Inspect asym-compare.json and L1T1-compare.json. The competitors use the same unweighted projections. IMOD reports errors for 16 tracked patches. AreTomo3 reports shifts and a coupled native map. The metrics concern different populations and carry different units. The coverage lists should agree. Comparison warnings explain why an automatic numerical ranking would be misleading.

## What the structural control changes

The mixed comparison explicitly requests `wedge.lowpass` on **both** series. This is a reduced-bandwidth comparison. Inspect the choices before using it for a scientific question that depends on fine detail or on intensity near the detector edge. The original stacks, fitted poses and unweighted movie sums remain available. The other resampling options do not apply this filter.

1. Subtract each 512 × 512 projection’s arithmetic mean. Multiply by a separable 32-pixel raised-cosine window on its source grid and round to float32.
2. Pull through the inverse of the selected rigid transform once with bilinear interpolation and zero exterior. Keep the original pitch and the center at sample (255.5, 255.5). Round to float32.
3. Convolve along X then Y in float64 with zero exterior. Coefficient `k` at offset `k − 8` is `C(16,k)/65536` for `k = 0…16`. Taper the target over 64 pixels per side and write float32. For either window width `e`, the weight at sample `i` is `sin²(π min(i,511−i,e)/(2e))`. Multiply the column and row weights.

Each filter axis has unit DC gain, standard deviation 2 pixels and amplitude response `cos(π f)^16` at frequency `f` cycles per pixel. At a quarter cycle per pixel the amplitude is 1/256. The central 384 × 384 samples have unit target taper. This calculation gives no estimate of specimen resolution. The aligned stack history records normalization, alignment and filtering separately from any reconstruction filter. A second resampling request against the aligned result is refused.

On L1T1 the original 32-pixel double taper without smoothing exceeded the IMOD whole-volume limit. A trial with smoothing but the narrower output taper also exceeded the peak limit at the last detector column. Keep those results rejected. The separate structural profile is checked against the same peak and RMS bounds over the entire grid, including both boundary columns. It does not establish an unfiltered GPU route for the measured specimen.

## Saved choices and recovery

| Record | What to inspect |
|---|---|
| first-choice.json and frozen.json | The first selection uses IMOD patches for asym and the AreTomo3 global fit for L1T1. Saving the low-pass batch freezes both choices. |
| second-choice.json and stale.json | The new preference uses the alternate fits, excluding the first acquired exposure v01 (0°) from asym while retaining its dose. Reusing the old name-based preview is refused. The old job still resolves its frozen selection. |
| window.json | One resampling step applies the original choices with the explicit structural control. The three uncorrected engines consume the same images and views. |
| relion-partial.json and relion.json | The L1T1 aligned file was temporarily unavailable. Its preflight failed before launch. Restoration and explicit retry retain the successful asym attempt. |
| gpu-partial.json and gpu.json | L1T1 was cancelled before dispatch. Only that member is retried. Each partial set has its own immutable revision. |
| changed-volume.json | A new RELION reconstruction uses the second synthetic fit with the changed view set. Earlier products remain available. |

Use the batch and revision IDs in those files for inspection. For example, start from a completed GPU batch.

~~~bash
cd "$trial/mixed"
batch=$(python -c 'import json; print(json.load(open("gpu.json"))["batch"])')
wedge science submission project "$batch"
wedge science status project "$batch"
revision=$(python -c 'import json; print(json.load(open("gpu.json"))["publication"])')
wedge metadata project project --revision "$revision" --series L1T1
wedge science lineage project "$revision"
~~~

The [metadata guide](metadata.md) describes project backup, standalone inspection and import on a receiver without the producers. Preserve the complete project backup to inspect all branches. A single job snapshot describes the selected product. External pixels require their own files.

## Read the measurements

The checker independently predicts every aligned projection using a padded Fourier transform and the analytical response. It tests missing, one-axis and repeated smoothing. It evaluates off-axis projections from native poses on three depth planes and recomputes signed patch residuals. It tests depth reversal, missing rotation and duplicate alignment. On the same-selection volumes it checks the grid, image digests, parent views, signed rays, full IMOD CPU/GPU agreement and synthetic landmark hand. The direct repeat script runs single-thread CPU IMOD and RELION outside WedgeTomo on the same aligned images and compares native density arrays with their respective saved outputs.

For L1T1, the checker reports neighboring image correlations and a leave-one-out prediction of each projection from the other 53. A 32-pixel shift supplies a comparison. These are structural diagnostics. A positive correlation alone cannot validate absolute orientation or correct an inaccurate alignment.

For a separate metadata-only benchmark run `python scripts/stage4/branch_scale.py` from the source root. Each line reports one fresh process at 5, 30 or 100 series. Each series has three exposures, a retake, motion, observations and two local-field branches. Small marker files stand in for images. The two selections alternate branch choices. Timings include the first lookup and four repeats. A separate untimed pass counts block reads, including repeated reads of shared blocks. Listing verifies all four revisions. One series lookup loads only its three blocks. RSS is in KiB on Linux. Table and index bytes are already included in database bytes. Do not add them twice or extrapolate this workload to detector processing.


### Storage and timing on the qualification workstation

These measurements used Ubuntu on WSL 2, Python 3.12.16, local storage and the G7 two-branch workload. Each row ran in a separate process. Warm times are medians of four further reads in milliseconds. The first read followed publication in the same process, so it can also benefit from cached files. Timings are illustrative.

| Series | Database bytes | Four snapshots, bytes | Whole project, bytes | Peak RSS, KiB | Listing, first / warm ms | Single series, first / warm ms | Listing blocks, total / distinct |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 483,328 | 270,336 | 815,114 | 78,260 | 22.1 / 19.5 | 5.1 / 4.6 | 28 / 12 |
| 30 | 1,671,168 | 1,204,224 | 3,145,446 | 85,988 | 95.8 / 101.8 | 5.0 / 5.4 | 128 / 62 |
| 100 | 4,911,104 | 3,792,896 | 9,558,136 | 112,536 | 317.6 / 310.2 | 7.8 / 6.6 | 408 / 202 |

The two selection publications took 0.295 and 0.267 seconds at 5 series, 0.710 and 0.683 at 30, and 1.831 and 1.803 at 100. A full selection reads one local field per series and two shared blocks. Listing validates both branches and both selections. A single-member lookup reads one field and two shared blocks. The small metadata workload grows approximately linearly after accounting for fixed project costs.

The native demonstration has a different cost. Its two series produced 40 publications with 48 member records including the partial and changed results. The project database took 5,914,624 bytes and the standalone snapshots took another 5,939,200 bytes. Together these exceed the 1 MB per series planning target. The member table used 4,190,208 database bytes, mostly repeated view and asset descriptions. The 67 distinct numerical blocks accounted for only 32,285 encoded payload bytes. Keeping earlier choices and standalone exports readable takes priority over reducing this overhead.

The complete project used about 8.89 GB including job directories, attempts and managed copies. Inputs, temporary staging and receiver copies require additional space. Do not use the metadata-only figures to size a native run. Remove disposable copies after saving the outputs and evidence you need.
