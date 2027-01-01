# Run the two STA tutorials

Start in the extracted [0.7.0 distribution](../../../STAGE_7_UBUNTU_QUICKSTART.md). Use its `scripts/stage7/tutorial.py` with the installed `wedge` and Python environment on the same PATH. Each recipe creates its own local project on the first call. It can stop after any published result. Do not put the project inside the raw data tree.

These are reduced functional exercises on one complete series each. The [guide crosswalk](tutorials.md) lists the original steps, acquisition calibrations, expected native products and [resource checks](tutorials.md#workstation-preflight-by-step). The [coverage guide](qualification.md) identifies which conclusions are supported. This document gives the runnable order. Each name in backticks is a `--through` target and a job folder below `RelionSTA` or `WarpSTA`.

## Prerequisites

Use the qualified Linux builds and absolute paths. A program with the same name can have different defaults or a different output format. Missing dependencies can be addressed at the affected job. No command here installs native software or downloads data.

| Needed by | Worker environment |
|---|---|
| Both refinements | [RELION 5.1.1 CPU managers](../stage-6/relion.md#set-up-the-pinned-programs), [STA executable and library directories](averaging.md#configure-the-workers), CUDA serial and MPI refinement, MPICH 5.0.2 with Hydra. Use the original manager builds for `WEDGE_RELION_MOTION`, `WEDGE_RELION_CTF` and `WEDGE_RELION_ALIGN`. A different link of the same source can have a different digest. |
| TS_01 import, motion and fits | Set `WEDGE_RELION_IMPORT` to the Python import launcher. Keep the pinned Python tomography scripts and `relion_tomo_reconstruct_tomogram` alongside it. Use the matching `WEDGE_RELION_PYTHON`, `WEDGE_RELION_SRC`, `WEDGE_RELION_LIB`, `WEDGE_RELION_CTFFIND4` (4.1.14), `WEDGE_RELION_GS` and `WEDGE_RELION_ALIGNLOG`. |
| Both tilt alignments | Set `WEDGE_STA_IMOD` to the qualified IMOD 5.1.12 tree with batchruntomo and Etomo. Supply the [Java, Qt and library paths](../stage-6/warp.md) in `WEDGE_ETOMO_JAVA`, `WEDGE_ETOMO_QT` and `WEDGE_ETOMO_LIB`. Keep the Stage 6 installation intact. |
| TS_01 denoising | `WEDGE_STA_CRYOCARE` points to a separate environment. The trained run used Python 3.9.25, cryoCARE 0.3.0, csbdeep 0.7.4, TensorFlow 2.7.4, Keras 2.7.0, NumPy 1.19.5, CUDA 11.8 runtime and cuDNN 8.9.6.50. Check the [interpreter and entry script pins](../../../src/wedgetomo/sta_denoise.py). |
| TS_1 frame processing through M | Set `WEDGE_STA_WARP` to the [WarpTools and M prefix](m-refinement.md). Check the worker, .NET runtime, TorchSharp and CUDA libraries as a set. Use the matched libtorch 2.13.0 build for M. |

See the [STA executable hashes](../../../src/wedgetomo/sta_builds.py) and [manager hashes](../../../src/wedgetomo/relion_profiles.py). A different build needs qualification before use. The source archive does not contain these binaries. TS_01 can run without Warp or M. TS_1 does not use cryoCARE or ModelAngelo.

### Local inputs

Set `raw` to the parent of `10164` and `10491`, or use the relevant parent for each route. Verify the relative paths in [relion.json](../../../scripts/stage7/relion.json) and [warp.json](../../../scripts/stage7/warp.json). The recipes record every selected digest for these two series, 85 files in total. Keep the original names and bytes. WedgeTomo checks the links at intake. Preserve the remaining selected series separately.

| Route | Required data | Extra local file |
|---|---|---|
| RELION | `10164/data/mdoc-files/TS_01.mrc.mdoc` and 41 MRC movies in `10164/data/frames` | [5L93 protein FASTA](https://www.rcsb.org/fasta/entry/5L93/download), SHA-256 `075af666db66368c047ce1ee52d55412b86cd09ff559ea01eab5074012f5cd89`. Needed at handoff. |
| Warp | `10491/data/tiltseries/mdoc/TS_1.mrc.mdoc`, 41 TIFF movies and `10491/data/gain_ref.mrc` | [EMD-15854](https://files.rcsb.org/pub/emdb/structures/EMD-15854/map/emd_15854.map.gz), compressed SHA-256 `aa46e7b6728a01c101325397d0c5e6ac61a42c74b09dd41b252d76117266d441`. Supply the uncompressed map, SHA-256 `98f2697f38a5ba6b0b51e0682823ba14e12bee1a1e5401fcb8b579788f752a09`. |

Set `work` to an existing local work area, `protein` and `template` to the respective paths. Use a new directory name for each project. Before each expensive step check disk and backing storage, available RAM, swap activity, CPU load and free memory on GPU 0. Allow room for both the projected growth and a reserve. On the 7.7 GiB WSL host we limited each computational thread pool to one, serialized GPU jobs and kept 32 GiB disk and 1 GiB host and GPU floors with higher launch requirements. The two pilots were budgeted for 20 GiB of retained project files plus 6 GiB staging beyond raw data, worker installations and reserve. Monitor the machine under load. Stop on sustained swapping or instability. After a resource failure permit at most one materially smaller attempt. Preserve the failed measurement.

~~~bash
export WEDGE_HOME="$work/personal" WEDGE_RESERVE_MIB=32768 WEDGE_STA_READ_MIB_S=96
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
df -h "$work"
free -m
uptime
nvidia-smi --query-gpu=index,name,memory.free --format=csv
pilot=scripts/stage7/tutorial.py
rel="$work/RelionPilot"
war="$work/WarpPilot"
r=(python "$pilot" relion "$rel" --raw "$raw" --asset "$protein" --compare)
w=(python "$pilot" warp "$war" --raw "$raw" --asset "$template" --compare)
~~~

### Execution and restart

Use Bash for the arrays. With no execution switch the script previews the first missing step and prints its recipe. `--compare` requires equality of CLI and Python plans including commands, input pins and storage. `--interface cli` submits the job with `wedge sta run`. The default calls `sta_jobs.submit`. Each invocation starts at most one copy of any given step. `--one` advances by one job. `--execute` continues to `--through STEP` or to the end. Use `--one` when checking resources interactively between jobs.

The script emits JSON lines. A `review` line gives the measured evidence for an applicable decision. A `start` line records the planned invocation. A `published` or `reused` line contains the job number and revision ID. Before replaying a decision, compare the evidence with the checks below. The result records in the project preserve the inputs, typed choices, effective settings and scientific output. Direct native commands or edits are unnecessary between steps.

To pause, finish the current step. Close the terminal and return with the same environment and arguments. Successful jobs with identical pins and settings print `reused`. A different saved recipe or an incomplete job stops the driver. Use the [job controls](../../../docs/jobs.md) inside the project to inspect `wedge job status NUMBER` and `wedge job logs NUMBER --attempt 1`. For cancellation use `wedge job cancel NUMBER`. Reconcile an interrupted attempt after its worker exits. For a recoverable failure with the same definition use `wedge job run NUMBER`, then return to the driver. A changed configuration requires a separate branch. Keep completed revisions available. Repeating `--group` with a different name starts a new job sequence and may repeat substantial work.

## RELION 5 on TS_01

Preview the intake and process up to the first decision. Run one expensive step at a time where required.

~~~bash
"${r[@]}"
"${r[@]}" --one --interface cli
"${r[@]}" --one
"${r[@]}" --one --interface cli
"${r[@]}"
wedge job status "$rel" RelionSTA/ctf
~~~

Continue with `"${r[@]}" --one` and review each result. On a monitored workstation the following boundary commands give the same path.

~~~bash
"${r[@]}" --execute --through predict
"${r[@]}" --execute --through extract --interface cli
"${r[@]}" --execute --through initial
"${r[@]}" --execute --through classify --interface cli
"${r[@]}" --execute --through post-refine
"${r[@]}" --execute --through post-polish --interface cli
"${r[@]}" --execute --through handoff
~~~

| Job sequence | Evidence and decision |
|---|---|
| `import` → `motion` → `ctf` → `review` | TS_01 uses 0.675 Å raw pixels, 3 e⁻/Å² per exposure. Global motion, early bin 2, separate odd and even sums, CTFFIND4 on the spectra. Inspect motion and fits. Frame 039 at approximately −60° showed a blocked field and an empty even sum. The compatibility check requires this exclusion alone. Keep its dose and the following exposure. |
| `sample` → `align` → `recon` | Centred, strictly band-limited factor-two sampling gives 2.7 Å detector pixels. Use IMOD fiducials of 10 nm and prealignment bin 4. Check the 40 views, original chronological dose and independent frame reconstructions. |
| `train` → `predict` → `spheres` | Train on 64 subvolumes of side 64 over five epochs of 24 steps, batch 1. Predict in 4 × 6 × 6 ZYX tiles. Use this map for annotation only. Require a 540 × 540 × 270 XYZ display at 10 Å and a darker median equatorial band around each of the four measured inner contours than 5–10 pixels inside it. Bind the displayed map hash to the picks. |
| `subset` → `extract` | Sample the four shells at 60 Å. Keep each shell in one half. Take 32 farthest-spaced centres per shell with ≥30 visible views using the calibrated projection matrices. Check 64 per half and 96-pixel 2D stack crops at 8.1 Å. |
| `model-selection` → `initial` | The small gradient branch uses 16 lexical IDs per half and six iterations followed by symmetry alignment for C6. Some particles can remain unassigned. Keep those rows. Only the following posed reconstruction branch uses the full set. |
| `average` → `first` → `first-join` | Average the 128 posed observations directly. Run a bounded split refinement and request a terminal join from iteration 3. Keep the split checkpoint. |
| `medium` → `med-average` → `second` → `second-join` | Re-extract at 4.05 Å, at least 12 visible views, maximum pre-exposure 50 e⁻/Å². Refine the reassigned centres with C6. |
| `deduplicate` → `classify` → `choose` | Inspect nearest distance in Å before the 30 Å cutoff, then run two-class C1 classification. In this small demonstration use class 1 if both halves remain and at most 64 particles proceed. Class labels are local to a fit. No quality ranking is implied. |
| `high` → `high-average` → `alignment-mask` → `fsc-mask` | Re-extract with 128-pixel crops at 2.7 Å. Use independent concentric masks with unity radius and taper 34 + 8 and 12 + 9 voxels respectively. Check the grid and applied symmetry. |
| `focused` → `focused-join` → `distinct` → `pre-ctf` → `post-refine` | Refine and join, check the nearest pair at 50 Å, recompute the independent half reconstructions, then postprocess and inspect FSC. |
| `ctf-fit` → `after-ctf` → `post-ctf` | Fit regularised defocus and scales to original projections. Inspect nonpositive scales. Reconstruct and postprocess the updated branch. |
| `polish` → `reextract` → `renew-average` → `post-polish` | Inspect the alignment and motion fit including its iteration limit. Updated trajectories invalidate the affected image samples. Use the new stacks and post-process again. |
| `renew` → `renew-join` → `terminal` → `post-final` → `handoff` | Renew C6 refinement, join, reconstruct and postprocess. Inspect the map and paired half-maps. Stage the map and protein sequence for ModelAngelo. Runtime and weights were unavailable. The recipe ends at input handoff. |

Review the [measured pilot](averaging.md) before interpreting a nominal crossing or polishing update. The detector fit, symmetry and small particle set limit this result.

## WarpTools to M on TS_1

Use the second project. The first two commands preview and then create the settings. Reopen at `quality` before accepting the view selection.

~~~bash
"${w[@]}"
"${w[@]}" --one
"${w[@]}" --execute --through quality --interface cli
"${w[@]}"
"${w[@]}" --execute --through hand-check
"${w[@]}" --execute --through recon --interface cli
"${w[@]}" --execute --through flip
"${w[@]}" --execute --through extract --interface cli
"${w[@]}" --execute --through binary
"${w[@]}" --execute --through check --interface cli
"${w[@]}" --execute --through optics
"${w[@]}" --execute --through poses --interface cli
"${w[@]}" --execute --through final
~~~

| Job sequence | Evidence and decision |
|---|---|
| `settings` → `frame-motion` → `quality` → `import` | Use 0.7894 Å, gain flipped in Y, 2.64 e⁻/Å² per exposure. Check the 41 medians, motion tracks and fitted resolution. Require median signal above 0.3 of the sweep median, mean motion below a 10 Å reconstruction pixel per movie, and fits finer than 20 Å. Retain the MDOC signs. |
| `align` → `hand-check` → `hand` → `ctf` → `recon` | Align through IMOD using 500 Å patches on 10 Å pixels. Check the defocus gradient under both Y conventions before keeping the positive sign. This establishes a defocus convention only. Estimate tilt CTF at bin 1 and reconstruct at 10 Å. |
| `template` → `match` → `flip` → `threshold` | Import the registered EMD-15854 map. Run matched, whitened 130 Å searches with O symmetry and compare the two top-20 means. Keep the higher ranking and score ≥3. Inspect the margin and score distribution. A small mean difference cannot prove absolute hand. |
| `halves` → `extract` | Verify distinct physical XYZ positions and the extraction budget of up to 326 particles. Alternate the permutation of sorted positions with PCG64 seed 70491. Retain the assignments in the project. Export premultiplied 64² stacks at 4 Å with at most five missing tilts per particle. |
| `sphere` → `seed` → `orient` → `fit` → `binary` | Low-pass a 130 Å sphere to 60 Å. Refine with O symmetry, then join explicitly from iteration 7. Check both half-maps, the shell profile and the 64³ 4 Å grid. Make the 0.04 binary mask. Leave expansion and softening to M. |
| `population` → `source` → `species` → `check` | Create a private population, bind the calibrated tilt source and import the joined refinement with its halves and mask at 2.5 Å. Inspect IDs, half counts, the 10 Å limit and the initial reconstruction before updates. |
| `first` → `second` → `angles` → `optics` | Run the staged pose, image warp, defocus, stage, magnification and optical updates. Check per-species resolution, changes in parameters and the map after each pass. |
| `items` → `reweight` → `frames` → `poses` | Estimate item and frame weights in separate steps with the corresponding fits. Inspect dose weights, particle transforms and reference updates. |
| `samples` → `final` | Set two temporal samples for the species. Run MCore on the updated population. Inspect the motion endpoints, half-maps, unsharpened and filtered map, FSC and worker diagnostics. |

Use the [M operator and transfer guide](m-refinement.md) for exact MCore refinements, reference updates and the separate return branches. `recon`, `fit` and `binary` are the three upstream revisions. The M-only driver can reuse the same tutorial settings with `--group WarpSTA`.

## Inspect a reopened result

Use the exact IDs printed by the driver. For a single pose per observation set `project` and `revision` to a particle-bearing result such as `focused-join` or `fit`. For a handoff or postprocessed map inspect the named revision itself and trace a particle in its preceding refinement.

~~~bash
wedge sta inspect "$project" "$revision" > "$work/result-$revision.json"
wedge sta particles "$project" "$revision" > "$work/particles-$revision.json"
particle=$(python -c 'import json,sys; print(json.load(sys.stdin)["rows"][0]["id"])' < "$work/particles-$revision.json")
wedge sta trace "$project" "$revision" "$particle"
~~~

For the temporal M `final` result, use `wedge sta inspect "$war" "$final"` and the [trajectory inspection procedure](m-refinement.md#run-the-import-and-tutorial). The single-pose `particles` and `trace` commands refuse to flatten the two samples. Keep the original project, dependencies and benchmark evidence. Preview [workspace cleanup](particles.md#cleanup-and-recovery) separately before discarding a regenerable intermediate. See [RELION continuation](averaging.md#replay-the-separate-continuation-demonstration) for the independent, tiny selected-job exercise.
