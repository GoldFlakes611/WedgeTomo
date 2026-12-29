# Operation and transfer inventory at H0

Use this with the [test contract](contracts.md), the [0.4.0 profiles](../stage-4/matrix.md) and the [operation ownership and source traces](../stage-4/baseline.md). The local index is a starting set for 6A. The directional tests below feed 7A. Discovery confers no eligibility to execute. Preserve the native build, command and worker separately. Do not infer the reverse direction of a transfer.

## Pinned operations

| Build | Operation, actual engine and dependencies | Effective baseline, direct control and limit |
|---|---|---|
| IMOD 5.1.12 | alignframes CPU motion, dose and gain. Newstack assembles or applies geometry. | [Seven-frame control](../stage-4/baseline.md) used unit binning, 0.4 nm and mode 2. No general motion adapter. Verify original frames and sampling separately. |
| IMOD 5.1.12 | Point2model and Tiltalign for fiducials. Tiltxcorr, Xftoxg, Newstack, Tiltxcorr, Imodchopconts, Model2point, Tiltalign, Xfproduct for patches. | P1 has supplied tracks. General bead service unverified. [G6](../stage-4/geometry.md) fits 4 × 4 patch trajectories to a global geometry. Preserve actual tracks and residuals. Local displacement is a different model. |
| IMOD 5.1.12 | Ctfplotter estimates, Ctfphaseflip corrects, Mtffilter handles dose, Alignlog reports diagnostics. | Autodoc only for these executables on this installation. No CTF correction from a Tilt run with angles alone. |
| IMOD 5.1.12 | Separate CPU Tilt and CUDA tilt-gpu. CPU geometry application and CUDA backprojection are different roles. | COSINTERP 0 on both, GPU 1, failure action 2,2. P1, G6 and G7 whole-volume comparisons and native log, kernel and worker checks. Default interpolation and unfiltered L1T1 excluded. |
| WarpTools 2.0.0dev41, py311ha998128_0 | create_settings, fs_motion and fs_ctf use calibrated frame input and separate WarpWorker2 passes via the external provisioner and libNativeAcceleration. fs_motion_and_ctf couples two roles. | [G5](../stage-4/warp.md) controls global 1×1×3 trajectory sampling, parity sums, per-movie dose and CTF. Exposure 0 for unweighted averages. Positive underfocus in Å, phase in rad. Combined mode and experimental temporal defocus are outside this result. |
| WarpTools, same build | ts_import builds TOMOSTAR, ts_stack assembles. ts_aretomo3 and ts_aretomo delegate to different AreTomo generations. ts_etomo_fiducials and ts_etomo_patches delegate to IMOD. ts_import_alignments reads an existing fit. | G6 verifies the **import** for both named producers. None of the four wrappers qualifies as an independently executed fit. ts_eval_model and filter_quality supply potential geometry and QC controls. |
| WarpTools, same build | ts_ctf and ts_defocus_hand involve series optics and hand. ts_reconstruct uses WarpWorker2 on original averages. | G6 verifies the 512² × 128 corrected volume with calibrated gradient hand, prior dose and matched per-view fits. A frame spectrum cannot establish hand. No inference that every series refinement is supported. |
| AreTomo3 2.2.2 Linux amd64 | Cmd 0 couples movie motion, assembly, optics, alignment and reconstruction. Cmd 1 starts from a stack. Cmd 2 addresses correction and reconstruction. | G6/G7 Cmd 1, Align 1, AtPatch 0 0, TiltCor 0 0, fixed axis, DarkTol 0, AtBin 1, Wbp 1, FlipVol 1, CorrCTF 0 and kV 0 for the stack-only bypass. Retain physical voltage separately. G0 with 300 kV estimated CTF even with correction off. Keep full, ODD, EVN and TLT partners. Never claim reuse from this coupled fit. |
| RELION 5.1.1 e7823d2 | run_motioncorr uses CPU/OpenMP or delegates to MotionCor2. run_ctffind uses CTFFIND. align_tiltseries calls IMOD or AreTomo2. Separate particle-dependent CTF refinement needs additional data. | Source-only inventory for these routes. Missing executables and dependencies remain gaps. No MotionCor2 redistribution, AreTomo3 substitution, particle processing or inferred GPU work. |
| RELION, same build | relion_tomo_reconstruct_tomogram, CPU backprojection. MPI partitions tomograms. | G6/G7 512² × 128 global geometry, unweighted, no CTF, per-view DC subtraction, one thread. Verify with direct CPU repeats. Fourier, MPI and Wiener variants unverified. Native GPU reconstruction unsupported. |
| WedgeTomo 0.4.0 | Intake, static gain integration, assembly, exclusion, rigid geometry, windowing and structural filtering, selection and quality readback. | [Stage 4 services](../stage-4/services.md). Validate command settings against pinned native records and independent pixel predictions. A static sum has no estimated motion. |

### What the source comparison found

The local [indexer](../../../scripts/stage5/inventory.py) records tool-scoped option names, line numbers, help/manual/source hashes and aliases. Run it with the exact release installation against the frozen metadata. Its execution section includes the immutable revision, builds, effective parameters and native argv. Standard-input files are referenced by name. Inspect the retained native controls for their contents. The name count includes operational switches, repeated names across tools, manual-only entries and source candidates. It is neither a denominator for scientific parity nor a list of accepted values. 6A must resolve each parameter's types, units, defaults, allowed values, interactions, dependencies, documented status and measured outcomes before enabling it.

* IMOD printed aliases map to Autodoc field names. StandardInput invokes the PIP parser. Inspect the actual fit.in and tilt.in as well as argv. Check tilt.cpp and gpubp.cu for CPU and GPU boundary differences. Source revision d671ba5cf0f4dd8d1017d997f0d138b56aeecac0. The [explicit structural control](../stage-4/mixed.md#what-the-structural-control-changes) remains mandatory on L1T1.
* Warp help reports 2.0.0. Pin the environment build and binary hashes, including the worker and acceleration library. G5 PDB links identify source 9984e1ec1b825d5c9f87c6a104239ad63f0cae4e. The old disposable source extraction is absent. fs_ctf grid Z > 1 and fs_motion_and_ctf c_grid Z > 1 are explicitly experimental. Worker queue arguments are private to that launch profile. Cluster options, denoising and downstream particle commands are outside this release.
* AreTomo3's manual is **2.2.0**. It mentions AtPatch, Serial and TmpDir absent from 2.2.2 help. LogDir appears in executed commands. The manual's Cmd 3 and 4, spelling variants and omitted options require separate verification. No matching source was available. The version warning for libtiff persists. Disable native TIFF claims. Source notes for another version cannot establish semantics.
* In RELION src/jaz/tomography/programs/reconstruct_tomogram.cpp, compare the common optimisation-set and display switches with program-specific flags. Use [the CPU source trace](../stage-4/baseline.md#relion-source-trace) for the algorithm distinction. Preserve case, including Fc and SNR. A CUDA-enabled classification binary supplies no tomography evidence.

## Detector profile freeze

| Family | Starting reader | Stage 5 boundary tests |
|---|---|---|
| TIFF | Stage 4 little-endian classic and BigTIFF, grayscale unsigned 16 LZW strips, predictor 1 or 2, orientation 1. Separate legacy unsigned 8-bit profile. | Include unsigned 8/16, uncompressed and LZW, non-square, multi-strip and multi-page fixtures. Check first/last page, gain transpose, both flips, multiplicative versus divisive normalization and defects. Ambiguous orientation, mixed grids, broken links, unsupported tile/color layouts and truncation must not pass. |
| MRC | Little-endian MRC2014 mode 2 movies, views, stacks and XYZ maps. Mode 6 count products. | Exercise modes 0, 1, 2, 6 and 12 with independent signed, unsigned and floating extrema. Include SerialEM extended bytes, count mode, declared axis permutation, sampling, origins and nonzero starts. Require explicit interpretation or refusal for inconsistent axes, unknown headers, ambiguous origin conventions and unsupported modes. Preserve source bytes. |
| Falcon EER | 65001 native tag-2 stored coordinates, separate grouping and header-dose assumption. | Use the [measured case](contracts.md) and exact event fixtures. Include subpixel quadrants, runs crossing byte and row boundaries, empty frames, selected intervals, uneven groups, count and exposure grouping, render scales and conservation. Keep 65000 and 65002 distinct pending controls. Never invent a matching gain, tilt or dose. |

**EER integers have different meanings.** IMOD alignframes.adoc lines 206 onward uses 0/1/2 for physical/2×/4×, positive group size versus negative count and balances the remainder. Warp create_settings defaults to 40 **groups**, accepts negative frames per group and gives eer_groupexposure priority. AreTomo's older manual describes EerSampling 2 with McBin 2 and per-raw-frame FmDose. RELION src/motioncorr_runner.cpp lines 96–97, 1147–1149 and 1239 use size 40, physical sampling 1 and integer division, omitting remaining frames. On 1148 pages that loses 28. src/renderEER.cpp lines 145–155, 361–389 and 575–596 distinguish additional render factors and one-based inclusive ranges. Record such omissions as loss and refuse the operation. Never translate an integer between readers without its grouping and sampling model.

## Directional transfer inventory

All rows require exact view keys, source digest, sampling, order, inclusion and correction history. Use the [physical bounds](contracts.md#numerical-decisions). Retain incomplete records for inspection. Missing facts block the corresponding continuation. These entries do not authorize any lossy derivative.

| Input → target | Mapping and independent control | Counterexample and status at entry |
|---|---|---|
| Raw TIFF/MRC → calibrated movie → Warp motion | Detector indices, gain transform, prior dose and exclusions. Predict static and shifted averages and halves. | Wrong gain or double dose. G5 subset only. |
| EER → count groups | Preserve exact events, page intervals and physical sampling. Compare independent render sums. | Truncated tail or mismatched gain. G3 detector only. |
| Corrected images → stack → alignment | Exact image digests and MDOC/angle join in selected order. Compare section by section. | Missing resampling evidence or retake substitution. G3/G6 unweighted subset. |
| CTF result → view optics | Match image and units. Check axial direction modulo 180°, ordered principal values and gradient convention. | Wrong image or treating estimation as correction. G5 estimates, standalone native ingestion pending H3. |
| IMOD XF/TLT/tracks → geometry | Partner stack, native center, forward matrix and ordered sections. Compare asymmetric points and reloaded rows. | Reversed composition, stale rows, 51 versus 61. G6 fitted profile only. |
| AreTomo3 ALN/TLT → geometry | Section versus acquisition index, axis, shifts, partner full and half stacks. Check off-axis signed rays. | Local coefficients dropped or wrong half. G6 global only. |
| IMOD or AreTomo3 global → Warp XML/settings/TOMOSTAR | Original named sums, enabled views, half-pixel center and Å offsets. Verify fresh readback per movie. | Scale applied twice, row reorder or disabled movie. G6 specific import only. |
| Warp native project → portable model | Check version, settings, per-image XML, grids, temporal domains, original frame keys and hand. | Missing or stale sidecar, unknown grid. Standalone recovery pending H3. |
| Aligned stack → IMOD Tilt or RELION STAR | Check applied transform, projection identity and correction flags. Compare signed CPU grids and STAR projections. | Second resampling, guessed inversion, wrong optics group. G6/G7 fixed input only. STAR import pending H3. |
| Tomogram → physical volume | Preserve native X,−Z,Y versus XYZ, origin, filter and sampling. Compare held-out points after relocation. | Reversed depth or assumed origin. G3 historical maps have limited replay. |
| Job SQLite → new project | Preserve original IDs and numerical blocks. Check offline read and full backup separately. | Missing external assets, digest mismatch or collision. G8 transfers do not establish advanced relinking. |

## Frozen observations

The 54 local references yield **1,331 tool-scoped names**. IMOD has 500 help plus Autodoc matches and 219 Autodoc-only fields. WarpTools has 397, including three output options with short aliases. AreTomo3 has 29 in both texts, 14 help-only and 12 older-manual-only. RELION has 31 in both help and source, 5 help-only and 124 source-only. Keep these categories separate. Name equality alone says nothing about a default or a valid numerical range. The 12 native geometry executions had 113 distinct command and flag pairs. The unmatched six are AreTomo3 LogDir, three WarpWorker2 provisioning flags and StandardInput for Tiltalign and Tilt. Review these alongside the private execution records. See [the baseline evidence](../../../evidence/stage-5/H0/README.md).

The [40 KiB synthetic SQLite file](../../../tests/fixtures/stage4-local.wtmd) was created with the approved 0.4.0 wheel and the release's tests/science_fixtures.py. Freeze provenance() with fitted() and fitted("s2", 0.17) and the union of their blocks. Keep its original bytes. It contains two distinct local fits, shared motion and tracks, a retake and a missing third series. Its asset references are synthetic marker identities. It contains no experimental pixels. The [regression](../../../tests/test_stage5_baseline.py) pins both the binary and the canonical export and derives off-center coordinates independently. The measured project and native records stay local.

To repeat the metadata workload from a source distribution with the installed package, run the following in fresh scratch storage. These checks read generated markers and four revisions, with no native processing.

```bash
python scripts/stage4/branch_scale.py > "$TMPDIR/branches.jsonl"
python scripts/stage5/check_scale.py "$TMPDIR/branches.jsonl"
```

The first H0 run used the extracted G8 installation alongside CPU-only receiver checks. At 5, 30 and 100 series respectively, warm list times were 21.95, 101.15 and 322.32 ms. Single-member medians were 5.51, 5.61 and 7.31 ms. Each read three blocks. Peak process RSS was 71,968, 80,400 and 106,132 KiB. These are baseline costs for 0.4.0. Measure the Stage 5 candidate separately.

Version 0.4.0 included a complete model audit on every list. For 0.5.0 the same four-revision workload measures the publication list and verifies a separate full audit after the timed reads. An ordinary list must load zero model blocks. The full audit must still read 28, 128 and 408 blocks across the respective revisions, covering 12, 62 and 202 distinct arrays. The single-member, full-selection, time and memory limits remain unchanged.

The [H4 installed measurement](../../../evidence/stage-5/H4/scaleInstall1.budgets) gave the following results on the same workstation. Each selection creates a new publication. A warm value is the median of four repeats. These are metadata-only workloads. Image throughput and native computation are measured separately.

| Series | List first / warm (ms) | One series first / warm (ms) | First / second selection (s) | Peak RSS (MiB) | Audit reads / distinct |
|---|---|---|---|---|---|
| 5 | 3.70 / 2.95 | 4.65 / 4.28 | 0.33 / 0.31 | 78.4 | 28 / 12 |
| 30 | 4.16 / 3.04 | 4.96 / 5.04 | 0.75 / 0.71 | 86.6 | 128 / 62 |
| 100 | 5.98 / 3.44 | 6.42 / 6.55 | 1.94 / 1.96 | 111.6 | 408 / 202 |
