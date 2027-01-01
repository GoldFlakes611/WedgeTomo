# What the Stage 6 measurements cover

[Ubuntu quickstart](../../../STAGE_6_UBUNTU_QUICKSTART.md) · [Discover settings and replay a recipe](backends.md) · [Operation table](matrix.md)

Use the operation table to choose a job. Then read the limits for that job in the engine guide. The 46 supported profiles include 29 added in 0.6.0. The earlier `imod.bead` remains unverified. Use `imod.beadtrack` for the tested seeded workflow. This RELION build cannot perform native CUDA tomography. `relion.native-gpu` remains unsupported.

## What was counted

A setting has a package, build, command and canonical name. Aliases lead to the same entry. H0 is the inventory recorded for Stage 5. The new inventory includes settings found in build-specific help, manuals and source, including wrapper options. Columns after **Total** partition each row.

| Build | H0 | Total | Common | Advanced | Experimental | Undocumented | Excluded |
|---|---:|---:|---:|---:|---:|---:|---:|
| [IMOD 5.1.12](imod.md) | 719 | 734 | 298 | 409 | 16 | 0 | 11 |
| [AreTomo3 2.2.2](aretomo.md) | 55 | 61 | 36 | 14 | 0 | 3 | 8 |
| [WarpTools 2.0.0dev41](warp.md) | 397 | 411 | 199 | 160 | 0 | 0 | 52 |
| [RELION 5.1.1](relion.md) | 160 | 247 | 124 | 42 | 8 | 0 | 73 |
| **All** | **1,331** | **1,453** | **657** | **625** | **24** | **3** | **144** |

The 1,282 common and advanced entries were checked for delivery to the indicated interface. In delegated cases this can be the manager. Common entries also have linked measurements, including controls that failed. For rare advanced options a parser observation can be the only check of a particular value. Some options have no separate effect in the tested combinations. Read the 33 restrictions in the catalog, including those applying to just one value or use. For example, a stable grid option can have an experimental time dimension.

~~~bash
wedge science coverage --human --package RELION --tool motioncorr_runner --option use_motioncor2
wedge science coverage > coverage.json
wedge science qc-fields > definitions.json
~~~

The JSON report groups results by package and by 39 actual engine routes, with one decision per setting. The following counts can overlap. For instance, a switch may reach the parser in a job with a measured outcome even though changing its value has no observable effect.

| Package | Delivered | Linked measurement | Parser only for the change | No independent effect here | Diagnostic only | Manager handoff only |
|---|---:|---:|---:|---:|---:|---:|
| IMOD | 707 | 304 | 403 | 0 | 0 | 0 |
| AreTomo3 | 50 | 51 | 0 | 0 | 1 | 0 |
| WarpTools | 359 | 359 | 19 | 24 | 22 | 0 |
| RELION | 166 | 166 | 0 | 3 | 23 | 3 |
| **All** | **1,282** | **880** | **422** | **27** | **46** | **3** |

The 51 AreTomo3 links by setting include the undocumented `LogDir` used by the historical stack control. `EerSampling` is the separate, diagnostic-only entry within the 50 stable settings. Check the scope, limitations, observation type and linked register for a claim. The [field dictionary](backends.md#interpret-a-quality-measurement) gives typed meanings, units and source locations for 919 fields in 74 families across 29 new and nine earlier profiles. These include calibration, context and placeholders. Seven additional entries describe unavailable routes and limitations. A definition describes how to interpret a result if present. Absence of a value is distinct from zero. Use the archived inputs and native reports to investigate an individual job.

## Which comparisons passed

The measured host ran Ubuntu 26.04.1 in WSL 2 with an 8 GiB GeForce RTX 2080. GPU claims require worker-specific CUDA observations. Check availability, space, peak usage and reserve at preview. Native CPU workers, GPU workers and delegated children have different requirements. A passing test on a small crop gives no capacity guarantee for a full detector.

### IMOD

* A 31-section synthetic local bead fit preserved the deliberately omitted section. The largest error on held-out detector coordinates was 0.545 px. Applying the stored model after transfer reproduced the reconstruction without a second fit.
* The [full-grid CPU/GPU comparison](imod.md#measured-cpu-and-gpu-limits) covered 33,554,432 L1T1 voxels per preparation. Relative to CPU peak the limits were 0.001 peak and 0.0002 RMS. Full bandwidth gave 0.002414 and 0.000336. A binomial filter with a 32 px taper gave 0.001431 and 0.000105. Both fail. Only the explicit order-16 binomial preparation with a 64 px taper passed at 0.000978 and 0.000100. Endpoint interpolation was sensitive. The full cause remains uncertain. Use CPU for the full-bandwidth comparison. Filtering changes the signal.

### AreTomo3

* Fifteen project jobs matched the corresponding direct modes across 39 arrays and 102 metadata comparisons. A 4 × 4 local fit preserved 496 patch records. An axis search missed the known angle by 3.12°. Retain the measured axis. A middle omission, some optical fits and a stationary EER movie missed accuracy limits. The movie operation is restricted to its tested TIFF input.
* Fresh fits estimate CTF at the physical voltage. Correction starts off. Selecting native correction also applies an implicit low-pass setting of 15 that attenuates fine detail. The [2.2.2 release notes](https://github.com/czimaginginstitute/AreTomo3/releases/tag/v2.2.2) describe the zero-voltage bypass in the historical stack comparison. The project retains the real acquisition voltage in either case.
* Check the fitted defocus range before correction. The 21,000 Å synthetic control at 4 Å/px lay outside the starting search range. Its corrected landmarks missed the limit. A calibrated in-range movie passed, with median absolute error 48.44 Å. The two hand scores tied. Fresh fitting and reuse of the same saved geometry can change intensities substantially. Compare like modes.

### WarpTools

* In the [direct example](warp.md#compare-direct-alignments) Warp corrects motion. WedgeTomo assembles one unweighted stack from 31 views, retaining an excluded retake in the exposure history. Two independent fits use it. IMOD patch and AreTomo3 marker RMS errors were 0.290 and 0.435 px against 1.5 px. This synthetic test establishes signed geometry. Use other controls for optical accuracy.
* [Delegated alignment](warp.md#understand-the-two-wrappers) creates a different job with its own stack preparation, worker, fit and import. Warp runs Etomo on CPU with GPU preparation or calls AreTomo3 on GPU. Warp forces `-CorrCTF 0 0` and `-DarkTol 0` and omits voltage and pitch on the latter route. The session reports 0 kV and 1 Å. It skips estimation and correction. The actual loaded stack stayed at 4 Å/px. Use the project chronology in place of the incomplete order CSV. Keep the local ALN, the unaligned processed stack and the globally transformed XML model separately.
* Joint tilt fits passed the tested defocus bounds. Some individual seeds and a coarse motion grid missed their targets. Switching gain encodings changed half-precision samples. The full 4,096² EER worker trial exceeded the available safety margin. A requested mask bypass was ineffective. Use only the unmasked reconstruction and documented sampling limits.

### RELION

* RELION's own CPU motion correction reproduced all 216 sums on 54 L1T1 windows. The native manager's total path is in detector pixels despite its label. Direct reconstruction uses the STAR projection model. Real space is the default, CTF off. [Optional real-space CTF](relion.md#weighting-and-sampling) holds the factor at unity up to the first peak and needs an explicit phase, including zero. In the optional Fourier Wiener mode the reported objective and gradient disagree. With penalty 7 the native volume differed from the mathematical solution by 2.95% of peak.
* CTFFIND 4.1.14 and 5.0.2 have distinct contracts. For 5.0.2 a checked prompt adapter declines thickness estimation and expert options, retains both streams and refuses unexpected prompts. Seven fits and the diagnostic pixels matched direct controls. The C++ and Python IMOD managers can round patch dimensions differently. The CUDA alignment and weighted backprojection delegate uses **AreTomo2 1.1.2**. The worker's completion message mislabels the reconstruction. Check actual arguments and kernels.
* Three settings reached only the MotionCor2 handoff. Forty-two manager commands and the gain orientation were checked. Licensed worker pixels, local fits and GPU activity are unverified. A separate MotionCor3 1.2.4 diagnostic matched its own direct output across 4,456,448 samples, but the manager lacked the expected patch log. Changing prior dose left the dose-selected sum unchanged. Correlations of roughly 0.95 missed the 0.98 bound. Neither external worker is a supported substitute for `relion.motion`.

## What remains outside these comparisons

Measured data test consistency under stated acquisition assumptions. They supply no independent absolute hand, motion, resolution or accuracy reference. Synthetic landmarks, spectra and numerical controls address specific questions. A saved publication or successful native exit alone cannot establish a usable fit. Inspect omissions and warnings, then compare physical values in the same frame.

Use only the stated input roles, products and same-mode reuse paths. General conversion of local trajectories, optical models, tilt axes, handedness, exposure histories, masks, weighting, resampled images and volume origins between packages still requires Stage 7 evidence. A surviving global transform cannot replace dropped local terms. Preserve original native files and revisions. If the requested conversion would lose information, stop.
