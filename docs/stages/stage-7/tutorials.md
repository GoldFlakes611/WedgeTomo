# Tutorial baselines and replay plan

These are the reference settings and planned WedgeTomo actions. Use the recorded run and its effective settings to tell which steps have been exercised. Keep direct native comparisons in separate directories. Do not use their products to fill an intermediate step in either workflow.

## Inputs and bounds

The selection consists of [EMPIAR-10164](https://www.ebi.ac.uk/empiar/EMPIAR-10164/) TS_01, TS_03 and TS_43 (126 files) and [EMPIAR-10491](https://www.ebi.ac.uk/empiar/EMPIAR-10491/) TS_1, TS_11, TS_17, TS_23 and TS_32 (211 files including the gain). Retain accession and authorship with the results under the [EMPIAR data policy](https://www.ebi.ac.uk/empiar/policies/). Only local read access to these selections and their use in this exercise are assumed. Keep all raw inputs, template, third-party software, models and local measurements outside the software archive.

The 31 December 2026 baseline matched each of the 337 selected relative paths exactly and checked 63,682,467,828 bytes against the recorded SHA-256 values. Each MDOC resolves 41 unique movies. Preserve section numbers and the acquisition sequence separately. The first data use 7420 × 7676 super-resolution MRC frames, eight or ten frames per movie. The MDOC's binned image size and 5.4 Å sampling describe a different grid. Use the tutorial's raw pixel calibration and delivered dose explicitly. Preserve zero report fields. The second selection uses 5760 × 4092 three-frame TIFFs and the matching float gain. Apply the documented gain orientation only at frame processing.

Start in two empty projects. First use one complete series with usable particles per project, starting with TS_01 and TS_1. One 7420 × 7676 × 8 float movie alone takes about 1.7 GiB. Multiple work arrays, FFTs, half sums, alignment and the desktop share a 7.7 GiB host. A 4400 × 6000 × 1000 float grid would require about 98 GiB unbinned. The tutorial uses binned volumes. Make a fresh output and peak estimate for each step. Serialize GPU work and start with one worker, bounded threads and a small balanced particle selection. Protect completed revisions and original files. Skip unsafe launches. After a resource failure only one materially smaller retry is permitted for the affected step. Preserve any change in binning, region, training count, series, search or precision with its reason. Never repeat a valid run just for resolution.

For each row save the choices and evidence against input revisions. On interruption open the same project, verify the last successful receipt and resume at the first incomplete job. Use the [restart inventory](backend-inventory.md) to distinguish a reusable result from an optimiser checkpoint. At each transfer verify view IDs, units, selected particles, independent half IDs and correction history. Inspect slices at matched physical scale and orientation, looking for recognizable shape and checking hand by geometry. Resolution and noise differences are expected on smaller selections. Do not accept an empty map, mirror or scale error.

## RELION 5

The [RELION 5 STA tutorial](https://relion.readthedocs.io/en/latest/STA_tutorial/index.html) is pinned by the SHA-256 of the index RST (`608dc51301e56121691c35a649f4c41f4c76aac0aafb95918eb8127b04cc5db7`) and individual RST editions in the local evidence. The worker prefix is `relion_`. Do not require a Warp or M project on this path.

| Chapter and native operation | WedgeTomo action and dependencies | Expected product and comparison |
|---|---|---|
| Introduction | Open a new project and register the selected paths | Selection and hash receipt, 41 movies per series |
| ImportTomo, `python_tomo_import SerialEM` | Bind MDOC and movies at 0.675 Å, 300 kV, Cs 2.7 mm, contrast 0.1, dose 3 e⁻/Å² per tilt, nominal axis 85°, defocus hand −1 | Series and per-view STAR. Reconcile the MDOC's 85.3° report, raw sampling, order and start dose |
| MotionCorrection, `run_motioncorr` | Use the CPU own-motion route, nominal bin 2, no local patches, retain even/odd images | Check 1.35 Å nominal averages, half pairs, tracks, contrast and weighting |
| CtfEstimation, `run_ctffind` | Use CTFFIND4 on the corrected observations or configured spectra | Review fits, defocus scale, astigmatism and associated tilt images |
| ExcludeTiltImages, selection | Display per-view quality and record accepted and excluded identities | Reconcile counts and continued exposure through exclusions |
| AlignTiltSeries, `align_tiltseries` | Use IMOD fiducials, 10 nm beads, chosen axis and accepted views | Compare reprojection, signs and tracked beads, record alignment quality |
| ReconstructTomo, `tomo_reconstruct_tomogram` | Use the tutorial 4000 × 4000 × 2000 field in motion-corrected pixels with a 10 Å output pitch (`--binned_angpix 10`), preserve halves | Inspect physical scale, centre, outline and internal density on matched sections. Check actual sampling and paired grids |
| Denoise, `python_tomo_denoise` | Train cryoCARE from independent even/odd sums and predict with the registered model | Training history, model archive and readable density for annotation. Check frame and origin against the source |
| ParticlePicking, sphere annotations and `python_tomo_get_particle_poses` | Save fitted spheres from the display revision. Sample the surface at 60 Å spacing | Check centre, radius, normals, coverage and count. Use observations from the original projections |
| ExtractSubtomos, `tomo_subtomo` | Bind poses, tomogram set and motion. Start with box 192, crop 96, bin 6 and 2D stacks | Reconcile frame visibility and centring. Validate the set, optics, image paths and premultiplication |
| ImportCoords, alternative `tomo_import_coordinates` | Validate supplied picks against their coordinate frame and explicitly choose centring, scaling and offset | Compare known physical points and IDs. This is an alternative to sphere sampling |
| InitialModel, `refine --grad` | Run initial modelling with the recorded C6 assumption | Read model and poses, inspect axial orientation and density |
| ReconstructPart, `tomo_reconstruct_particle` | Reconstruct from the selected original observations and assigned poses with C6 | Read average and paired halves. Verify assignments and orientation against the initial model |
| Refine3DIni, `refine` and `tomo_subtomo` | Auto-refine with separate halves. Re-extract at bin 2, box 256 and crop 128 for the next scale | Compare shift transfer in Å, FSC coverage, active sampling and true half membership |
| DuplicateParticles, `star_handler` or physical selection | Preview a 30 Å threshold with explicit precedence, then publish the retained set | Check distances at the boundary, retained source IDs and exclusions |
| Class3D, `refine` and selection | Classify with the tutorial's C1 setting. Inspect maps and publish the chosen classes | Reconcile classes and member counts. Preserve data for separate continuation |
| Refine3DHighRes, `tomo_subtomo`, `mask_create`, `refine`, `postprocess` | Re-extract, nominal box 512, crop 192 and bin 1. Prepare matched mask and refine | Retain halves, sharpened and unfiltered maps, mask and FSC. Check grid and independent matched shell calculation |
| TomoRefinement, set assembly | Bind both reference halves, final geometry, mask and FSC to the selected particles | Verify half identities and frequencies and resolve all required links |
| CtfRefine, `tomo_refine_ctf` | Fit requested optical changes and renew observation inputs | Inspect changed fits and optics, compare correction provenance and applied sampling |
| BayesianPolishing, `tomo_align` and renewed refinement | Estimate geometry and trajectories. Re-extract, refine and post-process | Trace one particle through geometry, shifts, half, mask and final map. Retain FSC and motion tables |
| ModelAngelo, external application | Stage the calibrated final map and the documented model input. Record executable, optional sequence, weights and dependency availability | Validate paths, header, arguments and output provenance. Distinguish the handoff from any model execution |

No pretrained model is required for cryoCARE training. Its training runtime and weights produced by the selected run are separate prerequisites for prediction. The local RELION ModelAngelo launcher is present. The actual ModelAngelo package and weights were unavailable in the selected environments at inventory. Keep any unavailable downstream inference explicit.

## WarpTools and M

Use the [tilt-series guide](https://warpem.github.io/warp/user_guide/warptools/quick_start_warptools_tilt_series/) and [M guide](https://warpem.github.io/warp/user_guide/m/quick_start_m/) from 8 July 2025. Their HTML SHA-256 values are `f6ccf0a1d7ab431b3eaff6f39564c252ff262d1445896233d2084ead76bf1734` and `42ac9347ce82af50db7e47b6c148e8591bfc9fbeb494d233bb10adfadbad6a1b`. Use the pinned local [EMD-15854 map](https://www.ebi.ac.uk/emdb/EMD-15854) as the sole external matching reference. The decompressed file from the [archive mirror](https://files.rcsb.org/pub/emdb/structures/EMD-15854/map/emd_15854.map.gz) has SHA-256 `98f2697f38a5ba6b0b51e0682823ba14e12bee1a1e5401fcb8b579788f752a09`. The map is 384³, XYZ, with zero header origin and 0.729 Å nominal sampling. Preserve the original header and choose symmetry explicitly.

| Step and native job | WedgeTomo action and dependencies | Expected product and comparison |
|---|---|---|
| Data and `create_settings` twice | Bind frames, gain flipped in Y, 0.7894 Å and 2.64 e⁻/Å². Define tomostar and 4400 × 6000 × 1000 field | Check both settings documents, gain extent and original file identities |
| `fs_motion_and_ctf` | Motion grid 1×1×3, CTF grid 2×2×1, high-frequency bound 7 Å, defocus maximum 8 µm, summed spectra, averages and halves | Inspect fitted motion, defocus and odd/even pairing per movie |
| `filter_quality` | Review distributions and record any cuts | Check selection against original 41 identities and histogram coverage |
| `ts_import` | Link MDOC to processed frames, exposure 2.64, intensity floor 0.3, retain axis convention with `--dont_invert` | Reconcile tomostar angles, exposure and exclusions |
| `ts_etomo_patches` | IMOD patch route at 10 Å, patch 500 and starting axis −85.6° | Inspect residuals, alignment transforms and associated views. `ts_import_alignments` is an alternative for external solutions |
| `ts_defocus_hand` | Run the hand check, record evidence and apply a flip only when supported | Check the before and after sign and tilt association |
| `ts_ctf` | Estimate tilt CTF with high bound 7 Å and maximum defocus 8 µm | Check fitted grid and units, retain original frame fits |
| `ts_reconstruct` | Reconstruct at 10 Å | Inspect representative sections for particle size, shape and orientation |
| `ts_template_match` | Bind EMD-15854, 130 Å diameter, O symmetry, whitening, subdivisions 3 and hand check on up to two inputs | Review match volumes, score distribution, hand and projected candidate positions. Report any reduced hand-check sample |
| `threshold_picks` | Save the threshold decision, nominal minimum 3 | Retain scores, rejected IDs, count and selected candidate revision |
| `ts_export_particles` | Use normalized coordinates, relative paths, 2D output, 4 Å, box 64 and diameter 130 Å | Check linked STAR files and actual stacks against a separate direct control, including coordinates and symmetry |
| RELION `refine_mpi` | Use a registered sphere seed, initial low-pass 40 Å, diameter 130 Å, O symmetry and split halves | Reopen refinement, check expected shell and grid, independent halves and FSC |
| RELION `mask_create` | Bind the refined density, nominal threshold 0.04 | Inspect a binary 4 Å mask against the selected half pair. Never hard-code a tutorial job number |
| MTools `create_population`, `create_source` | Register population and bind the original Warp processing settings | Match source files and all series IDs |
| MTools `create_species` | Select both unfiltered halves, mask and particles from the same refinement, diameter 130 Å, O, one time point, 0.7894 Å and 10 Å low-pass | Check resampling, identity, independent halves and species metadata |
| MCore import check | Use zero iterations | Inspect species maps, alignment, scale and state before refining |
| MCore first and subsequent fit | Refine 6×4 image warp, particle poses and defocus, first with exhaustive search. Update reference resolution from results | Compare actual enabled terms, maps, diagnostics, half and species continuity |
| MCore angles, then optics | Fit stage angles with warp and poses. Subsequently fit magnification, Cs, defocus and third-order aberrations with warp and poses | Check recorded terms, units, fitted geometry and reference resolution at each boundary |
| EstimateWeights and MCore | Resolve items, reconstruct, then resolve frames and refine particles | Preserve the distinct weight records, diagnostics and resulting density |
| MTools `resample_trajectories` and MCore | Select the actual species file, request two time samples, then combine warp, poses, angles, magnification and optical terms | Check trajectory time points, species maps and final diagnostics. Run the return to RELION separately |

The pinned MCore offers `--perdevice`. The guide's historical `--perdevice_refine 4` is unavailable in this build. Keep one worker and record the actual option. The [measured TS_1 example and return routes](m-refinement.md) use detector coordinates at 0.7894 Å, reference resampling to 2.5 Å and one iteration per fit. All stages ran with one series. The item fit has no inter-series contrast and normalizes to scale 1 and B 0 Å². A native empty-population smoke test cannot qualify the library dependencies needed at species creation.

## Independent controls

Use small off-centre landmarks and non-sequential projections to verify the chosen centre convention, basis signs, Å-to-pixel scale, orientation, shift application and ordered dose. Keep the original ground truth outside the project. Reverse an axis, perturb a shift, omit irradiation from a middle exposure and exchange half IDs in separate controls. A wrong transform must exceed the predeclared tolerance. A duplicated particle cannot enter both halves. Reordering or subsetting must preserve each original half. Check native operations on fixtures separately from qualitative comparisons of tutorial maps.

## Workstation preflight by step

This is the planning screen on 31 December 2026. At the check the working filesystem had 846,458 MiB free, private scratch used 6,284 MiB, RAM available was 6,613 MiB, swap free was 2,047 MiB, and the one RTX 2080 had 7,147 MiB free. Memory pressure was zero. The Windows backing drive was unavailable for a separate reading. Check all accessible filesystems, pressure, CPU load and current reservations before **every** expensive step. Recheck during work. Keep at least 32 GiB disk free and leave over 1 GiB of RAM and VRAM for the system. Start no simultaneous GPU jobs. Disallow sustained swapping. Stop immediately on instability.

The table gives **planning allowances**, in GiB, for peak additional job storage including scratch, host RAM and VRAM. These are conservative screening targets for the reduced work described, not measured peaks. A zero in the GPU column denotes CPU work. The series and the 32-particle starting sample are ceilings for this estimate. Re-estimate after a decision changes those inputs. For the first launch, compare the effective grid, process count, live project size, workspace cap, planned copies, available memory and thread limits to the row. **Ready** means the named inputs and programs are available for a bounded probe. **Conditional** needs the preceding result or the stated check. **Reduce** means the larger form is unsafe or cannot be budgeted reliably on this desktop. **Missing** identifies a separate dependency. No row authorizes a launch if actual headroom is smaller.

Array sizes below use 4 bytes per float, 2 per half-precision value and 2²⁰ bytes per MiB. Add headers, tables, logs, FFT work buffers, staging and publication. Reserve room for at least one simultaneous fresh output and its working copy. Exclude already registered source bytes from *incremental* storage. Source staging that cannot be done read-only needs a fresh copy allowance. The two recipes run sequentially. Revisit cumulative storage before every new branch. Do not start a job that would exceed the current scratch ceiling.

* For RELION, one full float frame is 217.27 MiB. A series of 41 averaged images at bin 2 is 2,227 MiB. At bin 4 it is 557 MiB. A full average and both halves triple this. The guide's 10 Å pitch at 1.35 Å input spacing implies 540 × 540 × 270, or 300.3 MiB per tomogram and 600.7 MiB for two. A reduced 400 × 400 × 200 tomogram at 13.5 Å would be 122.1 MiB. Keep physical extent and sampling in view when changing motion binning and reconstruction binning.
* For Warp one float frame is 89.91 MiB, and 41 averages take 3,686 MiB before half sums. A 10 Å reconstruction is about 50 MiB for approximately 348 × 474 × 79 voxels before native grid rounding. EMD-15854 is 216 MiB. A 326³ float M reference would be 132.2 MiB after resampling a 64 × 4 Å field. Multiple full-resolution projectors, per-particle buffers and copies can exceed the available GPU memory.
* Let P be particles, F the number of visible frames per particle (upper bound 41), N the cropped box and B the working box. A float 2D stack costs 4PFN² bytes. A RELION pseudo-volume and its normal companion cost 4P[N³ + (N/2+1)N(2N)] bytes. At P=32, N=96 this is 46.1 MiB for stacks or 218.3 MiB for pseudo-volumes. At N=192 the figures are 184.5 and 1,737 MiB. Warp 16-bit stacks at N=64 cost at most 10.25 MiB. Check the actual layout of separate Warp CTF files. Keep concurrent writers isolated. For Fourier work, 24 float arrays at B=256 are 1.5 GiB and at B=512 are 12 GiB. These are sizing scenarios. A particular program can use a different number of arrays. Check FFT padding and doubled MPI follower allocations.

| RELION chapter or group | Disk | RAM | GPU | Decision for the next operation |
|---|---:|---:|---:|---|
| Introduction and import | 0.5 | 1 | 0 | Ready to index one complete listed series in place. MDOC scale and delivered dose require explicit calibration |
| Own motion | 18 | 5 | 0 | Reduce to one series and one movie worker, early binning with half sums. Check 8-frame working buffers before choosing bin 2 or 4. Avoid a second unbinned movie in memory |
| CTFFIND4 | 3 | 3 | 0 | Conditional on corrected observations. One fit at a time with explicit sampling |
| Tilt review | 0.5 | 1 | 0 | Conditional on fits and thumbnails. Keep full irradiation ledger |
| IMOD alignment | 12 | 4.5 | 0 | Conditional on the headless build's own control. Limit one stack and binned working copies. Reduce before launch if several unbinned stacks are resident |
| Tomogram and both halves | 5 | 5 | 0 | Conditional on calibrated aligned views. Operate sequentially with one thread. Do not reconstruct the unbinned field |
| cryoCARE training | 5 | 4.5 | 5 | Reduce. 1,200 pairs of 72³ patches alone cost 3,417 MiB. Start with tens of smaller pairs and a bounded batch on a single device |
| Prediction | 3 | 4 | 5 | Conditional on the trained archive, identical grids and explicit spatial tiling |
| Spheres and alternative coordinate import | 0.5 | 1.5 | 0 | Conditional on annotations or supplied picks. Bound the first selection and retain all sources |
| Initial extraction and re-extraction | 5 | 5 | 0 | Conditional on the tilt stack and visibility. One worker with stacks. Reduce B=512 before launch unless a smaller working set can be demonstrated |
| Initial model | 3 | 3.5 | 4.5 | Conditional on extraction. Serial CUDA, uncombined experimental half IDs retained separately |
| Particle reconstruction | 4 | 5 | 0 | Conditional on poses. One inner and outer worker, set accumulation memory explicitly |
| Initial refinement | 5 | 5 | 5.5 | Conditional on independent halves. Three ranks, one thread per follower on the same GPU, small pool. Check actual two-follower demand |
| Duplicate removal and class choice | 0.5 | 1 | 0 | Conditional on identities and calibrated positions. Write only revised membership and tables |
| 3D classification | 5 | 4.5 | 5 | Conditional on reference, observations and number of classes. CUDA for eligible searches. CPU only with fixed alignment or rotation |
| Mask and post-processing | 3 | 4 | 0 | Conditional on matched maps and grid. Use one worker and store FSC |
| Higher-resolution refinement | 7 | 5 | 5.5 | Reduce working box, particle count or sampling resolution before unsafe padding. Keep independent halves |
| Tomographic reference assembly | 0.5 | 1 | 0 | Conditional on two halves, mask, FSC and linked geometry. Reference the pixels in place |
| CTF refinement and Bayesian polishing | 6 each | 5 | 0 | Conditional on a complete reference set. Reduce to one CPU thread, one series and a bounded box. Include motion and geometry updates |
| Renewed extraction, refinement and post-processing | As above | As above | As above | Conditional on updated optics and motion. Recheck all three rows against the new grid and existing disk usage |
| ModelAngelo handoff | 1 | 1 | 0 | Conditional on final map. Missing ModelAngelo runtime and weights for downstream inference. Do not allocate a GPU to an unresolved command |

| Warp and M step | Disk | RAM | GPU | Decision for the next operation |
|---|---:|---:|---:|---|
| Gain, template and two settings profiles | 1 | 1.5 | 0 | Ready for registration with checked template, gain orientation and input associations |
| Frame motion, CTF and halves | 26 | 5 | 5.5 | Reduce to one series, one GPU worker, one three-frame movie at a time. Avoid simultaneous full-series copies and assess FFT size before launch |
| Quality cuts and tilt import | 1 | 1.5 | 0 | Conditional on processed frame metadata and intensity evidence |
| Warp IMOD patch alignment | 6 | 4 | 4 | Conditional on Etomo control and 10 Å stack. GPU stages the stack, IMOD works on CPU |
| Defocus hand and tilt CTF | 5 each | 5 | 5.5 | Conditional on fitted axes. Separate the GPU hand check from the metadata update. Recheck the binned tilt grid before the CTF fit |
| Reconstruction | 4 | 5 | 5.5 | Conditional on tilt CTF and the effective 10 Å grid. Avoid simultaneous alternatives |
| Template matching and hand determination | 4 | 5 | 5.5 | Conditional on map, subdivision and subvolume sizes. Reduce spatial work per batch before unsafe allocation. Check whether a second series is needed for hand evidence |
| Threshold selection | 1 | 1.5 | 0 | Conditional on the score and candidate files. Retain selected and omitted identities |
| Warp 2D export or separate 3D control | 5 | 5 | 5.5 | Conditional on original processing, matched coordinates and box 64. Isolate each output. Check actual missing tilts |
| RELION refinement and mask | 5 and 1 | 4 and 2 | 5 and 0 | Conditional on the exported set, seed, O symmetry and two populated halves. Three refine ranks on one GPU, then CPU mask |
| Population, source, species | 4 | 4 | 5 | Conditional on Warp state and matched RELION products. Population and source metadata use CPU. Species preparation uses GPU |
| MCore import and each subsequent reconstruction | 8 | 5 | 5.5 | Conditional on resolvable species. Probe at zero iterations first. Reduce reference sampling explicitly if full-resolution projector sizes are unsafe |
| Defocus search, warp and pose stages, reference updates | 8 each | 5 | 5.5 | Reduce to one worker and a bounded particle batch. Recheck map size, fitted resolution and restart state after every stage |
| Stage angles, magnification and aberrations | 8 each | 5 | 5.5 | Conditional on converged usable inputs. Check the updated frequency range before allocating the next stage |
| Item and frame weights | 3 each | 3 | 5.5 | Both EstimateWeights jobs used the GPU on TS_1. Reuse the source correlations from the current species. Apply the MCore budget separately after each weight estimate |
| Temporal resampling and final MCore | 1 and 8 | 2 and 5 | 0 and 5.5 | Conditional on a valid species and two trajectory samples. Re-evaluate image storage and batch memory before final refinement |
| Return to RELION | As above | As above | As above | Conditional on invertible, verified mappings. Budget Warp re-extraction and RELION consumption separately |
