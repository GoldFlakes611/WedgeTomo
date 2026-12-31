# What Stage 7 covers

Use the [installed quickstart](../../../STAGE_7_UBUNTU_QUICKSTART.md) for offline inspection and migration, the [replay guide](replay.md) for the two experimental paths and the [native inventory](backend-inventory.md) for individual settings. The measurements below describe the bounded component campaigns. Each release replay has its own job IDs, measurement record and review.

## Capability and evidence

| Available operation | Experimental evidence | Additional tests and limits |
|---|---|---|
| [Recover a tomogram](reconstruction.md), its calibrated detector and applicable next actions | Both pilots use original movies and exposure records. | Synthetic Stage 6 records exercise IMOD, Warp, AreTomo and RELION metadata. A volume by itself cannot supply missing detector planes, angles, chronological dose or CTF. |
| [Import and edit particle metadata](particles.md), merge observations, assign halves, remove duplicates and export a selected job | TS_01 sphere normals and shell-level halves. TS_1 ranked searches and a seeded physical-position split. | Signed positions and origins, rotations, frame changes, reflected axes, unknown fields, missing or conflicting associations and invalid duplicate decisions. Unknown specimen hand stays unknown. |
| [Prepare and reuse samples](particles.md#choose-the-extractor) | 2D tilt stacks in both pilots. Additional matched subsets from the same data exercise 3D routes and direct consumers. | Tiny native controls for RELION stacks and pseudo-subtomograms with combined weights, Warp 2D and real-space 3D, angle or correction changes, relinking, incremental bytes and recovery. The representation determines which pose changes invalidate pixels. |
| Initial model, direct reconstruction, split refinement, explicit terminal joins, classification, masks and FSC | [TS_01 in RELION 5](replay.md#relion-5-on-ts_01), including re-extraction after signed detector updates. [TS_1 in RELION 5](replay.md#warptools-to-m-on-ts_1) with the Warp export. | C2 expansion and focused classification with an off-centre mask are fixture-tested. A [separate 24-particle selected-job round trip](averaging.md#replay-the-separate-continuation-demonstration) covers import, selection, refinement, transfer, relocation, native consumption and particle trace through Python and CLI. |
| [M population and return](m-refinement.md) | One tilt series, one species, static and two-sample fits. A fixed-pose RELION next job consumed the unchanged branch. Updated rigid transforms required new observations for the return. A 32-particle subset went back to M. | Check transform signs, detector calibration, projection ordering, original dose and the FSC before interpreting any improvement. A single RELION pose cannot represent a temporal M trajectory. |
| [Intermediate cleanup](particles.md#cleanup-and-recovery), cancellation and recovery | No removal of original or research project files is required to run either tutorial. | Disposable projects exercise queued and active users, restart dependencies, shared or external data, stale confirmations, partial removal, retry, regeneration, low space and interrupted publication. |

### Interpretation of the pilot results

The two public data selections contain eight complete series, 337 files and 63,682,467,828 bytes. Each local functional run uses one of the series with all its raw movies. Multi-series execution of the full selections and full-archive runs are unmeasured. Resource failures led to global motion with early binning, a further factor-two detector derivative, bounded training and a smaller gradient branch on TS_01. Keep those changes visible in any comparison.

* **TS_01.** Review 41 exposures and preserve the dose of the single excluded view. Four measured shells yield 2,431 orientations. Take 128 observations in two groups of 64. Run the separate small gradient fit with 32 observations. After the two-class demonstration use 64 for the detector and renewal branch. Inspect the central opening and six lobes in the masked C6 average. The symmetry is imposed. Four fitted scales were nonpositive and the motion fit stopped at 35 iterations. Phase randomisation, sparse sampling and a discontinuous curve make the nominal 31.4 Å crossing unreliable. The [ModelAngelo handoff](replay.md#relion-5-on-ts_01) prepares the input map and sequence. Inference and weights were unavailable.
* **TS_1.** The native defocus gradient was +0.941. The template and X-reflected search had top-20 means of 8.879 and 8.804. Inspect the small difference before keeping the original template. Threshold 3 gave 326 observations, 163 per half. Compare the shell diameter and opening across both unfiltered maps, the imposed O symmetry, binary mask and final species. On a 104³ grid at 2.5 Å M reported 10.43681 Å at corrected FSC 0.143. The separate subset import check reported 16.83405 Å. A fixed physical scale, compatible axes and continued half assignments matter more than improvement between two bounded fits. Neither experiment determines absolute specimen handedness independently.

### RELION option denominator

The [typed inventory](../../../src/wedgetomo/catalogs/sta.json) has 732 entries across 20 tools. It counts new and resumed refinement separately and counts MPI-only additions once. Python and CLI lookup, type, unit, native spelling and renderer checks cover 197 common and 489 advanced entries. The remaining 46 entries are discoverable exclusions, including disabled native switches and unsupported output modes. See [why particular switches are excluded](backend-inventory.md#7c-implementation-and-validation).

| Evidence | Entries | Meaning |
|---|---:|---|
| [Preparation and extraction](backend-inventory.md#parameter-checks-through-extraction) | 158 | Effective fields in pinned C++ parsers and Python command contexts |
| [Averaging and fitting](backend-inventory.md#7c-implementation-and-validation) | 398 | Effective fields in pinned native programs, including both optimiser modes |
| Argument and help coverage only | 130 | `star_handler` 49, `tomo_compute_FCC` 17, `tomo_refine_mag` 17, `particle_subtract` 13, `tomo_make_optimisation_set` 13, `tomo_split_optics` 13, `tomo_import_coordinates` 8 |
| Excluded | 46 | Renderer refuses to dispatch these settings |

The 556 effective-field checks establish delivery of parameters. Scientific execution applies to the specific tested settings, modes and products. Counts for the [Stage 6 managers](../stage-6/qualification.md) use their own denominator. Avoid adding the two inventories together.

### Devices and measurements

[RELION dispatch](averaging.md#configure-the-workers) accepts automatic or explicit visible-device assignments for supported modes. The rank layout excludes the MPI leader. Record visible devices, thread limits and saved assignments before running. The two- and four-device checks exercise actual argument rendering, rank mapping, local visibility, insufficient allocations, cancellation and reuse with simulated boards. Hardware evidence is for **one RTX 2080, 8 GiB, driver 610.88 under WSL 2**. Multiple MPI workers sharing GPU 0 count as one physical board. Simultaneous physical multi-GPU scaling and allocation checks need HPC hardware.

The 7B–7D record contains 102 successful application attempts, 13 failed attempts and 11 direct controls, including four failed controls. The successful GPU measurements cover 40 jobs. They include cryoCARE training and inference, RELION refinement and continuation, Warp frame and tilt processing, matching and extraction, species preparation, M refinement and weight estimation. Each has worker-level kernel evidence bound to the assigned UUID. In a mixed job the CPU manager can delegate the accelerated part. An IMOD launch via Warp does not qualify a separate GPU reconstruction. CPU-only tomography jobs keep CPU status. See the [mode table](backend-inventory.md#options-and-job-graph) for limits.

| Example from the earlier campaign | Seconds | Sampled host MiB | Board MiB | Retained MiB | Additional scratch MiB |
|---|---:|---:|---:|---:|---:|
| TS_01 first split, 128 particles | 85.774 | 781 | 4,840 | 14 | 71 |
| TS_01 motion fit, 64 particles | 18.410 | 1,932 | CPU | 1 | 2 |
| TS_1 final temporal update, 326 particles | 108.042 | 2,725 | 1,969 | 69 | 229 |
| TS_1 subset import check, 32 particles | 57.359 | 1,521 | 3,037 | 35 | 44 |

These are installed command times. Process-tree RSS at 250 ms can count shared libraries more than once. Board memory includes pre-existing allocations. Project size sampled once a second gives a lower bound on scratch beyond retained files. Three direct controls lack a separate scratch estimate. Each record supplies a method or a reason for missing metrics. Compare only runs with equivalent code, inputs, effective settings, particle and half IDs, worker builds, hardware and measurement boundaries. The [receipt reader](../../../src/wedgetomo/benchmark.py) can load a receipt by content ID and report differences with a baseline without the processing directory. Private receipts, failure logs and full-size data stay with the research workspace.

## Repeat focused checks

Read the [scientific review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) first. Use a disposable work area with adequate room, never a live research project. From the extracted source with the installed environment active, use the scientific test selection. Its exclusions also apply to focused tests.

~~~bash
python -m pip check
python -m mypy scripts/stage7
python -m pytest -q -rs @tests/scientific.txt tests/test_sta_recipes.py tests/test_sta_devices.py tests/test_sta_cleanup.py
~~~

For [native worker setups](replay.md#prerequisites), run the applicable groups separately with a fresh resource check before each GPU launch.

~~~bash
WEDGE_INTEGRATION=1 python -m pytest -q -rs @tests/scientific.txt tests/test_sta_return.py
WEDGE_STA_WARP_CONTROL=1 python -m pytest -q -rs @tests/scientific.txt tests/test_sta_warp.py
WEDGE_STA_PYTOM_CONTROL=1 python -m pytest -q -rs @tests/scientific.txt tests/test_sta_pytom.py tests/test_sta_recovered.py
~~~

PyTom uses its own 0.14.1 environment at `WEDGE_STA_PYTOM`. It is separate from the Warp template search. A skipped native test supplies no execution evidence. Check the [replay driver](replay.md#execution-and-restart) after scripted changes and compare plans before deciding to run a measured job.

## Limits and deferred work

The [native limitations](backend-inventory.md#physical-compatibility-and-validation-allocation) include the missing per-frame subtraction path for visible tilt stacks and the accelerated tomography restriction on multi-body refinement. A different 3D representation and validated per-body geometry would be needed before interpreting subtraction or motion of multiple bodies in a larger specimen. Helical priors, local symmetry, body-specific masks, general high-order optical fits and external or learned regularisation lack full scientific qualification. Do not infer support for them from an option listing.

Only selected native jobs are imported. Project discovery, bidirectional pipeline synchronisation, additional tutorials, full-archive processing, atomic-model inference and physical multi-device performance are outside these results. Source changes and worker upgrades require new checks where they affect a scientific contract.
