# Stage 7 development plan

## Subtomogram averaging

**7A–7D PASS · 7E BLOCKED by workstation limits · requires 6F PASS** · [Checklist](STAGE_7_DELIVERABLES.md) · [Implementation prompt](STAGE_7_OVERNIGHT_PROMPT.md)

[Roadmap and shared acceptance rules](../ROADMAP.md) · [Review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) · [Development library](../README.md)

## Development and independent review

Justin’s Stage 7 instruction supersedes the repository’s default development delegation for 7A–7E, including resumed sessions and fixes. The lead alone handles investigation, design, implementation, development tests, integration, fixes and documentation. Do not delegate development to other agents.

Use subagents only for mandatory independent verification and review. Each review round requires a fresh independent agent to reproduce the assigned checks and report the verdict. Reviewers may create independent evidence and reports within their assignment. They must not implement fixes or change the candidate or its tests. The lead cannot self-approve. If independent review is unavailable, sign-off stays pending. The existing review limits and stop rules apply.

## Scope and definition of completion

Keep comprehensive parameter support for the RELION STA operations implemented in Stage 7. Use the [official tutorial](https://relion.readthedocs.io/en/latest/STA_tutorial/index.html) and the WarpTools workflow as the only experimental validation runs. Retain real M refinement, both directions of RELION–M reuse and the existing required engineering checks.

### Validation scope

- **Tutorial workflows.** Demonstrate every required step of both recipes. Reuse their outputs for continuation, handoff and hardware checks. Use the single-series fallback when necessary. A missing required step remains a gap.
- **Other required functionality.** Use small synthetic fixtures, saved metadata and focused native controls. Check parameter mapping, effective settings, inputs and outputs using representative cases. A separate experimental run per option, interface or device mode is unnecessary. Use the same scope for independent review.
- **Additional native modes.** Prefer implementing applicable RELION tomography modes through existing adapters and validating them on tiny synthetic inputs. Prioritize symmetry expansion and masked (focused) classification, followed by signal subtraction. Include multi-body refinement if supported and practical. Absence from the tutorials alone is no reason to defer a feature.
- **Deferral.** For a nonessential mode requiring disproportionate engineering or hardware, record the specific obstacle and a future use case. Keep these entries outside release criteria. Distinguish a documented native limitation from a WedgeTomo gap or an untested mode. Revisit deferred modes when future specimens such as whole phages warrant them.

Track implementation status and validation evidence separately in the existing inventory. A passing synthetic test establishes functional support for the tested build, mode and representation. Label it “synthetic validation” and describe the tested limits. Reserve experimental claims for the two tutorials. Do not add datasets or extend either tutorial solely to qualify another operation.

## Individual RELION job import

Start from a user-selected result or optimisation set. Resolve only the files required to interpret that result and run the requested next step. Record the source job, file identities, linked inputs and available settings. Preserve external files unchanged and publish new WedgeTomo revisions. Report missing inputs with their expected roles and allow explicit relinking. Never guess which branch or iteration to use.

At 7A distinguish each supported job’s reusable outputs from the checkpoints needed to resume that same job. At 7B exercise import without a project pipeline file. At 7C show that an unrelated incomplete job does not block refinement, a missing required input blocks only dependent operations and an incompatible checkpoint cannot be used to restart. Defer automatic project discovery, full history reconstruction, pipeline edits and bidirectional project synchronization.

## Stage boundary

Build and validate the two complete tutorial workflows first. Extend the current metadata model only where a job needs new scientific information. Keep normal job status, restart files, final maps, available final FSC and benchmark records. Protect data throughout processing. Defer live iteration inspection and workflow comparison to Stage 9 and detailed conversion loss analysis to Stage 8. Retain input and output revisions, effective settings, native metadata and correction history needed for later analysis. Continue refusing unsafe or unverified conversions with a specific reason. No comparative experiments, rankings or loss reports are required for Stage 7.

## Practical validation limits

Apply these limits to implementation, review and replay. Prioritize two working tutorial paths. Reuse existing services, tests and valid measurements. Add a check only for an approved requirement or a realistic failure that affects the supported workflow. Exclude adversarial security analysis, hostile-input campaigns, speculative hardening and stress tests to exhaustion. Retain ordinary error handling and scientific checks under the [review rules](../SCIENTIFIC_REVIEW_BOUNDARIES.md).

- **Tutorial results.** Inspect representative slices or maps at comparable scale and orientation. Look for the expected overall structure and recognizable features. Investigate gross discrepancies such as a mirror image, incorrect scale, missing structure or an empty reconstruction. Differences in noise, contrast, fine detail, FSC or achieved resolution alone do not block acceptance. Do not optimize for pixel agreement. Use small targeted controls for coordinates, handedness, half-sets and correction history.
- **Workstation.** Before each expensive step check available RAM, VRAM, CPU load and free space on the working filesystem and backing drive where available. Estimate peak scratch and outputs. Keep headroom for the desktop. Reuse the selected inputs in place, start with a small particle set, limit workers and run one GPU job at a time. Recheck during long runs. Pause before disk exhaustion, sustained swapping or desktop instability. Avoid full replays solely to exercise another interface.
- **Stop rule.** Skip an unsafe launch. After a resource failure, stop and release the job’s resources safely. Allow at most one local retry for that step, only with a credible reduction in demand such as fewer workers, a smaller batch or a documented smaller input. Stop immediately on instability. If the reduced attempt fails, park that workload across sessions and reviews until conditions materially change. Record the limit and continue independent work. High GPU utilization alone is normal. Do not silently change scientific settings, substitute CPU execution for required GPU evidence or treat a software defect as a hardware limit.
- **Single-series fallback.** Target TS_01, TS_03 and TS_43 together for RELION when feasible. If that would exceed local capacity, use one complete tilt series directly. If the three-series run hits a resource limit, use the one lower-demand retry for a single series. Select a series with usable particles, record its ID and reuse compatible completed work. Apply the same approach to the five-series WarpTools recipe where the operation permits it. A safe, successful single-series run through the required steps satisfies local functional acceptance. Expect lower resolution and more noise. Do not require a larger rerun for image quality alone. Verify output readability, downstream reuse, correct geometry and independent particle half-sets. Record any step that genuinely needs more data separately. Keep multi-series defects visible.
- **Reporting.** Distinguish a complete tutorial on reduced inputs from a full selected-data replay. If a required step cannot run safely, identify it as resource-blocked, preserve completed results and defer that measurement to suitable hardware. Do not claim an unexecuted step passed or spend review rounds repeating the same failure.

## End-to-end tutorial acceptance

Require two independent WedgeTomo workflows starting in empty projects with raw inputs from the selected manifest. Use the installed CLI and corresponding Python services for every processing step. WedgeTomo must launch the native tools, pass artifacts between jobs, track results and expose the next valid actions. No manual backend commands, metadata edits, file copying, external project setup or untracked scripts may bridge steps. Direct native controls run separately.

At 7A pin each guide revision and map its steps to WedgeTomo actions, prerequisites, expected products and verification evidence. Identify optional alternatives explicitly. Check executables, auxiliary assets and model weights separately from the 337 raw input files. Preflight storage and hardware per step. Report unmet prerequisites at the affected step. Keep the two larger reference workspaces and TomoGuide outside acceptance.

### RELION 5 tutorial

Use EMPIAR-10164 TS_01, TS_03 and TS_43. At 7B import movies and metadata, correct motion, estimate CTF, review tilt exclusions, align, reconstruct, train and apply denoising, collect the tutorial sphere picks and extract observations. At 7C exercise the [RELION tutorial](https://relion.readthedocs.io/en/latest/STA_tutorial/index.html) initial model and particle reconstruction paths, staged refinement and re-extraction, duplicate removal, classification and selection, mask preparation, high-resolution refinement, post-processing, CTF refinement, Bayesian polishing and renewed refinement. Retain maps, half-maps, FSC evidence and the tutorial ModelAngelo handoff. Document the smaller input set and any parameter changes. Do not require Warp or M for this workflow.

### WarpTools tutorial

Use EMPIAR-10491 TS_1, TS_11, TS_17, TS_23 and TS_32. At 7B create Warp settings, process frames with the gain reference, estimate motion and CTF, import series, run IMOD patch alignment through WarpTools, check defocus hand, estimate tilt CTF and reconstruct. Register the [EMD-15854 template](https://www.ebi.ac.uk/emdb/EMD-15854) with source and checksum. Follow the [WarpTools guide](https://warpem.github.io/warp/user_guide/warptools/quick_start_warptools_tilt_series/) through template matching, threshold selection, picking and particle export. At 7C consume the export in RELION for initial refinement and binary mask preparation. Verify sampling, octahedral symmetry and half-set continuity.

At 7D create the M population, data source and species from these outputs. Run the import check and staged MCore refinements through the final map. Include image warp, particle poses, defocus, reference resolution updates, stage angles, magnification, aberrations, weighting and temporal trajectory sampling as specified by the pinned guide. Retain per-species results and diagnostics. Test the return to RELION separately under the [transfer plan](RELION_M.md).

### Release evidence

At each researcher decision, present the necessary evidence and save the choice with its input revisions. A WedgeTomo-launched native viewer or picker may collect interactive input if WedgeTomo captures and validates the result automatically. Replay recorded decisions only against compatible inputs. Verify interruption and resume at a job boundary in each recipe without repeating valid work.

At 7E ship two runnable recipes, operator walkthroughs and a step-by-step evidence index. From a clean install demonstrate each path from the selected raw inputs through its final products. Verify CLI and Python agreement using shared recipes and recorded decisions. Inspect final results, asset provenance and benchmark records after reopening. A complete reduced-input run must still exercise the full sequence. A precomputed downstream job, isolated smoke test or skipped required step cannot establish end-to-end completion. Report blocked paths as partial. Compare scientific consistency under the shared criteria without imposing published resolution targets.

## Separate continuation demonstration

Import a selected RELION 5 classification result and its required inputs, inspect particle metadata, select a class, run refinement and inspect the average and half-maps. Return the selected results to RELION and run the next native job without manual STAR edits or repeating completed corrections. Reopen the project and trace one particle from its source through refinement. Demonstrate the M round trip separately at 7D.

## Native GPU execution

At 7A determine native CPU and GPU support for each RELION STA job and mode. Distinguish upstream support from the capabilities of the installed binary and available hardware. Record the source or help evidence, worker executable and device settings. Recheck the Stage 6 build limitation before qualification.

At 7B–7D prioritize native GPU execution wherever supported. Qualify CPU-only modes on CPU. For accelerated tutorial paths, verify a bounded run on a physical GPU using native worker logs and matching device activity. Record requested and effective devices, worker identity, runtime, peak VRAM and scientific outputs. Identify CPU phases of mixed jobs. A GPU flag, visible device or successful CPU fallback alone cannot establish acceleration.

At 7E report GPU validation gaps separately from CPU-only modes. If a supported GPU path is unavailable, report the build, driver or resource constraint and keep GPU qualification open. Preserve valid CPU results. Distinguish single-GPU evidence from multi-GPU claims.

### Multi-GPU support

Stage 7 must implement multi-GPU execution for RELION jobs that support it. Defer physical multi-device qualification and scaling measurements to the HPC run. Keep implementation status and hardware evidence separate in the coverage report.

- **7A** Check each job’s native device syntax, serial and MPI executables, launcher, rank roles, thread limits and supported sharing rules against the pinned build. The local CUDA build directory contained `relion_refine` but no `relion_refine_mpi` at planning time. Resolve executable availability before claiming a working MPI route.
- **7B–7C** Expose automatic and explicit device assignments in Python, CLI and saved recipes. Resolve assignments against the worker’s allocated visible devices. Preserve ordering and distinguish physical identifiers from process-local indices. Generate and execute the correct native command, including rank and thread assignment where supported. Record the resolved mapping. Revalidate on restart and relocation. Report unavailable devices, incompatible layouts or missing executables before dispatch. Never silently collapse an explicit request onto one GPU.
- **Local acceptance** Use simulated two- and four-device inventories and a recording launcher to check the actual arguments and environment passed to each worker. Include reordered visibility, a missing device, unsupported job, rank mismatch, cancellation and resource release. Run a bounded real single-GPU control through the same path. Require configuration, dispatch and failure handling to pass locally. Label physical multi-GPU execution unverified until measured.
- **HPC follow-up** Replay a matched workload on one, two and four GPUs where available. Verify worker ownership, activity and peak memory on every assigned device. Compare scientific outputs, wall time and scaling against the single-device baseline. Retain results with the benchmark records. Do not require a speedup or HPC access for Stage 7 release.

## Local validation and benchmark records

The 30 December acquisition log reports 337 files verified against locally recorded SHA-256 values. At 7A read only the paths in `real_data/stage7/selected.txt`, match them to `SHA256SUMS` by exact relative path and check each series against its MDOC. The broader download manifests and incomplete archives are outside this run.

| Input | Selected series | Role |
|---|---|---|
| EMPIAR-10164, 126 files | TS_01, TS_03, TS_43 | RELION 5 workflow, particle import, extraction, classification and refinement on a subset |
| EMPIAR-10491, 211 files | TS_1, TS_11, TS_17, TS_23, TS_32 | [WarpTools tutorial](https://warpem.github.io/warp/user_guide/warptools/quick_start_warptools_tilt_series/), M refinement and return to RELION |

Start with one series and a bounded particle selection. Measure available WSL RAM, free GPU memory and scratch space before increasing scope. Serialize GPU runs. Record any reduced workload and the claims it supports. Defer TomoGuide to a separate HPC benchmark. No additional downloads are prerequisites for the local data selection.

Use the [practical validation limits](#practical-validation-limits) for both tutorials. Keep exact checks for known metadata and physical mappings separate from the qualitative comparison of final maps.

**Durable evidence.** At 7A define a versioned machine-readable run record and a human-readable index. At 7B–7D append records for measured processing runs under `evidence/stage-7/benchmarks/`. Key each run by immutable ID and link it to its parent baseline, code revision, package builds, device and driver, input hashes, particle selection, half-set assignments, recipe and effective settings. Preserve timings per operation, peak RAM and VRAM, disk usage including scratch, particle counts, FSC data and resolution criterion where applicable. Record measurement methods, failures and missing metrics explicitly. Preserve regressions when fixes are measured. Keep compact evidence independent of disposable intermediate volumes.

At 7E reopen the index without the processing directory. Trace a result to its inputs, recipe and measurements. Compare like workloads and flag changed hardware, builds or particle sets before interpreting differences. Keep private data out of the release archive.

## Milestones

Apply the shared acceptance rules at every gate.

### 7A · Reconstruction metadata first, then backend inventory · requires 6F

#### Reconstruction metadata recovery

The first implementation task is to recover a selected reconstruction’s scientific metadata from the WedgeTomo project alone. Complete this before wiring PyTom or RELION STA. Reuse the existing records in `src/wedgetomo/science.py` and the project revision and metadata services. Audit what existing reconstruction writers actually persist. Fill gaps at import or publication, extending the schema only for information the current records cannot express. Keep this work inside 7A.

| Existing record | Information to recover |
|---|---|
| Exposure | Stable view ID, acquisition order, section, nominal and effective tilt angles in degrees, exclusions, prior exposure and dose delivered in e⁻/Å² |
| Focus | Per-view fitted defocus U/V in Å, astigmatism angle, phase shift in radians and gradient where available. Keep reported values distinct from fitted values. |
| Optics | Accelerating voltage in kV, spherical aberration in mm, amplitude contrast as a fraction and defocus handedness separately from specimen hand |
| Volume, geometry and treatment history | Selected volume revision, axes, sampling, tilt geometry, contributing views, actual reconstruction CTF model and settings, dose weighting and applied corrections. Distinguish estimated, requested, applied, explicitly absent and unknown. |

Expose one resolved record through existing Python and CLI inspection paths. Resolve by reconstruction revision and view identity. Preserve acquisition history including irradiation from excluded views. Derive cumulative exposure in acquisition order with an explicit start, midpoint or end convention. Only then select and order the contributing views for export. Keep angle, dose and defocus arrays aligned. Never infer correction state from the presence of a CTF estimate.

Treat native metadata as evidence on intake. Retain original files and units, record provenance and surface conflicts. A downstream job reads the selected WedgeTomo revision without re-parsing a producer’s project. Generate its native inputs at dispatch. Missing or incompatible required data must identify the affected field, view and job. Accept explicit corrections as new revisions. Never invent an unknown value or silently let backend defaults override a recorded value.

**7A acceptance.** Use a small synthetic reconstruction and an asymmetric fixture with non-sequential acquisition, an excluded middle view and distinct per-view values. In a disposable reopened project with producer metadata files unavailable, recover the recorded fields and generate PyTom inputs and RELION STAR metadata. Check against independently recorded source values, including dose order, units, handedness and the selected branch’s CTF treatment. Check one incomplete record gives a specific diagnostic. This is metadata recovery only. Image files are still required for processing.

**7B consumption.** Verify actual native consumption on the existing bounded routes. Follow the [PyTom reader checks](../../../reverse_engineer/PYTOM_MATCH_PICK.md) for ordered tilt, cumulative dose and defocus files and microscope arguments. Check Å to µm and radians to degrees. Avoid mixing explicit settings with automatic native imports. PyTom Match Pick 0.14.1 exposes phase flipping as its explicit reconstruction CTF model. Omit the flag for confirmed uncorrected data. Preserve richer models and refuse unsupported mappings. Verify RELION’s linked tilt, optics and particle records use the same physical view identities.

#### Backend inventory and tutorial baseline

Start from the [Stage 6 qualification](../stage-6/qualification.md) for RELION 5.1.1. Pin actual RELION, Warp and M builds, dependencies, launchers and hardware capabilities. Recheck GPU support for each operation. A CPU result cannot validate a GPU path.

Inventory the pinned RELION STA operations and their documented settings using source and native help. Identify required tutorial steps, other required features and optional extensions. Map representative fixtures to shared behavior.

Check native tomography compatibility for symmetry expansion, masked classification, signal subtraction and multi-body refinement independently. Record the supported input representation and actual consumer. Single-particle support alone is insufficient. Assign applicable operations to [small synthetic tests](#small-synthetic-tests) at 7C.

Verify the [selected inputs](STAGE_7_DEVELOPMENT_PLAN.md#local-validation-and-benchmark-records), record tutorial editions, permissions, expected artifacts and a bounded replay recipe. Preserve originals. Map every chapter to a native job, WedgeTomo action and measurable comparison. Prepare independent synthetic controls for geometry and half-set errors.

Map each RELION STA job to its native inputs, effective settings, output files, downstream consumers and supported restart points. Identify reusable Stage 6 services.

Verify M prerequisites early with a small synthetic smoke test. Identify which RELION products require original Warp data or re-extraction before selecting the paired fixture.

Define the particle records and selection operations below before wiring RELION jobs. The existing science selection in `src/wedgetomo/requests.py` stores a choice per series. A particle selection needs many members per series and its own versioned contract.

### 7B · Particle metadata and extraction in RELION and Warp · requires 7A

#### Extending project metadata

Use the existing project database and service interfaces. At 7A check what is already represented before adding fields. The design borrows three ideas from cryoSPARC.

| Published design | WedgeTomo application |
|---|---|
| [Dataset joins and unions by UID](https://tools.cryosparc.com/api/cryosparc.dataset.html) | Give a particle a stable project ID. Map imported native IDs in the context of their source. Resolve reordered and filtered rows by ID, never by table position. |
| [Inherited result fields](https://guide.cryosparc.com/application-guide/low-level-results-interface) | Reference unchanged coordinates, observation metadata and image locations from the source revision. Record changed poses, classes and selections against the same IDs. Resolve inherited fields when exporting native job inputs. |
| [Typed job outputs and external results](https://tools.cryosparc.com/api/cryosparc.tools.html) | Expose existing and imported artifacts by role, including particle sets, templates, volumes and masks. A consumer selects a compatible revision and role through the current services. |

At 7B extend `src/wedgetomo/schema.py` records for revisions, artifacts and external references. Reuse science job membership, shared blocks and use records where appropriate. Keep volume geometry in the existing scientific model. Add only missing particle fields, relationships and asset roles. Use existing lookup and inspection paths. No parallel database, cryoSPARC dependency, new general catalog or browsing UI.

Verify a Stage 6 tomogram remains usable after upgrade. Filter and reorder particles, update a pose, then export and reopen the result. Check that the selected particle still resolves its original image, half-set and source metadata, the original pose remains accessible and no bulk image was copied. Confirm a missing external file leaves metadata readable and blocks only dependent processing.

#### Reference maps and masks

Treat imported and generated reference volumes, half-maps, templates, binary masks and soft masks as reusable, versioned project assets. At 7A inventory the pinned RELION preparation utilities, including `relion_image_handler` and `relion_mask_create`, and verify executable availability. Reuse the volume geometry in `science.py` and MRC inspection in `maps.py` where supported. Preserve richer metadata when a reader cannot represent it.

- **7B · Register and inspect.** Expose import, lookup, inspection, preparation and export via Python, CLI and versioned JSON. Store asset ID, revision, role, content identity, parent revisions, source and producer. Record dimensions in XYZ, voxel spacing in Å per axis, origin and convention, axis mapping, handedness and coordinate frame. Retain the original header, supplied values and their provenance. Keep unknowns explicit and report conflicts before use. Distinguish declared symmetry, symmetry actually applied during preparation and symmetry requested by each job. Never infer C1 from missing metadata.
- **7B · Prepare.** Use native RELION utilities for filtering, resampling, reboxing and mask generation. Record actual commands, build, units, effective settings and ordered transformation history. For masks include the source density, threshold, extension and soft edge. Distinguish a sampling metadata correction from resampling pixels. Create a linked derivative for each changed result. Preserve originals and share unchanged files across jobs.
- **7C · Consume.** Bind each job to explicit asset revisions and record their use in the job revision. Verify physical grid alignment, orientation, sampling, extent and consumer-specific mask values. Preserve half-map group and half identity. Refuse incompatible inputs with an explanation and offer explicit preparation where possible. Test with an asymmetric off-centre landmark, equal dimensions but different sampling, a shifted mask, swapped axes, conflicting symmetry metadata and a missing half-map. Compare with direct native preparation and demonstrate downstream refinement and FSC inspection.
- **7D–7E · Reuse.** Verify transfer to M and return to RELION for supported roles. Round-trip metadata through a relocated project, preserving fields the native format cannot carry in linked project records. Verify earlier jobs retain their original bindings after a new mask revision. Protect referenced assets from cleanup and avoid duplicating payloads.

#### Particle records and selection revisions

Store particle metadata in the authoritative project database. Expose the same operations through typed Python services, CLI and versioned JSON. Accept observations without a template, score or orientation.

- Preserve each source observation with a stable ID, source run or import, original row and native identifier, series and reconstruction revision, coordinates, units and frame. Record available template, score definition, pose convention and physical transform. Keep native values alongside normalized values.
- Track particle identity separately from observations. Record selection membership, pose revisions, class, half-set, extraction and refinement lineage where available. A merged particle links to all contributing observations and identifies which supplied the retained centre and pose.
- Merge complementary selections by union. Preserve unmatched picks and handle repeated observation IDs idempotently. Save a new selection revision with both parents. Duplicate removal must also work on a single selection. Preserve inputs and record every exclusion, reason and retained ID.
- Remove duplicates using a recorded physical distance threshold and explicit source precedence within a common series, frame and target population. Reject ambiguous transforms or conflicting half-sets. Preserve symmetry-expanded copies.
- Verify counts, retained IDs and exclusions on a small merged fixture. Confirm that reopening the original selection restores its membership.

#### Native preparation and extraction

Replay import, motion correction, CTF estimation, tilt exclusion, alignment, reconstruction and denoising training and prediction. Reuse verified Stage 6 results where applicable. Check correction history and reject duplicate corrections.

Keep picking minimal. Accept supplied coordinates and native RELION selections. Provide one basic template matching route each for PyTom Match Pick and Warp, preserving source IDs, optional scores, poses and frame metadata through RELION extraction. Defer advanced picking controls, consensus picking, cross-picker ranking and AI picking.

Import the pinned RELION optimisation set and resolve its linked particle, tomogram, optics, trajectory and reference data as applicable. Preserve original STAR files, unknown fields, units, stable identity and relative path relationships. Distinguish missing optional data from missing job prerequisites. Test reordered rows, broken links, ambiguous coordinates and incompatible sampling. Report the affected job and repair needed before launching it.

Verify physical coordinates, axes, handedness and binning against independent asymmetric landmarks before extraction.

Cover 2D tilt stacks and 3D pseudo-subtomograms, extraction and re-extraction, box sizes, sampling, edge handling and tilt visibility. Compare pixels, weights, counts and exclusion reasons with direct runs. Validate optimisation sets and all linked tables after relocation.

#### Choosing an extraction backend

At 7A inventory both extractors independently. At 7B expose explicit RELION and Warp choices through CLI, Python and saved recipes regardless of the picker. Support native execution and import of existing results with sufficient provenance. Preview required inputs, missing dependencies, applied corrections, estimated storage and eligible next jobs before launch. If only one route is compatible, explain why. Never silently change the selected engine.

| Route | Practical advantage | Limitation to document and verify |
|---|---|---|
| [RELION Extract](https://relion.readthedocs.io/en/latest/STA_tutorial/ExtractSubtomos.html) | Direct integration with native optimisation sets. 2D stacks avoid an extra interpolation in refinement and usually require less storage than 3D pseudo-subtomograms. | Requires consistent RELION tomography metadata. Test the 3D route separately, including initial modelling. |
| [WarpTools ts_export_particles](https://warpem.github.io/warp/user_guide/warptools/quick_start_warptools_tilt_series/) | Uses existing Warp processing and particle coordinates. The tutorial exports 2D series for RELION refinement. | Warp 3D particles with CTF volumes use a different RELION workflow from tomography-mode pseudo-subtomograms. Verify each native consumer separately. |

Keep two extractions from one selection as sibling revisions. Isolate native output paths, including Warp runs writing into a shared processing directory. Serialize conflicting writers if isolation is unavailable. Bind downstream jobs to an explicit revision. Include producer, build, representation, frame, applied corrections and weighting in reuse decisions. Reject double correction, unsupported mixes or ambiguous provenance. Reuse compatible data within each branch. Verify that cancelling or cleaning one branch cannot alter the other.

Qualify each route against its own native controls and demonstrate its tutorial handoff. Document the inputs needed to run it. Defer matched comparisons and recommendations.

#### Extraction reuse

Store each verified extraction once as an immutable project artifact or a validated external dependency. Job revisions reference the same particle images, weights and associated files. Write job-specific STAR tables and selections separately. Reuse automatically across compatible jobs, branches, retries and restarts. Follow the shared storage rules for writer isolation, exports and backups.

- **7A** Document dependencies separately for 2D stacks and 3D pseudo-subtomograms. Identify what the extractor applied to each artifact and what the downstream job reads from metadata. Include source revisions, particle identity and extraction centre, image index, representation, sampling, box, tilt visibility, geometry, motion, CTF, weighting, normalization and relevant implementation settings. Compare effective values only where they affect the requested data.
- **7B** Resolve existing artifacts before scheduling extraction. Validate completeness, provenance and the consumer’s ability to use the original indexing. Reuse unchanged observations for a subset or reordered selection when supported. A class label or new job ID alone never requires new pixels. Coalesce concurrent identical requests. Publish only complete results and protect data referenced by another job during cleanup.
- **7C–7D** After refinement, polishing or M updates, check which changes affect stored observations. Rebuild only affected particles or the smallest safe native unit. Preserve earlier branches. If provenance is insufficient, explain the missing evidence and regenerate from verified sources when possible. Otherwise block the affected operation. Report reuse decisions, changed dependencies and incremental disk cost through CLI and Python.
- **Acceptance** Run classification and refinement against one compatible extraction. Verify native consumption, one extraction invocation, shared artifact identity and zero extra persistent image bytes for reuse. Exercise selection changes, retry, concurrent requests and relocation. Change the extraction box and test a missing or incomplete artifact. Confirm stale data cannot be consumed and the original branch remains reproducible. Verify the same rules for imported extractions and both representations.

#### User-controlled workspace cleanup

Protect scratch, open outputs and checkpoints while any producer, worker or downstream reader still needs them. Keep valid restart dependencies through pauses and recoverable interruptions. Reuse the existing job lifecycle and retention records. A completed parent process alone does not establish that workers have stopped.

For user-requested cleanup, preview unused retained intermediates and estimated space, require confirmation and recheck references immediately before removal. Never remove originals, final results, shared inputs, active files or data required to resume a job. Release disposable scratch promptly once safe under the shared rules.

Test cleanup during a running job, a pause, cancellation and a subsequent resume using disposable fixtures. Check that a queued consumer protects its inputs, resumed work succeeds and abandoned scratch is removed only after all users release it.

### 7C · RELION averaging and refinement · requires 7B

Run a native RELION job using WedgeTomo exports, import the resulting job as a new revision and continue from it through WedgeTomo. Test the reverse handoff by opening WedgeTomo results in RELION. Verify identities, shifts, orientations, class assignments, half-sets and effective settings after relocation. Exercise supported restart files and reject mismatched checkpoints. Confirm the direct RELION route needs no Warp, M or PyTom installation.

Exercise particle reconstruction, de novo initial models, staged auto-refinement, duplicate removal, 3D classification, selection and high-resolution refinement. Test masks, symmetry, angular searches, references, continuation and changes of sampling. Recover known poses within predefined tolerances accounting for symmetry.

Run post-processing, tomographic CTF refinement, Bayesian polishing and subsequent reconstruction and refinement. Retain final geometry, trajectories and optics for each completed job. Exercise the tutorial ModelAngelo handoff and retain external dependency and output provenance.

Validate independent half-set assignments through restart and selection. Reject duplicate particles across halves. Preserve half-maps, masks and Fourier shell correlation curves. Independently recompute a matched curve, test scrambled data and explain resolution differences against direct native runs.

#### Small synthetic tests

Reuse a tiny asymmetric density, mask and particle table with known poses, IDs and two half-sets. Supply only the additional observations needed by each native mode. Run through WedgeTomo on the pinned backend, check the effective settings and reopen the outputs. A generated command or successful exit alone is insufficient.

| Operation | Minimum functional evidence |
|---|---|
| Symmetry expansion | Use a simple C2 example. Verify two expected orientations per input, distinct expanded identities, unchanged parent links and half-set membership. |
| Masked classification | Use a mask around one off-centre feature. Verify the native job uses the selected mask and particles, returns readable class results and preserves particle associations. Do not require a particular class ordering or convergence on a tiny sample. |
| Signal subtraction | Check that the expected component is attenuated against a known control and that original observations and IDs remain intact. |
| Multi-body refinement | If implemented, verify that each body retains its assigned mask, pose and map using a minimal two-body fixture. |

Share fixture data and native controls where possible. Use a focused negative case for a plausible mapping error. Independent review may reproduce the same small tests without requiring a separate experimental run.

Check documented options on implemented jobs through focused tests. Share fixtures for equivalent settings and record limitations, including features without experimental qualification.

### 7D · M refinement and RELION interoperability · requires 7C

Create and reopen an M population, attach data sources, define species and import compatible particles, references, half-maps and masks. Run and resume native refinement, record effective settings and compare poses, maps and diagnostics with a direct M control.

Execute the [directional validation plan](RELION_M.md) for RELION to M and M back to RELION, including Warp-mediated re-extraction. Demonstrate downstream consumption and a complete iteration. Use a small synthetic fixture for additional transfer checks. Document that distinction.

Document the supported handoffs, required files and restart steps for each direction. Check half-set integrity, physical coordinates and correction histories independently. Refuse lossy or unverifiable transfers.

### 7E · Coverage audit and release · requires 7D

Report tutorial results, fixture-tested capabilities, parameter coverage, deferred features and required gaps separately. Verify both tutorials and required handoffs. Deferred uncommon operations do not block release.

Verify both tutorial workflows and replay the separate continuation demonstration through Python and CLI from a clean installation. Verify offline inspection, cancellation, recovery, relocation and Stage 6 regression. Deliver a local archive, operator guides, tutorial walkthrough, transfer guide and evidence index.

## Review ledger

Record each started round, candidate, reviewer, scope and evidence link under evidence/stage-7/{gate}/.

| Gate | Status | Reviews | Focus |
|---|---|---|---|
| 7A | PASS | 2/5 | Mode limits, catalogue units, per-step preflight and extraction dependencies |
| 7B | PASS | 2/5 | Detector calibration, correction declarations and minimum visibility on reuse |
| 7C | PASS | 1/5 | Averaging, restart, native continuation, half-set FSC, detector updates and two tutorial branches |
| 7D | PASS | 1/5 | M source and species, refinement, temporal and optical models, directional transfer and native continuation |
| 7E | BLOCKED | 1/5 | Clean installation and partial tutorials, continuation, device coverage, recovery, upgrades and release |

### Independent review history

| Gate | Round | Candidate | Reviewer | Scope | Verdict |
|---|---|---|---|---|---|
| 7A | 1/5 | `ae8e920` | `seven_a_first` | [Reconstruction recovery, backend inventory, tutorial baselines and particle contracts](../../../evidence/stage-7/7A/round-1/assignment.md) | [FAIL](../../../evidence/stage-7/7A/round-1/review.md) |
| 7A | 2/5 | `c0db7dd` | `seven_a_second` | [Mode limits, catalogue units, per-step preflight and extraction dependencies](../../../evidence/stage-7/7A/round-2/assignment.md) | [PASS](../../../evidence/stage-7/7A/round-2/review.md) |
| 7B | 1/5 | `816b271` | `seven_b_first` | [Particle identities, selection, two tutorial preparations, extraction, assets and reuse](../../../evidence/stage-7/7B/round-1/assignment.md) | [FAIL](../../../evidence/stage-7/7B/round-1/review.md) |
| 7B | 2/5 | `77f0d16` | `seven_b_second` | [Detector calibration, correction declarations and minimum visibility on reuse](../../../evidence/stage-7/7B/round-2/assignment.md) | [PASS](../../../evidence/stage-7/7B/round-2/review.md) |
| 7C | 1/5 | `dba7ddd` | `seven_c_first` | [Averaging, restart, native continuation, half-set FSC, detector updates and two tutorial branches](../../../evidence/stage-7/7C/round-1/assignment.md) | [PASS](../../../evidence/stage-7/7C/round-1/review.md) |
| 7D | 1/5 | `ca9945c` | `seven_d_first` | [M source and species, refinement, temporal and optical models, directional transfer and native continuation](../../../evidence/stage-7/7D/round-1/assignment.md) | [PASS](../../../evidence/stage-7/7D/round-1/review.md) |
| 7E | 1/5 | `44ddd29` | `seven_e_first` | [Clean installation and partial tutorials, continuation, device coverage, recovery, upgrades and release](../../../evidence/stage-7/7E/round-1/assignment.md) | [BLOCKED](../../../evidence/stage-7/7E/round-1/review.md) |
