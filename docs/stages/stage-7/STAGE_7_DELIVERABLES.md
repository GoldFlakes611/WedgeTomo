# Stage 7 acceptance checklist

[Subtomogram averaging](STAGE_7_DEVELOPMENT_PLAN.md) · [Roadmap and shared acceptance rules](../ROADMAP.md) · [Review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) · [Development library](../README.md)

Leave this template blank. Complete a copy in STAGE_7_MORNING_REPORT.md with per-criterion verdicts and evidence links. Apply the full plan for each row. Distinguish blocking defects, missing evidence and advisory observations.

## Each milestone

- [ ] Confirm [single-agent development](STAGE_7_DEVELOPMENT_PLAN.md#development-and-independent-review) and independent verification and review. The lead owns all candidate changes. Record the independent reviewer and evidence for each round.

- [ ] Confirm prerequisites, candidate hashes, environment, build identities and disposable reproduction steps.
- [ ] Record independent expectations, thresholds, observed results, counterexamples, failures and skipped tests.
- [ ] Preserve historical projects, evidence and prior releases. Keep original native inputs unchanged.
- [ ] Obtain fresh independent review of each gate. Review material corrections within the remaining rounds. Update the review ledger.
- [ ] Check review counts before starting. Stop the entire run if the fifth review ends without PASS.
- [ ] Apply the [practical validation limits](STAGE_7_DEVELOPMENT_PLAN.md#practical-validation-limits). Exclude adversarial security review. Check resources before and during work, stop unsafe jobs and allow at most one justified lower-demand retry. Clean disposable data when safe and report cleanup failures.

## 7A · Reconstruction metadata first, then backend inventory

- [ ] First verify [reconstruction metadata recovery](STAGE_7_DEVELOPMENT_PLAN.md#reconstruction-metadata-recovery) from a reopened project without producer sidecars. Check actual stored fields and provenance, per-view ordering, excluded-view dose, defocus, optics, phase, handedness and applied CTF model. Validate generated PyTom and RELION inputs and incomplete-data diagnostics.
- [ ] Inventory CPU and GPU capabilities by RELION job and mode. Distinguish native limitations from local build and hardware restrictions.
- [ ] Start from the [Stage 6 qualification](../stage-6/qualification.md) for RELION 5.1.1. Pin actual RELION, Warp and M builds, dependencies, launchers and hardware capabilities. Recheck GPU support for each operation. A CPU result cannot validate a GPU path.
- [ ] Apply the [validation scope](STAGE_7_DEVELOPMENT_PLAN.md#validation-scope). Map the two tutorial workflows, remaining required features and deferred extensions to the existing inventory. Keep full parameter coverage for implemented RELION jobs.
- [ ] Verify native tomography compatibility by mode. Prioritize symmetry expansion and masked classification for implementation. Record specific reasons for deferring any disproportionate nonessential work.
- [ ] Verify the [selected inputs](STAGE_7_DEVELOPMENT_PLAN.md#local-validation-and-benchmark-records), record tutorial editions, permissions, expected artifacts and a bounded replay recipe. Preserve originals. Map every chapter to a native job, WedgeTomo action and measurable comparison. Prepare independent synthetic controls for geometry and half-set errors.
- [ ] Map each RELION STA job to its native inputs, effective settings, output files, downstream consumers and supported restart points. Identify reusable Stage 6 services.
- [ ] Verify M prerequisites early with a small native smoke test. Identify which RELION products require original Warp data or re-extraction before selecting the paired fixture.

- [ ] Define versioned particle records and selection revisions separately from per-series choices. Cover picks with and without templates, poses and scores.

## 7B · Particle metadata and extraction in RELION and Warp

- [ ] Exercise the [particle operations](STAGE_7_DEVELOPMENT_PLAN.md#particle-records-and-selection-revisions) through CLI and Python. Trace merged particles to all source observations and verify immutable parents.
- [ ] Preview and remove duplicates within and across selections. Verify distance units, boundary cases, ambiguous groups, frame changes, source ordering, distinct series, symmetry copies and half-set conflicts.
- [ ] Reconcile counts, reopen a relocated project and extract the merged revision in RELION. Verify a prior selection remains usable without rerunning matching.

- [ ] Replay import, motion correction, CTF estimation, tilt exclusion, alignment, reconstruction and denoising training and prediction. Reuse verified Stage 6 results where applicable. Check correction history and reject duplicate corrections.
- [ ] Keep picking minimal. Accept supplied coordinates and native RELION selections. Provide one basic template matching route each for PyTom Match Pick and Warp, preserving source IDs, optional scores, poses and frame metadata through RELION extraction. Defer advanced picking controls, consensus picking, cross-picker ranking and AI picking.
- [ ] Import the pinned RELION optimisation set and resolve its linked particle, tomogram, optics, trajectory and reference data as applicable. Preserve original STAR files, unknown fields, units, stable identity and relative path relationships. Distinguish missing optional data from missing job prerequisites. Test reordered rows, broken links, ambiguous coordinates and incompatible sampling. Report the affected job and repair needed before launching it.
- [ ] Verify PyTom and RELION consume WedgeTomo-derived inputs without silent defaults, conflicting native imports or repeated corrections.
- [ ] Verify physical coordinates, axes, handedness and binning against independent asymmetric landmarks before extraction.
- [ ] Cover 2D tilt stacks and 3D pseudo-subtomograms, extraction and re-extraction, box sizes, sampling, edge handling and tilt visibility. Compare pixels, weights, counts and exclusion reasons with direct runs. Validate optimisation sets and all linked tables after relocation.

- [ ] Import a [selected job result](STAGE_7_DEVELOPMENT_PLAN.md#individual-relion-job-import) without a pipeline file. Verify provenance, explicit relinking and unchanged source files.

- [ ] Verify [extraction reuse](STAGE_7_DEVELOPMENT_PLAN.md#extraction-reuse) for imported and generated 2D and 3D products. Check shared identity, concurrency, incomplete data, relocation and safe invalidation.

- [ ] Register and inspect external [reference maps and masks](STAGE_7_DEVELOPMENT_PLAN.md#reference-maps-and-masks). Preserve physical geometry, symmetry provenance, role and history. Verify native RELION preparation, immutable derivatives and shared storage.

- [ ] Exercise [both extraction backends](STAGE_7_DEVELOPMENT_PLAN.md#choosing-an-extraction-backend) with explicit routing, native imports and distinct 2D and 3D representations. Test incompatible inputs, conflicting output paths, cancellation, reuse and branch isolation.

## 7C · RELION averaging and refinement

- [ ] Start refinement from selected classification outputs despite an unrelated incomplete job. Distinguish missing dependencies for a new job from invalid restart checkpoints.

- [ ] Run a native RELION job using WedgeTomo exports, import the resulting job as a new revision and continue from it through WedgeTomo. Test the reverse handoff by opening WedgeTomo results in RELION. Verify identities, shifts, orientations, class assignments, half-sets and effective settings after relocation. Exercise supported restart files and reject mismatched checkpoints. Confirm the direct RELION route needs no Warp, M or PyTom installation.
- [ ] Exercise particle reconstruction, de novo initial models, staged auto-refinement, duplicate removal, 3D classification, selection and high-resolution refinement. Test masks, symmetry, angular searches, references, continuation and changes of sampling. Recover known poses within predefined tolerances accounting for symmetry.
- [ ] Run post-processing, CTF refinement, Bayesian polishing and renewed refinement. Retain final geometry, trajectories, optics and the ModelAngelo handoff.
- [ ] Validate independent half-set assignments through restart and selection. Reject duplicate particles across halves. Preserve half-maps, masks and Fourier shell correlation curves. Independently recompute a matched curve, test scrambled data and explain resolution differences against direct native runs.
- [ ] Run the [small synthetic tests](STAGE_7_DEVELOPMENT_PLAN.md#small-synthetic-tests) for implemented modes through WedgeTomo. Verify native settings, readable results and the expected scientific behavior, including expansion lineage and mask selection.
- [ ] Check representative non-default parameters and effective settings on implemented jobs. Reuse fixtures for equivalent cases.

- [ ] Demonstrate classification and refinement sharing compatible extractions without new persistent image bytes or another extraction call. Measure disk usage and explain reuse decisions after polishing and box changes.

- [ ] Run refinement with prepared assets. Verify exact revision bindings, half-map identity and FSC provenance. Reject incompatible grids and test missing or contradictory metadata.

## 7D · M refinement and RELION interoperability

- [ ] Create and reopen an M population, attach data sources, define species and import compatible particles, references, half-maps and masks. Run and resume native refinement, record effective settings and compare poses, maps and diagnostics with a direct M control.
- [ ] Execute the [directional validation plan](RELION_M.md) for RELION to M and M back to RELION, including Warp-mediated re-extraction. Demonstrate downstream consumption and a complete iteration. Use a separate matched fixture if the tutorial lacks required source data. Document that distinction.
- [ ] Document supported handoffs, required inputs and restart steps. Verify half-set integrity, physical mappings and correction history. Refuse unsafe inputs.

- [ ] Check hand and physical landmarks independently across packages. Investigate structural differences and report resolution differences without requiring pixel equality.

- [ ] Verify reference and mask reuse through M, RELION, relocation and cleanup. Confirm a new mask leaves prior jobs unchanged.

## 7E · Coverage audit and release

- [ ] Verify [multi-GPU support](STAGE_7_DEVELOPMENT_PLAN.md#multi-gpu-support) for applicable RELION jobs. Require saved device assignments, validated native dispatch, simulated two- and four-device tests, failure handling and a real single-GPU control. Record physical multi-device qualification separately for HPC.
- [ ] Verify [native GPU execution](STAGE_7_DEVELOPMENT_PLAN.md#native-gpu-execution) on accelerated tutorial paths. Use focused fixtures for other required modes and distinguish dispatch tests from physical execution.

- [ ] Audit the [benchmark records](STAGE_7_DEVELOPMENT_PLAN.md#local-validation-and-benchmark-records) from 7A–7D. Verify offline traceability, retained failures, resource measurements and comparable workload labels.

- [ ] Report implementation status separately from synthetic and tutorial evidence. Accept passing synthetic checks for the tested modes. Identify deferred work, native limitations and required gaps separately.
- [ ] Verify both tutorials and replay the separate continuation demonstration through Python and CLI from a clean installation. Verify offline inspection, cancellation, recovery, relocation and Stage 6 regression. Deliver a local archive, operator guides, tutorial walkthrough, transfer guide and evidence index.

- [ ] Verify [cleanup](STAGE_7_DEVELOPMENT_PLAN.md#user-controlled-workspace-cleanup) cannot delete work in progress, active worker files, queued inputs or restart dependencies. Test pause, resume and cancellation before removing unused scratch.
- [ ] Verify shared extractions, active and queued jobs, external targets, final results, provenance and benchmark history survive cleanup. Test stale previews, interrupted removal, safe retry and regeneration on disposable projects.

- [ ] Verify the [metadata extension](STAGE_7_DEVELOPMENT_PLAN.md#extending-project-metadata) on a Stage 6 project. Reorder and filter particle IDs, change a pose, export and reopen. Confirm unchanged fields resolve to the original revision and image data remain shared.

## Installed package behavior

- [ ] Verify affected workflows share unchanged large files safely, preserve metadata and show incremental storage cost. Account for necessary copies and their lifetime.
- [ ] Under constrained resources, verify responsive status and cancellation, bounded worker usage and free-space protection on affected workflows.
- [ ] Verify zero abandoned temporary or partial files after normal exit, failure, cancellation, low space and crash recovery. Protect active and published data.
- [ ] Measure repeated validation costs against the shared budgets. Verify reuse for unchanged records and invalidation when dependencies change.

## Release

- [ ] Inspect overall structure, hand and scale. Investigate gross disagreement without requiring matching pixels or published resolution. Label reduced runs and unexecuted steps accurately.
- [ ] Pass [end-to-end tutorial acceptance](STAGE_7_DEVELOPMENT_PLAN.md#end-to-end-tutorial-acceptance) from clean projects without manual commands or edits between jobs. Deliver both recipes and step-level evidence, including saved decisions, restart and reopened results.
- [ ] Run the RELION tutorial (three selected series when feasible, one complete series sufficient for local functional acceptance) from raw movies through picking, averaging, classification, polishing, renewed refinement, post-processing and the ModelAngelo handoff.
- [ ] Run the WarpTools tutorial (five selected series, or a documented smaller set if required by local limits) from raw movies through alignment, EMD-15854 matching, particle export, RELION refinement and mask creation, M setup and all required refinement stages through the final map.

- [ ] Import a selected RELION 5 classification result and its required inputs, inspect particle metadata, select a class, run refinement and inspect the average and half-maps. Return the selected results to RELION and run the next native job without manual STAR edits or repeating completed corrections. Reopen the project and trace one particle from its source through refinement. Demonstrate the M round trip separately at 7D.
- [ ] Verify the shared release checks, clean replay, previous recipes, upgrade, recovery and separate checksum.
- [ ] Deliver the stage-specific guides and examples, coverage and limitations, evidence index and handoff.
