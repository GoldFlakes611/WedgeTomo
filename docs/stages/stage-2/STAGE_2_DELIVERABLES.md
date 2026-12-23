# WedgeTomo Stage 2 deliverables

**Before scoring this checklist**, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md). Record the review round out of five. Separate release-blocking defects, missing required evidence and advisory observations. Stop the run if the fifth review ends without PASS.

**Phase A is CPU-only.** This limit applies to all agents and reviewers. Do not develop, install, build, run or test GPU or CUDA components. Disable GPU acceleration in mixed backends. Mark GPU paths Unverified and deferred to a separately authorized Phase B. They do not block Phase A.

Use this reusable checklist with the [Stage 2 plan](STAGE_2_DEVELOPMENT_PLAN.md) and [overnight prompt](STAGE_2_OVERNIGHT_PROMPT.md). The first run covers **Phase A on macOS, A0–A7**. The target is a scientist running measured data through ordinary project jobs, inspecting the results and moving the project to Ubuntu. Sections 3–9 give the product requirements. Example flags and candidate backend combinations remain provisional.

Record actual status and evidence links once under §12 of the plan after authorization. Include a completed snapshot in the morning report. Keep this file unchecked.

## Acceptance across A0–A7

- [ ] For each milestone, save candidate hashes, environment, commands, fixture identities, expected and observed results, logs, failures and reproduction instructions under `evidence/stage-2/Ax/`. Identify every skip. Require all prerequisites, applicable checks and a fresh independent review for PASS. Count reviews of partial work toward the same five rounds.
- [ ] Apply §§10–11 to each claimed pathway. Before measurement, specify units, frames, conventions, independent expectations, uncertainty and justified bounds. Report worst errors and affected objects. Validate with asymmetric controls and compare native and Wedge runs. Keep unsupported claims unverified.
- [ ] Check exact ordered IDs, exclusions, role mappings, lineage and retained digests. Require zero unexplained changes. Exercise failure and cleanup on copies. On reopen, require a complete old or new revision, no duplicate launch and no changed consumer.
- [ ] Keep the accepted [0.1.0 release](../../../SUMMARY.md#stage-1), P1 tests, historical evidence and TS_1 originals (local `evidence/real-data/10491/inputs.sha256`) intact. Verify the baseline checksum and rerun the synthetic two-engine workflow.

## A0 · Research and compatibility assessment (§§8–11)

- [ ] Review all eight reports and the readiness assessment in §10.1. Inventory host resources, installed versions, executable paths, dependencies, data and source revisions. Archive permitted official documentation under `reverse_engineer/documentation/` with URL, version, retrieval date and identity. Record gaps.
- [ ] Deliver capability and producer-to-consumer matrices under `reverse_engineer/compatibility/` covering every §9 candidate. Identify independent, coupled and delegated operations. Record versions, hardware, parameters, defaults, inputs, intermediate files, conventions, corrections, outputs, limitations and evidence for each investigated path.
- [ ] Classify paths as Verified, Conditional, Lossy, Incompatible or Unverified with reasons and restrictions. Document the proposed measured workflow, validation protocol and executable probes. Require separate scientific justification and user authorization for any lossy conversion.
- [ ] Reviewer traces matrix entries to documentation and source, repeats local probes and challenges a version mismatch and an unsupported conversion.

## A1 · Independent metadata model (§6)

- [ ] Ship a typed, runtime-validated measured-data profile, field dictionary and persisted example. Separate measurements, derived values, overrides, assumptions and unknowns. Preserve native evidence. Support experimental data without ideal landmarks or synthetic shifts.
- [ ] Map §6.1 entities to current records or documented future extensions. Represent acquisition, image identities and order, sampling, dose, motion, CTF, selection, geometry, alignment evidence, volumes and provenance. Distinguish estimated transforms from corrections already applied to pixels.
- [ ] Specify origins, axes, units, rotations, binning, cropping, original and effective tilts, global and local model limits. Separate defocus, coordinate and physical handedness, including method, evidence and correction. Reject ambiguous or repeated corrections.
- [ ] Reviewer independently checks coordinate round trips, reorders and repeated angles, wrong scale, sign, axes, missing values and conflicting histories. Reopen measured and P1 examples without changing their meaning.

## A2 · Scientific revisions and relationships (§§4–6)

- [ ] Deliver versioned collections and named, independently pinned input roles. Reopen a multi-series project with alternate selections, a reprocessed series, reconstruction branches and a volume, reference and mask linked independently.
- [ ] Demonstrate automatic inheritance and trace validated overrides to their sources. Preserve immutable attempts, input revisions, outputs and prior consumers across reruns, manual changes imported as new revisions, retries and cleanup.
- [ ] Document and test schema and historical interpretation rules. Preserve original serialized evidence and distinguish readable history from eligibility for new jobs. Verify consistent backup, migration and relocation without the original registry.
- [ ] Reviewer interrupts migration and publication, races writers, swaps input roles, removes an external dependency and checks exact lineage and unchanged sibling branches.

## A3 · Scientist-facing CLI (§§3–5)

- [ ] Ship direct `wedge job <operation>` commands for implemented operations over reusable services. Keep JSON configuration and reuse. Resolve folder and numeric references to the same immutable revision. Support automatic and explicit output directories with project-wide sequential job IDs.
- [ ] Provide general and backend help, units, methods, defaults, constraints, inherited and calculated values, explicit overrides and separate resource settings. Provide human and machine output, compatibility checks and dry runs showing inputs, destination, counts, exclusions, sampling, corrections and restrictions.
- [ ] Demonstrate list, status, info, logs, cancel, retry, clone, clear and removal from active view. Show browsable operation folders with job records, native commands, logs, metadata, outputs and reports. Keep the project database authoritative.
- [ ] Reviewer compares folder, number and JSON runs, tests ambiguous references, collisions and invalid options, verifies previews launch nothing and publish nothing, and checks edited files cannot silently change history.

## A4 · Import framework (§7)

- [ ] Document supported versions and field requirements by category. Deliver working examples for raw acquisition with associated metadata, a measured tilt series, a previously processed external result, a reference and a mask. Mark remaining §7.1 categories explicitly.
- [ ] Inspect before publishing. Detect source and version, follow dependencies, match identities, recover history and report missing or conflicting information. Accept explicit values for resolvable gaps. Reject ambiguous mappings atomically. Publish an immutable revision with operation-specific eligibility and reasons.
- [ ] Check reference and mask dimensions, sampling, origin, axes, value interpretation and linkage. Report mismatches. Require explicit, reproducible, scientifically justified conversions. Preserve original files.
- [ ] Reviewer exercises missing sidecars, duplicate names, contradictory metadata, mismatched masks and a partial import usable for one operation but ineligible for another. Check that failed imports leave prior records intact.

## A5 · Backend adapter framework (§§8–11)

- [ ] Deliver reusable adapter interfaces for discovery, version checks, capabilities, parameter definitions, native import and export, preparation, execution, interpretation, validation and diagnostics through the Wedge model.
- [ ] Connect compatibility decisions to CLI inspection and launch checks. Demonstrate version, method, metadata and correction restrictions. Preserve native evidence, effective arguments and conversion history. Document experimentally tested IMOD and RELION CPU paths and the limits of every claim.
- [ ] Reviewer compares native and mediated runs, checks independent transformations and tests unsupported local geometry, double correction, stale outputs, incomplete success, cancellation and interrupted publication.

## A6 · Measured CPU demonstration (§12.1)

- [ ] Deliver a replayable CLI transcript and project evidence for create → measured import → IMOD alignment → separate IMOD and RELION reconstructions → job listing. Prefer TS_1 (local `evidence/real-data/10491/README.md`). Document source preparation and verify every view, exclusion, image digest and correction. The earlier direct scripts alone cannot pass.
- [ ] Reopen the same immutable alignment for both engines without refitting. Validate alignment evidence, volume dimensions, sampling, orientation, finite values and physical correspondence against the predeclared protocol. Report filtering differences and limits of inference. Fitted residuals alone cannot establish absolute accuracy.
- [ ] Separately import an external result and run an eligible downstream job without repeating upstream work. Demonstrate refusal of an incompatible connection. Save native comparisons, branch lineage and resource measurements.
- [ ] Reviewer independently reproduces the workflow and numerical checks. Challenge swapped views, wrong origin, sign, sampling and duplicate transforms. Confirm earlier outputs survive rejection and P1 still passes.

## A7 · Portable development handoff (§§12–13)

- [ ] Ship a versioned allowlisted archive and sibling SHA-256 under `dist/`. Include source, build metadata, dependency versions, tests, small reproducible fixtures, permitted example backup, evidence, CLI guide, limitations and a Stage 2 Ubuntu quickstart. Exclude private data, secrets, environments and third-party trees or binaries.
- [ ] Verify checksum, extract outside the checkout, install cleanly and run dependency, typing, lint, format, regression and native integration checks. Rehearse the documented CPU workflow and populated project transfer. Restore without registry or backends, check missing assets, then verify continuation with supported tools.
- [ ] Reviewer audits the final archive, follows only shipped instructions and compares IDs, attempts, parameters, revisions, lineage and digests after relocation. Run the Ubuntu CPU checks in an isolated emulated Ubuntu guest if needed. This qualifies for A7. Report guest version, architecture and emulator separately from macOS results. Untested Ubuntu installation stays open.
- [ ] Deliver `STAGE_2_MORNING_REPORT.md` with runnable commands, completed checklist, eight verdicts and evidence links, numerical results versus bounds, failures, exact transfer steps and the first unmet requirement. Identify workstation checks still pending.

## Later Stage 2 deliverables · separate runs

These are roadmap outcomes for §§13–15. Define detailed tests on the intended host before claiming support.

- [ ] **B · NVIDIA workstation** — Deliver a WSL Ubuntu installation and storage report, GPU and CUDA diagnostics, resource selection and monitoring, and per-package execution evidence for WarpTools, AreTomo3, motion, CTF, reconstruction, template matching and cross-backend exchange. Report native Linux requirements before changing deployment.
- [ ] **C · Preprocessing** — Demonstrate multiple measured series from raw movies through motion, CTF estimation and refinement, image and series exclusions, alignment, handedness, reconstruction, template matching and picking across independently chosen backends. Verify external result import and refinement export.
- [ ] **D · Averaging and refinement** — Demonstrate particle exchange and extraction, references and masks, preserved half-sets, averaging, classification, iterative pose, CTF and tilt geometry refinement, and import of external refinement results with complete lineage.
