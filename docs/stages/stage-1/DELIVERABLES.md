# WedgeTomo overnight deliverables

**Before scoring this checklist**, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md). Record the review round out of five. Separate release-blocking defects, missing required evidence and advisory observations. Stop the run if the fifth review ends without PASS.

Use this checklist with [the development plan](DEVELOPMENT_PLAN.md#standalone-milestones). All plan criteria apply, including the [evidence rules](DEVELOPMENT_PLAN.md#evidence-and-stopping-rules). Keep this as a reusable checklist. Record actual status and evidence once, under each milestone in the plan. Include a completed copy or generated summary in the morning report.

**Acceptance rule** — Each milestone needs independent feature verification, scientific negative controls and applicable reliability checks on the delivered version. Missing required evidence prevents PASS. Retain regressions for confirmed defects. Test failure and cleanup on disposable projects only.

## M0 · Feasibility

- [ ] Inventory executable paths, versions, dependencies and fixtures. Reconcile R1 and R4 with installed tools and relevant source revisions.
- [ ] Deliver deterministic asymmetric phantom, generator, seed, hashes, ground truth independent of production code, reordered views and exclusions. Set justified physical error limits before measuring.
- [ ] Exercise actual IMOD and second reader, preferably RELION. Document common supported geometry, corrections, metadata, versions and replay commands. Verify ordered IDs exactly and positions within bounds.
- [ ] Independent reviewer checks expected positions separately and challenges swapped associations, missing views, wrong scale and orientation. Reader acceptance alone qualifies only M0.

## M1 · Installation and portable projects

- [ ] Install typed Python package and CLI in a clean environment. Provide help, dependency diagnostics, create, list, open, register, detach and consistent backup or transfer.
- [ ] Project owns all records and stable IDs. Resolve relative assets after relocation and report external references. Handle copied identities, duplicate registrations and overlapping job numbers without merges.
- [ ] Enforce schema versions, integrity, coordinated writes and recoverable migrations. Distinguish a consistent backup from a live database copy.
- [ ] Independent reviewer restores two projects without the registry, detaches one, interrupts writes and migration, races writers and checks unsupported storage diagnostics.

## M2 · Prepared inputs and geometry

- [ ] Document and ship one supported example bundle. Specify required, optional, unknown and missing fields. Preserve original evidence, calibration, applicable CTF, acquisition and pixel history.
- [ ] Persist series, exposures, representations, units, frames, selection, ordered mappings, artifacts and immutable revisions. Inspect them through the CLI after reopening.
- [ ] Independent reviewer checks hand-calculated geometry, repeated angles, valid reorderings and exact membership. Reject ambiguous mappings, missing or nonfinite values, bad units and contradictory histories atomically.

## M3 · Local jobs and recovery

- [ ] Provide templates, parameter inspection and validation, creation, connections, execution, status, logs, cancellation, retry, cloning, clearing and removal from active view. Validate resources separately.
- [ ] Preserve monotonic job IDs and distinct attempts. Freeze input revisions, requested, inherited and effective parameters, native arguments, versions, working directory and logs.
- [ ] Stage fresh outputs, validate before publication and reconcile interrupted attempts. Keep existing consumers pinned. Preview cleanup impact, protect originals and distinguish removed, unavailable, archived and damaged artifacts.
- [ ] Independent reviewer exercises success, failure, cancellation, stale files, incomplete zero-exit results, crash during publication, retry, rerun and cleanup. Verify no partial revisions, duplicate launches or reused IDs.

## M4 · IMOD alignment and reconstruction

- [ ] Run real IMOD alignment on the reference case, preferring global fiducials. Save native evidence, effective options, selection and corrections. Independently validate before publishing.
- [ ] Reopen the immutable alignment in another process and run a separate IMOD reconstruction. Verify dimensions, sampling, orientation, landmark errors, identities and lineage.
- [ ] Independent reviewer checks geometry from saved evidence, then challenges incompatible geometry, stale files, missing associations and doubled corrections. Previous results must survive rejection.

## M5 · Two reconstruction engines

- [ ] Generate second-engine inputs from exactly the same alignment revision and selected views. Record conversions and pixel history. Run a distinct real engine without manual edits or realignment.
- [ ] Compare each volume to ground truth and to the other volume in the declared physical frame. Report per-axis and spatial errors, worst landmark and limits. Separate intensity and filtering differences. No post hoc fitting.
- [ ] Independent reviewer reproduces measurements and lineage, challenges sign, scale, order, duplicate transforms, incompatible requests, plausible wrong artifacts and stale results. Simulations cannot pass.

## M6 · Release and Ubuntu handoff

- [ ] From a clean installation follow only the user guide to repeat M2–M5. Run typing, runtime validation and regression checks. Repeat with permitted representative data if available. Label synthetic-only evidence.
- [ ] Transfer a populated project to a second clean environment. Recover without original registry or backend installations. Compare IDs, revisions, parameters, attempts, lineage and retained digests. Exercise missing external files and cleanup on copies.
- [ ] Document supported versions, input contract, commands, configuration, conventions, limitations, troubleshooting, backup, restoration and retention.
- [ ] Package portable source, build metadata, dependency instructions, tests, small reproducible example, verification evidence and a consistent example project backup when available. Include an Ubuntu quickstart with CPU smoke test, expected results, backend diagnostics and full integration commands.
- [ ] Independent reviewer unpacks the actual archive in a fresh location, checks its contents and follows the documented workflow. Record host OS and distinguish Ubuntu checks still pending. Verify archive SHA-256.
- [ ] Deliver morning report with verdicts, evidence links, failing commands, prerequisites, transfer instructions and next work for GPU and GUI development. Identify the existing adapter and application entry points.
