# Stage 5 acceptance checklist

[Scientific metadata and data ingestion](STAGE_5_DEVELOPMENT_PLAN.md) · [Roadmap and shared acceptance rules](../ROADMAP.md) · [Review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) · [Development library](../README.md)

Leave this template blank. Complete a copy in STAGE_5_MORNING_REPORT.md with per-criterion verdicts and evidence links. Apply the full plan for each row. Distinguish blocking defects, missing evidence and advisory observations.

## Each milestone

- [ ] Confirm prerequisites, candidate hashes, environment, build identities and disposable reproduction steps.
- [ ] Record independent expectations, thresholds, observed results, counterexamples, failures and skipped tests.
- [ ] Preserve historical projects, evidence and prior releases. Keep original native inputs unchanged.
- [ ] Obtain fresh independent review of each gate. Review material corrections within the remaining rounds. Update the review ledger.
- [ ] Check review counts before starting. Stop the entire run if the fifth review ends without PASS.
- [ ] Check workstation limits, clean disposable data and record remaining paths and sizes if cleanup fails.

## H0 · Freeze the baseline and entry contracts

- [ ] Verify G8, freeze the data profiles, thresholds and small test set, and record build drift.
- [ ] Verify G8 and replay the released Stage 4 examples. Record any drift.
- [ ] Freeze versions, native capabilities, scientific options, directional transfers, dependencies and exclusions.
- [ ] Set numerical and performance budgets from documented baselines. Inventory measured data and rights.
- [ ] Attach per-criterion results for [H0](STAGE_5_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## H1 · Scientific models and migration

- [ ] Check Stage 4 byte preservation, advanced model evaluation, field discovery, migration, rollback and deliberate coordinate errors.
- [ ] Verify backward-compatible job snapshot reads, validation, JSON export and import with frozen Stage 4 fixtures. Preserve bytes and model semantics.
- [ ] Represent all required trajectories, tracks, grids, optics, dose and geometry models in the canonical format.
- [ ] Check independent evaluation at interior, edge and invalid coordinates. Detect wrong units, order and direction.
- [ ] Migrate mixed projects with rollback, unchanged mappings, selective reads and corruption handling.
- [ ] Attach per-criterion results for [H1](STAGE_5_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## H2 · Detector files and corrected views

- [ ] Exercise TIFF, MRC and real EER profiles with dose, gain, order, sampling and malformed-input controls.
- [ ] Exercise each claimed MRC, TIFF and EER profile, including negative inputs, grouping and dose controls.
- [ ] Attach per-criterion results for [H2](STAGE_5_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## H3 · Native and intermediate entry points

- [ ] Test all eight entry points, reader reloads, correction tracking, stale sidecars and blocked invalid next steps.
- [ ] Verify IMOD, AreTomo3, Warp and RELION sidecars against exact assets and native reader reloads.
- [ ] Reuse aligned stacks and imported volumes without refitting or repeating applied corrections. Preserve missing-history boundaries.
- [ ] Attach per-criterion results for [H3](STAGE_5_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## H4 · Portable results and recovery

- [ ] Resolve collisions and relink by digest, reject wrong assets, restore backup and demonstrate independent inspection.
- [ ] Transfer advanced job snapshot records between projects with ID collisions and missing assets. Verify relinking by digest.
- [ ] Attach per-criterion results for [H4](STAGE_5_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## H5 · Ingestion release

- [ ] Reproduce the mixed import and relocation example on a clean installation.
- [ ] Attach per-criterion results for [H5](STAGE_5_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## Installed package behavior

- [ ] Verify affected workflows share unchanged large files safely, preserve metadata and show incremental storage cost. Account for necessary copies and their lifetime.
- [ ] Under constrained resources, verify responsive status and cancellation, bounded worker usage and free-space protection on affected workflows.
- [ ] Verify zero abandoned temporary or partial files after normal exit, failure, cancellation, low space and crash recovery. Protect active and published data.
- [ ] Measure repeated validation costs against the shared budgets. Verify reuse for unchanged records and invalidation when dependencies change.

## Release

- [ ] Open a mixed Stage 4 project, import a native result without repeating its computation, inspect scientific fields offline and recover the same physical mappings after transfer. Researchers choose files and supply evidence. The importer determines the verified processing state.
- [ ] Verify the shared release checks, clean replay, previous recipes, upgrade, recovery and separate checksum.
- [ ] Deliver the stage-specific guides and examples, coverage and limitations, evidence index and handoff.
