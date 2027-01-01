# Stage 9 acceptance checklist

[Quality control and production readiness](STAGE_9_DEVELOPMENT_PLAN.md) · [Roadmap and shared acceptance rules](../ROADMAP.md) · [Review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) · [Development library](../README.md)

Leave this template blank. Complete a copy in STAGE_9_MORNING_REPORT.md with per-criterion verdicts and evidence links. Apply the full plan for each row. Distinguish blocking defects, missing evidence and advisory observations.

## Each milestone

- [ ] Confirm prerequisites, candidate hashes, environment, build identities and disposable reproduction steps.
- [ ] Record independent expectations, thresholds, observed results, counterexamples, failures and skipped tests.
- [ ] Preserve historical projects, evidence and prior releases. Keep original native inputs unchanged.
- [ ] Obtain fresh independent review of each gate. Review material corrections within the remaining rounds. Update the review ledger.
- [ ] Check review counts before starting. Stop the entire run if the fifth review ends without PASS.
- [ ] Check workstation limits, clean disposable data and record remaining paths and sizes if cleanup fails.

## 9A · QC and comparison reports

- [ ] Check metric definitions, physical units, plots, missing values, outliers and export reproducibility.
- [ ] Attach per-criterion results for [9A](STAGE_9_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 9B · Measured scientific qualification

- [ ] Verify synthetic controls, TS_1, fiducial-rich, fiducial-less and real EER evidence with stated limitations.
- [ ] Run independent synthetic controls and TS_1 regression. Confirm plausible wrong transformations fail.
- [ ] Verify fiducial-rich, fiducial-less and alternative acquisition cases including real EER.
- [ ] Report residuals, reprojections, structural and CTF diagnostics with limitations. Separate reference comparisons from ground truth.
- [ ] Attach per-criterion results for [9B](STAGE_9_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 9C · Researcher selection and service contracts

- [ ] Verify CLI, JSON and Python agreement, recorded choices, dependency explanations and independent operator use.
- [ ] Reproduce the CLI workflow independently and verify Python agreement and stable machine-readable results.
- [ ] Attach per-criterion results for [9C](STAGE_9_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 9D · Storage and bounded performance

- [ ] Report metadata growth, latency, peak resources, snapshot reads and lossless compression on bounded fixtures.
- [ ] Measure job snapshot duplication, read latency and combined storage across branches and retries. Confirm lossless array compression.
- [ ] Use generated metadata for 5, 30 and 100 series. Treat 500 as optional. Never process hundreds of real series.
- [ ] Measure storage by category, branch growth, query latency, memory, backup and restore.
- [ ] Attach per-criterion results for [9D](STAGE_9_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 9E · Failure recovery and portability

- [ ] Prove no orphan reservations, overwritten products, duplicate dispatch or changed preferences. Restore elsewhere with missing assets.
- [ ] Test pressure, interruption, scheduling contention, selective retry, relocation and missing external assets.
- [ ] Attach per-criterion results for [9E](STAGE_9_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 9F · Production readiness release

- [ ] Replay prior recipes, verify both inventories and release the reviewed local package with limitations.
- [ ] Reconcile every native capability and transfer with the frozen inventory, evidence, exceptions and outstanding gaps.
- [ ] Pass applicable regression and integration checks including Stage 4 recipes. Independently verify checksum, clean installation, migration and recovery.
- [ ] Deliver the format specification, parameter and compatibility documentation, CLI examples, benchmark and measured reports, limitations and final review.
- [ ] Attach per-criterion results for [9F](STAGE_9_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## Installed package behavior

- [ ] Verify affected workflows share unchanged large files safely, preserve metadata and show incremental storage cost. Account for necessary copies and their lifetime.
- [ ] Under constrained resources, verify responsive status and cancellation, bounded worker usage and free-space protection on affected workflows.
- [ ] Verify zero abandoned temporary or partial files after normal exit, failure, cancellation, low space and crash recovery. Protect active and published data.
- [ ] Measure repeated validation costs against the shared budgets. Verify reuse for unchanged records and invalidation when dependencies change.

## Release

- [ ] Compare two candidate processing branches, inspect outliers, choose results per series, submit a mixed batch, recover a failed member and move the project while retaining the evidence behind each choice.
- [ ] Verify the shared release checks, clean replay, previous recipes, upgrade, recovery and separate checksum.
- [ ] Deliver the stage-specific guides and examples, coverage and limitations, evidence index and handoff.
