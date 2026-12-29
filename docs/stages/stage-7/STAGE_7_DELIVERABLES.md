# Stage 7 acceptance checklist

[Interoperability and compatibility](STAGE_7_DEVELOPMENT_PLAN.md) · [Roadmap and shared acceptance rules](../ROADMAP.md) · [Review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) · [Development library](../README.md)

Leave this template blank. Complete a copy in STAGE_7_MORNING_REPORT.md with per-criterion verdicts and evidence links. Apply the full plan for each row. Distinguish blocking defects, missing evidence and advisory observations.

## Each milestone

- [ ] Confirm prerequisites, candidate hashes, environment, build identities and disposable reproduction steps.
- [ ] Record independent expectations, thresholds, observed results, counterexamples, failures and skipped tests.
- [ ] Preserve historical projects, evidence and prior releases. Keep original native inputs unchanged.
- [ ] Obtain fresh independent review of each gate. Review material corrections within the remaining rounds. Update the review ledger.
- [ ] Check review counts before starting. Stop the entire run if the fifth review ends without PASS.
- [ ] Check workstation limits, clean disposable data and record remaining paths and sizes if cleanup fails.

## 7A · Compatibility rules and discovery

- [ ] Verify rule boundaries, directionality, mixed findings, build changes and unknown combinations.
- [ ] Test both directions where applicable, including build drift, lossless, partial, unsupported and unknown cases.
- [ ] Attach per-criterion results for [7A](STAGE_7_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 7B · Faithful transfers

- [ ] Prove lossless routes by native consumption and reject plausible wrong transformations.
- [ ] Attach per-criterion results for [7B](STAGE_7_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 7C · Loss measurement and consent

- [ ] Measure lost information and verify refusal, single-use consent, cancellation, retries, changed inputs and immutable originals.
- [ ] Quantify local-model loss and verify field-level disclosures, downstream consequences and immutable originals.
- [ ] Test refusal, stale decisions, retries and concurrent replay. Require fresh authorization for every loss.
- [ ] Attach per-criterion results for [7C](STAGE_7_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 7D · Mixed workflows

- [ ] Demonstrate both direct routes, mixed selection, downstream reuse, refusal and an audited derivative.
- [ ] Attach per-criterion results for [7D](STAGE_7_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 7E · Compatibility release

- [ ] Audit coverage, test documentation agreement and replay the required workflows independently.
- [ ] Attach per-criterion results for [7E](STAGE_7_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## Installed package behavior

- [ ] Verify affected workflows share unchanged large files safely, preserve metadata and show incremental storage cost. Account for necessary copies and their lifetime.
- [ ] Under constrained resources, verify responsive status and cancellation, bounded worker usage and free-space protection on affected workflows.
- [ ] Verify zero abandoned temporary or partial files after normal exit, failure, cancellation, low space and crash recovery. Protect active and published data.
- [ ] Measure repeated validation costs against the shared budgets. Verify reuse for unchanged records and invalidation when dependencies change.

## Release

- [ ] Preview a workflow for a particular series, see exactly what can be reused, and run a supported combination without repeating corrections. Explain a refusal and authorize a specific reduced derivative while retaining the faithful branch.
- [ ] Verify the shared release checks, clean replay, previous recipes, upgrade, recovery and separate checksum.
- [ ] Deliver the stage-specific guides and examples, coverage and limitations, evidence index and handoff.
