# Stage 6 acceptance checklist

[Comprehensive backend integration](STAGE_6_DEVELOPMENT_PLAN.md) · [Roadmap and shared acceptance rules](../ROADMAP.md) · [Review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) · [Development library](../README.md)

Leave this template blank. Complete a copy in STAGE_6_MORNING_REPORT.md with per-criterion verdicts and evidence links. Apply the full plan for each row. Distinguish blocking defects, missing evidence and advisory observations.

## Each milestone

- [ ] Confirm prerequisites, candidate hashes, environment, build identities and disposable reproduction steps.
- [ ] Record independent expectations, thresholds, observed results, counterexamples, failures and skipped tests.
- [ ] Preserve historical projects, evidence and prior releases. Keep original native inputs unchanged.
- [ ] Obtain fresh independent review of each gate. Review material corrections within the remaining rounds. Update the review ledger.
- [ ] Check review counts before starting. Stop the entire run if the fifth review ends without PASS.
- [ ] Check workstation limits, clean disposable data and record remaining paths and sizes if cleanup fails.

## 6A · Shared backend architecture

- [ ] Reconcile every documented option, verify discovery, typed validation, previews, resource requirements and recipe replay.
- [ ] Attach per-criterion results for [6A](STAGE_6_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## Repeat separately at 6B, 6C, 6D and 6E

- [ ] Reconcile all scientifically relevant options against discovery, CLI help, effective settings and saved recipes.
- [ ] Compare each claimed operation with direct native controls. Exercise advanced and non-default settings according to the [parameter coverage rules](STAGE_6_DEVELOPMENT_PLAN.md#parameter-coverage). Verify CLI and configuration access, evidence for reduced coverage and any required approval from Justin for undocumented behavior.
- [ ] Distinguish coupled, delegated and standalone implementations. Verify physical GPU execution per claim.

## 6B · IMOD

- [ ] Verify direct IMOD controls, tracking QC, local transforms and the documented CPU/GPU investigation.
- [ ] Attach per-criterion results for [6B](STAGE_6_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 6C · AreTomo3

- [ ] Compare direct AreTomo3 runs and reload models, exclusions, QC and coupled outputs.
- [ ] Attach per-criterion results for [6C](STAGE_6_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 6D · Warp and independent coordination

- [ ] Verify Warp operations, both wrapper traces, independent calls, trajectories, optical QC and output interpretation.
- [ ] Attach per-criterion results for [6D](STAGE_6_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 6E · RELION

- [ ] Check RELION settings, view identity, physical geometry, diagnostics and engine attribution.
- [ ] Attach per-criterion results for [6E](STAGE_6_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## 6F · Integration and backend release

- [ ] Audit every catalog item and reproduce both independently coordinated examples from the release.
- [ ] Attach per-criterion results for [6F](STAGE_6_DEVELOPMENT_PLAN.md), including applicable counterexamples and independent sign-off.

## Installed package behavior

- [ ] Verify affected workflows share unchanged large files safely, preserve metadata and show incremental storage cost. Account for necessary copies and their lifetime.
- [ ] Under constrained resources, verify responsive status and cancellation, bounded worker usage and free-space protection on affected workflows.
- [ ] Verify zero abandoned temporary or partial files after normal exit, failure, cancellation, low space and crash recovery. Protect active and published data.
- [ ] Measure repeated validation costs against the shared budgets. Verify reuse for unchanged records and invalidation when dependencies change.

## Release

- [ ] Discover documented settings, save a reproducible recipe and run each backend directly. Demonstrate Warp preprocessing followed separately by direct AreTomo3 and IMOD alignment on controlled inputs. Stage 7 qualifies general transfer rules.
- [ ] Verify the shared release checks, clean replay, previous recipes, upgrade, recovery and separate checksum.
- [ ] Deliver the stage-specific guides and examples, coverage and limitations, evidence index and handoff.
