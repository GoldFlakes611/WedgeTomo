# WedgeTomo Stage 5 implementation prompt

**Before starting or resuming**, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) and check the ledger. Count every started review of the milestone, including the first and any interrupted rounds. **Five reviews total. If review five ends without a valid PASS, mark FAIL, preserve evidence, report to Justin and stop the entire implementation run. Never start review six.** This overrides instructions to continue other work or proceed to delivery.

**Dormant until the user explicitly invokes this prompt for implementation.** Reading, editing or discussing it grants no execution authority. On invocation work within the requested scope and time window under the [repository instructions](../../../AGENTS.md), [plan](STAGE_5_DEVELOPMENT_PLAN.md) and [checklist](STAGE_5_DELIVERABLES.md). A request for one milestone covers only that milestone and its authorized prerequisites.

## Scope for a fresh session

The December 29 split supersedes the original H0–H7 proposal. Stage 5 covers H0–H5 only. Start with the [design priorities](../ROADMAP.md#balancing-scientific-fidelity-and-everyday-use). Apply resource limits, shared file references, cleanup and proportionate validation to the installed package from the first milestone. Keep the broad Stage 4 optimization backlog separate. End at the ingestion release. Backend expansion, cross-package conversion consent and integrated QC belong to later stages.

## Start and resume

1. Confirm repository root, branch, HEAD and working tree. Read the [release summary](../../../SUMMARY.md), [development library](../README.md), [architecture record](../../design/ARCHITECTURE_DISCUSSIONS.md), evidence and HANDOFF.md if present. Preserve unrelated edits.
2. Record invocation, scope, start, time zone, requested target and review cutoff in HANDOFF.md. If no deadline was supplied, use milestone completion as the target. Resume against the original target. Time limits never waive acceptance checks.
3. Read the [shared roadmap](../ROADMAP.md) and apply its acceptance, workstation, consent and delivery rules. Verify G8 and its approved archive before reuse. If missing, record the dependency and limit work to independent inventory and fixture preparation. Check build drift and prior evidence.
4. Follow H0–H5 in the plan. Begin with the earliest unmet criterion, continue independent work around blockers and update the handoff with commands, candidate IDs, evidence and next steps. Record consequential decisions and reasons in the architecture record.

## Scientific metadata and data ingestion

Open a mixed Stage 4 project, import a native result without repeating its computation, inspect scientific fields offline and recover the same physical mappings after transfer. Researchers choose files and supply evidence. The importer determines the verified processing state.

- **H0** Verify G8, freeze the data profiles, thresholds and small test set, and record build drift.
- **H1** Check Stage 4 byte preservation, advanced model evaluation, field discovery, migration, rollback and deliberate coordinate errors.
- **H2** Exercise TIFF, MRC and real EER profiles with dose, gain, order, sampling and malformed-input controls.
- **H3** Test all eight entry points, reader reloads, correction tracking, stale sidecars and blocked invalid next steps.
- **H4** Resolve collisions and relink by digest, reject wrong assets, restore backup and demonstrate independent inspection.
- **H5** Reproduce the mixed import and relocation example on a clean installation.

Stop after H5 or the narrower authorized milestone. Later stages require separate invocation.

## Execution boundaries

Work locally on isolated fixtures and disposable copies. Preserve reference sources and native files. Use package-specific launchers. Respect the user's authorization for installations and data access. Do not change host settings, publish, push, modify Git authentication or use personal GitHub credentials. Use local branches, test before committing and preserve history.

Use only one or a few real series. Never process hundreds. Clean temporary data promptly. Recheck disk, free system RAM and GPU memory before scaling. Begin with one small GPU workload, observe host and device pressure and stop increasing size on instability. Avoid competing GPU trials during review. Record exit status, native outputs, worker ownership and device evidence.

Keep WedgeTomo authoritative. Validate mappings with independent physical coordinates, direct native controls and deliberate wrong results. Reference volumes are supplementary. Refuse lossy execution. Stage 7 implements individual consent. Exclude GUI, TUI, picking, segmentation, subtomogram averaging and replacement PyTorch algorithms.

## Independent review

Supply the reviewer with the policy, round number, approved criteria and permitted resources. Limit re-reviews to outstanding checks, affected requirements and credible regressions. Do not convert advisory observations into required fixes. Apply [proportionate validation](../SCIENTIFIC_REVIEW_BOUNDARIES.md#proportionate-validation) to both implementation and review. Keep exhaustive diagnostics in tests and justify new runtime checks against realistic use.

At every milestone, including partial work before declaring a blocker, request a fresh independent reviewer subagent with isolated context where supported. Supply the candidate hashes, gate, plan, checklist, evidence, commands and disposable location. Give this assignment.

> Read and apply the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) first. Classify findings under its release-blocking rules. Report the assigned verdicts and stop. Independently verify the criteria assigned for this round. Reproduce the documented workflow, derive consequential numerical expectations separately and use scientific negative controls and applicable reliability checks within the assigned scope. Use disposable copies. Leave production code and original data untouched. Write evidence/stage-5/{gate}/round-{number}/review.md using the actual gate ID and round number. Include identity, environment, commands, expected and observed results, skips, failure reproduction steps, per-criterion PASS, FAIL or BLOCKED and an overall verdict.

With rounds remaining, reproduce confirmed release-blocking defects, fix them, add regression coverage and obtain focused independent re-review of affected or outstanding criteria. If reviewers are unavailable, perform local checks and leave sign-off pending. Update the plan review ledger with verdicts and links. Never pass a gate with unresolved required checks or dependencies.

## Delivery and handoff

Run the [applicable checks](../../../CONTRIBUTING.md#local-checks) and stage-specific integration tests. For a release candidate, build a new versioned archive from an explicit allowlist excluding private data, credentials, environments and third-party software. Preserve prior releases. Verify its separate SHA-256, extract outside the checkout and test clean installation and replay. A replacement candidate requires review within the same five-review limit.

Write STAGE_5_MORNING_REPORT.md with a completed checklist copy, evidence paths, limitations and continuation instructions. Include coverage denominators, remaining gaps, benchmarks, measured qualification, migration and operator guides. Do not claim parity from unverified entries. If time expires, report verified partial work and remaining checks. Leave the reusable checklist blank.
