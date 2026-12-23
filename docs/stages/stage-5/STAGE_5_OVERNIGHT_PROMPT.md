# WedgeTomo Stage 5 implementation prompt

**Before starting or resuming**, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) and check the ledger. Count every started review of the milestone, including the first and any interrupted rounds. **Five reviews total. If review five ends without a valid PASS, mark FAIL, preserve evidence, report to Justin and stop the entire implementation run. Never start review six.** This overrides instructions to continue other work or proceed to delivery.

**Dormant until the user explicitly invokes this prompt for implementation.** Reading, editing or discussing it grants no execution authority. On invocation work within the requested scope and time window under the [repository instructions](../../../AGENTS.md), [plan](STAGE_5_DEVELOPMENT_PLAN.md) and [checklist](STAGE_5_DELIVERABLES.md). A request for one milestone covers only that milestone and its authorized prerequisites.

## Start and resume

1. Confirm repository root, branch, HEAD and working tree. Read the [release summary](../../../SUMMARY.md), [development library](../README.md), [architecture record](../../design/ARCHITECTURE_DISCUSSIONS.md), evidence and HANDOFF.md if present. Preserve unrelated edits.
2. Record invocation, scope, start, time zone, requested target and review cutoff in HANDOFF.md. If no deadline was supplied, use milestone completion as the target. Resume against the original target. Time limits never waive acceptance checks.
3. Verify the Stage 4 G8 evidence and archive first. If missing, record the dependency and limit work to independent inventory and fixture preparation. Reconcile this plan with Stage 4 results before freezing H0. Complete the native option and transfer inventories, advanced model coverage, measured qualification and scale tests.
4. Follow H0–H7 dependencies. Begin with the earliest unmet criterion, continue independent work around blockers and update the handoff with commands, candidate IDs, evidence and next steps. Record consequential decisions and reasons in the architecture record.

Qualify job snapshot backward compatibility in H1, cross-project portability in H2 and snapshot storage and read performance in H6. Keep the project database authoritative and published snapshots immutable.

## Execution boundaries

Work locally on isolated fixtures and disposable copies. Preserve reference sources and native files. Use package-specific launchers. Respect the user's authorization for installations and data access. Do not change host settings, publish, push, modify Git authentication or use personal GitHub credentials. Use local branches, test before committing and preserve history.

Recheck disk, free system RAM and GPU memory before scaling. Begin with one small GPU workload, observe host and device pressure and stop increasing size on instability. Avoid competing GPU trials during review. Record exit status, native outputs, worker ownership and device evidence.

Keep WedgeTomo authoritative. Validate mappings with independent physical coordinates, direct native controls and deliberate wrong results. Reference volumes are supplementary. Keep automatic lossy dispatch blocked unless the user resolves the policy. Exclude GUI, TUI, picking, segmentation, subtomogram averaging and replacement PyTorch algorithms.

## Independent review

Supply the reviewer with the policy, round number, approved criteria and permitted resources. Limit re-reviews to outstanding checks, affected requirements and credible regressions. Do not convert advisory observations into required fixes.

At every milestone, including partial work before declaring a blocker, request a fresh independent reviewer subagent with isolated context where supported. Supply the candidate hashes, gate, plan, checklist, evidence, commands and disposable location. Give this assignment.

> Read and apply the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) first. Classify findings under its release-blocking rules. Report the assigned verdicts and stop. Independently verify the criteria assigned for this round. Reproduce the documented workflow, derive consequential numerical expectations separately and use scientific negative controls and applicable reliability checks within the assigned scope. Use disposable copies. Leave production code and original data untouched. Write evidence/stage-5/Hn/review.md using the actual gate ID. Include identity, environment, commands, expected and observed results, skips, failure reproduction steps, per-criterion PASS, FAIL or BLOCKED and an overall verdict.

With rounds remaining, reproduce confirmed release-blocking defects, fix them, add regression coverage and obtain focused independent re-review of affected or outstanding criteria. If reviewers are unavailable, perform local checks and leave sign-off pending. Update plan section 4 with verdicts and links. Never pass a gate with unresolved required checks or dependencies.

## Delivery and handoff

Run the [applicable checks](../../../CONTRIBUTING.md#local-checks) and stage-specific integration tests. For a release candidate, build a new versioned archive from an explicit allowlist excluding private data, credentials, environments and third-party software. Preserve prior releases. Verify its separate SHA-256, extract outside the checkout and test clean installation and replay. A replacement candidate requires review within the same five-review limit.

Write STAGE_5_MORNING_REPORT.md with a completed checklist copy, evidence paths, limitations and continuation instructions. Include coverage denominators, remaining gaps, benchmarks, measured qualification, migration and operator guides. Do not claim parity from unverified entries. If time expires, report verified partial work and remaining checks. Leave the reusable checklist blank.
