# WedgeTomo Stage 6 implementation prompt

**Before starting or resuming**, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) and check the ledger. Count every started review of the milestone, including the first and any interrupted rounds. **Five reviews total. If review five ends without a valid PASS, mark FAIL, preserve evidence, report to Justin and stop the entire implementation run. Never start review six.** This overrides instructions to continue other work or proceed to delivery.

**Dormant until the user explicitly invokes this prompt for implementation.** Reading, editing or discussing it grants no execution authority. On invocation work within the requested scope and time window under the [repository instructions](../../../AGENTS.md), [plan](STAGE_6_DEVELOPMENT_PLAN.md) and [checklist](STAGE_6_DELIVERABLES.md). A request for one milestone covers only that milestone and its authorized prerequisites.

## Start and resume

1. Confirm repository root, branch, HEAD and working tree. Read the [release summary](../../../SUMMARY.md), [development library](../README.md), [architecture record](../../design/ARCHITECTURE_DISCUSSIONS.md), evidence and HANDOFF.md if present. Preserve unrelated edits.
2. Follow [handoff ownership](../../../AGENTS.md#handoff-ownership). Only the lead updates HANDOFF.md, the assignment list, review ledger and morning report. Record invocation, scope, start, time zone, requested target and review cutoff in HANDOFF.md. If no deadline was supplied, use milestone completion as the target. Resume against the original target. Time limits never waive acceptance checks.
3. Read the [shared roadmap](../ROADMAP.md) and apply its acceptance, workstation, consent and delivery rules. Verify H5 and its approved archive before reuse. If missing, record the dependency and limit work to independent inventory and fixture preparation. Check build drift and prior evidence.
4. Apply the [parallel development rules](../../../AGENTS.md#parallel-development). The lead assigns distinct backend investigations and features. Agents may prepare research, inventories and tests for upcoming gates in parallel without starting dependent implementation or influencing independent reviewers. Apply the [parameter coverage rules](STAGE_6_DEVELOPMENT_PLAN.md#parameter-coverage) in developer and reviewer assignments.
5. Follow 6A–6F in the plan. Begin with the earliest unmet criterion, continue independent work around blockers and update the handoff with commands, candidate IDs, evidence and next steps. Record consequential decisions and reasons in the architecture record.

## Comprehensive backend integration

Discover documented settings, save a reproducible recipe and run each backend directly. Demonstrate Warp preprocessing followed separately by direct AreTomo3 and IMOD alignment on controlled inputs. Stage 7 qualifies general transfer rules.

- **6A** Reconcile every documented option, verify discovery, typed validation, previews, resource requirements and recipe replay.
- **6B** Verify direct IMOD controls, tracking QC, local transforms and the documented CPU/GPU investigation.
- **6C** Compare direct AreTomo3 runs and reload models, exclusions, QC and coupled outputs.
- **6D** Verify Warp operations, both wrapper traces, independent calls, trajectories, optical QC and output interpretation.
- **6E** Check RELION settings, view identity, physical geometry, diagnostics and engine attribution.
- **6F** Audit every catalog item and reproduce both independently coordinated examples from the release.

Stop after 6F or the narrower authorized milestone. Later stages require separate invocation.

## Execution boundaries

Work locally on isolated fixtures and disposable copies. Preserve reference sources and native files. Use package-specific launchers. Respect the user's authorization for installations and data access. Do not change host settings, publish, push, modify Git authentication or use personal GitHub credentials. Use local branches, test before committing and preserve history.

Use only one or a few real series. Never process hundreds. Clean temporary data promptly. Recheck disk, free system RAM and GPU memory before scaling. Begin with one small GPU workload, observe host and device pressure and stop increasing size on instability. Avoid competing GPU trials during review. Record exit status, native outputs, worker ownership and device evidence.

Keep WedgeTomo authoritative. Validate mappings with independent physical coordinates, direct native controls and deliberate wrong results. Reference volumes are supplementary. Refuse lossy execution. Stage 7 implements individual consent. Exclude GUI, TUI, picking, segmentation, subtomogram averaging and replacement PyTorch algorithms.

## Independent review

Supply the reviewer with the policy, round number, approved criteria and permitted resources. Limit re-reviews to outstanding checks, affected requirements and credible regressions. Do not convert advisory observations into required fixes. Apply [proportionate validation](../SCIENTIFIC_REVIEW_BOUNDARIES.md#proportionate-validation) to both implementation and review. Keep exhaustive diagnostics in tests and justify new runtime checks against realistic use.

At every milestone, including partial work before declaring a blocker, request a fresh independent reviewer subagent with isolated context where supported. Supply the candidate hashes, gate, plan, checklist, evidence, commands and disposable location. Give this assignment.

> Read and apply the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) first. Classify findings under its release-blocking rules. Report the assigned verdicts and stop. Independently verify the criteria assigned for this round. Reproduce the documented workflow, derive consequential numerical expectations separately and use scientific negative controls and applicable reliability checks within the assigned scope. Use disposable copies. Leave production code and original data untouched. Write evidence/stage-6/{gate}/round-{number}/review.md using the actual gate ID and round number. Include identity, environment, commands, expected and observed results, skips, failure reproduction steps, per-criterion PASS, FAIL or BLOCKED and an overall verdict.

With rounds remaining, reproduce confirmed release-blocking defects, fix them, add regression coverage and obtain focused independent re-review of affected or outstanding criteria. If reviewers are unavailable, perform local checks and leave sign-off pending. Update the plan review ledger with verdicts and links. Never pass a gate with unresolved required checks or dependencies.

## Delivery and handoff

Run the [applicable checks](../../../CONTRIBUTING.md#local-checks) and stage-specific integration tests. For a release candidate, build a new versioned archive from an explicit allowlist excluding private data, credentials, environments and third-party software. Preserve prior releases. Verify its separate SHA-256, extract outside the checkout and test clean installation and replay. A replacement candidate requires review within the same five-review limit.

Write STAGE_6_MORNING_REPORT.md with a completed checklist copy, evidence paths, limitations and continuation instructions. Include coverage denominators, remaining gaps, benchmarks, measured qualification, migration and operator guides. Do not claim parity from unverified entries. If time expires, report verified partial work and remaining checks. Leave the reusable checklist blank.
