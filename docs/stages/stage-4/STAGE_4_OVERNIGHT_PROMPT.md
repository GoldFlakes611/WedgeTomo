# WedgeTomo Stage 4 implementation prompt

**Before starting or resuming**, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) and check the ledger. Count every started review of the milestone, including the first and any interrupted rounds. **Five reviews total. If review five ends without a valid PASS, mark FAIL, preserve evidence, report to Justin and stop the entire implementation run. Never start review six.** This overrides instructions to continue other work or proceed to delivery.

**Dormant until the user explicitly invokes this prompt for implementation.** Reading, editing or discussing it grants no execution authority. On invocation work within the requested scope and time window under the [repository instructions](../../../AGENTS.md), [plan](STAGE_4_DEVELOPMENT_PLAN.md) and [checklist](STAGE_4_DELIVERABLES.md). A request for one milestone covers only that milestone and its authorized prerequisites.

## Start and resume

1. Confirm repository root, branch, HEAD and working tree. Read the [release summary](../../../SUMMARY.md), [development library](../README.md), [architecture record](../../design/ARCHITECTURE_DISCUSSIONS.md), evidence and HANDOFF.md if present. Preserve unrelated edits.
2. Record invocation, scope, start, time zone, requested target and review cutoff in HANDOFF.md. If no deadline was supplied, use milestone completion as the target. Resume against the original target. Time limits never waive acceptance checks.
3. Start from 0.3.0 and G0. Recheck the earlier import, measured-data, adapter, AreTomo3 and Stage 3 execution limits. Inventory installed builds and available data. Resolve RELION CUDA support per operation. Never count classification as tomography. Build the CLI and service workflow through reconstructed tomograms with per-series choices and measured GPU evidence.
4. Follow G0–G8 dependencies. Begin with the earliest unmet criterion, continue independent work around blockers and update the handoff with commands, candidate IDs, evidence and next steps. Record consequential decisions and reasons in the architecture record.

## Required dependency setup

On invocation you are authorized to download, build, install and test missing or incompatible Stage 4 dependencies and executables in isolated user-local environments without asking again for routine setup. Follow the [dependency procedure](STAGE_4_DEVELOPMENT_PLAN.md#dependency-setup-and-verification) at G0 and throughout G1–G8. Include transitive dependencies, delegated tools and GPU workers. For binary-only software use the official distribution.

Before proceeding with work that needs a tool, run a representative operation through its intended launcher and verify the output and any required GPU activity. Save reproducible build and test evidence. Fix failures and retest. If still blocked, document the cause and continue unrelated work.

In G1 run the section 3 SQLite (.wtmd) versus JSON + NPZ benchmark before selecting the job format. Obtain independent review and document the decision. Publish one immutable snapshot per published scientific job revision from the authoritative project database. Verify standalone CLI access, cross-project import and recovery before sign-off.

## Execution boundaries

Work locally on isolated fixtures and disposable copies. Preserve reference sources and native files. Use package-specific launchers. Respect the user's authorization for installations and data access. Do not change host settings, publish, push, modify Git authentication or use personal GitHub credentials. Use local branches, test before committing and preserve history.

Recheck disk, free system RAM and GPU memory before scaling. Begin with one small GPU workload, observe host and device pressure and stop increasing size on instability. Avoid competing GPU trials during review. Record exit status, native outputs, worker ownership and device evidence.

Keep WedgeTomo authoritative. Validate mappings with independent physical coordinates, direct native controls and deliberate wrong results. Reference volumes are supplementary. Keep automatic lossy dispatch blocked unless the user resolves the policy. Exclude GUI, TUI, picking, segmentation, subtomogram averaging and replacement PyTorch algorithms.

## Independent review

Supply the reviewer with the policy, round number, approved criteria and permitted resources. Limit re-reviews to outstanding checks, affected requirements and credible regressions. Do not convert advisory observations into required fixes.

At every milestone, including partial work before declaring a blocker, request a fresh independent reviewer subagent with isolated context where supported. Supply the candidate hashes, gate, plan, checklist, evidence, commands and disposable location. Give this assignment.

> Read and apply the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) first. Classify findings under its release-blocking rules. Report the assigned verdicts and stop. Independently verify the criteria assigned for this round. Reproduce the documented workflow, derive consequential numerical expectations separately and use scientific negative controls and applicable reliability checks within the assigned scope. Use disposable copies. Leave production code and original data untouched. Write evidence/stage-4/Gn/review.md using the actual gate ID. Include identity, environment, commands, expected and observed results, skips, failure reproduction steps, per-criterion PASS, FAIL or BLOCKED and an overall verdict.

With rounds remaining, reproduce confirmed release-blocking defects, fix them, add regression coverage and obtain focused independent re-review of affected or outstanding criteria. If reviewers are unavailable, perform local checks and leave sign-off pending. Update plan section 6 with verdicts and links. Never pass a gate with unresolved required checks or dependencies.

## Delivery and handoff

Run the [applicable checks](../../../CONTRIBUTING.md#local-checks) and stage-specific integration tests. For a release candidate, build a new versioned archive from an explicit allowlist excluding private data, credentials, environments and third-party software. Preserve prior releases. Verify its separate SHA-256, extract outside the checkout and test clean installation and replay. A replacement candidate requires review within the same five-review limit.

Write STAGE_4_MORNING_REPORT.md with a completed checklist copy, evidence paths, limitations and continuation instructions. Include the section 1 demonstration, migration guide, physical GPU evidence, matrix and Stage 5 gaps. Do not begin Stage 5. If time expires, report verified partial work and remaining checks. Leave the reusable checklist blank.
