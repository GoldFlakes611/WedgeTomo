# WedgeTomo Stage 7 implementation prompt

**Before starting or resuming**, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) and check the ledger. Count every started review of the milestone, including the first and any interrupted rounds. **Five reviews total. If review five ends without a valid PASS, mark FAIL, preserve evidence, report to Justin and stop the entire implementation run. Never start review six.** This overrides instructions to continue other work or proceed to delivery.

**Dormant until the user explicitly invokes this prompt for implementation.** Reading, editing or discussing it grants no execution authority. On invocation work within the requested scope and time window under the [repository instructions](../../../AGENTS.md), [plan](STAGE_7_DEVELOPMENT_PLAN.md) and [checklist](STAGE_7_DELIVERABLES.md). A request for one milestone covers only that milestone and its authorized prerequisites.

**Single-agent development for Stage 7.** On every start or resume, follow Justin’s [development and independent review instructions](STAGE_7_DEVELOPMENT_PLAN.md#development-and-independent-review) in place of the default development delegation in AGENTS.md. The lead does all development, research, tests, fixes and documentation directly. Spawn agents only for mandatory independent verification and review at each milestone. Record this division in the handoff.

## Start and resume

1. Confirm repository root, branch, HEAD and working tree. Read the [release summary](../../../SUMMARY.md), [development library](../README.md), [architecture record](../../design/ARCHITECTURE_DISCUSSIONS.md), evidence and HANDOFF.md if present. Preserve unrelated edits.
2. Record invocation, scope, start, time zone, requested target and review cutoff in HANDOFF.md. If no deadline was supplied, use milestone completion as the target. Resume against the original target. Time limits never waive acceptance checks.
3. Read the [shared roadmap](../ROADMAP.md) and apply its acceptance, workstation, consent and delivery rules. Verify 6F and its approved archive before reuse. If missing, record the dependency and limit work to independent inventory and fixture preparation. Check build drift and prior evidence.
4. Follow 7A–7E in the plan. Begin with the earliest unmet criterion, continue independent work around blockers and update the handoff with commands, candidate IDs, evidence and next steps. Record consequential decisions and reasons in the architecture record.

## Subtomogram averaging

Require [end-to-end tutorial acceptance](STAGE_7_DEVELOPMENT_PLAN.md#end-to-end-tutorial-acceptance) for both RELION 5 and WarpTools. Start from the selected raw movies, orchestrate each required step through WedgeTomo and retain replayable researcher decisions. Check auxiliary inputs including EMD-15854 at 7A. Keep the native controls separate.

For the additional continuation test, import a selected RELION 5 classification result and its required inputs, inspect particle metadata, select a class, run refinement and inspect the average and half-maps. Return the selected results to RELION and run the next native job without manual STAR edits or repeating completed corrections. Reopen the project and trace one particle from its source through refinement. Demonstrate the M round trip separately at 7D.

- **7A** Implement and verify [reconstruction metadata recovery](STAGE_7_DEVELOPMENT_PLAN.md#reconstruction-metadata-recovery) first. Then complete the backend inventory and tutorial baseline.
- **7B** Implement [particle metadata and selection revisions](STAGE_7_DEVELOPMENT_PLAN.md#particle-records-and-selection-revisions), RELION STAR import, export and extraction. Keep picking to basic inputs and template matching routes.
- **7C** Verify RELION averaging, refinement and native continuation. Prioritize symmetry expansion and masked classification where tomography supports them. Use [small synthetic tests](STAGE_7_DEVELOPMENT_PLAN.md#small-synthetic-tests) for additional native modes. Defer disproportionate nonessential work with a reason under the [validation scope](STAGE_7_DEVELOPMENT_PLAN.md#validation-scope).
- **7D** M refinement and RELION interoperability
- **7E** Coverage audit and release

Follow the [individual job import scope](STAGE_7_DEVELOPMENT_PLAN.md#individual-relion-job-import). Defer project discovery and synchronization.

Use the [local validation and benchmark rules](STAGE_7_DEVELOPMENT_PLAN.md#local-validation-and-benchmark-records) and retain comprehensive parameter support for implemented jobs. Only the RELION 5 and WarpTools tutorials require experimental validation. Reuse their results and use small synthetic fixtures elsewhere. Keep TomoGuide and the full archives deferred. Follow the [M transfer plan](RELION_M.md). Record missing data or hardware as blockers for affected checks and continue independent work. Never claim parity from the tutorial alone.

Stop after 7E or the narrower authorized milestone. Later stages require separate invocation.

Prioritize [native GPU execution](STAGE_7_DEVELOPMENT_PLAN.md#native-gpu-execution) wherever supported. Run CPU-only jobs on CPU. Keep unavailable GPU paths explicitly unverified.

Implement [multi-GPU support](STAGE_7_DEVELOPMENT_PLAN.md#multi-gpu-support) now for supported RELION jobs. Test dispatch locally and defer physical scaling measurements to HPC.

Enforce [automatic extraction reuse](STAGE_7_DEVELOPMENT_PLAN.md#extraction-reuse) across compatible jobs. Verify native consumption and incremental storage costs. Preserve shared inputs and regenerate only invalidated data at the smallest safe native granularity.

Implement [user-controlled cleanup](STAGE_7_DEVELOPMENT_PLAN.md#user-controlled-workspace-cleanup) for retained intermediates. Test only on disposable fixtures. Implementation authority does not authorize clearing the research workspace. Continue automatic scratch cleanup.

Protect files required by running jobs, workers, queued consumers and paused jobs. Test restart and safe cleanup. Retain final scientific results and available FSC. Defer live inspection and iteration histories.

Apply the [reference map and mask requirements](STAGE_7_DEVELOPMENT_PLAN.md#reference-maps-and-masks) across 7A–7E. Verify native RELION preparation, metadata preservation and downstream consumption in RELION and M.

Extend [existing project metadata](STAGE_7_DEVELOPMENT_PLAN.md#extending-project-metadata) for stable particle IDs, inherited fields and typed reference, mask and map roles. Avoid a separate catalog or storage system.

Run [both extraction routes](STAGE_7_DEVELOPMENT_PLAN.md#choosing-an-extraction-backend) as part of their tutorials. Validate each against its native control.

Keep the [Stage 7 boundary](STAGE_7_DEVELOPMENT_PLAN.md#stage-boundary). Leave detailed loss reporting, controlled workflow comparisons and recommendations to later stages.

## Execution boundaries

Work locally on isolated fixtures and disposable copies. Preserve reference sources and native files. Use package-specific launchers. Respect the user's authorization for installations and data access. Do not change host settings, publish, push, modify Git authentication or use personal GitHub credentials. Use local branches, test before committing and preserve history.

Apply the [practical validation limits](STAGE_7_DEVELOPMENT_PLAN.md#practical-validation-limits) throughout the run and every review. Check disk, scratch, RAM, VRAM and host load before and during expensive steps. Limit CPU workers and serialize GPU work. Stop on instability. Never repeat an unchanged resource failure. Allow at most one safe lower-demand retry per affected step, then record the blocker and continue independent work. Preserve active files and remove abandoned scratch when safe.

If the three-series RELION run is unsafe, start with one complete series. If it fails for resources, use the single lower-demand retry for one series. Accept a complete, reliable single-series workflow even at lower resolution. Document its limits and any untested multi-series behavior. Do not repeat a working run solely to improve image quality.

Keep WedgeTomo authoritative. Validate mappings with independent physical coordinates, direct native controls and deliberate wrong results. Reference volumes are supplementary. Refuse lossy conversions. Keep general interoperability in Stage 8.

## Independent review

Supply the reviewer with the policy, round number, approved criteria and permitted resources. Limit re-reviews to outstanding checks, affected requirements and credible regressions. Do not convert advisory observations into required fixes. Apply [proportionate validation](../SCIENTIFIC_REVIEW_BOUNDARIES.md#proportionate-validation) to both implementation and review. Keep exhaustive diagnostics in tests and justify new runtime checks against realistic use.

At every milestone, including partial work before declaring a blocker, request a fresh independent reviewer subagent with isolated context where supported. Supply the candidate hashes, gate, plan, checklist, evidence, commands and disposable location. Give this assignment.

> Stay within ordinary scientific and functional review. Limit experimental validation to the two tutorials. Do not require experimental evidence per feature or block on deferred operations. Exclude adversarial security analysis. Judge tutorial maps by overall structure, scale and handedness without pixel or resolution matching. Observe the workstation stop rule and reuse valid evidence. Read and apply the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) first. Classify findings under its release-blocking rules. Report the assigned verdicts and stop. Independently verify the criteria assigned for this round. Reproduce the documented workflow, derive consequential numerical expectations separately and use scientific negative controls and applicable reliability checks within the assigned scope. Use disposable copies. Leave production code and original data untouched. Write evidence/stage-7/{gate}/round-{number}/review.md using the actual gate ID and round number. Include identity, environment, commands, expected and observed results, skips, failure reproduction steps, per-criterion PASS, FAIL or BLOCKED and an overall verdict.

With rounds remaining, reproduce confirmed release-blocking defects, fix them, add regression coverage and obtain focused independent re-review of affected or outstanding criteria. If reviewers are unavailable, perform local checks and leave sign-off pending. Update the plan review ledger with verdicts and links. Never pass a gate with unresolved required checks or dependencies.

## Delivery and handoff

Run the [applicable checks](../../../CONTRIBUTING.md#local-checks) and stage-specific integration tests. For a release candidate, build a new versioned archive from an explicit allowlist excluding private data, credentials, environments and third-party software. Preserve prior releases. Verify its separate SHA-256, extract outside the checkout and test clean installation and replay. A replacement candidate requires review within the same five-review limit.

Write STAGE_7_MORNING_REPORT.md with a completed checklist copy, evidence paths, limitations and continuation instructions. Include coverage denominators, remaining gaps, benchmarks, measured qualification, migration and operator guides. Do not claim parity from unverified entries. If time expires, report verified partial work and remaining checks. Leave the reusable checklist blank.
