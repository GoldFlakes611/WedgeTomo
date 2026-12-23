# WedgeTomo Stage 3 deliverables

**Before scoring this checklist**, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md). Record the review round out of five. Separate release-blocking defects, missing required evidence and advisory observations. Stop the run if the fifth review ends without PASS.

[Development plan](STAGE_3_DEVELOPMENT_PLAN.md) · [Overnight prompt](STAGE_3_OVERNIGHT_PROMPT.md)

**First delivery covers S0–S7.** Apply the full plan criteria alongside this checklist. Keep this file unchecked. Record milestone verdicts and evidence in plan §8 and put a completed copy in `STAGE_3_MORNING_REPORT.md`. S8 requires a separate decision.

## Common acceptance checks

- [ ] Preserve both accepted releases, original projects, private inputs and earlier evidence. Give each candidate and fixture a reproducible identity. Exercise interruption, rejection and cleanup on disposable copies.
- [ ] Record commands, versions, configuration, expected and observed results, logs, failure reproductions and skips under `evidence/stage-3/Sx/`. Redact credentials, private paths and sensitive data from distributable evidence.
- [ ] A fresh independent reviewer verifies the exact candidate against each assigned criterion using scientific negative controls and documented failure cases. Require prerequisites, mandatory checks and reviewer sign-off for PASS.
- [ ] Use one guest at a time. Record peak resource use, test concurrency, guest changes and cleanup. Separate native Mac, emulated Ubuntu, simulated resources and untested site behavior.

## S0 · Baseline and contracts

- [ ] Verify the [0.2.0 handoff](../../../SUMMARY.md#stage-2) and retained checksums. Reproduce the existing local P1 controls. Document any missing CPU executables and exact recovery steps.
- [ ] Record host and guest capacity, safe task limits, available Slurm packages, isolation options and storage paths. Identify the disposable guest and protected originals.
- [ ] Document state transitions, legacy CLI behavior, migration and rollback, submission identity and resource units. Freeze timing expectations, scientific bounds and disposable fixtures for documented failures before measuring.
- [ ] Check the [resource model](STAGE_3_DEVELOPMENT_PLAN.md#gpu-allocation-topology-and-task-placement) for 1×4, 2×2, 4×1 and 4×4 nodes × GPUs per node. Verify totals, CPU and memory units, rank and thread counts, and the three ways of dividing four devices among tasks. Reject a task that cannot fit a required host.

## S1 · Persistent master and local CPU

- [ ] Start without Slurm or a GPU. Disconnect, reattach, check health, pause dispatch, drain, restart and stop. Verify single-writer protection and denial of unauthorized control.
- [ ] Compare actual overlapping task intervals with configured limits. Verify thread budgets, dynamic assignment and continued access to existing jobs through documented commands.
- [ ] Interrupt migration and publication. Verify an intact old or new state, coherent backup and registry-free relocation with stable IDs and no duplicate launches.

## S2 · Ubuntu cluster laboratory

- [ ] Rebuild one disposable guest from documented steps. Show real Slurm submission, accounting, two logical compute nodes, per-node placement, timeouts, node failure and recovery.
- [ ] Run two unprivileged users with separate queues of work. Record actual scheduling, pending reasons and resource limits. Challenge cross-user access and cancellation using only test identities.
- [ ] Demonstrate simulated GPU request, contention and release without CUDA. Verify cleanup, reproducible reboot and separation from the host. Document limits of enforcement.
- [ ] Run the [placement tests](STAGE_3_DEVELOPMENT_PLAN.md#simulated-gpu-placement-tests) in one guest. Verify simulated 1×4 and 2×2 allocations against per-node records. A single-host four-GPU request must never start on two two-GPU hosts. Record rejection or pending reason, distinguish temporary contention and clean up.

## S3 · Slurm lanes and arrays

- [ ] Compare queue previews, submitted settings and observed allocations for one job and a 100-element cheap array. Use the guest-safe ceiling from S0. Measure actual peak overlap and verify all task identities.
- [ ] Challenge reordered series, out-of-order completion, duplicate job numbers and invalid lane values. Reject inaccessible inputs, unsafe substitutions and unsupported settings before launch.
- [ ] Simulate rejection and lost submission receipts. Prove that the master finds accepted work or reports uncertainty without submitting a duplicate.
- [ ] Compare Wedge previews, saved attempts and actual Slurm placement for both fixed layouts. Reject known impossible placement without silently redistributing devices. Preview 4×1 and 4×4 without adding live nodes.
- [ ] Run four independent single-GPU array elements at safe concurrency. Confirm one simulated GPU per element without assuming distinct nodes. In a separate four-GPU batch allocation, verify two concurrent steps receive two disjoint simulated GPUs each and release all reservations.

## S4 · Kill and recovery

- [ ] Kill a queued task, an active task, a mixed array and a local process with a resistant child. Check the exact target, outstanding counts and unaffected siblings against independent scheduler or process evidence.
- [ ] Record request, durable acknowledgement, visible progress and verified termination timestamps. Exercise stale status, delayed accounting, missing queue entries and completion races. No premature Killed state or false release claim.
- [ ] Restart across submission, cancellation and publication. Isolate a controller outage. Recover outstanding intent, block unsafe Clear and retry, and show how an operator resolves any remaining uncertainty.

## S5 · Partial results and job lifecycle

- [ ] Inspect, export and consume a completed snapshot during sibling execution. Verify pins after later arrivals and restart. Reject partial, corrupt, stale and plausible wrong-series files.
- [ ] Retry only unfinished tasks after confirmed termination. Adjust compatible resources, preserve successes and check final coverage. Changed scientific settings must not inherit incompatible products.
- [ ] Verify Kill before Clear for active jobs. Preview and reset a terminal job, edit and re-queue the same ID. Check protected consumers, interrupted cleanup and original revision-level clear behavior.

## S6 · Scientific equivalence

- [ ] Exercise real IMOD and RELION CPU reconstruction locally and via Slurm with the same immutable alignment and selected views. Use small asymmetric P1 controls and record exact binaries and inputs.
- [ ] Independently check ordered IDs, exclusions, correction history, geometry, handedness, sampling, origins and physical landmarks. Report worst errors against predeclared limits for ground truth, local versus scheduled and cross-engine comparisons.
- [ ] Detect swapped views, wrong scale, reflections and stale products. Preserve prior scientific regressions. Label synthetic and measured evidence separately. A mock or refit cannot pass.

## S7 · First delivery

- [ ] Replay the [three simulated researcher scenarios](STAGE_3_DEVELOPMENT_PLAN.md#simulated-researchers-on-a-laptop) through independent Wedge instances. Verify collision isolation, continued work after disconnect, usable results and selective recovery. Capture researcher-visible feedback and independent timelines.
- [ ] Run typing, lint, format, regression, migration and native integration checks. Audit the explicit release allowlist. Ship versioned source, build metadata, dependency versions, tests, small fixtures, sanitized examples, operator guide and `STAGE_3_UBUNTU_QUICKSTART.md`.
- [ ] Verify sibling SHA-256, extract outside the checkout and follow only shipped instructions. Check clean standalone and guest installs, Slurm replay, quiescent transfer and restored scientific lineage. Review the actual final archive independently.
- [ ] Deliver the morning report with eight verdicts, completed checklist, evidence links, resource measurements, scientific results, commands, known gaps and exact next step. Keep archive review and final checksum external.

## S8 · Compute sessions, separate follow-up

- [ ] Request explicitly with a finite wall time. Verify capacity, expiry warnings, manual release and absence of implicit allocation or renewal.
- [ ] Mix compatible interactive and batch work across projects. Check subset assignment, project isolation and cancellation of one job without losing siblings or the session.
- [ ] Recover after master loss and verify scheduler expiry independently. Distinguish simulated devices from actual hardware qualification. Obtain separate review.
