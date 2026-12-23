# WedgeTomo — Stage 3 Development Plan

**Review scope.** Before assigning, conducting or resuming a review, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md). Apply its release-blocking criteria and five-review stop to every milestone. Historical examples and evidence do not expand the assignment.

## Persistent master, local execution and Slurm

**Status** · Implementation started · 19 December 2026 UTC
**Baseline** · WedgeTomo 0.2.0, [Stage 2 Phase A](../stage-2/STAGE_2_DEVELOPMENT_PLAN.md#12-phase-a--macos-foundations) · Independent release review (local `evidence/stage-2/A7/review.md`)
**Target** · Standalone CPU workstation and real Slurm on a simulated cluster in an isolated Ubuntu VM

[Reusable acceptance checklist](STAGE_3_DELIVERABLES.md) · [Overnight implementation prompt](STAGE_3_OVERNIGHT_PROMPT.md)

Stage 3 brings scheduler work forward ahead of the [NVIDIA workstation phase](../stage-2/STAGE_2_DEVELOPMENT_PLAN.md#13-phase-b--nvidia-workstation-and-wsl-ubuntu). Preserve the outstanding Stage 2 science and hardware goals. The user invoked the [Stage 3 overnight implementation](STAGE_3_OVERNIGHT_PROMPT.md) on 19 December 2026 at 06:46:09 UTC. S0–S7 include isolated CPU builds, one disposable Ubuntu lab, independent reviews and candidate delivery. The [project summary](../../../SUMMARY.md#release-status) records scope and the 14:46:09 UTC target.

## 1. Researcher outcome

A researcher queues a set of independent tomogram reconstructions, disconnects and returns to inspect individual results as they finish. A failed series can be retried without rerunning successful ones. If a calculation hangs, the researcher can see whether it has actually stopped before editing or clearing anything.

The same job can run on one laboratory computer or through a site scheduler. A workstation needs no Slurm installation, separate worker service, GPU or institutional administrator. A lab can share one WedgeTomo instance under one operating-system account. At an institution, researchers can run independent personal instances and submit under their own Linux and Slurm identities. A shared account cannot provide individual access control or reliable personal attribution.

**First delivery** · S0–S7 cover the persistent master, local CPU execution, Slurm batch processing, recovery, cancellation, partial results and Ubuntu qualification. **Proposed follow-up** · S8 adds reusable compute sessions once batch execution is reliable. Session support has a separate acceptance decision.

---

# Part I — Researcher experience

## 2. A persistent master

Start one background master per installation. The CLI is its first client. The future browser application and MCP will use the same services. The master runs on a host permitted by the site and needs no dedicated GPU. Closing a client or disconnecting SSH leaves it running.

| Proposed control | Observable behavior |
|---|---|
| Start / status | Identify the instance, health, storage, lanes, active work and last successful scheduler contact. A second start cannot create a competing coordinator. |
| Maintenance | Pause new dispatch. Continue monitoring, cancellation and publication. Clearly list any jobs already handed to Slurm, including pending elements that can still start. |
| Graceful stop | Default to draining submitted work. Show what remains and let the researcher leave maintenance without losing queued work. |
| Stop now | Preserve independently running calculations where possible. Record ownership and outstanding requests for recovery. Explain any work that cannot survive detachment. |
| Cancel and stop | Explicitly request cancellation and report unresolved tasks. Never report a clean shutdown of all work without confirmation. |
| Restart | Reconcile prior work before resuming dispatch. Show stale observations and unresolved submissions. |

Keep numerical libraries usable independently. Preserve documented standalone commands and define how legacy synchronous callers reach the coordinator. A live project must have one writer authority even when older tools or a second installation try to open it. Default to authenticated, owner-only local access. Remote hosting and browser exposure require separate qualification.

## 3. Resources and placement

The job specifies **what it can use**. The queue dialog or CLI selects **where it runs**. Preview the effective request, supported limits, expected task count and resource totals before submission. Show scientific parameters separately from execution settings.

| Lane | Researcher chooses | Resource assignment |
|---|---|---|
| Local | Maximum concurrent tasks, CPU threads and memory budget. Future GPU count and optional device selection. | Wedge dispatches the next ready series when capacity becomes free. |
| Slurm batch | Site profile, account, partition, optional QoS or constraints, per-task CPUs, memory, wall time, GPU requirements and concurrency ceiling. | Slurm selects eligible nodes and devices under site policy. |
| Existing compute session, S8 | A compatible subset of the researcher's allocation. | Wedge accounts for work within that allocation and honors the site's device visibility. |

For 300 one-CPU tasks with a concurrency ceiling of four, an illustrative array is `--array=0-299%4`. Four is a maximum, never a guarantee of four running tasks or four physical nodes. Show wall time **per array element**. Distinguish per-task memory from per-node memory and CPU threads from MPI ranks. Expose node counts and multi-device controls only where the execution model supports them.

Prefer one independent series per task. Respect each engine's existing internal threading. Do not split an individual reconstruction across machines in this release. Allow compatible requests even when a smaller allocation could be more efficient. Wedge gives neither researcher preferential priority. Slurm determines actual order, backfill and fair-share. Test contention without promising that a smaller job always starts first.

### GPU allocation topology and task placement

Keep the resources acquired from Slurm separate from how an engine uses them. Preview and retain the requested layout, effective submission and observed placement for each attempt. Record node count, GPUs per node, CPU cores and memory per node separately from maximum concurrent tasks, GPUs per task, MPI ranks and threads per rank. Specify whether the GPU count applies to a whole application or to individual tasks. Derive totals without counting the same devices twice.

| Request | Placement guarantee | Example use |
|---|---|---|
| One node × four GPUs | All four devices on one host | One compatible four-GPU application or several independent tasks |
| Two nodes × two GPUs | Two devices on each of two hosts | Independent work grouped by host |
| Four nodes × one GPU | Four distinct hosts with one device each | Fixed distribution across machines |
| Four nodes × four GPUs | Sixteen devices, four on each host | Large batches on a larger cluster |
| Four independent one-GPU array elements | Each gets one device when scheduled. Hosts may repeat. | Flexible placement for independent tomograms |

For fixed placement, validate each task against a single host unless the engine explicitly supports distributed execution. For example, one four-GPU node can serve one four-GPU task, two two-GPU tasks or four one-GPU tasks. Two two-GPU nodes cannot serve a single task requiring four co-located devices. Reject a known impossible layout with a reason. A suitable but occupied node can wait. Never silently relax placement or infer distinct nodes from array concurrency.

Stage 3 tests resource assignment with CPU probes and simulated devices. Real multi-GPU STA, distributed MPI execution and GPU performance remain deferred.

### GPU behavior to preserve for hardware qualification

- Only offer device counts supported by the chosen operation and engine. Local users may select automatic placement or specific devices up to the requested count. Display zero-based indices and track stable device identities.
- Show current utilization, memory, external compute processes, Wedge reservations and observation age. Use NVIDIA driver telemetry such as NVML. A temporarily idle process can hold substantial memory. Missing telemetry means unknown. Recheck at launch and report conflicts.
- Slurm assigns physical devices. Honor the allocation's visible device mapping. Simulated resource requests establish scheduling behavior only. Actual device discovery, CUDA execution and performance belong to physical hardware qualification.

## 4. Results, retries and cancellation

Show the job's expected series count and disjoint counts for waiting, running, cancelling, unresolved and terminal tasks. Each series exposes its identity, activity, elapsed time, logs, last observation, failure reason and available actions. Keep historical attempts separate from current coverage.

**Progressive publication.** Validate each result against its own pinned inputs before exposing it. A researcher can inspect, export or feed a completed tomogram to a compatible downstream job while siblings are pending. A downstream snapshot freezes the exact selected revision IDs. Late arrivals never change it. Label incomplete collections and report missing, failed and excluded series. Require full expected coverage before claiming complete success.

**Retry.** Retry failed, timed-out or confirmed stopped tasks with compatible inputs and parameters. Permit changes to resources such as time and memory after checking that scientific meaning stays fixed. Link each reused success to its producing attempt. Changed scientific parameters require a fresh calculation. Never combine results from incompatible configurations.

### Kill first, then clear

| Action or state | Researcher sees | Required behavior |
|---|---|---|
| Kill task or job | Immediate acknowledgement after durable recording | Prevent further dispatch in scope, including pending array elements. Request termination of active work. |
| Cancelling | Counts stopped and outstanding, last update and elapsed time | Monitor descendants, scheduler steps and pending work. Retry safe cancellation requests across restarts. |
| Cancellation unconfirmed | Last known activity, reason and next check | Keep monitoring. Allow a repeated request. Block clear, conflicting retry and replacement launches. |
| Killed | Verified terminal outcome and remaining valid results | Preserve prior successes and logs. Distinguish tasks that finished before cancellation from those actually stopped. |
| Clear job | Preview affected outputs, consumers and retained records | Only after all work is confirmed terminal. Return the same job ID to Building with editable parameters and connections. |

A completed or failed job with no outstanding work can be cleared directly. **Clear never initiates Kill.** Keep earlier committed results. Quarantine late files from cancelled work until the outcome is resolved. A scheduler acknowledgement, a missing queue entry or a local process ID alone cannot prove termination. When completion races with Kill, show the verified outcome, including “already completed” where applicable.

For local work, track the owned process group and descendants, escalate after a documented grace period and guard against reused process IDs. For Slurm, verify cluster, owner, submission identity and exact array element or allocation before cancellation. Confirm terminal state using available scheduler history and execution evidence. Loss of accounting must remain visible. Never cancel unrelated work.

**Compatibility proposal.** The [0.2.0 CLI](../../jobs.md) uses `job cancel` for cancellation and `job clear` for revision-level output cleanup. Preserve those meanings. Give whole-job reset a distinct explicit operation, provisionally `job reset`, with preview and apply. Replace active results and run metadata on reset. Retain minimal historical provenance and any artifacts required by pinned consumers. Protect originals, hidden consumers and prior downstream snapshots. Offer explicit dependent cleanup only after separate review of its scope.

---

# Part II — Execution and recovery

## 5. Who owns each record?

| Record | Owner and lifetime |
|---|---|
| Personal configuration | Master instance, lane profiles, replaceable project registry and session inventory. Losing the registry must not lose scientific history. |
| Job and definition revision | Project owns stable job ID, editable definition and immutable versions of submitted parameters and inputs. |
| Task | Stable identity within a frozen set of expected work, including series, input revisions and requested product. Array order is a lookup, never scientific identity. |
| Attempt | Project records each execution or selective retry, its task subset, effective resource settings, software versions and previous outcomes. |
| Scheduler submission | Record intent, unique correlation token, cluster, receipt, array mapping and timestamped observations separately. One array may serve many tasks. |
| Output revision | Project owns validated artifacts, digests, lineage, corrections and availability. Published revisions survive relocation independently of scheduler history. |

Use the existing [job layer](../../../src/wedgetomo/jobs.py), [local coordinator](../../../src/wedgetomo/runner.py), [execution services](../../../src/wedgetomo/execution.py) and [retention rules](../../../src/wedgetomo/retention.py) as starting points. Keep typed validation and short coordinated transactions. Run native calculations and scheduler calls outside write transactions.

Keep project SQLite on qualified storage under coordinator control. Workers receive immutable task specifications, read-only input references and unique staging paths. They return logs, receipts and candidate products. Workers never update authoritative project tables. Verify path mapping, permissions, shared visibility and free space before dispatch. A shared directory does not establish safe distributed SQLite locking. Make any storage placement assumptions explicit and preserve consistent backup and relocation.

## 6. Surviving uncertainty

1. Freeze the work list, configuration digests and exact index mapping. Persist submission intent before contacting Slurm.
2. Record the scheduler receipt separately. If the call times out after acceptance, locate the original work using the recorded identity. When evidence is ambiguous, hold the affected tasks for reconciliation and continue unrelated work.
3. Observe live state and accounting independently. Treat delayed files, stale logs, unavailable accounting and missing jobs as separate conditions. Bound polling and show observation age.
4. Verify each staged product and publish once. Recover cleanly if interrupted between validation, file placement and metadata commit. Reject wrong-series, duplicate, stale, partial and superseded outputs.
5. On restart, recover outstanding cancellation requests before dispatch. Reconcile local process ownership, scheduler state and publication records. Never blindly resubmit an uncertain task or adopt unidentified files.

The design draws on [Relay's submission model](../../../reverse_engineer/RELAY_ARCHITECTURE.md), [nextPYP's per-series recovery](../../../reverse_engineer/NEXTPYP_ARCHITECTURE.md) and [AreTomo3's device dispatch](../../../reverse_engineer/ARETOMO_ALIGNMENT.md). Verify actual engine behavior independently. Compare [Slurm arrays](https://slurm.schedmd.com/job_array.html), [GPU resources](https://slurm.schedmd.com/gres.html) and [CryoSPARC queue controls](https://guide.cryosparc.com/application-guide/creating-and-running-jobs) with the versions selected during implementation.

# Part III — Ubuntu test environment and roadmap

## 7. Real scheduler, simulated cluster

The previous Ubuntu qualification (local `evidence/stage-2/A7/README.md`) used an isolated Ubuntu 24.04.5 amd64 guest under QEMU. The reviewed configuration had two virtual CPUs, 3 GiB RAM and no network. Inventory the available VM before choosing a topology. Preserve the qualified image, use a disposable copy and keep the Mac host free of cluster services.

Target a real Slurm controller, authentication, accounting, two logical CPU compute nodes, a simulated GPU resource pool, shared staging and two unprivileged researcher identities. Choose the simplest supported isolation that exercises actual scheduling. Verify whether the available Slurm build supports multiple daemons per host. If necessary, isolate logical nodes within the guest. Cap workloads to physical capacity and document any limits on enforced isolation.

Record package sources and versions, configuration, trust boundaries, boot order, storage, resource ceilings, test users, controller recovery and teardown. Keep credentials out of the repository and evidence. Exercise real submission, live queries, accounting and cancellation through `sbatch`, `squeue`, `sacct`, `scontrol` and `scancel` as supported. Use controlled synthetic workers for timing and fault injection, then real CPU engines for scientific acceptance.

A one-node smoke test is useful partial evidence. It cannot establish multi-node behavior. Simulated GPUs must never make a CUDA engine appear available. A single VM cannot qualify institutional networking, parallel filesystems, GPU isolation, speedup or site policies.

### Simulated GPU placement tests

Use the same guest for successive configurations. Give one logical host four simulated GPUs, then give each of two hosts two simulated GPUs. Restrict eligible nodes to the active configuration. Capture per-host scheduler records, task or step assignments and released capacity. Repeat the same four-GPU single-host request in both configurations. It must succeed in the first and never run in the second. Distinguish a scheduler rejection from a pending request, record the reason and cancel any remaining test request.

Run four independent one-GPU array elements in waves at the laptop-safe ceiling. Separately, within one four-GPU batch allocation, run two overlapping two-GPU steps and check that each step reserves a distinct pair of devices. Verify all three single-host task layouts in planning tests, including four simultaneous one-GPU tasks without requiring four live processes. Test larger four-node examples through configuration and preview checks only. Reusable interactive sessions remain S8.

### Simulated researchers on a laptop

Use one disposable guest at a time. Start with two unprivileged accounts, two short scripted CLI clients and at most two concurrent lightweight tasks. Keep logical queue depth independent of actual CPU and memory usage. Reuse the same accounts for later scenarios. Run the small native reconstructions separately from contention tests. Reduce concurrency if the host shows memory pressure or low disk space. Record any coverage lost.

| Scenario | Researcher A | Researcher B | Evidence |
|---|---|---|---|
| Contention | Submit a long array of cheap tasks | Submit a small job while A has work outstanding | Submission, eligibility, start and completion times, pending reasons, resource use and release |
| Isolation | Use the same project name and job number as B | Attempt to inspect private outputs and cancel A's disposable task as B | Access denied, A continues, no mixed logs, artifacts or ownership |
| Recovery | Disconnect and restart A's master during active work | Cancel a selected task, inspect results and retry unfinished work | Independent state histories, no duplicate publications and no collateral cancellation |

Use deterministic delays, small files and injected failures. Have a reviewer repeat a scenario from the user guide and record any misleading status or missing feedback. No extra VMs or concurrent teams of agents are needed. Interactive allocation testing belongs to S8.

## 8. Milestones and acceptance criteria

**Status register · 19 December 2026 UTC**. The [public summary](../../../SUMMARY.md#stage-3) covers the release checks. Local review files remain outside Git. The S7 Pi correction (local `evidence/stage-3/S7/pi-delta.json`) changed the polling allowance of one native integration test after emulated Ubuntu exceeded 15 seconds (local `evidence/stage-3/S7/native-o-repro.log`). All S0–S6 application code, operating limits, scientific assertions, configuration, examples and guides are unchanged. The fresh Pi retest (local `evidence/stage-3/S7/final-p.log`) covered the corrected master case, backup, both CPU engines and release checks. The S7 review also covers this verification change.

| Milestone | Verdict | Verification |
|---|---|---|
| S0 | **PASS** | [Execution contracts](execution-contracts.md) · Original review (local `evidence/stage-3/S0/review.md`) · Zeta independent review (local `evidence/stage-3/S0/review-zeta.md`) of 18,087 placement trials and six native controls · Unchanged on Omicron (local `evidence/stage-3/S0/omicron-scope.log`) |
| S1 | **PASS** | [Local CPU guide](local-master.md) · Zeta failure (local `evidence/stage-3/S1/review-zeta.md`) · Reproduction (local `evidence/stage-3/S1/README.md`) · Independent Theta re-review (local `evidence/stage-3/S1/review-theta.md`) · Omicron change scope (local `evidence/stage-3/S1/omicron-scope.log`) |
| S2 | **PASS** | [Slurm lab](slurm-lab.md) · Replay (local `evidence/stage-3/S2/README.md`) · Fresh independent rebuild (local `evidence/stage-3/S2/review.md`) · Six unchanged lab files (local `evidence/stage-3/S2/omicron-scope.log`) |
| S3 | **PASS** | Theta failure (local `evidence/stage-3/S3/review-theta.md`) · Iota failure (local `evidence/stage-3/S3/review-iota.md`) · Slurm placements and pause controls (local `evidence/stage-3/S3/README.md`) · Independent re-review (local `evidence/stage-3/S3/review-kappa.md`) · Omicron change scope (local `evidence/stage-3/S3/omicron-scope.log`) |
| S4 | **PASS** | Five campaigns (local `evidence/stage-3/S4/d-t-i-k-m-combined.json`) · Interruption and release (local `evidence/stage-3/S4/README.md`) · Independent re-review (local `evidence/stage-3/S4/review-omicron.md`) · Kappa failure (local `evidence/stage-3/S4/review-kappa.md`) · Mu failure (local `evidence/stage-3/S4/review-mu.md`) · Xi failure (local `evidence/stage-3/S4/review-xi.md`) |
| S5 | **PASS** | Pinned results, retry and reset (local `evidence/stage-3/S5/README.md`) · Independent review (local `evidence/stage-3/S5/review-omicron.md`) |
| S6 | **PASS** | Independent numerical check (local `evidence/stage-3/S7/compare-physical-mu.json`) · Four CPU reconstructions (local `evidence/stage-3/S6/README.md`) · Independent review (local `evidence/stage-3/S6/review-omicron.md`) |
| S7 | **PASS** | Original Linux test failure (local `evidence/stage-3/S7/final-o.log`) · Correction (local `evidence/stage-3/S7/pi-delta.json`) · Final archive (local `evidence/stage-3/S7/audit-final-p.json`) · Release checks (local `evidence/stage-3/S7/README.md`) · Independent review (local `evidence/stage-3/S7/review-pi.md`) |
| S8 | Deferred | Separate decision required |

Use the [separate checklist](STAGE_3_DELIVERABLES.md) for reviews and copy its results into the morning report. Work on S1 and S2 can proceed independently after S0. Continue feasible local work if VM provisioning is blocked.

### S0 · Baseline and execution contracts

- Verify the [project summary](../../../SUMMARY.md#release-status) checksums, accepted releases and saved evidence. Inventory guest access, disk, dependencies, Slurm build options and installed CPU engines. Work on disposable copies.
- Map current commands, schema, locks, cancellation, publication and retention paths. Specify migration, compatibility, state transitions, resource units and recovery tests before changing them.
- Define fixed and flexible placement contracts from §3. Test resource totals, per-host feasibility and engine limits independently of physical device availability.
- Reproduce the local P1 calibration. Freeze fixture identities, numerical bounds, cancellation observation intervals and expected outcomes before testing.

### S1 · Master and local execution — requires S0

- Start, inspect, drain, disconnect, restart and recover a private master without Slurm. Reject a competing writer and unauthorized access. Exercise existing CLI workflows.
- Run independent tasks with bounded CPU and memory requests. Vary task durations and prove that free slots take ready work without exceeding capacity.
- Interrupt schema migration and writes. Restore a coherent project without the registry, including stable job IDs and immutable attempt history.

### S2 · Ubuntu cluster laboratory — requires S0

- Reproduce the cluster on a clean guest copy. Show node identities, real task placement, pending reasons, accounting and clean teardown.
- Run concurrent workloads as two users. Test resource ceilings, cross-user isolation, timeouts, an unavailable node and simulated GPU allocation and release. Record actual ordering.
- Reproduce the one-host and two-host configurations in §7 directly through Slurm. Verify placement, contention, impossible requests and release.
- Demonstrate the difference between logical resources and enforced limits. No host installation, private data, credentials or reliance on real GPUs.

### S3 · Slurm lane and arrays — requires S1 and S2

- Preview and submit a single job and an array. Verify exact task mapping with reordered inputs, overlapping project job numbers and out-of-order completions.
- Run a 100-element lightweight array capped at four, or a lower documented guest-safe ceiling. Verify every expected identity exactly once in published results and measure peak concurrency.
- Repeat §7 placement tests through Wedge. Compare saved requests and previews with scheduler and step records, including flexible arrays and concurrent steps within a single batch allocation.
- Reject malformed lane settings, unsafe argument interpolation, inaccessible paths and unsupported resource requests. Exercise scheduler rejection and receipt loss after successful submission.

### S4 · Observable cancellation and recovery — requires S3

- Cancel queued, running and mixed arrays, individual tasks and local subprocess trees. Verify sibling work survives targeted cancellation. Compare CLI observations with independent process and scheduler records.
- Interrupt the master before submission, after acceptance, during cancellation and during publication. Simulate delayed accounting, controller outage, stale receipts and completion racing with cancellation.
- Measure acknowledgement and terminal confirmation separately. Require durable visible progress, explicit uncertainty and no false “Killed”, duplicate dispatch or premature clear. Verify control recovery after reconnect.

### S5 · Progressive results and safe reuse — requires S4

- Consume a validated subset while other tasks run. Restart and verify exact downstream pins. Reject truncated files, plausible wrong-series outputs and late arrivals from superseded attempts.
- Retry only unsuccessful tasks with adjusted compatible resources. Verify unchanged successful digests, fresh attempt identities and complete final coverage.
- Kill, inspect, clear, edit and re-queue under the same job ID. Exercise protected descendants, previews, interrupted cleanup and legacy revision-level clear. Never delete originals.

### S6 · Scientific equivalence — requires S5

- Use deterministic asymmetric P1 fixtures with distinct task identities. Run real IMOD and RELION CPU reconstructions locally and through Slurm on the same immutable alignment revision and ordered selected views for each comparison. No refitting.
- Follow [scientific controls](../../science.md) and [P1 bounds](../../../evidence/M0/bounds.md). Declare axes, origins, sampling, handedness, units and tolerances before measurement. Compare each engine with independent ground truth, its local counterpart and the other engine in a common physical frame.
- Check exact exclusions, corrections, IDs and provenance. Challenge swaps, reflections, wrong scale and stale outputs. Report worst errors, affected landmarks and all skips. Keep measured TS_1 regression evidence private and separate from synthetic qualification.

### S7 · First delivery — requires S0–S6

- Demonstrate two researchers, a large array and a small competing job. Disconnect, inspect a partial result, kill a selected task, restart, retry and finish without duplicate publication.
- Run full applicable typing, lint, regression, migration, integration and scientific checks. Verify standalone installation without Slurm and an independent Ubuntu setup with Slurm. Transfer a quiescent project and recheck lineage and retained artifacts.
- Package from an explicit manifest. Exclude secrets, personal configuration, private inputs, VM images, environments and third-party source or binaries. Verify checksum and clean installation outside the checkout. Deliver operator instructions, troubleshooting, known limitations and evidence.
- Distinguish macOS, emulated Ubuntu, simulated GPU scheduling and untested physical HPC behavior in every support claim.

### S8 · Reusable compute sessions — proposed follow-up after S7

- Require an explicit request with a finite scheduler wall time. Never allocate implicitly on Train or renew automatically. Show pending state, available capacity, expiry warnings and manual release.
- Reuse a researcher-owned allocation across compatible projects and mix batch and interactive work. Test subset placement without oversubscription. Preserve each project's scientific records separately.
- Kill one workload while siblings and the allocation survive. Verify release, scheduler expiry, master loss, reconnect and truthful unfinished-task reporting. Use CPU tasks and simulated devices until physical hardware is qualified.

## 9. Independent verification and scope

For each milestone, including partial work before declaring a blocker, obtain a fresh independent reviewer. Supply candidate hashes, checklist, reproduction steps and a disposable location. Reviewers leave production code untouched, exercise foreseeable failures on disposable projects and independently calculate consequential numerical results. Save per-criterion verdicts, commands, environment, expected and observed results, failures and skips under `evidence/stage-3/Sx/`. Fix confirmed release-blocking defects, retain regressions and request focused re-review only within the remaining rounds. Missing sign-off, unmet prerequisites and skipped required checks prevent PASS.

Update the status register, [project summary](../../../SUMMARY.md#release-status) and [architecture record](../../design/ARCHITECTURE_DISCUSSIONS.md) as implementation progresses. Preserve previous evidence and releases. Do not carry forward earlier overnight authorizations.

**Deferred work** · Physical NVIDIA qualification, multi-node reconstruction of one volume, remote dedicated workers, GUI, MCP, AI-assisted troubleshooting and full workflow automation. Future chains should support waiting for an entire parent, consuming individual validated series where scientifically valid and pausing for researcher decisions. Stage 3 establishes explicit snapshot consumption without silently enrolling new inputs.
