# Stage 3 execution contracts

[Operator guide](operator.md) · [Existing jobs](../../jobs.md) · [P1 bounds](../../../evidence/M0/bounds.md)

## Preview resources now

From a checkout with the [development dependencies](../../../README.md), save this as `request.json` and run `PYTHONPATH=src python -m wedgetomo.cli plan-resources request.json`. An installation of this checkout also provides `wedge plan-resources request.json`. The command prints JSON and does not open a project, register a user, launch work or query Slurm. Errors go to stderr with exit status 1.

```json
{
  "tasks": 8,
  "max_concurrent": 4,
  "wall_time_s": 600,
  "task": {"engine": "probe", "ranks": 2, "threads_per_rank": 2, "memory_mib": 1024, "gpus": 2},
  "placement": {
    "mode": "fixed",
    "allocation": {"nodes": 1, "per_node": {"cpus": 8, "memory_mib": 4096, "gpus": 4}}
  }
}
```

This reserves nothing. The proposed allocation has eight CPU slots, 4096 MiB and four simulated GPUs on one node. Each task needs four slots, 1024 MiB and two devices shared across both ranks. Two tasks fit at once for a peak of four ranks, eight threads, 2048 MiB and four devices. The 600 seconds cover the entire fixed allocation, including successive waves. Peak task demand excludes unused capacity. Each task must fit one node. Idle fractions on different nodes cannot be pooled.

Replace `placement` with one of these objects to change the model.

- `{"mode":"array"}` gives each element its own task resources and wall time. No common allocation, node count or host uniqueness is implied. With unknown site capacity the preview leaves slots per node unknown and reports the requested ceiling bounded by task count.
- `{"mode":"array","eligible":{"nodes":2,"per_node":{"cpus":8,"memory_mib":4096,"gpus":2}}}` limits the example to two simultaneous tasks. Both array and fixed modes accept a homogeneous eligible pool. Supply physical limits independently of current occupancy. A known impossible host or node count is an error. Temporary contention can reduce actual concurrency.
- For local CPU work, remove task GPUs and set `{"mode":"local","budget":{"cpus":8,"memory_mib":4096}}`. Wall time applies to each task. The reported total is a budget. This preview does not enforce a memory limit.

All counts and seconds are positive integers except GPUs, which default to zero. One MiB is 1,048,576 bytes. CPUs count schedulable thread slots. Ranks and threads per rank default to one. Only the planning probe models multiple ranks, threads or simulated devices. There is no MPI launch or CUDA capability. The existing align, imod, relion and measured variants retain one CPU thread and no GPU allocation. Engine settings, corrections, selected views and input pins belong to the scientific job. Resource settings do not change those inputs. A preview does not establish site limits, executable availability or scientific eligibility.

## Current 0.2.0 boundaries

| Path under src/wedgetomo | Behavior to preserve |
|---|---|
| cli.py, job_cli.py, operations.py | Direct operations support preview and foreground execution. Legacy templates, configuration, connect, run and retry use stable project job numbers. Status, logs and exact revision selection remain available. |
| storage.transaction, schema.migrate | Exclusive .wedge flock around project checks and SQLite transactions on qualified local storage. DELETE journal, foreign keys, synchronous FULL. Write opens migrate in BEGIN IMMEDIATE. Older read previews migrate a memory copy. Schema 1 covers core history, 2 science and logs, 3 roles, catalog, folders and dependencies. |
| jobs.idle, runner._run | One active attempt per job. Recheck plan and pins, lease a fresh private runs directory, freeze snapshot and role pins, then execute outside the transaction. |
| jobs.cancel, execution.Execution.run, runner.reconcile | Record cancelling, check about every 100 ms, kill the native process group on interruption, wait for the leader. Reconciliation checks the inherited attempt lock. This legacy behavior alone cannot verify every descendant or scheduler outcome. |
| runner._commit, storage.publish, folders.project_attempt | Recheck receipts and pins. Publish verified artifacts under objects with the revision and terminal attempt. Refresh browsable exports separately. Staged data or an export directory alone cannot prove success. |
| retention.clear, projects.backup and restore | Revision cleanup protects originals, hidden consumers, role pins and descendants. Backup rejects active attempts and checks SQL and retained bytes. Restore in a new directory and verify independently of the registry. |

## Execution contract

Local admission uses schema 4. Batch submission and whole-job reset use schema 5.

1. **Authority.** A private master owns an installation lock, authenticates owner-local clients and holds a separate project lease through all writes. Use a schema bump before enrolling a project so older programs reject it. Recheck ownership under the existing project lock to close takeover races. Foreground callers submit to the owner and wait, with standalone operation under equivalent exclusive authority when unmanaged. Pause and drain block new dispatch while observations and publication continue. A stopped client does not cancel an attempt.
2. **Migration and rollback.** Quiesce jobs, check history and create a verified backup first. Add tables and indexes in one migration transaction. Preserve legacy jobs, attempts, roles, logs, receipts, snapshots and revision IDs byte for byte. Reject unknown versions. Interrupt at each DDL boundary and before/after commit. Reopen with integrity and foreign key checks, requiring exactly the old or new version. Roll back by restoring the pre-upgrade snapshot into a new path. Never decrement user_version on a modified database. Keep the upgraded copy for any later work. Exclude locks, sockets and registry entries from transfers.
3. **Submission.** The project freezes definition digest, expected task IDs, series and ordered revision pins, product, attempt subset, normalized resource request, effective dispatch and zero-based index map. Persist a unique correlation token and intent before any external call. Match cluster, owner, token, submission window, job ID and element against live and accounting records. Index and scheduler number alone cannot identify a task. Keep timestamped observations separate from intent and receipt. Reconcile ambiguous acceptance before retry. Workers receive only immutable inputs and unique staging paths.
4. **Transitions.** Building → queued → submitting → pending/running → validating → succeeded or failed. A queued cancellation can finish without launch. Record active cancellation durably before acknowledgement, then show cancelling until termination is independently confirmed. Preserve a proven earlier completion. Uncertain submission, loss of contact, missing accounting or ambiguous process ownership enters unresolved with last observation, reason and next check. Resume observations before dispatch after restart. No replacement, reset or resource release claim while unresolved. Count each expected task once across waiting, running, cancelling, unresolved and terminal. Full success requires exact coverage.
5. **Publication and recovery.** Validate task identity, input hashes, software and correction history, geometry and product bytes. Crash before file placement, between placement and SQL commit, and after commit. Reopen against the attempt and immutable receipts. Quarantine unmatched files, preserve committed results and publish at most once. A downstream snapshot freezes exact revision IDs. Retry only confirmed unsuccessful tasks compatible with the same definition. Keep job cancel and revision-level job clear distinct from a previewed whole-job reset.

## Frozen verification targets

The original S0 checklist and test protocol remain in the development workspace. Use the [P1 fixture hashes](../../../evidence/M0/fixture.sha256) and bounds above before measurement. Use two lightweight slots with delays 3, 0.25, 0.25 seconds. Task three must start before task one finishes. Repeat under a one-slot budget with zero overlap. Observe local work every 100 ms, allow 2 s TERM grace, and measure durable acknowledgement separately from verified exit. Poll Slurm initially every 2 s with backoff to 30 s. Show stale observations after two misses and uncertainty after 30 s without evidence. No timeout by itself confirms termination.
