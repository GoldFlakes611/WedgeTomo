# Run and recover a WedgeTomo batch

For a workstation, begin with the [local CPU queue](local-master.md). The [resource planner](execution-contracts.md) works offline. Only the [isolated Ubuntu lab](slurm-lab.md) enables Slurm submission. Both lanes use the same scientific jobs. Stage 3 schedules independent probes and synthetic P1 IMOD or RELION CPU reconstruction jobs. Alignment and the previous measured workflows remain on the local lane. Simulated GPUs are scheduler counters. They cannot enable CUDA.

Start from a verified backup or a fresh example. A master owns one project per private WEDGE_HOME. Starting it enrolls that copy in schema 4. The first accepted batch or applied job reset opts it into schema 5. Preserve earlier backups for rollback. A pre-upgrade CLI will refuse upgraded copies. Never downgrade the SQLite version.

## Four independent series

Run this block as **wta or wtb inside wtlab** with an active installation, a live lab and the package as the current directory. Pick a fresh directory. The project, home and worker paths must be on private local storage visible at the same absolute location to both logical nodes. The scheduler accepts only the isolated profile. Use a simple name without shell or Slurm substitutions. The example prints the shuffled order.

```bash
. "$HOME/venv/bin/activate"
D="$HOME/probe1"
P="$D/project"
export WEDGE_HOME="$D/home"
python -I scripts/stage3/probe_batch.py "$D" --tasks 4 --delay 5 --first-delay 25
wedge batch preview "$P" "$D/batch.json" --live
wedge master start "$P"
wedge batch submit "$P" "$D/batch.json" > "$D/submission.json"
B=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["batch"])' "$D/submission.json")
wedge batch list "$P"
wedge batch status "$P" "$B"
squeue --me -r -o '%i %j %u %T %r %N %b'
```

The submit response acknowledges a saved request. Slurm returns its own number separately. To reconnect, set D, P, WEDGE_HOME and B as above and run status. A lost CLI response calls for `batch list` and inspection of the saved submissions before another action. Repeating submit after success starts a new calculation.

Each member gives a distinct project job number and a unique series label. The input revision, scientific configuration and input digests belong to the saved job. The batch stores an immutable association, independent of array index, finish time or job numbers in other projects. The Slurm request selects a site and resources for that association. For example, the following JSON schedules **two existing probe jobs** in reverse order.

```json
{
  "site": {"cluster": "wtlab", "account": "lab", "partition": "lab"},
  "members": [{"job": 2, "series": "second"}, {"job": 1, "series": "first"}],
  "request": {
    "task": {"engine": "probe", "memory_mib": 128, "gpus": 1},
    "tasks": 2, "max_concurrent": 2, "wall_time_s": 300,
    "placement": {"mode": "array"}
  }
}
```

Optional `site.qos` and `site.constraint` accept one simple identifier each. The default lab has no special feature requirements. Leave them absent unless configured. Preview checks the definitions, input availability, staging space and host feasibility. Add `--live` to check eligible host size independently of current occupancy. The master rechecks before dispatch. A single member in array mode uses an ordinary batch job. Larger arrays receive one allocation per element, with memory in MiB and wall time rounded up to whole minutes per element. The saved job can also impose a shorter execution timeout. Each live task uses one rank and one CPU thread. Limit the guest to two inexpensive probes across all clients, or one native reconstruction in isolation. Stated memory governs admission. It is not a hard kernel bound.

Keep the original project inputs available while work is queued. After a pause or restart the master checks the pinned revision, staged files, executable and remaining space again before submission. If the project changes during this check, including a pause followed immediately by resume, the master leaves the request waiting and checks it again. An unrelated update may therefore delay submission. If a check fails, inspect the task detail and submission history. A `not submitted` failure has no send time. Restore the original bytes or correct the storage problem before requesting a retry. An existing send time without a receipt needs [reconciliation](#when-status-is-uncertain).

The lab offers two logical 1-CPU, 768 MiB, two-device hosts in layout `two`, or a single 2-CPU, 1536 MiB, four-device host in layout `one`. To repeat fixed placements, stop the drained lab before changing layouts. Repeat the block with a **new D** and replace the probe generator arguments after D as follows.

| Arguments | Expected result |
|---|---|
| `--tasks 100 --delay 1 --first-delay 12` | One hundred unique series with at most two running. Hosts may repeat |
| `--tasks 2 --mode two --gpus 2 --delay 7` | Two hosts, two simultaneous steps with a pair of device IDs on each |
| `--tasks 2 --mode one --gpus 2 --delay 7` | One host, two disjoint pairs of device IDs in one reservation |
| `--tasks 1 --mode one --gpus 4 --delay 3` | All four IDs on one host. Live preview rejects this on layout two |

Fixed placements use one allocation and one shared time limit. A step's resources must fit on one host. The static planner can model larger layouts. Preview four nodes without changing this lab. Temporary contention appears in the live pending reason. Two running tasks are a ceiling, never a promise.

When the first example finishes, verify results before stopping the master. The independent auditor uses the original request, launch files, product hashes and fresh Slurm accounting. It requires the original test directory and scheduler history. Use `--overlap 2` and `--out-of-order` only when testing those expectations.

```bash
wedge batch status "$P" "$B" --history > "$D/finished.json"
python -I scripts/stage3/audit_probes.py "$D" "$D/finished.json"
wedge master stop
wedge master status
```

## Read the live record

In `wedge master status`, `slurm.enabled` means this account can use the lab profile. The `cluster` field also preserves the name of a previous submission after a move to a standalone machine. Neither field confirms controller availability. Check `scontrol ping` inside the guest and the last contact times for your submitted work.

The five counts partition the frozen list. `waiting` includes saved and pending requests. `running` includes validation. For observed Slurm activity, read `last_observed_activity`. It counts each allocation once and shows validation separately. A fixed allocation can contain several tasks. Check `squeue` for live resource use. `cancelling` is a durable request in progress. `unresolved` means that evidence is missing, conflicting or stale. `terminal` covers verified outcomes. Check `succeeded` and `complete` separately. A terminal failure is still terminal. Use the task group and phase for live progress. The underlying attempt state reserves its job while work is outstanding. Historical coverage describes publication, and `batch inspect` verifies retained files.

Use `wedge job logs "$P" JOB --attempt NUMBER` for the attempt's worker transcript, replacing the two numbers from status. The Slurm stdout file lives under `runs/SUBMISSION_TOKEN` in the project. Worker staging is private and expendable only after verification. Never edit stop markers, receipts, locks or manifests. Published revisions under `objects` and project records own the results. Browsing copies are convenient exports.

All `*_ns` fields use Unix epoch nanoseconds. Status includes elapsed seconds, last observation age, last live and accounting records, errors and the next check. Polls normally start two seconds apart, with backoff up to 30 seconds. Two misses or over 30 seconds without evidence mark observations stale. A poll may take additional time. No time limit proves that execution ended.

| Control | Effect |
|---|---|
| `wedge master pause` or `drain` | Hold new dispatch. Monitor work already handed to Slurm, including pending elements that may still start. Read `slurm.active` and `drained` |
| `wedge master resume` | Reopen dispatch. The pause flag survives restart |
| `wedge master stop` | Drain admitted work, leaving unsubmitted requests queued. Check for `health` equal to `offline` |
| `wedge master stop --now` | Finish active local work and detach from Slurm. Use the same home, project location and owner to recover |
| `wedge master stop --cancel` | Cancel queued and active work. The master continues to monitor outstanding cancellations. An acknowledgement alone cannot prove shutdown |

## Cancel, inspect and retry

Run these examples on a fresh batch with a long first element while the master is online. Substitute the job number N from the task record. Cancel either one task or the entire batch.

```bash
wedge batch cancel "$P" "$B" --job "$N"
wedge batch status "$P" "$B" --history
# To request cancellation of every remaining task instead, omit --job.
```

Read `outstanding` in the context of each command. In `batch cancel` it counts the selected targets awaiting confirmation. In `batch status` it counts all unfinished members. If five tasks are still running or waiting and you cancel one, the cancellation response can show 1 while status still shows 5. A final status of 0 means every outcome is known. Check `succeeded` before treating the batch as complete.

`wedge job cancel "$P" "$N"` also targets the current job. Acknowledgement follows durable intent. Check outstanding counts and the requested and verified times separately. A local supervisor signals only its owned process group, gives it two seconds after TERM and then escalates to KILL if needed. Unverified descendants keep the attempt unresolved. A submitted task has a persistent stop marker. Active array elements also receive targeted Slurm cancellation after owner, submission and element checks. A selected step inside a shared allocation cooperates with the marker so siblings survive. A completed allocation may still lack a step record. The master waits for identified accounting or a verified skipped-step receipt. A result completed before cancellation can still publish. Later output stays quarantined.

For a fixed allocation, inspect the allocation and the named steps in `batch status --history`. A step that finished before the request can still publish after validation, even if Slurm cancelled the allocation. Wedge compares the allocation summary with the allocation record returned alongside its steps. If those records disagree or the second query fails, all outstanding members stay unresolved. This can happen briefly while Slurm updates the cancellation signal. When the allocation records agree, an incomplete or conflicting step holds only the affected member. Restore accounting and use `batch recheck` before retrying only the unsuccessful tasks.

During shutdown the allocation can end before its last step. Slurm can record that step as FAILED when the worker exits after obeying the cancellation marker. Wedge reports cancellation only when it can verify the requested stop against the worker and the named step. A terminated batch process can leave no local record of the return from `srun`. That record is still required to publish a successful result.

Once a sibling has published, freeze a partial collection. Omitting `--jobs` selects every validated success visible at that moment. Explicit selection takes space-separated job numbers. A snapshot reports missing, failed and excluded series independently. Inspect and export work offline. Creation and consumption go through the master.

```bash
wedge batch snapshot "$P" "$B" > "$D/selection.json"
S=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["snapshot"])' "$D/selection.json")
wedge batch inspect "$P" "$S"
wedge batch export "$P" "$S" "$D/export"
wedge batch consume "$P" "$S"
```

Each consumer is a new, unlaunched checksum job pinned to one exact revision. Run an individual consumer with `wedge job run "$P" JOB` when a local CPU is free. It reads a copy of the primary artifact and reports the digest. Additional series require a new selection. The export is complete only with its final `snapshot.json`.

After every original task has a verified outcome, inspect the retry proposal. To adjust resources, supply `--resources FILE` to both retry commands. FILE contains only the request object from the example, with tasks equal to the unfinished count and the same engine. For one failed probe use tasks 1, max_concurrent 1, memory_mib 192 and wall_time_s 360. A changed job definition, input, site, reset, newer attempt or invalid retained product blocks reuse. The master rechecks retained products when reserving the retry. Batch completion records publication history. Use snapshot inspection to verify current file availability. Make a new batch for changed science.

```bash
wedge batch retry "$P" "$B" --dry-run
wedge batch retry "$P" "$B"
wedge batch status "$P" "$B" --history
```

## Reset and move

For an idle editable job, preview `wedge job reset "$P" "$N"`. Check the outputs, consumers, snapshot pins and retained files. Add `--apply` to retire the current generation atomically and return the job to Building. The job number stays fixed. Use `wedge job edit "$P" "$N" CONFIG.json` or `wedge job connect "$P" "$N" REVISION`, then run or enqueue again. Earlier attempts, originals, logs and immutable revisions remain in history. Explicit `JOB@ATTEMPT` pins still resolve. A snapshot consumer retains its selected input. Role-based scientific recipes stay immutable and require a fresh job for changed inputs.

Reset deletes no files. The older [revision-level cleanup](../../jobs.md) uses `job clear` and retains its own preview and protection checks. Neither operation cancels work. Wait for terminal confirmation, then stop the master before applying revision cleanup. An unconfirmed attempt blocks cleanup of earlier revisions of the same job even after the master disconnects. Snapshot pins always protect their inputs. Review hidden consumers and descendants before removing any unpinned primary output.

If revision cleanup is interrupted, preview the exact revision again. Before the database commit the primary remains available. After commit it stays removed or archived even if a crash left a file on disk. Backup copies only retained products. Verify any requested external archive separately. Use a new archive destination if an unregistered copy remains after interruption.

Stop new submissions, finish or cancel waiting tickets, confirm no outstanding attempts and stop the master. Use [project backup and restore](../../projects.md) to transfer to a fresh directory. Preserve external assets separately and inspect the restored project. A quiescent transfer includes project history, snapshots, pins and retained files. Live sockets, private registration, worker staging and Slurm services stay behind.

## When status is uncertain

1. Preserve the original directory and identity. Use `wedge master status` and `wedge batch status "$P" "$B" --history`. Locate the token, UID, path, scheduler ID, last live and accounting times, and the exact zero-based element index.
2. In the guest, check `scontrol ping`, `squeue --me -r` and `sacct -nP --array --duplicates -j ID -o JobID,JobIDRaw,JobName%60,User,Cluster,State,ExitCode,Start,End,NodeList,AllocTRES`. For a missing receipt, query `sacct -nP --array --duplicates --name=wt-TOKEN -S YYYY-MM-DD` from the submission date. Never cancel by an unverified numeric ID. A missing queue entry has no terminal meaning.
3. Restore the same lab controller and accounting service. Restart the master on the original path if necessary. Use `wedge batch recheck "$P" "$B"`. Repeating cancellation is safe. Recheck looks for the original work and cannot submit another copy.
4. If evidence remains missing or contradictory, retain the project and logs, keep the affected jobs blocked and investigate with the lab operator. Other jobs can continue. There is no manual success override or timeout-based release. Never edit the database to manufacture a terminal result.

In this Slurm build, the name search can omit cancelled elements that never became eligible. After confirming the allocation identity, use the numeric ID query to check every element. Several never-started elements can share one raw ID. A running element can briefly have a second pending row for that shared ID. Wedge rechecks the live split with the controller before signalling it. Conflicting terminal rows stay unresolved.
