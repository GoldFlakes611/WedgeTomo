# Run saved jobs with the local CPU master

Install [WedgeTomo 0.3.0](../../../README.md) into your active environment. A master runs under your own account on one supported local disk. Each private WEDGE_HOME controls one project at a time. A master needs no Slurm, GPU, web server or separate worker service. Only jobs that invoke a scientific engine need its installation available at master startup.

**Before enrolling an existing project**, stop standalone runs, reconcile any abandoned attempts and take a verified `wedge project backup ROOT NEW_SNAPSHOT`. Prefer a disposable restored copy for evaluation. Starting the master upgrades that project to schema 4. Old Wedge versions then refuse it, even after shutdown. Other projects remain on their previous migration path. To roll back, restore the earlier sealed backup into a new directory with the earlier software. Preserve the upgraded copy for work done since the backup.

## Try a small queue

Run these commands in a shell with this checkout installed and two logical CPUs available. A new personal directory must be private to its owner (mode 0700). The commands use fresh directories, tiny probe outputs and no native engines.

```bash
D=$(mktemp -d)
export WEDGE_HOME="$D/home"
P="$D/project"
wedge project create "$P"
printf '%s\n' '{"kind":"probe","parameters":{"delay_s":3}}' > "$D/long.json"
printf '%s\n' '{"kind":"probe","parameters":{"delay_s":0.25}}' > "$D/short.json"
wedge job create "$P" "$D/long.json"
wedge job create "$P" "$D/short.json"
wedge job clone "$P" 2
wedge project backup "$P" "$D/before"
wedge master start "$P" --paused --cpus 2 --max-tasks 2 --memory-mib 256
wedge master enqueue "$P" 1 2 3 --memory-mib 128
wedge job list --project "$P"
wedge master resume
wedge master status
```

The submitted numbers identify existing jobs. The response gives one durable ticket per job in the same order. Requests either all enter the queue or none do. The master takes the next job that fits when a slot frees up. One slot and 128 MiB remain available while only the long probe runs. Inspect status again after several seconds. All three requests should succeed. An initial `resume` response can still show queued work.

Closing your client leaves the master running. To reattach, reuse the same WEDGE_HOME and project path. Use `wedge master status` to see the instance, project, CPU and memory limits, outstanding reservations, unresolved activity, tickets and prior results. A ticket becomes the attempt ID on launch. Attempt numbers are per job. A rejected preflight has no attempt. For jobs with browsing folders, check `folder_warning` for export problems. A committed result stays successful even if export fails. The foreground command waits for the export report. If the master stops between publication and reporting, the next start flags the export as unconfirmed. Active reservations include planning and export time around the child process. After the example finishes, try these commands.

```bash
wedge job status "$P" 1
wedge job logs "$P" 2
wedge job run "$P" 3
wedge master drain
wedge master status
wedge master stop
```

- **Run and retry.** For enrolled projects with a live master, foreground `job run` and `job retry` use the same queue and wait for their ticket. The default memory request is 256 MiB. A paused master waits for resume from another terminal. For an explicit budget or asynchronous response use `master enqueue ROOT JOB... --memory-mib N` with optional `--retry`. Retry requires a failed, interrupted or cancelled attempt. A new run is a new attempt even if the same job succeeded previously.
- **Pause and drain.** Both close dispatch and let admitted work finish. Drain reports whether all admitted work has finished. Check `drained` separately from the list of waiting jobs. New requests can wait while paused. Pause persists across restart until `master resume`.
- **Stop.** Stop rejects further submissions, waits for admitted work and exits, retaining waiting tickets. The command acknowledges the request. Check for `health: offline` with `wedge master status` before restarting. Start again with the same root and desired limits. If you previously drained, resume explicitly. A reduced budget can leave an earlier request blocked. Restart with sufficient capacity or cancel the waiting job.
- **Cancel.** `wedge job cancel ROOT JOB` can withdraw a waiting request or request cancellation of a running attempt. Inspect the ticket and logs. The [operator guide](operator.md) explains termination verification and recovery.
- **Other operations.** Project list and open, job list and info, status, logs, revisions, configuration and comparison are available during processing. Prepare jobs, import data, apply revision-level cleanup and back up while the master is stopped. You can edit idle configurable jobs through the master. Backup and applied cleanup also require an empty waiting queue. After shutdown, standalone commands still work with the new software. A second installation cannot own the same running project.

## Failure and recovery

If the response to enqueue is lost, inspect the project and master before submitting again. On restart the master checks active attempts before new launches. A child holding the attempt lease blocks dispatch and appears in `unresolved`. A released lease with no publication marks an interrupted attempt. Inspect its output and use explicit retry. The coordinator never promotes uncommitted files. A missing attempt lock is insufficient proof of exit. Preserve the project and logs for investigation. Do not delete locks, edit SQLite or decrement its version to force recovery.

The start command reports a private diagnostic log. If it fails, check that the personal home belongs to you and is private, the project is local, another master is not running and standalone jobs have finished. A stale address after abrupt shutdown does not establish a running master. A new start takes the installation lease and publishes a fresh socket. An unrelated master.address entry blocks startup before enrollment. Preserve the file and choose a new private home if needed. The OS account is the trust boundary. Do not share the account if you need individual access control.

Each supported operation requests one CPU thread. CPU, concurrent task and memory budgets govern admission. Memory is an estimate in MiB per job, with no kernel limit or guarantee of physical availability. Select a conservative budget for the actual data. The [Slurm exercise](operator.md) is restricted to an isolated test guest. Remote, physical GPU, multi-project queues and cross-host filesystems need separate qualification. See [resource preview](execution-contracts.md) for modeling other layouts.
