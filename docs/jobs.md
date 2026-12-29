# Running local Wedge jobs

Choose a local disk. The following example uses tiny synthetic records from the package to exercise metadata, branching and management. Run from the installation source directory. A job runs in the foreground by default.

```bash
D=$(mktemp -d)
export WEDGE_HOME="$D/personal"
python scripts/miniature.py "$D/files"
wedge project create "$D/project"
cd "$D/project"
wedge job import --input ../files/A --dry-run
wedge job import --input ../files/A
wedge job exclude --input Import/job001 --exclude v2 --reason motion
wedge job import --input ../files/B --output Import/second
wedge job collect --input 2 --input Import/second --name survey
wedge job list
wedge job info 4 --json
wedge job config 2 > ../selection.json
wedge job submit --config ../selection.json --dry-run
wedge job submit --config ../selection.json
wedge job status 5
wedge job logs 5
wedge job clone 5
wedge job run 6
wedge job remove 6
```

The two survey members have 3 and 4 selected images. Jobs 2, 5 and 6 use the same immutable input. Removing job 6 hides it from the active list. Its record remains accessible by number. The small fixture exercises selection and associated-volume lookup. It has no qualified projection geometry for native processing.

## Choose inputs and review settings

* Use the current project directory or pass `--project ROOT` after the operation. Input paths for import are ordinary filesystem paths relative to the shell. A saved import request includes the absolute source and SHA-256. Other operations pin project revision IDs. A moved project can use those managed revisions without the original source. A new attempt to import from the original path requires the original bytes.
* Use a project-relative job folder, a positive job number or a complete lowercase revision ID. A bare folder or number requires a single successful revision and a successful latest attempt. After multiple successes or a later failure, use `5@1`, `Import/job001@1` or a revision ID to choose the exact result. A saved consumer keeps the same pin when another attempt finishes.
* Wedge allocates a global number across all kinds of jobs, including hidden and legacy jobs. The default path is `Operation/jobNNN`. For an explicit output use two components such as `--output AlignTiltSeries/test_A`. Start each with an ASCII letter, then use letters, digits, underscores or hyphens, up to 64 characters per component. The name `jobNNN` must match the allocated number. Choose a new location. Existing paths, links and paths under objects or runs are refused.
* Use `--dry-run` or its synonym `--check` to inspect resolved inputs, proposed destination, settings, inheritance, output dimensions where known, selected IDs, exclusions, sampling, corrections, CPU resources and restrictions. The proposed number can change if another writer saves a job. Previews never reserve it, run native programs or publish data. They read an older schema through an in-memory copy. A native preview is conditional on a live executable check at launch. Use `wedge doctor` for active probes, `wedge compatibility` for a summary and `wedge compatibility --input 1 --operation exclude` for the recorded capabilities of one revision.
* Use `--save-only` to create a definition and reserve its folder without execution. Then run `wedge job run NUMBER`. Each run receives a distinct attempt. Use `--threads 1` and `--timeout-s 120` by default. Timeout accepts 1–3600 seconds for execution. Discovery, input inspection, waiting for project locks and final exports can add time. Scientific options, requested values, resolved defaults and resources are separate in the JSON preview.
* Add `--json` for structured output on every direct operation and management command. The legacy positional `wedge job run ROOT JOB`, other positional management commands and `wedge job status ROOT` keep JSON output. The project, revisions, compare, doctor, inspect-measured, config, template, validate, create, edit and connect commands already emit JSON. An invalid connection returns exit 1. Argument errors and unsuccessful attempts return exit 2. A failed attempt includes its identity and detail in stdout. Preflight errors are sent to stderr.

## Inspect and recover

`job.json` identifies the saved job. Each `attempt-001` directory has `commands.json` with the native argument arrays, a combined `run.out`, an explanatory `run.err`, the frozen request and execution plan in `metadata/snapshot.json`, and a file inventory and state in `reports/result.json`. Successful attempts add revision metadata, managed native output copies and any scientific record. Input movies and generic auxiliary assets appear by digest and managed path in the inventory to avoid redundant browsing copies. [Stage 5 intake](stages/stage-5/entries.md#export-and-recovery) also references input stacks, gain, native companions and corrected images. Its volume and count outputs have separate writable copies. Use `wedge intake export` to recover a complete original entry. Treat the command arrays as evidence. They may refer to temporary paths on the original host.

The database and objects directory own the result. Use the outputs for browsing and analysis. Editing a copy never changes a consumer. A changed job marker prevents folder-based lookup and further exports to it. Inspect by number. Preserve manual edits separately and import them as a new job with `--previous` and `--reason`. Folder export warnings are separate from publication state. Restore a verified project backup into a new directory to regenerate clean browsing copies. These copies take additional disk space and are excluded from the backup.

For new Stage 5 scientific jobs, WedgeTomo reserves a private attempt directory and a future revision ID before writing images. After native workers stop, WedgeTomo retires their working projections, input copies, fit intermediates and duplicate volume files. It keeps the run log, process and device records and the complete published evidence. Earlier releases' work directories are left alone. Keep notes and manual changes in the editable job folder or elsewhere outside `runs`.

A batch can report `folder_warnings` even when the managed result is complete. Check its job number, correct the storage problem and run `wedge job reconcile 5` for job 5 to recreate a missing editable view. Existing views are preserved. An interruption before the publication decision leaves no successful revision. Reconciliation checks the worker lease and ownership first, cleans up only files from that attempt and keeps an unresolved cleanup visible. If a path, byte count and error are reported, address the reported cause and repeat reconciliation before retrying. Never remove files from `objects` yourself.

Use `wedge job cancel 5` in another terminal during execution. Inspect `wedge job status 5` and `wedge job logs 5 --attempt 1`. For a crashed coordinator, run `wedge job reconcile 5` after its worker exits. The worker lease prevents duplicate execution. Then `wedge job retry 5` starts a separate attempt after a failure, cancellation or interruption. To change an immutable request, export it with `wedge job config 5`, edit the exported file, check it with `wedge job submit --config FILE --check` and submit a new job. Use `wedge job validate FILE` for syntax and settings only. See the [catalog](catalog.md) for versioned roles and cleanup rules.

### Science preview and storage

Use the [science request](stages/stage-4/services.md) to select exact revisions and settings. In the Stage 5 preview, `storage` follows `wedge.science-space/1`. Read the estimate in bytes for the project filesystem. It covers the eligible members. A blocked series requires a new preview after its inputs or dependencies change.

| Field | How to use it |
|---|---|
| `shared_bytes` | Size of existing referenced assets, counting each managed path once. These bytes are already on disk. |
| `retained_asset_bytes`, `browsing_asset_bytes` | Estimated new scientific payload and independent editable payload. Native outputs can vary. |
| `peak_scratch_bytes` | Largest temporary workspace of a member in the serial batch, including native staging. |
| `metadata_allowance_bytes`, `log_limit_bytes` | Allowance for records, sidecars, journals and logs, and the per-job limit on captured text. |
| `peak_growth_bytes` | Combined additional space for managed and editable products, scratch and the allowance. |
| `reserve_bytes`, `concurrent_reservation_bytes`, `shortfall_bytes` | Free-space floor, additional demand from other local attempts and the remaining deficit. |
| `working_bytes`, `memory_reserve_bytes` | Largest estimated host memory demand of a member and the headroom to keep free. Check the separate hardware verdict for device requirements. |

Disk availability can change independently of the scientific receipt. If there is a shortfall, free space outside the managed project, select fewer eligible series or move a verified backup to a larger disk. The application checks again at submission and reserves capacity per worker at launch. The account's active scientific jobs share a disk floor per filesystem and a host memory floor. The larger applicable reserve wins. Independent transfers require an idle destination filesystem for this account's WedgeTomo writers.

Set `WEDGE_RESERVE_MIB` and `WEDGE_MEMORY_RESERVE_MIB` in the worker environment to positive integer MiB, each 1024 by default. The worker checks available space and memory during processing and before committing. Excess pressure or more than 16 MiB of captured text stops a scientific job. After a stop, check its detail and log and retry with sufficient headroom. These are application estimates and limits. Other programs can still use the disk.

```bash
wedge job import --input ../files/aligned
wedge job extract-volume --input 7 --index 0
wedge job clear 8
wedge job clear 8 --apply --archive ../kept.mrc
```

Inspect the proposed impact first. The archive must be a new file outside the project. An edited browsing copy survives cleanup. Imported originals are protected. The derived volume remains in history with archived status. The earlier selection and survey are unchanged.

## P1 synthetic CPU calibration

For prepared P1 data use `wedge import PROJECT BUNDLE` and copy the returned revision ID. The original template and JSON protocol remains supported. With the qualified tools installed, these commands use the same alignment and reconstruction checks.

```bash
wedge job align --backend imod --help
wedge job align --input "$PREPARED_ID" --backend imod --method global-fiducials --binning 1
wedge job reconstruct --input "$ALIGN_JOB" --backend imod --thickness-px 64
wedge job reconstruct --input "$ALIGN_JOB" --backend relion --thickness-px 64
wedge compare . "$IMOD_REVISION" "$RELION_REVISION"
```

Set the shell variables to the printed IDs or job number from the preceding step. Only P1 uses the prescribed 31 views, 10 Å/px, vertical axis and known landmarks. Additional binning, CTF correction and dose weighting are unsupported. IMOD 5.1.12 uses a weighted reconstruction. RELION 5.1.1 double uses unweighted real-space backprojection. See the [input contract](input.md) for the calibration assumptions.

Before clearing an output, review `source_jobs` and `tracked_by` in the preview. A later import can name the browsing copy or the managed file as its source. In that case Wedge keeps the file, even if the import is hidden or has only a saved definition. Export edited files to a separate location before import if the original job will be cleared.

Each saved import records the complete absolute source file list, including assets identified by a measured JSON record. It protects those paths from cleanup even while the record is offline. For an intentionally moved source, submit a new direct import with the new asset root and the original digest.

If a coordinator exits after creating a folder and before its job record commits, the unregistered folder cannot be used as an input. Check `wedge job list --json` and preserve that directory for inspection. Repeat the original submission with a different, unused explicit output such as `--output Import/recovered`. The catalog still assigns the next number.

## Measured CPU processing

Use the [adapter guide](adapters.md) for preparing TS_1, checking installations and launching the measured alignment and both readers. For either P1 or measured outputs, `wedge compare . 3 4` reads IMOD job 3 and RELION job 4 in the current project. Use `3@1` to select a specific successful attempt. The two jobs must share the exact same alignment revision. A matching series name does not establish that identity.
