# Local projects

Use Python 3.11+ on a local Mac or Linux disk. For 3.12 and 3.13 use the pinned quickstart. The commands here select compatible versions from the declared ranges, including on 3.11. The local registry workflow has run on macOS arm64 and an emulated Ubuntu 24.04 amd64 guest. For the current workstation and native tools use the [Stage 5 quickstart](../STAGE_5_UBUNTU_QUICKSTART.md). The [earlier CPU walkthrough](../STAGE_2_UBUNTU_QUICKSTART.md) records the older guest configuration. Run from the distribution directory. The registry holds paths and project IDs only.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install '.[test]'
wedge --help
wedge doctor
work=$(mktemp -d)
export WEDGE_HOME="$work/registry"
wedge project create "$work/A" --name "First series"
wedge project list
wedge project open "$work/A"
wedge project backup "$work/A" "$work/snapshot" --preview
wedge project backup "$work/A" "$work/snapshot"
wedge project restore "$work/snapshot" "$work/B" --preview
wedge project restore "$work/snapshot" "$work/B"
WEDGE_HOME="$work/fresh" wedge project register "$work/B"
```

Set WEDGE_HOME or use a leading --home DIRECTORY. The default is ~/.wedgetomo. The personal index can be deleted and rebuilt with register. `wedge project detach ID` forgets a path, even when unavailable. Re-registering the same path and ID is idempotent. A different path with that ID requires explicit detachment first, even if the old path is gone. Use only one working copy per ID. Detached copies retain the ID and can diverge in other registries. No synchronization or merge. Projects are addressed by directory independently of registration. Job numbers are local to a project. Project management commands emit JSON. Job commands offer human-readable output and `--json`. Invalid inputs return nonzero. The doctor reports missing optional tools even for inspection-only installs.

Use backup to a new directory on local storage and transfer that entire directory. Restore checks snapshot.json, SQLite integrity, identity, foreign keys, retention and SHA-256 for every retained managed file. Register the restored path. Only transfer trusted snapshots over authenticated channels. Checksums detect accidental damage. Anyone replacing both the data and the checksums can bypass that check. Live databases, copied database files and snapshots are distinct. Never copy live project files as a backup. A destination from an earlier client without a seal or live marker is incomplete. Preserve it and choose a different new directory. Source files are never overwritten. Private staging is excluded from backup. Persisted logs and published evidence travel with the database and objects. External references remain pointers and can be missing on the new host.

The local writer uses flock on .wedge and SQLite rollback journaling with FULL synchronous writes and foreign keys. Schema 1 holds the base project, revisions, jobs and attempts. Schema 2 adds exposures, logs and immutability triggers. Schema 3 adds the scientific catalog, role tables and job folders. See [schema and lineage](catalog.md). Read-only previews migrate an in-memory copy if needed. A write migrates an older supported project transactionally. Back up with the existing installation before upgrades. Restore the backup in a new directory. Preview the [scientific upgrade](stages/stage-4/metadata.md#project-upgrade-and-recovery) there before writing. Scientific results extend schemas 3, 4 and 5 to 6, 7 and 8 respectively. Named model records require schemas 9, 10 or 11. See [Stage 5 migration](stages/stage-5/migration.md) before updating. Older clients cannot open the upgraded schema. Unknown versions are rejected. Use a private local directory, outside sync services and network mounts. macOS checks for a disk device, Linux checks filesystem type. These checks cannot prove the behavior of a remotely backed block device or a cloud sync client. NFS, SMB, object stores, shared clusters, concurrent manual edits and hostile projects are unsupported. Backup waits for database writers and refuses unresolved attempts.

Keep WEDGE_HOME separate from the project. If the registry has a duplicate or malformed entry, choose a new directory for WEDGE_HOME and register each project by path. Never combine registries by hand. The program checks every managed destination against its source digest after the final copy and before marking a snapshot or restore complete. Snapshot contents include execution histories, paths of historical tools and any external audit references you requested. Inspect them before transferring a project to someone else.

Before copying assets, backup reopens the new database and compares its schema, all records and ID counters with the locked source. It checks the database checksum again after copying. A damaged destination must be discarded. Doctor also checks the probes' exit status and rejects conflicting version reports across output streams. Newstack and Tilt rely on the installation's VERSION file and their own usage lines when they report no version themselves. Run the integration tests to qualify an installation.

## Space and recovery

Preview first with the same source and destination paths. The result uses `wedge.project-transfer/1`. All sizes are bytes. The destination must be new and its parent must already exist. In Python use `projects.backup(root, destination, preview=True)` or `projects.restore(backup, destination, preview=True)`. The preview consults the stored inventory. Full file verification still takes place on execution.

The estimated peak includes the database, every retained managed object, closed snapshots and an allowance for journals, directory entries and reports. Restore also charges for editable browsing copies. The staged payload becomes the final payload by directory rename on the destination filesystem. Count it once. A whole backup is independent of the source. A positive `shortfall_bytes` means the copy would cross the configured free-space reserve. Use another local disk or move a [single job snapshot](stages/stage-5/transfer.md) if that meets your needs.

A private staging directory is visible during copying. Leave it alone. The program verifies the copy and finishes rebuilding the job folders before publishing the restored project. Ordinary failures clean up private files. After a crash rerun the same backup or restore from the same source to the same destination. It checks ownership, reclaims the incomplete copy and starts again. If the requested destination already exists, the command refuses to replace it. Check the completed copy with a separate restore or project open. If cleanup reports a path, size and error, resolve that storage error before retrying. Unexpected files stop automatic cleanup. Preserve those files separately.

## Transfer and verification

A project backup copies the consistent database and retained managed objects. Restore rebuilds browsable job folders. Earlier attempts, role bindings and logs remain part of the project. An exported working file is a convenience copy. Back up independent edits separately, then import them as new revisions. For explicit original-path checks use `--track-source` on import. A missing external original and a missing retained object have different consequences. The receiver can use intact managed copies without the original. A missing required managed object prevents the dependent operation.

Use the [populated transfer rehearsal](../STAGE_2_UBUNTU_QUICKSTART.md#rehearse-a-populated-transfer) to test offline restore, exact inventory comparison and optional continuation with fresh native readers.
