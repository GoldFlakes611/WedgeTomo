# Upgrade, recover or transfer scientific metadata

## Upgrade a project

Use the prior release to stop or reconcile active work and make a sealed backup. A whole-project backup includes retained managed files and immutable metadata. Unmanaged originals may still be external. Preserve those separately. The project database remains authoritative. Use new local directories for backup and restore. Example commands assume a Stage 4 project at `$PROJECT` and a separate scratch directory at `$WORK`.

~~~bash
wedge project backup "$PROJECT" "$WORK/saved"
wedge project restore "$WORK/saved" "$WORK/copy"
~~~

Use 0.5.0 on the copy. The preview is read-only. Explicit migration checks the existing publications and canonical metadata. An unresolved pending publication needs `wedge metadata recover "$WORK/copy"`. For a missing or damaged closed snapshot, restore a known-good backup before migration. Do not replace a failed publication or edit a database by hand.

~~~bash
wedge metadata migrate "$WORK/copy" --models --preview
wedge metadata migrate "$WORK/copy" --models
wedge metadata project "$WORK/copy"
~~~

| Before | With Stage 5 model support | Project mode |
|---:|---:|---|
| 6 | 9 | Local |
| 7 | 10 | Managed with queue |
| 8 | 11 | Managed with batches |

These transitions keep the job, revision, attempt, view, block and snapshot identities, including alternative and incomplete results. The transaction advances the minimum supported writer without rewriting the scientific records. Repeating it is safe. A Stage 4 writer will refuse schemas 9–11. Existing projects can be inspected at their old schema. Publication of a member with named models automatically upgrades the writer version in the same transaction. A transfer preview reports `metadata.requires_models` for such an input. For older schema 3–5 projects, the original `metadata migrate` command still activates Stage 4 records. Add `--models` to enable the newer writer too.

After an interruption, reopen the project and inspect the version and pending publications before retrying. For rollback use the earlier release to restore the untouched pre-upgrade backup into another new directory. Retain new publications separately. Avoid registering two copies of the same project ID in a single personal registry. Use separate `WEDGE_HOME` locations or restore into a new workspace. Do not run a downgrade by editing version numbers.

## Move a job without the source database

An independent receiver creates a new local revision. It preserves the original identity and input and output relationships in the transfer history. A complete JSON export contains the scientific records, original locators and lossless numerical blocks. It has no bulk image data. Select an empty destination and keep the JSON file for retry. Run from the extracted directory with a fresh `$WORK`.

~~~bash
file=tests/fixtures/stage4-local.wtmd
wedge metadata export "$file" --json > "$WORK/job.json"
wedge project create "$WORK/receiver"
wedge metadata import "$WORK/job.json" --source-format json --project "$WORK/receiver" --preview
wedge metadata import "$WORK/job.json" --source-format json --project "$WORK/receiver"
wedge metadata project "$WORK/receiver"
~~~

Use `--assets DIRECTORY` for a transfer with files. Use the digest of the exact selected input for `--sha256`. A JSON document and a SQLite file have different outer hashes. In Python, use `snapshot.read_json(path)` or `snapshot.from_export(record)`, and `transfer.ingest(project, path, source_format="json")`. Inspect a transferred field with the returned revision and series ID. Missing assets leave the job inspectable. Any mismatching supplied file blocks import. A partial member export cannot replace a complete job. See [models and evaluations](models.md) and [import capacity and recovery](../../../STAGE_5_UBUNTU_QUICKSTART.md#import-capacity-and-recovery).

For files that moved, generate an [asset link document](transfer.md) and verify the selected files under one explicit root. A new revision retains the original provenance, including earlier metadata-only transfers.
