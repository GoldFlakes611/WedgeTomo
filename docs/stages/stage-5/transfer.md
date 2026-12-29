# Move a result to another project

A complete job snapshot contains the scientific values, numerical blocks and provenance for all its members. Bulk images and native files travel separately. A receiver can examine a snapshot without a producer, source database or original registry. To move an entire project with its original ID, use [project backup and restore](../../projects.md#transfer-and-verification).

## Receive the metadata first

Use the [installed CLI](../../../STAGE_5_UBUNTU_QUICKSTART.md). Set `JOB` to a closed job.wtmd, `SHA` to its whole-file SHA-256 from the sender and `WORK` to a new working directory. Keep the file and its receipt together. To work with the lossless JSON export, use `--source-format json` on links and import and the digest of that JSON file. Never use a single-member inspection as the transfer file.

~~~bash
wedge metadata validate "$JOB" --sha256 "$SHA"
wedge metadata links "$JOB" --sha256 "$SHA" > "$WORK/links.json"
wedge project create "$WORK/receiver"
wedge metadata import "$JOB" --sha256 "$SHA" --project "$WORK/receiver" --preview
wedge metadata import "$JOB" --sha256 "$SHA" --project "$WORK/receiver" > "$WORK/received.json"
wedge metadata project "$WORK/receiver"
~~~

A local job number may already exist. Each successful import creates a separate job, attempt and revision. Provenance records the original project, job, attempt and revision, each later transfer, pinned dependencies, calculations, outputs, selection and missing members. The recorded commands remain historical evidence. Missing pixels remain unavailable. Inspect [fields and QC definitions](fields.md) by local revision and series, or use the [independent reader](models.md) directly on the job file.

`wedge metadata project` lists the publication index and checks each snapshot file's availability. To read the model records, specify `--revision` and optionally `--series`. Use `wedge metadata validate` for an explicit check of a transferred snapshot file. [Backup and restore](../../projects.md#transfer-and-verification) check the complete project's scientific records and retained assets.

Repeated Python previews can reuse a successful check while the project, managed files, dependencies, installed readers and request remain unchanged. Storage headroom and runtime readiness are checked again. Results are kept only in that process. A new CLI invocation starts fresh. Job submission, execution and publication independently verify their required inputs.

## Link moved assets

The editable `wedge.asset-links/1` document has an `origin` with the original four source identifiers and a `files` array. Each row has `role`, `sha256` and `path`. Change only the path to the new **relative file path** under one directory. Use forward slashes. Supply complete ordinary files. The receiver never searches adjacent folders. File roles separate distinct views and corrected branches even when their bytes agree. Two series with the same role and identical calibration may share one file.

Generate the list from the sender’s job when available. A later transfer also lists its own generated records. Remove rows for files you cannot supply. An explicitly listed file must exist and match the original digest and any recorded size. Unlisted portable references still use their stored paths under the chosen root. Unresolved references need an explicit link. Keep the original scientific record and the complete native partners for downstream use. A damaged or misassociated file blocks the import. Missing inputs may block a scientific operation even when inspection is available.

Set `FILES` to the directory with the moved files. These commands link assets to the **receiver’s** first, metadata-only snapshot. They leave it inspectable and publish a new revision. The same links can instead accompany the original job in one import.

~~~bash
first=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata_snapshot"]["path"])' "$WORK/received.json")
partial="$WORK/receiver/$first"
links="$WORK/links.json"
link_sha=$(sha256sum "$links" | cut -d' ' -f1)
partial_sha=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata_snapshot"]["sha256"])' "$WORK/received.json")
wedge metadata import "$partial" --project "$WORK/receiver" --sha256 "$partial_sha" \
  --assets "$FILES" --relink "$links" --relink-sha256 "$link_sha" --preview
wedge metadata import "$partial" --project "$WORK/receiver" --sha256 "$partial_sha" \
  --assets "$FILES" --relink "$links" --relink-sha256 "$link_sha" > "$WORK/linked.json"
~~~

Check the preview’s bindings and shortfall before execution. It reports each state and digest and the project growth estimate. The import copies verified assets into receiver-managed storage. A supplied link digest pins the exact editable document, including whitespace. The recipe also pins the source digest, link digest and verified inventory on launch and retry. Private absolute paths stay in the local recipe. Published scientific settings include the link digest. Check eligibility with the new revision before using a reconstruction or correction. An old revision and any consumers keep their original choices.

Python exposes the same service. Use pathlib paths and write the template to a fresh file before editing it.

~~~python
from wedgetomo import transfer

table = transfer.links(job, expected=sha)
with links.open("x", encoding="utf8") as output:
    output.write(table.model_dump_json(indent=2))
# After choosing relative paths and checking the resulting document
preview = transfer.ingest(receiver, job, expected=sha, assets=files, relink=links, preview=True)
result = transfer.ingest(
    receiver, job, expected=sha, assets=files, relink=links,
    relink_sha256=preview["metadata"]["relink_sha256"],
)
~~~

An intake export reconstructs the original package names, even after a change of storage paths. Use [the entry export procedure](entries.md). A changed transform, calibration, image or setting is a new scientific input. A relink can never substitute a changed file.

## Revise a native package

Keep both sets of native files. Update the intake ledger with the new file digests, units, settings and any changed view evidence. Inspect it and resolve scientific contradictions first. Supply the earlier **local intake revision** as `PREVIOUS`. If you received the package by metadata transfer, use the local revision of that transfer. Its original producer must be an intake for the same series. Preview reports the exact local revision and its publication digest.

~~~bash
wedge intake inspect "$LEDGER" --assets "$FILES"
wedge intake preview "$PROJECT" "$LEDGER" --assets "$FILES" --previous "$PREVIOUS" > "$WORK/revision.json"
receipt=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$WORK/revision.json")
wedge intake execute "$PROJECT" "$LEDGER" --assets "$FILES" --previous "$PREVIOUS" --expect "$receipt"
~~~

Use `intake.preview(..., previous=revision)` and `intake.ingest(..., previous=revision, expected=receipt)` in Python. A corrected intake pins its parent by revision and SHA-256. Its new job, reader settings, ledger, assets, attempt and snapshot are independently available. Existing consumers retain their exact inputs. Reusing a receipt after changing the ledger or the selected parent fails.

The CLI requires an explicit previous revision when the same native profile and series have changed at an already imported ledger path or the same set of sidecar paths. It cannot infer that a renamed and edited package belongs to an earlier intake. Supply the previous revision whenever you revise a package, even if you also moved the files. Use separate ledgers and directories for unrelated acquisitions that share a series label.
