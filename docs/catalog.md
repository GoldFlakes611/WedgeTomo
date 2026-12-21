# Scientific revisions and input roles

The schema 3 project extends the original SQLite catalog. A new scientific job uses a versioned `wedge.job/1` configuration. Run the service example from a checkout or an extracted package with a Wedge installation. Choose a fresh local directory for the exercise.

```bash
D=$(mktemp -d)
python scripts/miniature.py "$D/files"
wedge --home "$D/personal" project create "$D/project"
python - "$D" <<'PY'
import sys
from pathlib import Path
from wedgetomo import jobs, runner, series, storage
from wedgetomo.recipes import Recipe
d = Path(sys.argv[1]).resolve()
root = d/"project"
def run(c):
    number = jobs.create(root, c)["job"]
    result = runner.run(root, number)
    assert result["state"] == "succeeded", result
    return result["revision"]
def read(name):
    source = d/"files"/name/"series.json"
    return run(Recipe(kind="import",parameters={
        "type":"tilt-series", "source":str(source),
        "assets":str(source.parent),"sha256":storage.digest(source)}))
a, b = read("A"), read("B")
selection = run(Recipe(kind="exclude",pins={"series":a},
                       parameters={"ids":["v2"],"reason":"contamination"}))
survey = run(Recipe(kind="collect", pins={"member.0000":selection,"member.0001":b},
                    parameters={"name":"survey"}))
print(series.describe(root,survey)["metadata"])
PY
```

Expect members A with v4, v1, v3 and B with v4, v2, v1, v3 in that order. The first two A views have equal angles. Each view belongs to its series. These miniature files test identity and storage only. The identity transforms and associated test volumes provide no evidence about a reconstruction algorithm.

## What is pinned

* Every input is a revision UUID. Numbered `member.0000`, `member.0001` and subsequent roles preserve collection order independent of dictionary order. Membership must be dense, nonempty and distinct by series ID. Supply the prior collection as `previous` to publish an updated version with the same name. Other series can keep exactly the same revision.
* To exclude views, pin `series` and provide the subset of currently included IDs to remove and a reason. At least one view must remain. The new selection records its prior revision, prior membership and reason, and inherits acquisition order, calibration, dose and CTF estimates, transforms and applied corrections by ID. Earlier volume results stay with their original selection.
* To revise a source, import the changed external file as a new job, pin the old revision as `previous` and supply a reason. The type and series label must agree. The declared relationship records the operator's intent. It does not prove an identical physical specimen. A repeated run of the original import still checks the original SHA-256.
* An imported measured v1 alignment may have associated volumes. `extract-volume` pins the alignment and projects one such file by zero-based index into a separate tomogram revision. There is no new reconstruction. The `link` operation checks the independently chosen `volume`, `reference` and `mask` roles, including the exact reference pinned at mask import. The reference must fit in the volume. Dimensions of mask and reference agree, with matching sampling, axes and origin. No alignment, threshold or particle search is implied.

## Catalog, history and recovery

The `job_roles` and `attempt_roles` tables have separate foreign keys. The primary input and parent columns remain single navigation hints. Read the complete role set before using data. A published collection is one immutable revision with many separately pinned members. The dependencies view includes both primary and secondary edges. Each attempt can publish one new revision with multiple files. To create independent revisions, use separate jobs or attempts.

The `catalog` row pins the exact bytes of record.json. Measured v1 imports keep the input JSON byte for byte, including whitespace. Other imports keep the original map alongside a generated record. The catalog seal covers the attempt's original serialized request and plan, log, output metadata, folder assignment, roles and artifact identities. It detects accidental inconsistency. It is not a signature against a writer controlling the database. The storage contract assumes a trusted local filesystem and cooperating writers. The authoritative files live under objects. A tracked external path is an optional audit of an original. Normal downstream work requires intact managed copies, and can continue after the external copy disappears.

Use `wedge revisions PROJECT REVISION` for historical inspection. The reader checks the original sealed fields without replacing defaults or regenerating commands. A damaged or cleared artifact remains in history with its availability state. Eligibility for a new job requires a supported profile, compatible roles, and all retained ancestors verified again. A generic measured record can be readable even if there is no supported backend operation for its geometry. P1 jobs still use the original formats and numerical checks. They cannot consume measured data.

For an upgrade, keep the sealed original backup. Restore into an empty destination using `wedge project restore SNAPSHOT NEW_PROJECT`. The loader verifies the exact database digest, membership and retained files before migration. Opening a live project upgrades it in place under its project lock. Version 1 first receives the original science tables. Version 2 receives four empty tables, indexes, triggers and a dependency view in a transaction, without reserializing any previous rows. A crash rolls back incomplete DDL. Older clients cannot open version 3. The P1 transfer verifier compares the original table inventory to the destination allowing only the added empty tables and version change on a v2 restore.

Use status and reconcile after interruption before retrying. Uncommitted files can remain in private runs or objects after interruption. They never become inputs and are excluded from backups. Never edit or delete those directories manually. Clear previews include descendants and job consumers. Imported originals and derived tomograms with pinned consumers are protected. Hiding a job preserves every attempt and pin.
