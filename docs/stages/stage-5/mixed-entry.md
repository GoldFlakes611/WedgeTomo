# Reuse an IMOD patch fit from the mixed study

Use this walkthrough if you have a completed [Stage 4 mixed demonstration](../stage-4/mixed.md). The measured series and its alternative reconstructions stay in the project. This example takes the existing synthetic `asym` alignment, recovers its native IMOD 5.1.12 files and adds an independently inspected intake. No native program runs.

If you only have the release archive, use the [nine-view example](../../../STAGE_5_UBUNTU_QUICKSTART.md#transfer-a-native-result-to-a-second-project). The archive includes synthetic metadata and the P1 backup. The large mixed project, measured movies and third-party programs stay with their owners.

## Choose the original result

Follow [migration and rollback](migration.md#upgrade-a-project) on a separate restore. Activate the new environment and run from the unpacked 0.5.0 directory. Set `WORK` to the private directory used for migration. Its `copy` subdirectory should be the restored project. Use fresh names for each output below.

The original mixed demonstration uses job 11 for the synthetic patch fit. Check the job number against the `asym-patch.json` task in your demonstration folder. If you used a different order, change the job directory in the selection below. Do not use the batch summary, a later selection or a reconstruction as the source.

~~~bash
set -e
copy="$WORK/copy"
wedge metadata project "$copy" > "$WORK/before.json"
python - "$WORK/before.json" > "$WORK/patch.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))["publications"]
job, = [r for r in rows if r["path"].startswith("ScientificJobs/job011/")]
assert job["state"] == "verified"
print(json.dumps(job))
PY
saved=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["path"])' "$WORK/patch.json")
pin=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$WORK/patch.json")
job="$copy/$saved"
wedge metadata field "$job" alignment.transform --series asym --view v30
python scripts/stage5/mixed_entry.py "$job" --sha256 "$pin" --assets "$copy" \
  --output "$WORK/patch" --preview
~~~

The preview verifies the selected job, acquisition ledger and native archive. It lists the file sizes and includes a 64 KiB upper bound for the new ledger. Check `storage.shortfall_bytes` before each copy. The recovered example uses about 31 MiB. Importing and linking each keep an additional managed copy. Retain the original job and its assets.

## Recover and inspect the package

~~~bash
python scripts/stage5/mixed_entry.py "$job" --sha256 "$pin" --assets "$copy" \
  --output "$WORK/patch"
ledger="$WORK/patch/intake.json"
wedge intake inspect "$ledger" > "$WORK/assessment.json"
python - "$WORK/assessment.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
assert report["status"] == "verified" and report["stage"] == "fitted"
assert len(report["views"]) == 32 and len(report["selected"]) == 31
assert report["eligible"] == ["apply-geometry"]
print(report["applied"], report["estimated"], report["blocked"])
PY
wedge intake preview "$copy" "$ledger" > "$WORK/preview.json"
python -c 'import json,sys; print(json.load(open(sys.argv[1]))["storage"])' "$WORK/preview.json"
~~~

The package contains `raw.mrc`, 23 native partners and a new exposure ledger. It omits the intermediate prealigned image. The stack contains unweighted motion-corrected sums. The tilt alignment is estimated, with 16 patch tracks across 31 selected projections. Its geometry has yet to be applied. The ledger records the SHA-256 of the original job and the full acquisition order. The example accepts only this synthetic profile. For independent data supply the [native files and ledger for your own acquisition](entries.md#supply-the-native-partners).

## Publish, transfer and check the coordinates

Use the preview receipt only after reviewing the location, storage and decisions. This adds one job to the **restored** project. The second project has its own identifiers. The commands use the current file locations. For files that have already moved, use [explicit links](transfer.md#link-moved-assets).

~~~bash
receipt=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$WORK/preview.json")
wedge intake execute "$copy" "$ledger" --expect "$receipt" > "$WORK/added.json"
readback=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata_snapshot"]["path"])' "$WORK/added.json")
digest=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata_snapshot"]["sha256"])' "$WORK/added.json")
result="$copy/$readback"
wedge project create "$WORK/recipient"
wedge metadata import "$result" --sha256 "$digest" --assets "$copy" \
  --project "$WORK/recipient" --preview
~~~

If the receiver has enough space and the bindings match, publish there. Confirm all three stages in the same shell.

~~~bash
wedge metadata import "$result" --sha256 "$digest" --assets "$copy" \
  --project "$WORK/recipient" > "$WORK/received.json"
received=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["metadata_snapshot"]["path"])' "$WORK/received.json")
local_job="$WORK/recipient/$received"
wedge metadata field "$local_job" series.exclusion --series asym --view retake
wedge metadata field "$local_job" acquisition.prior_dose --series asym --view v05
wedge metadata field "$local_job" qc.metrics --series asym
wedge metadata field "$local_job" optics.defocus_u --series asym --view v30
python - "$WORK" <<'PY'
import json, sys
from pathlib import Path
from wedgetomo import snapshot

work = Path(sys.argv[1])
def load(name, folder):
    doc = json.loads((work / name).read_text())
    row = doc.get("metadata_snapshot", doc)
    data = snapshot.read(work / folder / row["path"], expected=row["sha256"])
    return data.members["asym"]

old = load("patch.json", "copy")
for member in (load("added.json", "copy"), load("received.json", "recipient")):
    assert member.included == old.included and member.metrics == old.metrics
    current = {v.id: v for v in member.views}
    worst = 0.0
    for v in old.views:
        other = current[v.id]
        assert other.prior_e_A2 == v.prior_e_A2 and other.exclusion == v.exclusion
        if v.id in old.included:
            for point in ((287.75, 242.75), (180, 302.625), (255.5, 255.5)):
                p, q = v.transform.forward(*point), other.transform.forward(*point)
                worst = max(worst, *(abs(a-b)*4 for a,b in zip(p,q)))
    assert worst <= 1e-10
    print(len(member.included), "views, maximum coordinate difference in Å", worst)
PY
~~~

The fifth acquisition was rejected. Its 2 e⁻/Å² still brings the dose before `v05` to 10 e⁻/Å². Coordinates are zero-based pixels, X toward increasing column and Y toward increasing stored row, on a 4 Å grid centered at (255.5, 255.5). Check the reported residuals in nm for all 496 observations. The native package alone does not supply the Warp defocus estimates, gain settings or motion trajectories. The imported defocus field should be missing. Use the original snapshot when you need its full history.

The recovered package and its new ledger are independent of the project after publication. Keep them for another transfer or remove your disposable example files when finished. Keep the sealed backup and original study. For a later correction use [an explicit previous revision](transfer.md#revise-a-native-package).
