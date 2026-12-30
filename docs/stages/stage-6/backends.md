# Discover a setting and replay an operation

Use `wedge science catalog` offline to read the native option inventory. Use `wedge science discover` on the processing host for executable profiles and actual build readiness. Publication still depends on the input revision, available resources, worker evidence and scientific checks. A native switch can appear in the inventory without being available for execution.

For AreTomo3, follow [the fitting and reuse guide](aretomo.md) to compare global and local alignment, inspect rejected views and reconstruct from the same saved fit.

The [Warp guide](warp.md) covers motion, dose, optical fitting, alignment wrappers and reconstruction. Its worked example sends one Warp-prepared stack to IMOD and AreTomo3 independently. See the [profile table](matrix.md) for input roles, products and hardware requirements.

The [RELION guide](relion.md) distinguishes native reconstruction and motion from delegated CTFFIND, IMOD and AreTomo2 processing. Its example replays an unweighted tomogram from calibrated STAR projections.

## Find a command or option

```bash
wedge science catalog --package IMOD --tool tilt --coverage common --human
wedge science catalog --package WarpTools --tool fs_motion --coverage advanced --human
wedge science catalog --package WarpTools --tool create_settings --option o --human
wedge science catalog --package AreTomo3 --tool AreTomo3 --option kV --human
wedge science catalog --package RELION --tool reconstruct_tomogram --option w --human
wedge science discover --profile imod.tilt
wedge science schemas
```

Leave off `--human` for JSON. Names and aliases are case sensitive. Omit the leading dashes. In `wedge.backend-catalog/1` the key consists of package, build, tool and option. Each row records the native value type, defaults, units, limits, dependencies, exclusions, overrides, resources, products, actual engine, support limits, source references and intended checks. Null means omitted, unknown or dependent on other inputs. Read the limits before choosing a value. A profile's own build, defaults, required role and outputs apply only within its stated scope. For example, AreTomo3 global fitting also makes a volume. Its pinned stack-only comparison suppresses optical fitting with a special engine setting. A physical acquisition voltage remains mandatory in the input history. Turning correction off alone can still leave estimation active.

Common options require native comparison and replay. Advanced entries require delivery checks and representative interaction tests. Experimental modes, undocumented behavior without approval and exclusions carry explicit limits. A restriction can apply to only part of an option. For example, Warp frame CTF grids with a temporal dimension above one are experimental. The ordinary single-plane form stays in the inventory. Check the support and evidence fields for a particular build. The checks field describes intended verification. Read the unfiltered catalog’s `restrictions` array for the experimental and undocumented register, including special values on otherwise ordinary options. A coverage filter matches the primary classification only.

## Read the evidence for a setting

`wedge science coverage` reads a separate, versioned report bound to the installed catalog. Use the same spelling, filters and aliases as `catalog`. Run it without filters for all four package summaries, actual engine routes and the 1,453 individual entries. Use a single setting to distinguish a parser check, a measured calculation, a limited mode and an unavailable worker.

```bash
wedge science coverage --package IMOD --tool alignframes --option ad --human
wedge science coverage --package WarpTools --tool fs_ctf --option grid --human
wedge science coverage --package AreTomo3 --tool AreTomo3 --option CorrCTF --human
wedge science coverage --package RELION --tool motioncorr_runner --option use_motioncor2 --human
```

In `wedge.backend-coverage/1`, a delivery means the pinned parser or manager received the intended setting. A link to an operation measurement does not establish the independent effect of every option in that operation. `measured` counts entries with at least one linked measurement. `delivered` counts stable options received by the indicated parser, manager or worker. `parser_only` can apply to the changed value in a measured operation. `handoff_only` flags an unverified external worker. For traceability, `register_id`, the one-based `line` and the package's `register_sha256` identify the corresponding local qualification record. The archive contains the report and guides. Raw qualification runs stay in the research workspace. For example, the RELION manager sent MotionCor2 commands, but the native worker pixels and GPU activity have no qualification. See the [per-engine results](qualification.md) before enabling a mode.

## Interpret a quality measurement

`wedge science qc-fields` reads definitions. It needs neither an installed instrument program nor a project. Use a profile to find field IDs. Add `--field` for a specific source, unit, population and caveat. For the actual values, open the result identified in the definition. Different operations can use different array orders and units.

```bash
wedge science qc-fields --profile relion.motion --human
wedge science qc-fields --profile relion.motion --field relion-motion.movies.native_accum_motion.total
wedge science qc-fields --profile relion.ctffind5 --field relion-optics.estimates.fit.phase_rad --human
```

The Python calls below return the same reports as the JSON commands. Use `model_dump(mode="json")` to get ordinary JSON values or `model_dump_json(indent=2)` to write the complete report. `wedge science schemas` includes the two models `CoverageReport` and `QualityReport`. The QC dictionary format is `wedge.qc-fields/1`.

```python
from wedgetomo import backend_coverage, backend_quality

coverage = backend_coverage.discover(
    "RELION", tool="motioncorr_runner", option="use_motioncor2"
)
print(coverage.options[0].verdict)
field = backend_quality.discover(
    "relion.motion", field="relion-motion.movies.global_path_A.total"
)
print(field.fields[0].id, field.fields[0].unit)
```

For a new native result, use `wedge science native-result PROJECT PUBLICATION SERIES PROFILE`. Read the report with its ordered views, dose history, excluded sections and actual worker. Use `--audit` to check the native archive and device evidence when present. For an older profile, follow the dictionary's location in the task, fitted model or published member. A missing value, a disabled measurement, a native placeholder and a measured zero have different meanings.

## Check a partial native configuration

Save the following as `draft.json` in a new working directory.

```json
{
  "format": "wedge.native-settings/1",
  "package": "WarpTools",
  "build": "2.0.0dev41",
  "tool": "create_settings",
  "parameters": {"angpix": 1.7, "bin_angpix": 3.4, "o": "scene.settings"}
}
```

```bash
wedge science settings draft.json
```

The canonical output name is `output`. The derived base-two binning exponent is 1. Supplying `bin` too is an error. Use JSON numbers, booleans and arrays for numeric values, switches and lists. Repeated options take an array of occurrences. Provide paths as individual strings. The offline draft checks types, listed numeric constraints, some command interactions and aliases. It never opens a named input, parses a shell string or starts a job. Review remaining dependencies and file-dependent limits in the result. Defaults describe the native baseline before overrides. `executable` is always false. For processing, choose a qualified profile and its typed parameters below.

For EER, a positive `eer_groupexposure` overrides `eer_ngroups`. Supply a positive total `exposure` in e⁻/Å². WarpTools divides two double-precision numbers and rounds up. In this build 2.1 divided by 0.3 is just over seven, so the effective group count is **eight**. The settings XML stores −8. An exact group count still requires checking that every original frame is included before using a grouping.

## Try a synthetic project

Run from the extracted source tree in an installed environment. This creates one small project with two synthetic alignments and no detector images. Use an empty location. Preserve the printed directory if you want to inspect the results later.

```bash
work=$(mktemp -d)
echo "$work"
export WEDGE_HOME="$work/personal"
python scripts/stage4/service_demo.py "$work/example"
cd "$work/example"
wedge science preview project forward-request.json --human
wedge science recipe project forward-request.json > forward-recipe.json
wedge science replay project forward-recipe.json --save > saved.json
batch=$(python -c 'import json; print(json.load(open("saved.json"))["batch"])')
wedge science status project "$batch" --human
wedge science resume project "$batch" --human
```

The [science service guide](../stage-4/services.md) covers cancellation, retry, logs and reconciliation. Use a fresh file for every saved recipe. Shell redirection can truncate an existing file. Each replay creates new jobs. To continue interrupted work use the existing batch ID.

## Try a native IMOD CPU reconstruction

Start again at the extracted source root with the qualified IMOD CPU build available. The [CPU guide](../../ubuntu-cpu.md) describes the installation. The example uses the Stage 5 nine-section synthetic alignment. It omits the retaken exposure and retains its dose. The installed service copies and verifies the working input before launch.

```bash
work=$(mktemp -d)
echo "$work"
export WEDGE_HOME="$work/personal"
wedge project create "$work/project"
python scripts/stage5/entry_demo.py "$work/example"
cd "$work"
wedge intake preview project example/original/intake.json > intake-preview.json
receipt=$(python -c 'import json; print(json.load(open("intake-preview.json"))["receipt"])')
wedge intake execute project example/original/intake.json --expect "$receipt" > imported.json
python - <<'PY'
import json
from pathlib import Path
item = json.loads(Path("imported.json").read_text())
assert item["state"] == "succeeded"
request = dict(
    format="wedge.science-request/1",
    profile="imod.tilt",
    inputs=[dict(series="signed-angles", pins=dict(alignment=item["revision"]))],
    parameters=dict(thickness_px=36),
)
Path("tilt.json").write_text(json.dumps(request))
PY
wedge science preview project tilt.json --human
wedge science recipe project tilt.json > tilt-recipe.json
wedge science replay project tilt-recipe.json > result.json
python -c 'import json; print(json.load(open("result.json"))["state"])'
```

Check the preview's `storage` section in JSON for shared bytes, retained outputs, writable browsing copies, private scratch space and any shortfall. Both profiles run one series at a time. The IMOD example requests one thread, 1536 MiB host memory and no GPU. It records the ordered eight views, CPU build, 36-pixel depth, linear backprojection, disabled cosine stretch and no CTF or dose weighting. Check the published volume against the native output in the job folder. Native axes X,−Z,Y become X,Y,Z in the published map.

## Python and migration

```python
from pathlib import Path
from wedgetomo import backend_catalog, backend_recipe, backend_settings, requests, services

root = Path("project")
row = backend_catalog.discover("IMOD", tool="tilt", option="THICKNESS")
query = requests.read(Path("tilt.json"), requests.Request)
preview = services.preview(root, query)
plan = backend_recipe.prepare(root, query)
with Path("new-recipe.json").open("x") as stream:
    stream.write(plan.model_dump_json(indent=2))
loaded = requests.read(Path("new-recipe.json"), backend_recipe.Recipe)
batch = backend_recipe.replay(root, loaded, save=True)
```

Existing `wedge.science-request/1` files still use their original schema. Preview them with the current build before creating a new recipe. No database migration is required for the new catalog. For older projects follow the [backup and migration guide](../stage-5/migration.md). A backend recipe binds the project, selected revision, inputs, command arguments, controls, runtime and relevant catalog hash. It contains no bulk pixels. Explicit export resolves native controls from the original metadata. Replay re-derives them from the request and compares before dispatch. A newer selection with the same name cannot redirect the saved job. After build or input changes inspect the new preview and make a new recipe. A recipe alone cannot move data between projects.

The CLI reports invalid or ineligible requests and changed recipes on stderr in `wedge.science-error/1` and exits 1. A completed replay with failed, partial or cancelled work exits 2. A successful save or run exits 0. Record the batch ID and check its state before retrying.

See [IMOD controls and saved results](imod.md) for seeded tracking, local fits, optical processing and measured GPU limits.

## Diagnose a missing or changed build

Run discovery from the same environment and account that will start the job. For a GPU profile inspect the launcher and the worker separately. For a delegated job check the manager, its helper programs and the actual processing binary. Preserve the original recipe for comparison.

~~~bash
wedge science discover --profile relion.ctffind5 > runtime.json
python - <<'PY'
import json
with open("runtime.json") as stream:
    profile, = json.load(stream)["profiles"]
print(profile["profile"], profile["qualification"])
runtime = profile["runtime"]
for item in runtime["files"]:
    if item["state"] != "verified":
        print(item["name"], item["state"], item["sha256"])
print(runtime["installation"], runtime["device"], runtime["device_detail"])
PY
~~~

| Observation | Action |
|---|---|
| `missing` | Configure the named dependency. Check that the intended environment and the required companion programs are available. |
| `different-build` or `unusable` | Compare the observed identity with the declared binary or library group. Return to the pinned installation. A version string alone cannot qualify a new build. |
| Device `busy` or `unavailable` | Read `device_detail`. Wait for the current user of the board or restore the qualified launcher, profiler and hardware. No CPU substitution takes place for GPU jobs. |
| `UNVERIFIED_BUILD` or `ASSET_UNAVAILABLE` in preview | Resolve the named build or missing input. For transferred jobs, inspect omitted assets and use [verified relinking](../stage-5/transfer.md) when applicable. |
| `INELIGIBLE_MEMBERS` | Inspect each series in the preview. The recipe requires every listed member to be eligible. Keep the original request when creating a smaller study. |
| `STALE_RECIPE` | Reopen the original request, check pins, dependencies, controls and native settings, then save a new recipe to a new file. Preserve the previous snapshot and its history. |

On the test host only one native worker runs at a time. During intake, wait for the active filesystem reservation to clear. Preview shows an estimated peak including private staging and a separate writable view of results. Published input files stay shared. The default disk and host memory reserves are each 1,024 MiB. Set `WEDGE_RESERVE_MIB` and `WEDGE_MEMORY_RESERVE_MIB` in the processing shell to adjust those margins. Keep headroom for the rest of the workstation. Use fewer inputs or a project on a larger local filesystem if a request does not fit. Check job status and follow the [recovery procedure](../stage-4/services.md) after a failure. Wait for worker shutdown and cleanup before reusing the GPU.

## Upgrade from 0.5.0

Use your 0.5.0 shell to finish or reconcile active jobs and take a backup. Preserve original referenced files separately. Choose fresh locations on a local filesystem. Set `PROJECT` to your original project and `WORK` to a new empty directory. Use the same values in both shells.

~~~bash
wedge project backup "$PROJECT" "$WORK/saved"
~~~

In the installed **0.6.0** environment restore the backup as a new project. Check its mode and preview the model upgrade. The catalog requires no project schema change. A project that already supports Stage 5 models keeps its version. A project still on an earlier schema may need the [Stage 5 transitions](../stage-5/migration.md#upgrade-a-project).

~~~bash
wedge project restore "$WORK/saved" "$WORK/copy"
wedge metadata migrate "$WORK/copy" --models --preview
~~~

After reviewing the preview, apply it to the copy. If recovery is requested, use `wedge metadata recover "$WORK/copy"` before retrying. Preserve any reported unresolved publication until it can be checked against a known-good backup.

~~~bash
wedge metadata migrate "$WORK/copy" --models
wedge metadata project "$WORK/copy"
~~~

Verify the original series, revision IDs, exposures, selections, partial jobs and omissions. Preview old requests from that project against the restored pins. Use a fresh receipt and recipe before execution. A build change can affect a built-in operation too. For a single job imported into a different project use the returned local revision, retaining its recorded source lineage.

For rollback, use the original **0.5.0** installation to run `wedge project restore "$WORK/saved" "$WORK/rollback"` to a fresh location. Keep the 0.6.0 copy and all new results separate. Never open it for writing with the earlier client. Preserve the backup until you have verified the restore, native files and external dependencies.
