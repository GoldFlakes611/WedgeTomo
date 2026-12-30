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
