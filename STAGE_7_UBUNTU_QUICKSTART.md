# WedgeTomo 0.7.0 on Ubuntu

Use a local Linux filesystem. Start with the offline example below. [Stage 7](docs/stages/stage-7/qualification.md) adds particle tracking, extraction, averaging, native continuation and M refinement. The [two walkthroughs](docs/stages/stage-7/replay.md) start from raw movies. You can also [link one RELION job](docs/stages/stage-7/particles.md#select-a-native-result) without importing the entire pipeline.

## Install the archive

Put the separate checksum and archive together in a fresh directory outside the checkout. Use Python 3.12 with venv support. Check space on the working disk and any backing drive before extraction. The source distribution includes a synthetic example. Keep native programs, CUDA libraries, trained models and measured inputs separate. For an offline installation export `PIP_NO_INDEX=1` and set `PIP_FIND_LINKS` to a local directory of compatible wheels including build dependencies.

~~~bash
set -e
df -h .
sha256sum -c wedgetomo-0.7.0.tar.gz.sha256
test ! -e wedgetomo-0.7.0
test ! -e env
tar -xzf wedgetomo-0.7.0.tar.gz
cd wedgetomo-0.7.0
sha256sum --check --quiet MANIFEST.sha256
sha256sum --check --quiet docs/stages/stage-4/example.sha256
python3.12 -m venv ../env
. ../env/bin/activate
python -m pip install -c requirements-tested.txt '.[test,detectors]'
python -m pip check
wedge --version
wedge science matrix | diff -u docs/stages/stage-7/matrix.md -
~~~

Expect `0.7.0` and an exact match to the [current build of the Stage 6 profiles](docs/stages/stage-7/matrix.md). The historical Stage 6 table records the earlier WedgeTomo version. Keep the extracted folder for scripts and guides. In a later shell enter it and reactivate `. ../env/bin/activate`.

## Make a project and inspect a reference

This exercise runs the installed CLI and Python without acquiring measured data or starting any native application. Choose a fresh work directory. Keep it until you finish inspecting your results.

~~~bash
work=$(mktemp -d)
export WEDGE_HOME="$work/personal"
project="$work/Pilot"
wedge project create "$project"
wedge sta options --tool tomo_subtomo --name min_frames
wedge sta options --tool refine --mode resume --mpi --name gpu
python - "$work/reference.json" <<'PY'
import sys
from pathlib import Path
from wedgetomo import sta_assets, sta_jobs
sphere = sta_assets.Sphere(frame="apoferritin", box=64, pixel_A=4.0, diameter_A=130.0)
recipe = sta_jobs.request("map-sphere", "TS_1", {}, sphere)
Path(sys.argv[1]).write_text(recipe.model_dump_json(indent=2))
PY
wedge sta preview "$project" "$work/reference.json"
wedge sta run "$project" "$work/reference.json" --output Demo/sphere > "$work/result.json"
rev=$(python -c 'import json,sys; print(json.load(sys.stdin)["revision"])' < "$work/result.json")
wedge sta inspect "$project" "$rev" > "$work/inspection.json"
python - "$project" "$rev" <<'PY'
import sys
from pathlib import Path
from wedgetomo import sta_assets
reference = sta_assets.load(Path(sys.argv[1]), sys.argv[2])
print(reference.name, reference.header.dimensions_xyz, reference.header.sampling_A)
PY
(cd "$project" && wedge job list)
~~~

Look for a 64³ sphere at 4 Å per voxel and one successful job. The reference has no particle observations. To run a saved definition separately use `wedge sta save` followed by `wedge job run NUMBER` inside the project. `wedge sta run` both saves and runs the job. Preserve IDs from this project for follow-up work. A named result folder belongs to a single job.

## Upgrade from 0.6.0

Finish or reconcile active work first. Use a separate copy and the **old executable** for the backup. Run these steps with `old` set to the absolute path of the 0.6.0 executable, `existing` to the original project and `work` to a fresh local directory. Preserve external movies, images, calibrations and target files independently.

~~~bash
"$old" project backup "$existing" "$work/before"
"$old" project restore "$work/before" "$work/copy"
export WEDGE_HOME="$work/upgrade-home"
wedge metadata migrate "$work/copy" --models --preview
wedge metadata migrate "$work/copy" --models
wedge metadata project "$work/copy"
~~~

Inspect the preview before performing the migration. If a publication is pending follow [recovery](docs/stages/stage-5/migration.md). The first saved STA job enables particle and native-file relationships. Existing model projects with schemas 9–11 move to 12–14 according to their execution features. Older clients refuse these versions. Saving a definition can trigger the change even before it runs. Named selections and pose edits retain links to unchanged source rows and image artifacts. Use [trace and export](docs/stages/stage-7/particles.md) to check inheritance and physical units.

For rollback use `"$old" project restore "$work/before" "$work/rollback"` in an independent personal registry. Keep new work in the upgraded copy. To move the upgraded project use the new CLI for backup and restore into another fresh directory, then check the external dependency list and restore or relink missing sources. A [single native job export](docs/stages/stage-7/averaging.md) is for an external consumer. It cannot restore a project history.

## Proceed to measured work

- Configure [qualified native workers and public input paths](docs/stages/stage-7/replay.md). Preview a single step before running it. Preserve the displayed storage requirements and any blocked dependency.
- For [RELION averaging and detector refinement](docs/stages/stage-7/averaging.md), decide whether you have calibrated detector planes, a virtual stack or a 3D particle pair. Only the original views can support a fresh detector fit.
- Use the [M transfer guide](docs/stages/stage-7/m-refinement.md) for Warp sources and species. Use [reconstruction recovery](docs/stages/stage-7/reconstruction.md) for a Stage 6 density.
- For earlier workflows, use the [operation table](docs/stages/stage-7/matrix.md), [local job controls](docs/jobs.md) and [CPU setup](docs/ubuntu-cpu.md). Consult [scope and evidence](docs/stages/stage-7/qualification.md) before interpreting a result.
