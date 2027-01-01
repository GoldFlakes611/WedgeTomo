# WedgeTomo 0.6.0 on Ubuntu

Use this release to look up settings for IMOD, WarpTools, AreTomo3 and RELION, check which workers are available, and run a pinned recipe. Start with the offline example below. The [operation table](docs/stages/stage-6/matrix.md) lists input roles and products. The [qualification guide](docs/stages/stage-6/qualification.md) explains what the measurements support.

## Install the archive

Start in a new directory on a local filesystem outside the checkout. Put the archive and its separate SHA-256 file together. Use Python 3.12. For an offline install set `PIP_NO_INDEX=1` and `PIP_FIND_LINKS` to a directory of compatible wheels for the pinned dependencies and build tools. Allow additional space for projects. The archive includes synthetic inputs and a historical calibration backup. Native applications, measured data, CUDA drivers and vendor software are separate.

~~~bash
set -e
sha256sum -c wedgetomo-0.6.0.tar.gz.sha256
test ! -e wedgetomo-0.6.0
test ! -e env
tar -xzf wedgetomo-0.6.0.tar.gz
cd wedgetomo-0.6.0
sha256sum --check --quiet MANIFEST.sha256
sha256sum --check --quiet docs/stages/stage-4/example.sha256
python3.12 -m venv ../env
. ../env/bin/activate
python -m pip install -c requirements-tested.txt '.[test,detectors]'
python -m pip check
wedge --version
wedge science matrix | diff -u docs/stages/stage-6/matrix.md -
~~~

Expect version `0.6.0` and no difference in the table. Keep the extracted directory and environment together for the examples. From that directory in a new shell, use `. ../env/bin/activate` again.

## Look up one setting and one measurement

These commands read the installed records without opening a project. Remove `--human` to get versioned JSON. The catalog describes the native option. Coverage reports the extent of testing and restrictions. QC definitions explain how to interpret a value in a result.

~~~bash
wedge science catalog --package RELION --tool reconstruct_tomogram --option lambda --human
wedge science coverage --package RELION --tool reconstruct_tomogram --option lambda --human
wedge science qc-fields --profile relion.motion --field relion-motion.movies.native_accum_motion.total --human
wedge science discover --profile relion.tomogram
~~~

RELION's Fourier penalty has a native default of 10. Check the [solver warning](docs/stages/stage-6/relion.md#weighting-and-sampling) before using it. The motion total in the worker log uses detector pixels despite its label. Use the calibrated path in Å for physical comparisons. A missing program in discovery is expected on a reader-only installation.

## Save a recipe without processing images

This creates a small two-series study. Keep the printed workspace name. It contains the project, its registry and a request for the selected alignments. The preview is read-only. Saving a batch creates jobs without starting the calculations.

~~~bash
work=$(mktemp -d)
echo "$work"
export WEDGE_HOME="$work/personal"
python scripts/stage4/service_demo.py "$work/study"
root="$work/study/project"
request="$work/study/forward-request.json"
wedge science preview "$root" "$request" --human
wedge science recipe "$root" "$request" > "$work/plan.json"
wedge science replay "$root" "$work/plan.json" --save > "$work/saved.json"
batch=$(python -c 'import json,sys; print(json.load(sys.stdin)["batch"])' < "$work/saved.json")
wedge science status "$root" "$batch" --human
wedge science resume "$root" "$batch" > "$work/completed.json"
wedge science status "$root" "$batch" --human
~~~

Expect two eligible series and a successful batch. A recipe binds the selected revisions, commands, controls and runtime. Replaying it creates a new batch. To continue an existing one, use its batch ID. Keep a failed or partial attempt for [inspection and recovery](docs/stages/stage-4/services.md). The [backend guide](docs/stages/stage-6/backends.md) includes the same workflow in Python, drift diagnostics and migration steps.

## Run on an equipped host

Each example starts in the extracted source directory. Use a new output directory per run. The project and work directory need space for inputs, separate worker staging and retained products. Check every preview, including the peak and free-space reserve. Run one study at a time on the qualified workstation. Stop when a dependency or resource check fails and resolve the reported cause.

| Goal | Start here |
|---|---|
| Track seeded beads and apply a local fit on CPU | [IMOD 5.1.12 example](docs/stages/stage-6/imod.md#track-beads-and-apply-a-retained-local-model) and [CPU programs](docs/ubuntu-cpu.md) |
| Run a known 21-view STAR reconstruction on CPU | [RELION example](docs/stages/stage-6/relion.md#try-a-reconstruction) and [per-worker setup](docs/stages/stage-6/relion.md#set-up-the-pinned-programs) |
| Use motion, film CTF or tilt operations | [WarpTools guide](docs/stages/stage-6/warp.md) and [launcher setup](docs/stages/stage-4/warp.md) |
| Reconstruct from a saved alignment | [AreTomo3 fit and reuse](docs/stages/stage-6/aretomo.md) and [launcher setup](docs/stages/stage-4/geometry.md) |
| Verify actual CUDA work | [Observer and device guide](docs/stages/stage-4/gpu.md) |

### Two independent fits from one stack

Use the WarpTools 2.0.0dev41 launcher and worker, IMOD 5.1.12 CPU tools, AreTomo3 2.2.2 launcher and executable, the qualified observer and a free GPU. The measured host was Ubuntu 26.04.1 under WSL 2 with an 8 GiB RTX 2080. The operation requires the pinned builds. A CPU-only system can inspect a completed study. The script checks admission for all four operations before creating the project.

~~~bash
trial=$(mktemp -d)
echo "$trial"
export WEDGE_HOME="$trial/personal"
wedge science discover --profile warp.motion
wedge science discover --profile imod.patch
wedge science discover --profile aretomo3.fit
python -I scripts/stage6/coordination.py "$trial/direct"
python -I scripts/stage6/coordination.py --check "$trial/direct"
~~~

Open `$trial/direct/summary.json`. Expect `verified` true, `alignment_wrappers` false, 31 ordered views, one excluded retake and identical input publication IDs for `jobs.patch` and `jobs.fit`. The two programs fit independently. The AreTomo3 job also estimates CTF at the acquisition voltage and reconstructs a volume with CTF correction off. Check the actual programs, marker errors and recorded device work. The second command reopens the stored observations without launching a producer. Keep the project, requests and recipes together.

For the distinct wrapper paths, use [the delegated recipes](docs/stages/stage-6/warp.md#run-a-wrapper-on-the-same-stack) with `direct="$trial/direct"`. To reuse the direct AreTomo3 fit, use [the saved SART example](docs/stages/stage-6/aretomo.md#reconstruct-again-from-the-saved-fit) with `PROJECT="$trial/direct/project"`, `SERIES=asym` and `FIT` set to `jobs.fit.publication`. Export all three variables. These are separate jobs. This study does not establish a general conversion of local fits or corrections between programs.

## Upgrade or roll back

First [back up the project and restore a separate copy](docs/stages/stage-6/backends.md#upgrade-from-050). Keep the original software, backup and external assets until the restored and upgraded project has passed your checks. Use the old environment and an untouched backup for rollback. The Stage 5 [detector](docs/stages/stage-5/detectors.md), [input](docs/stages/stage-5/entries.md) and [transfer](docs/stages/stage-5/transfer.md) guides still apply to those formats. The command `wedge science matrix` prints this release's table, even for a restored project.
