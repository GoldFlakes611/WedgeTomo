# Stage 5 · Ubuntu ingestion guide

**WedgeTomo 0.5.0** can inspect and transfer scientific results without a running server or an installed producer. Keep your original projects and the archive from the [0.4.0 quickstart](STAGE_4_UBUNTU_QUICKSTART.md) until you have verified the upgraded copies. Check the [qualified profiles and limitations](docs/stages/stage-5/qualification.md) before processing data.

## Install the local archive

Place the archive and its separate checksum in an empty directory outside the checkout. Use Python 3.12 and a new virtual environment. The example is the same pinned 0.3.0 P1 backup as in 0.4.0. For an offline installation set `PIP_NO_INDEX=1` and `PIP_FIND_LINKS` to a local wheel directory containing the pinned dependencies and build tools.

~~~bash
set -e
sha256sum -c wedgetomo-0.5.0.tar.gz.sha256
test ! -e wedgetomo-0.5.0
tar -xzf wedgetomo-0.5.0.tar.gz
cd wedgetomo-0.5.0
sha256sum --check --quiet MANIFEST.sha256
sha256sum --check --quiet docs/stages/stage-4/example.sha256
python3.12 -m venv ../ingestion-env
. ../ingestion-env/bin/activate
python -m pip install -c requirements-tested.txt '.[test,detectors]'
python -m pip check
wedge --version
wedge science matrix | diff -u docs/stages/stage-5/matrix.md -
~~~

## Inspect a frozen pair offline

The example uses synthetic marker references and has no external pixels. No producer is required. Use an empty project name and keep the output until you finish inspection.

~~~bash
export WEDGE_HOME="$PWD/../ingestion-home"
file=tests/fixtures/stage4-local.wtmd
sha=814e2d157b9aee59377b5d4999d6631c28b78a0557f24b9f11e25a0d6290edc3
wedge metadata validate "$file" --sha256 "$sha"
wedge metadata inspect "$file" --series s2
wedge project create ../receiver
wedge metadata import "$file" --project ../receiver --sha256 "$sha" --preview
wedge metadata import "$file" --project ../receiver --sha256 "$sha"
wedge metadata project ../receiver
~~~

Expect two series, four distinct numerical blocks and three blocks for a single series. The excluded retake still contributes dose. The third series is missing. The preview reports storage in bytes. For a real transfer, add `--assets` with the source root to both import commands. Verified external files are copied to the receiver for independence. Without them the metadata remains inspectable. See the [metadata format](docs/stages/stage-4/metadata.md) and [native profile limits](docs/stages/stage-5/matrix.md).

## Explore an alignment and upgrade a copy

Use the [field dictionary](docs/stages/stage-5/fields.md) to locate dose, acquisition, correction and model records. The [model guide](docs/stages/stage-5/models.md) walks through the quadratic alignment of a second synthetic job and checks its physical mapping with a standalone reader. Follow the [migration and rollback procedure](docs/stages/stage-5/migration.md) before publishing new models into an existing project. It also covers full JSON transfer without any original project database.

## Import capacity and recovery

`storage` uses `wedge.import-space/1`. The estimated peak includes one private copy of each needed file and an allowance for metadata, logs, snapshots and database transactions. The staged assets become the retained assets by renaming one directory. Do not add the staged and retained counts. Shared bytes measure repeated references avoided. Physical allocation depends on the filesystem. A positive shortfall means that the transfer would cross the free-space reserve. Omit the assets for a metadata-only copy or choose a project with more space.

Check `retained_asset_bytes` for the managed payload and `browsing_asset_bytes` for additional writable files in the job folder. Their sum is `total_asset_bytes`. The peak includes both and the metadata allowance. Input stacks, gain, corrected views, original movies and native companions have one managed copy. The job report lists their paths and digests. Use [intake export](docs/stages/stage-5/entries.md#export-and-recovery) to request a separate, writable original package. Historical volumes and generated event counts retain analysis copies. A `folder_warning` after publication leaves the successful managed result in place. After freeing space, use `wedge job reconcile` on that job to finish the browsing view.

The default disk and memory reserves are each 1024 MiB. Set `WEDGE_RESERVE_MIB` and `WEDGE_MEMORY_RESERVE_MIB` to positive integers in the worker environment to adjust them. Only one local metadata import per account and destination filesystem holds the writer reservation at a time. Capacity is checked again at launch and while copying. Insufficient headroom defers or stops the import. Recheck the source and rerun the preview when it changes.

A stopped import has its own attempt. Check job status, reconcile an interrupted job and retry explicitly using the [recovery commands](docs/jobs.md). Keep the original snapshot and external files until the new publication verifies. Recovery uses the attempt's recorded staging directory identity. If cleanup fails, retain the reported path and correct the storage problem before reconciling again. Never delete shared project objects by hand.

For renamed assets, use [explicit links and revised intake lineage](docs/stages/stage-5/transfer.md). When moving an entire project, [preview the backup and restore separately](docs/projects.md#space-and-recovery). Restore needs more space for the writable job folders. An interrupted copy can be retried to the same destination while it remains unpublished.

## Before processing a transferred result

Run `wedge science preview "$PROJECT" request.json` or use `services.preview` for the new local revision. Check both the eligible series and `storage.shortfall_bytes`. The [processing estimate](docs/jobs.md#science-preview-and-storage) includes the selected inputs, new products, editable copies, temporary native files and allowances for records and logs. Allow the current transfer to finish before starting a scientific job on the same filesystem. Both use the disk and memory reserves above.

## Check detector pixels offline

Run the [three-frame example](docs/stages/stage-5/detectors.md#try-a-three-frame-movie) in a new directory. It checks frame order and pixel values without a native tool or project. The same guide describes real MRC, TIFF and Falcon inputs, explicit gain calibration, incomplete groups and optional count export.

## Inspect an existing alignment

For a nine-section synthetic IMOD pair, a new local project, and a byte-identical re-export, follow the [entry example](docs/stages/stage-5/entries.md#try-the-small-example). The same guide covers raw and corrected images, fitted and resampled stacks, CTF estimates, volumes, the required sidecars for each pinned native package and recovery after an interrupted export.

## Transfer a native result to a second project

This exercise needs no backend. It makes two example projects, stores a nine-view IMOD alignment and copies its snapshot and five named partners into a parcel. The receiver can check the omitted retake, its contribution to dose and every coordinate mapping before it has any pixels. A second local job reconnects renamed files by role and SHA-256. The original job stays available.

~~~bash
python scripts/stage5/transfer_demo.py ../transfer
wedge metadata project ../transfer/receiver
~~~

Expect eight selected views. Section zero maps (41, 25) to (28, 20) pixels. The excluded v01 contributes 1.5 e⁻/Å² before v02. The example checks all nine mappings twice at the receiver. The final lines give the relinked snapshot and its own digest.

To exercise an upgrade, first follow [migration and rollback](docs/stages/stage-5/migration.md) on a disposable restore of your mixed Stage 4 project. Use a new output directory. The following command adds one synthetic example job to that **restored project**. It never launches an alignment program. Use [your own ledgers](docs/stages/stage-5/entries.md) for research data and [the transfer commands](docs/stages/stage-5/transfer.md) for real file movement.

~~~bash
python scripts/stage5/transfer_demo.py ../upgraded-transfer --project ../restored
~~~

If you have the original Stage 4 mixed demonstration, [recover its 31-section IMOD patch alignment](docs/stages/stage-5/mixed-entry.md) instead of generating input files. Follow that example on a separate restore. It keeps the original acquisition order, patch observations and excluded exposure. The measured series stays in place.
