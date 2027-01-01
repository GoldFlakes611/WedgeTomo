# Working with particles and extractions

For reconstruction, refinement, continuation and half-map analysis, see [Averaging and refinement](averaging.md). To use a full-tilt Warp export in M, follow [the M tutorial and RELION return paths](m-refinement.md).

Use a local project with the [required native tools](backend-inventory.md). A saved recipe uses `wedge.job/1` with kind `sta` and parameters `wedge.sta/1`. Each input role points to a published revision. Copy IDs from the latest successful job report for the desired branch. A re-run produces a new revision while the previous one remains available.

## A first selection

Starting from a published reconstruction, provide the actual grid of the coordinate source. The example uses XYZ base pixels at 3 Å per pixel. Replace the example specimen, grid and coordinate with measured values. For RELION 5 centred coordinates the physical origin is N/2 in the base grid. For a cropped or permuted volume use `particles.Frame` with a first-sample origin in Å, signed CRS-to-XYZ axes, pitch and evidence. Never infer the grid from the display size.

```python
from pathlib import Path
from wedgetomo import particles, sta_jobs, sta_particles

def save_observation(project: Path, reconstruction: str) -> str:
    frame = particles.Frame.relion(
        "A", reconstruction, "A", (96, 96, 64), 3.0,
        evidence="XYZ base grid from the A tomogram table",
    )
    picks = particles.Picks(
        population="shell",
        frames={"base": frame},
        observations=(particles.Observation(
            source="manual", row=0, native_id="pick-01", frame="base",
            coordinates=(13.5, -20.0, 8.0), units="centered-A",
        ),),
    )
    recipe = sta_jobs.request(
        "observations", "A", {"reconstruction": reconstruction}, picks
    )
    Path("observations.json").write_text(recipe.model_dump_json(indent=2))
    preview = sta_jobs.preview(project, recipe)
    print(preview["product"]["metadata"]["preview"])
    result = sta_jobs.submit(project, recipe)
    if result["state"] != "succeeded":
        raise RuntimeError(result["detail"])
    revision = result["revision"]
    print(sta_particles.export(project, revision))
    return revision
```

`voxel` uses zero-based coordinates in the specified grid, `fraction` multiplies by N, and `warp-fraction` multiplies by N−1. A pick can omit a score, template or orientation. Include the original row in `native` where available. Keep a source name stable within an import and distinguish independent runs. A measured external source requires its digest. The particle ID derives from the population and source observation identity. Row order is never an identifier.

The CLI reads the same file. Run either the Python submission or the CLI submission for a new result. Use `wedge sta save` to keep a job definition without starting it.

```sh
wedge sta preview "$project" observations.json
wedge sta run "$project" observations.json
wedge sta inspect "$project" "$revision"
wedge sta particles "$project" "$revision"
wedge sta trace "$project" "$revision" "$id"
```

## Merge and edit

Pin one or more published particle revisions under distinct role names. Use `select` and `selections.Edit`. An unfiltered edit takes the union. Pass `ids` in the desired order or `classes` to select classes. Supply `poses`, `labels` or `halves` by project ID. Register a terminal choice only after inspecting the preview.

```python
from wedgetomo import selections, sta_jobs

def merge(first, second):
    edit = selections.Edit(
        reason="Retain the manually verified centre for nearby picks",
        distance_A=15.0, precedence=("manual", "match"),
        inherit_orientation=True,
    )
    return sta_jobs.request("select", "A", {"first": first, "second": second}, edit)
```

Set precedence to the exact source names in the observations. Inspect `ambiguous` and `blocked` in the preview. Overlaps use the inclusive Euclidean distance between physical centres after applying recorded offsets. A chain whose endpoints are too far apart needs a separate decision. Supply compatible specimen registrations and do not mix target populations or conflicting half assignments. Distinct symmetry copies remain distinct. The output links each survivor to its observations and retains exclusions with reasons. Inspect a prior revision to return to the original selection. A changed label leaves its images shared.

## Choose the projection source

| Operation | Settings class in `wedgetomo` | Required inputs and decisions |
|---|---|---|
| `relion-import`, `relion-motion` | `sta_movies.Acquisition`, `relion_motion.Options` | Start from MDOC, movies, calibration and gain where applicable. Pin `series` for motion. |
| `relion-ctf`, `tilt-selection` | `sta_preparation.Ctf`, `sta_preparation.Review` | Inspect fits and exclusions. Discarded exposures still contribute to later dose. |
| `relion-sample`, `relion-align`, `relion-reconstruct` | `sta_sampling.Sampling`, `sta_preparation.Fiducials`, `sta_preparation.Reconstruction` | The optional detector reduction precedes alignment. Keep half sums for training. |
| `denoise-train`, `denoise-predict`, `spheres` | `sta_denoise.Train`, `sta_denoise.Predict`, `sta_spheres.Decision` | Use the prediction for annotation. Record its digest, sphere coordinates, spacing and half assignments. Extract from the calibrated projection series. |
| `relion-views` | `sta_recovered.Source` | Pin a compatible earlier WedgeTomo `reconstruction`. Supply the [measured conventions](reconstruction.md). |
| `warp-settings`, `warp-frames`, `warp-quality`, `warp-import` | `sta_warp.Setup`, `sta_warp_frames.Frames`, `Quality`, `Import` | Use the real gain orientation, motion, per-movie fits, frame decisions and associations. |
| `warp-align`, `warp-check-hand`, `warp-hand`, `warp-ctf`, `warp-reconstruct` | `sta_warp_tilt.Align`, `CheckHand`, `Hand`, `Ctf`, `Reconstruct` | Keep both the hand check and the explicit choice. The inversion setting affects the defocus gradient. |
| `warp-relion-views` | `sta_sampling.Sampling` | Pin the rigid pre-M Warp `series`. Prepare new RELION 5 detector images at 2× the input pitch. Requires even detector and specimen dimensions. |

Use `series` for a single previous processing state. Read `next_operations` on the published result where available. The [tutorial guide](tutorials.md) describes the two routes. Inspect map slices with `wedge sta views "$project" "$revision" slices.png --file "$name" --z 12 --thickness 3`. The operation saves a display copy.

### Map inputs and basic matching

Use `map-import` with `sta_assets.Import`, an absolute path, digest and `Registration`. Set `retain=True` to store a managed copy. A linked map otherwise requires the source for pixel operations. Record the frame, first-voxel convention, hand, observed sampling, role and evidence. A half needs both a group and an index. Missing symmetry remains unknown. Keep declared, applied and requested symmetry separate.

Read a map with `sta_assets.load(project, revision, role, name=name)`. For `map-prepare` pin `map` and supply `sta_assets.Prepare` with tool, values and reason. Examples include `image_handler` with `{"lowpass": 15}` in Å, `{"rescale_angpix": 4}` for new samples, or `{"new_box": 64}` for a new field. `force_header_angpix` only corrects the header when independently justified. Use `mask_create` with a reviewed `ini_threshold`, `extend_inimask` and `width_soft_edge` in pixels. Each preparation yields a derivative with the measured output grid. Reuse the old map revision to make a different mask.

* `pytom-pick` uses `sta_pytom.Match`, `template`, `mask` and either a registered `volume` with measured tilt range or a compatible `reconstruction` and its metadata. The latter refuses an unrepresentable optical or weighting model.
* `warp-match` uses `sta_warp_particles.Match` with `series` and `template`. For the tutorial run both X choices, inspect the measurements and use `warp-threshold` with `series`, `original`, `flipped` and `sta_warp_particles.Threshold`. Keep the chosen minimum and reason. Neither score type establishes equivalence across pickers.

### Select a native result

Use `relion-result` with `sta_import.Import` and no parent pins. Give the absolute native working directory, one relative entry file, kind, source and population. Add a linked tomogram table for a separate particle result, trajectory file when applicable, and the available settings and correction history. No pipeline file is needed. Supply `relink={"old/path.mrc": "/new/path.mrc"}` for moved native assets. The lookup key is the native path in the selected result. Resolve broken links with a new import.

The original STAR bytes and unknown fields stay in the selected revision. The default row identifier is `TomoParticleName`. Specify another stable `native_key` if necessary. A legacy unbinned pixel table requires an explicit `unbinned_voxels` choice. Importing a result does not by itself establish that the pixel-generating parameters are known. An existing RELION extraction needs its exact `extraction` settings and `producer_sha256` for automatic reuse. Without these, regenerate from the verified projections if available. Inspect `optional`, `required_for_processing` and `repair` before continuing. Unavailable images leave the stored observations accessible.

Before using imported detector images for extraction, declare the treatment of the linked projection averages. For example, if the native log confirms unweighted sums and CTF estimation only, pass the following object in the `detector` field of `sta_import.Import`.

```json
{"prior_dose_weighted":false,"ctf_corrected":false,"evidence":"Motion log records unweighted sums. CTFFIND wrote estimates only."}
```

The first flag concerns dose from earlier tilts. Frame weights within a movie are a separate operation. The second flag concerns CTF treatment of the images themselves. Corrections applied during tomogram reconstruction only belong in the reconstruction history. Keep the original processing notes in `history`. They cannot establish these flags automatically. Omit `detector` if treatment is unknown. The imported metadata remains available for inspection. Review `detector_issues` and resolve the calibration or treatment by linking the corresponding unweighted, CTF-uncorrected views on the original physical grid. Each in-plane pitch must agree with the detector calibration to one part per million.

## Choose the extractor

Pin `series` and `particles`. Both must refer to the same registered specimen and series. A source picker does not choose the extractor. A RELION-only series lacks the Warp tilt fit and processing files. A native Warp particle export lacks the real detector images needed for RELION extraction. Choose the registered series described above.

| Operation | Representation | Important settings and consumer |
|---|---|---|
| `relion-extract` | `relion-stack2d` | `sta_pixels.Extract` with box, crop, binning, minimum frames and optional dose limit. Compact observations for tomography. |
| `relion-extract` | `relion-pseudo3d` | Backprojected observations with a Fourier weights and multiplicity file per particle. |
| `warp-extract` | `warp-stack2d` | `sta_warp_export.Export` with box, pitch in Å, diameter in Å, missing-tilt limit and devices. Retain the native placeholder and virtual geometry for the linked stacks. |
| `warp-extract` | `warp-volume3d` | A 3D volume with a separate CTF for the 3D-image path. Incompatible with the RELION tomography pseudo-volume reader. |

The optional Warp `n_tilts` limit selects the least irradiated exposures first. It restores their original tomogram order before applying the stack visibility flags. A disabled tilt still occupies its position in that selection. Review `selected_views` in the preview and leave the limit unset for the complete series. Ambiguous dose ties at the cutoff require another limit. Use limited-dose 3D exports only on a series with every tilt enabled. The pinned 3D worker otherwise checks the enable flag at a different index from the tilt it weights.

For either RELION representation, `min_frames` filters membership on every request. Imported pseudo-subtomogram tables can omit the visibility flags. In that case the first reuse requires the detector headers, calibrated geometry, dose order and any linked trajectories. Reuse records the resulting flags. The reuse count and file list include only eligible particles.

For an existing Warp export pass `sta_warp_export.Existing` in `existing`. Give the manager, worker, tilt XML and TOMOSTAR identities, relative particle table and a map from each native relative name to `sta_movies.Input(path=..., sha256=...)`. Include the optimisation set, tomogram table and dummy image for stacks. For volumes include all CTF files. Use `particle_ids` to join native labels to project IDs if the STAR lacks those IDs. Supply the same effective settings as the original run and omit a device request for import.

Inspect `product.metadata.preview.reuse` for shared counts and origins, new IDs, changed dependencies and incremental image bytes. Preview storage also includes scratch and metadata. Job-specific STAR files are separate. A reused payload retains its original owner and index. Consumers address an explicit output revision, even for a reordered subset. After extracting, compare the actual `reuse` record to the estimate. A missing external payload can require relinking or re-extraction. The earlier result retains its original bindings.

Use `wedge sta export "$project" "$revision" "$destination"` for a separate editable tree outside the project. Select individual names with repeated `--file` arguments. A partial export includes only those names. Keep every linked table, image, weight and trajectory required by the next reader. A complete tree may include upstream inputs. Reserve space for a full copy. Existing destinations are refused.

## Cleanup and recovery

Automatic attempt cleanup and user selection of retained intermediates are separate. Use the existing job status, cancel, reconcile and retry services. Reconcile a stopped coordinator only after its worker group releases the attempt. Pause leaves waiting tickets in the queue. Resume in the same project with the same pinned inputs. Restore unavailable external paths before retrying.

```sh
wedge sta cleanup "$project" "$owner"
wedge sta cleanup "$project" "$owner" --file "$stack"
wedge sta cleanup "$project" "$owner" --file "$stack" --confirm "$confirmation"
```

The first call lists optional retained IMOD input stacks in an owner revision. The second previews the specific names and yields `confirmation` only if all are eligible. Review the estimated bytes and the listed files before intentionally applying that exact selection. Python exposes `sta_cleanup.cleanup(project, owner, names=[stack], confirm=confirmation)`. Omit `confirm` to preview. The job history stays intact.

The project lock, active attempts, queue, pinned snapshots, registered sources and other revisions protect dependent work. A changed plan requires a new preview. After an interrupted removal inspect `unresolved` and repeat the preview on any remaining names. A missing or changed file requires inspection. Retention never selects particle images, required placeholders, maps, external inputs or restart checkpoints. To regenerate a removed staging stack, rerun its original preparation job as a separate revision.

The local master accepts a single GPU slot. Enable it with `--gpus 1` when queuing accelerated work. Set the job memory reservation to at least the preview's `storage.memory_bytes` rounded **up** to MiB. Reopening with fewer slots leaves excess work queued. An automatic assignment that resolves to several boards requires an explicit single board for this queue. For a supported multi-device job run the saved recipe directly with `wedge sta run` in its worker allocation.
