# Inspect and correct a reconstruction

Start with a project path, an immutable **result revision** and the series identifier. Use the revision returned by the job, including when a workspace has moved on to another result. Inspection reads the project's scientific records. A missing working copy of a native project does not require a rerun.

```sh
wedge metadata reconstruction "$project" --revision "$revision" --series "$series"
wedge metadata reconstruction "$project" --revision "$revision" --series "$series" \
    --operation relion.tomogram --branch full --dose end --consumer pytom --output new-pytom
wedge metadata reconstruction "$project" --revision "$revision" --series "$series" \
    --operation relion.tomogram --branch full --consumer relion --output new-relion
```

Omit the operation or branch only if the result is unique. A selection can contain several producers, and a producer can return several densities. The error lists available choices. The last two commands require a compatible result and fresh output directories. Without `--output` the response includes the same metadata in memory. No pixels are staged by these commands.

```python
from pathlib import Path
from wedgetomo import consumer_metadata, inspection, recovery, sta_jobs

root = Path(project)
density = inspection.reconstruction(root, revision, series,
                                    operation="relion.tomogram", branch="full",
                                    convention="end")
print(density.source, density.origin, density.volume, density.ctf)
for view in density.views:
    print(view.exposure.id, view.effective_deg, view.start_e_A2,
          view.cumulative_e_A2, view.focus)
binding = consumer_metadata.generate(density, "relion")
print(binding.ordered_ids, binding.arguments, binding.images)
```

## What the project knows

`wedge.reconstruction/1` distinguishes the selected source from its producing revision. Check the file identity, build, input pins, settings, evidence roles and any amendments before exporting. Axes describe columns, rows and sections with signs. Shape and pitch are given in physical XYZ order. An unknown specimen hand is independent of the sign used for the defocus gradient. Reported nominal focus stays distinct from the fitted U/V, azimuth, phase and gradient. The fit alone says nothing about how reconstruction treated CTF. Resolve treatment from the selected volume and the execution record.

The original exposure ledger includes omitted and excluded views. Accumulate dose in acquisition order, including excluded exposures. At start use the known prior dose, at midpoint add half the delivered dose, and at end add the full delivered dose. All are in electrons per square ångström. A missing observation is unknown. A later known prior exposure can anchor the sum again. Selection and output ordering occur after dose calculation. Do not infer acquisition order from section, file order or tilt.

| Producer family | Information available at publication | Limits to check |
|---|---|---|
| Existing scientific volume or associated reconstruction | Volume geometry, contributing view IDs, recorded treatments and exposure, optics and fit records | Treatment with no evidence stays unknown. An inferred algorithm name cannot supply geometry. |
| RELION tomogram | Native result settings, algorithm, weighting, density branches and offsets, fitted X/Y/Z and translations, original detector and image identities, hands and per-tilt fits | A half density, full density and observations are different roles. Image files remain necessary for dispatch. |
| Warp tomogram | Native sampling, dimensions, correction and weighting settings, fitted model and contributing tilts where available | Do not flatten a spatially varying fit into a per-tilt scalar. |
| AreTomo3 | Available reconstruction branch, fitted view geometry and optics, correction settings and reported hand | A fit alone cannot provide pixels. Retain unknown dose treatment if unreported. |
| AreTomo2 via RELION | WBP volume, alignment table and tilt identities | This route has no calibrated RELION particle observation table by default. |
| IMOD bead reconstruction | Signed X, −Z, Y storage axes, applied sections, fitted transforms and local fit where used | Source and solution must agree. Do not infer a physical origin or relabel this volume as XYZ. |

Existing schema 9–11 projects remain readable. Old native jobs can require their compact, project-owned result reports for quantities absent from earlier scientific rows. Preserve these reports. A missing report or image cannot be recovered by guessing from a filename. New publications store the reconstruction evidence with the indexed member. The extended scientific record uses version 3. Previous versions keep their original encodings. Preview an upgrade with `wedge metadata migrate "$project" --sta --preview`. After a consistent backup, remove `--preview` to enable the STA schema (12, 13 or 14 according to project services). Saving a new STA job also enables it. Retain the backup for earlier readers.

## Consumer conventions

* PyTom Match Pick 0.14.1 gets ascending effective tilt angles in degrees, aligned cumulative doses (choose `end` for the through-view convention), positive underfocus in µm and shared phase in degrees. A confirmed zero uses the native zero default. Voltage is in kV, Cs in mm and amplitude contrast a fraction. Pass the explicit gradient hand. Only a confirmed phase flip sets `--tomogram-ctf-model phase-flip`. A confirmed uncorrected branch omits it. Require an isotropic XYZ grid, compatible geometry and an unweighted dose branch. Ambiguous tilt, unsupported X leveling, astigmatism, fitted gradients, unequal phases and richer correction models require a different input. Never combine these arguments with automatic producer imports.
* RELION gets a global STAR linked to a per-series STAR. Each contributing row binds to its original image identity, geometry, fitted U/V in Å, phase in degrees and **start** dose regardless of the inspection convention. Unbinned dimensions must be integral. Detector and reconstructed sampling have different roles. Projection translations are in Å. This export describes observations. The selected reconstruction remains a separate object with its own treatment.

## Explicit amendments

Use the named field and view diagnostic to correct a known measurement. Keep a reason and the source of the replacement. This example assumes a documented delivered dose for view `px9`.

```python
change = recovery.Correction(
    reason="Delivered dose for px9 from the acquisition log",
    operation="relion.tomogram", branch="full",
    views={"px9": recovery.ViewCorrection(dose_e_A2=2.25)},
)
recipe = sta_jobs.request("correct-reconstruction", series,
                          {"previous": revision}, change)
print(sta_jobs.preview(root, recipe))
Path("amend.json").write_text(recipe.model_dump_json(indent=2))
# When the preview is correct, choose one submission interface.
result = sta_jobs.submit(root, recipe)
```

Equivalent CLI commands are `wedge sta preview "$project" amend.json` and `wedge sta run "$project" amend.json`. Use `save` instead of `run` for later execution. Inspect the new revision with the same metadata reader. The old measurements, input images and treatment history stay accessible. An amendment can document an unknown treatment. It cannot change a known treatment or reprocess images. Choose an appropriate reconstructed branch or perform a new reconstruction for that purpose.
