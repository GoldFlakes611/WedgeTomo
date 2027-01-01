# RELION and M interoperability

[Stage 7 plan](STAGE_7_DEVELOPMENT_PLAN.md) · [M quick start](https://warpem.github.io/warp/user_guide/m/quick_start_m/) · [RELION tutorial](https://relion.readthedocs.io/en/latest/STA_tutorial/index.html)

## Status and prerequisites

This is a validation plan. Both directions remain unverified. The M guide describes an iterative workflow involving Warp. Check the exact tomography modes and file conventions of the installed builds before using it. Never infer that a RELION refinement table alone supplies the underlying tilt images or Warp processing history.

Start from one immutable source series and a known asymmetric landmark set. Assign stable IDs before exporting. Save a manifest of input revisions, checksums, package versions, source files, generated paths, commands and effective settings. Record each route separately for direct import, conversion and re-extraction.

For each [extraction route](STAGE_7_DEVELOPMENT_PLAN.md#choosing-an-extraction-backend), distinguish reusable particle metadata from image observations and original source models. Document the prerequisites for M, any re-extraction and the exact RELION consumer on return.

## RELION to M

1. Resolve the refinement particle table, optimisation set, tomogram and optics references, half-maps, mask and any motion information. Verify the physical frame and reference sampling. Identify the corresponding M data source for each tomogram.
2. Confirm which native STAR dialect the importer accepts. Resolve names through the manifest. Stop on ambiguous basename matches, missing source metadata or unrepresentable motion. Preserve the RELION branch.
3. Create the population and species using matched sources, particles and maps. Compare imported positions and orientations against independent projected landmarks before refinement. Check both half-set populations by particle ID.
4. Run a bounded refinement in M. Compare with a separately prepared native control using the same source data and settings. Record updated particle and source revisions separately.

Bind each M species to the exact [reference and mask revisions](STAGE_7_DEVELOPMENT_PLAN.md#reference-maps-and-masks) used. Record any explicit preparation derivatives. Check physical registration and symmetry semantics on import and return even when dimensions match.

Retain completed M outputs and native restart state. Protect live files while MCore or any worker still uses them.

## M to RELION

1. Freeze the selected M iteration. Identify which refined quantities live in particle records, source models or generated images. Check whether the intended RELION consumer can apply each exactly once.
2. Test direct reuse separately from Warp re-export. Where appropriate, regenerate particle observations from the updated source revision through Warp. Link the resulting images and metadata to that revision. Refuse a requested model transfer if re-extraction cannot preserve its required semantics.
3. Load the resulting set in the intended RELION job. Verify particle counts, visibility, optics, pose and half-set identity before running classification or refinement. Compare a direct native control and inspect downstream products.
4. Return a selected subset to M. Reconcile retained, rejected and newly generated records. Test unchanged round trips separately from genuine refinement updates. Compare updated values with the selected iteration.

Apply the [extraction reuse rules](STAGE_7_DEVELOPMENT_PLAN.md#extraction-reuse) on return from M. Demonstrate one compatible reuse case and one update requiring regenerated observations. Record which correction changed and whether it was already applied to the stored data.

## Field map and counterexamples

Use these checks for the implemented handoffs. Keep the detailed transfer inventory for Stage 8. Derive expectations independently of the converter.

| Quantity | Positive check | Deliberate failure |
|---|---|---|
| Series, particle, species and class | Reconcile stable IDs after filtering and reordering | Duplicate basename or reused particle ID |
| Coordinates and shifts | Compare physical points across crop, binning, centre convention and pixel size changes | Half-pixel offset or doubled origin shift |
| Orientations and priors | Transform an asymmetric basis and compare symmetry-equivalent rotations | Inverted rotation or reflected axis |
| Half-sets, maps and masks | Match membership, map grid, handedness and reference revision | Swapped half-map or duplicate across halves |
| Tilt geometry, visibility and motion | Compare projected positions by tilt and time | Reordered or excluded view, stale warp field |
| CTF, dose, optics and weighting | Trace parameters and corrections applied to each observation | Repeated weighting or wrong optics group |
| Image representation and sampling | Verify image index, dimensions, sampling and source revision | Stale extraction after a geometry change |

Verify the receiving job actually uses the required corrections.

## Operator documentation required at 7D

Publish one runnable example per verified route with exact commands or native interactions, sample directory tree, expected counts, intermediate files, validation output and restart instructions. Include a refusal example and recovery steps for every failed prerequisite. State which tasks can reuse each output and which need the original project.

Preserve the native branch and refuse incompatible inputs with a reason. Stage 8 owns detailed conversion reports.
