# Comparing processing workflows from final maps back to raw data

Deferred from Stage 7. Stage 8 owns the handoff analysis and Stage 9 owns workflow comparisons.

A researcher should be able to start with two final maps, see which processing decisions differed, and identify the next comparison needed to choose a workflow. Maintain a guide by operation and a report by result. Generate both from the same operation, transfer, lineage and benchmark records. This document specifies the comparison method. The examples below are questions to test, not measured rankings.

## Guide by operation

At 9A group the [existing operation profiles](../stage-6/matrix.md) and the new STA inventory by scientific task. Include competing modes within a single package. Cover every in-scope task with alternatives, including routes rejected or unverified for the current dataset. For jobs with only one viable route, explain why alternatives were ruled out. Distinguish a wrapper from its actual compute engine.

| Decision | What to document for each alternative | Consequence to trace downstream |
|---|---|---|
| Movie alignment and weighting | Motion model, gain handling, frame rejection and dose history | Which aligned images and weights enter tilt processing? |
| CTF estimation and correction | Per-view or local models, handedness, optics and applied corrections | Can the intended refinement consume the model without double correction? |
| Tilt selection and alignment | Exclusions, fiducials or patches, global and local geometry, direct or delegated execution | Which projections and particle positions change? |
| Reconstruction and denoising | Sampling, crop, filters, weighting and whether a volume is for picking or quantitative analysis | What changes in particle recovery or registration? |
| Picking and selection | Coordinate source, thresholds, template, duplicate policy and retained identities | Is the same particle population being compared? |
| Extraction | [Warp and RELION routes](../stage-7/STAGE_7_DEVELOPMENT_PLAN.md#choosing-an-extraction-backend), representation and observation model | What can be reused, and what requires new images? |
| Initial model, masks and classification | Reference source, symmetry, search settings, masks and class selection | Which structural states and particles survive? |
| Alignment and refinement | RELION refinement, polishing and M stages, parameters actually optimized and prerequisites | Which poses, optical models and observations change? Are the stages complementary? |
| Reconstruction of the average and post-processing | Half-sets, mask, filtering, sharpening and FSC definition | Is apparent improvement present before post-processing and under matched evaluation? |

For each route record the versioned profile, input requirements, effective settings, intended benefit, limitations, incompatibilities, valid next steps and regeneration cost. Distinguish interchangeable operations from complementary stages and incompatible models. Cite the supporting native documentation or measured run IDs. Label untested expectations explicitly. Link applicable guides from the processing recipes. Do not expand backend implementation scope simply because a comparison mentions another tool.

## Information loss at each handoff

Document each direction separately for imports, exports, format and coordinate conversions, and transfers between processing models. Include proposed routes that cannot run. At 8A define the following record in the shared transfer inventory. At 8B–8D populate it from preview and, for executed routes, verify the actual consumer inputs. Use the same records for Python, CLI, JSON and the operator guide.

| Question | Required evidence |
|---|---|
| What crossed the boundary? | Source and target revisions, builds, operation, intended use, parameters and affected series, views, particles or maps |
| What changed? | Per-field or model component, record exact preservation, reversible transformation, approximation, omission or unknown status. Include units, precision, coordinate conventions and any irreversible changes to pixels. |
| Where is it available? | Distinguish what the target file stores, what the receiving job actually uses and what remains available only in WedgeTomo or original files. Identify missing source data separately from losses introduced here. |
| How much did it matter? | Measure physical displacement, angular error, sampling change or affected counts where meaningful. Record method, tolerance and evidence. Explain unmeasured effects instead of assuming zero error. |
| What can happen next? | Name affected analyses, unsafe reuse, faithful alternatives and the earliest retained revision needed for regeneration. Record the verdict and whether the handoff occurred. |

For example, reducing local alignment to a global transform can lose position-dependent shifts even if the volume dimensions match. Compare projected landmarks across the field. A map export omitting per-tilt CTF can preserve the displayed density while preventing later CTF-aware processing from that export alone. Treat these as illustrative risks until verified for a specific route.

In each backward trace identify the first handoff that lost a quantity and carry its consequences into affected descendants. Keep inherited limitations distinct from new losses and separate planned scientific transformations from incidental conversion loss. A later conversion cannot restore a missing value merely by adding a field. Require evidence of recovery from an identified richer source. Flag comparisons affected by unequal information before attributing a difference to an algorithm.

Stage 7 refuses lossy or unverified conversions. Show predicted consequences for refused routes without claiming the output exists. Preserve original files and the richest available metadata. Stage 8C adds [single-use consent](../stage-8/STAGE_8_DEVELOPMENT_PLAN.md) for eligible reduced derivatives.

## Report by result

1. Select two final artifact revisions and a goal, such as comparable structural detail within a VRAM limit. Show specimen, series, particle population, half-set assignments, reference and mask revisions, resolution method, hardware, software builds, elapsed time, peak RAM and VRAM and incremental storage. Flag incompatible comparisons before ranking results.
2. Walk backward through actual input revisions on every branch, including reused and imported data. Show shared ancestors, diverging jobs, changed settings, dropped observations, corrections and later recomputation. Stop at raw data or a documented external boundary. Preserve unknown history. Link every difference to its evidence and producing recipe.
3. Compare matched results at successive checkpoints. Check hand, physical scale and structural agreement first. Compare FSC curves under equivalent conventions alongside particle retention, map interpretability and resource costs. Report trade-offs where objectives disagree. Never treat the best resolution number alone as proof of a better workflow.
4. Test an explanation by branching from the last compatible shared inputs, changing one decision and replaying only affected descendants. Keep particle IDs, half-sets, evaluation masks, downstream settings and seeds fixed where meaningful. When a decision changes particle membership, report both the actual selections and a matched subset if available. Record unavoidable coupled changes. If several factors differ, attribute the observation to the whole route and name the next experiment needed.
5. Preserve a conditional recommendation with the goal, evidence, limits and runnable recipe. State when evidence is insufficient. Do not assemble a recommended pipeline from individually winning jobs without validating their handoffs and measuring the combined result.

## Stage 9 evidence

At 9B use both retained tutorial histories. Trace each independently. The tutorials use different specimens and cannot isolate backend effects. Demonstrate the method on the matched extraction comparison and at least one decision outside extraction, such as the same RELION particle set before and after polishing with matched downstream refinement. Use bounded runs and reuse existing checkpoints. Document every relevant alternative without requiring exhaustive combinations.

At 9F deliver the operation guide, two backward traces and the matched comparisons with the benchmark index. Reopen them without bulk intermediates. Verify that a changed earlier setting is visible, a reused input is counted once, and incompatible or missing evidence cannot produce a spurious winner. Stage 8 extends transfer eligibility. Stage 9 builds on these records for comparative QC and researcher selection.
