# Deferred RELION and M iteration monitoring

Stage 9 design notes. Check the available native outputs before implementing.

## Iteration history and FSC

Make iteration inspection a 9A goal for native and imported RELION jobs. Expose it through typed Python services, CLI and versioned JSON for the future GUI. The GUI itself remains deferred.

- **Discovery at 9A.** For each job and mode, map native iteration products to their producer, units, availability conditions and completion markers. In the pinned RELION source inspect `src/ml_model.cpp` and `src/metadata_label.h`. Verify actual files against native controls. A column can exist without a meaningful measurement.
- **Incremental updates.** Identify records by job revision, run attempt, iteration and applicable class, body and half. Preserve branch ancestry on continuation. Provide a lightweight ordered history and incremental refresh after a cursor. Publish a point as soon as a complete, consistent iteration is available while the job runs. Repeated scans must be idempotent. Ignore partial writes, preserve gaps and recover missed iterations after restart. Avoid reading full maps or particle tables to refresh the chart.
- **Resolution chart.** Return iteration number and resolution in ångströms with method, source, scope, threshold, mask and correction status when known. Keep RELION current resolution, estimated class resolution, half-map FSC crossings and final post-processing results distinct. Never substitute one for another. When independent halves are established, retain the native shell samples including frequency and FSC. Offer the FSC 0.143 crossing as a labelled derived series. Document the crossing rule and interpolation. Report unavailable values with reasons for placeholders, absent independent halves or no supported crossing. Never plot missing data as zero.
- **Drill-down.** Fetch the full FSC curve, class averages or volumes, class occupancy, particle assignments, pose changes and convergence statistics for a selected iteration where available. Link large artifacts by identity and page particle records. Allow starting a new branch from a selected iteration when its required outputs remain available. Validate restart checkpoints separately.
- **Retention.** Preserve compact history, curves, provenance and benchmark summaries through cleanup and relocation. Show which maps, assignments or checkpoints have been removed and which operations are still possible. Never require retained image volumes to reopen the trend chart.

Test a running refinement, a classification without valid half-map FSC and an imported job. Independently verify selected shell values and threshold crossings against native tables. Include a partial write, a repeated iteration number after restart, multiple classes, an absent crossing and a cleaned checkpoint. Check CLI and Python agreement and verify a new branch leaves the original unchanged.

## M iteration history

Apply the [iteration history and FSC](#iteration-history-and-fsc) contract to M at 9A. At 9A inventory the pinned MCore and MTools outputs, including completion markers, update frequency, units, species scope and files overwritten by later runs. Follow the [M monitoring checks](#m-refinement-monitoring). Expose completed M iterations through the same Python, CLI and versioned JSON interfaces as RELION. Preserve backend-specific diagnostics and distinguish unavailable metrics from pending results.

Show each species separately within its population revision. Link the RELION starting state and subsequent return to their M revisions without combining distinct iteration axes or resolution definitions. Maintain compact history through restart, cleanup and relocation. Offer inspection and branching from retained states only when native dependencies are sufficient.

## M refinement monitoring

1. Use the [WarpTools MCore tutorial](https://warpem.github.io/warp/user_guide/warptools/quick_start_warptools_tilt_series/) to distinguish the initial import check, completed refinement iterations and internal optimization steps. Capture each completed state before the next run can overwrite it. Record backend build, attempt, population revision, species, iteration, active refinement settings and source artifact identities.
2. Inspect native resolution estimates, shell samples, half-maps, pose changes, alignment, deformation and CTF diagnostics where produced. Retain native names, units, scope and provenance. Apply the shared crossing rule only to meaningful independent half-map FSC data. Label derived measurements and their inputs. Do not infer improvement from an enabled setting or use a RELION value to fill an M gap.
3. Compare live and imported records against the same retained native outputs. Test interrupted writes, duplicate refreshes, resumed runs and separate species with different available metrics. Use a controlled fixture for missing fields. Confirm an internal step never creates a spurious resolution point.
4. After returning to RELION, follow both branches back to their original measurements. Verify the compact history survives intermediate cleanup and project relocation. Check that unavailable maps or restart files disable only dependent actions.
