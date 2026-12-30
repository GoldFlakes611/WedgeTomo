# Stage 6 development plan

## Comprehensive backend integration

**0.6.0 passed · 6A–6F complete** · [Checklist](STAGE_6_DELIVERABLES.md) · [Implementation prompt](STAGE_6_OVERNIGHT_PROMPT.md)

[Roadmap and shared acceptance rules](../ROADMAP.md) · [Review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) · [Development library](../README.md)

## Researcher demonstration

Discover documented settings, save a reproducible recipe and run each backend directly. Demonstrate Warp preprocessing followed separately by direct AreTomo3 and IMOD alignment on controlled inputs. Stage 7 qualifies general transfer rules.

## Parameter coverage

At 6A record the classification, evidence, intended checks and support limits for each option in the pinned build. Apply these rules at 6B–6F and in independent reviews.

- **Common settings and required workflows** receive full native comparisons, interaction, boundary and replay tests. Keep these checks for any advanced setting needed to establish a scientific claim.
- **Rarely used advanced settings** remain accessible through both the CLI and typed configuration, with discoverable help. For stable documented options verify type, mapping and delivery of the intended value to the engine. Use representative profiles for interactions, boundaries and replay. A separate full scientific suite for every rare option is unnecessary. State what was actually tested.
- **Experimental, unfinished or apparently abandoned features** may receive limited support or be deferred. Cite build-specific evidence for that assessment, record limitations and use focused checks for any exposed behavior. Rarity alone does not establish abandonment.
- **Undocumented behavior** requires investigation and documentation of sources, observations, risks and remaining uncertainties. Consult Justin and obtain approval before making it part of a supported workflow, including implicit dependencies in wrappers. Keep it outside support claims pending that decision.

## Milestones

The shared acceptance rules apply at every gate. Follow the listed dependencies. The final gate requires all preceding gates, the demonstration above and the shared release checks.

### 6A · Shared backend architecture · requires H5

Freeze the complete command and parameter catalog against manuals, help, source and executed controls. Include aliases, defaults, valid ranges, units, dependencies, exclusions, resource requests, actual engines, quality assessment and implicit overrides. Keep documented experimental options in the deferred register with their evidence and rationale.

At 6A demonstrate the shared interface with existing qualified operations. Apply the following acceptance checks separately to each backend at 6B–6E.

- Expose the scientific parameter inventory through typed configuration, discovery and concise CLI help. Show ordinary defaults, advanced options and effective values. Test invalid dependencies, coupled steps, implicit overrides, build drift and reproducibility from recorded settings. Do not rely on an unchecked pass-through string.
- Cover IMOD bead and patch workflows including available local fits, AreTomo3 local alignment and reconstruction modes, Warp motion grids, CTF and tilt refinements, reconstruction and native wrappers, and RELION tomography operations supported by its actual build. Verify every claimed GPU path with device evidence. Test direct and delegated configurations separately where both exist.
- For each actual engine compare a direct native run with the adapted run on identical pinned inputs. Check estimates and corrected pixels or volumes within predetermined numerical bounds. Validate quality metadata and model reuse after clean reload. Detect wrapper-triggered refitting, forced exclusions, hidden filtering and altered defaults.
- Record a verdict for each H0 inventory item. A mode available only as a coupled operation must identify its inputs and products precisely. Unavailable scientific parameters and unaccounted output fields remain explicit gaps.

Apply these controls separately at 6B–6E using the parameter coverage rules above. For every stable documented parameter prove that WedgeTomo exposes it and that the native engine receives the intended value. Test default and non-default profiles, interacting settings, boundary failures and replay after clean reload. Record skipped hardware coverage as a gap. Extract typed QC values, definitions and source references at each gate.

### 6B · IMOD · requires 6A

Exercise bead and patch tracking, local fits, geometry application, reconstruction and CPU and supported GPU paths. Revisit the Stage 4 full-bandwidth discrepancy under the shared scientific rules.

### 6C · AreTomo3 · requires 6B

Exercise global and local fits, exclusions, reconstruction modes and coupled outputs. Distinguish native fitting from reuse of imported geometry. Preserve exact stack partners and extract patch and fit diagnostics.

### 6D · Warp and independent coordination · requires 6C

Cover motion grids, dose weighting, CTF estimation and refinement, tilt refinement, reconstruction and wrappers. Trace Warp’s IMOD and AreTomo3 integrations as specified below. Demonstrate both direct routes with wrapper invocation disabled.

Use read-only references under reverse_engineer/, available source, manuals and controlled native traces. Compare wrapper and direct runs on identical pinned data. Record executable paths, environment, arguments, defaults, temporary naming and files, stack preparation, angles, axes, binning, signs, transforms, exclusions, correction order, output parsing and postprocessing. Compare effective inputs, physical results and recovered metadata. Implement WedgeTomo’s own preparation, invocation and import for the documented features Warp relies on. For undocumented dependencies follow the approval rule above and record any resulting parity gaps. Keep documented wrapper modes available as separately identified routes.

### 6E · RELION · requires 6D

Exercise the pinned tomography operations including STAR optics, projections, assembly, supported corrections and reconstruction. Distinguish delegated engines from native ones and verify actual device use.

### 6F · Integration and backend release · requires 6E

Deliver the versioned catalog and QC definitions, direct and delegated recipes, wrapper analysis, drift diagnostics and per-engine coverage report. Identify which results still require Stage 7 conversion evidence.

## Review ledger

Record each started round, candidate, independent reviewer, scope and evidence link under evidence/stage-6/{gate}/ using the actual gate ID. Read the review boundaries before starting or resuming. Five reviews without PASS stop the run.

| Gate | Status | Started | Evidence required |
|---|---|---|---|
| 6A | PASS | 2/5 | Reconcile every documented option, verify discovery, typed validation, previews, resource requirements and recipe replay. |
| 6B | PASS | 1/5 | Verify direct IMOD controls, tracking QC, local transforms and the documented CPU/GPU investigation. |
| 6C | PASS | 1/5 | Compare direct AreTomo3 runs and reload models, exclusions, QC and coupled outputs. |
| 6D | PASS | 1/5 | Verify Warp operations, both wrapper traces, independent calls, trajectories, optical QC and output interpretation. |
| 6E | PASS | 2/5 | Check RELION settings, view identity, physical geometry, diagnostics and engine attribution. |
| 6F | PASS | 1/5 | Audit every catalog item and reproduce both independently coordinated examples from the release. |

### 6A rounds

1. Started 2026-12-29 21:12 UTC, 2726baa, six_a_first. [Catalog, validation, installed previews and replay](../../../evidence/stage-6/6A/assignment1.md). [Evidence](../../../evidence/stage-6/6A/README.md) and [independent report](../../../evidence/stage-6/6A/round-1/review.md). **FAIL**. Warp group exposure override predicted seven groups where the native settings writer recorded eight. Other checks passed.
2. Started 2026-12-29 21:23 UTC, 031d836, six_a_second. [Warp grouping, target sampling, affected checks and prior results](../../../evidence/stage-6/6A/assignment2.md). [Independent report](../../../evidence/stage-6/6A/round-2/review.md). **PASS**. Ten paired checks matched and 13 invalid inputs were refused. Earlier unchanged evidence retained.

### 6B rounds

1. Started 2026-12-29 22:05 UTC, 799796d, six_b_first. [IMOD parameter delivery, tracking, local models, optics, recovery and reconstruction](../../../evidence/stage-6/6B/assignment1.md). [Evidence](../../../evidence/stage-6/6B/README.md) and [independent report](../../../evidence/stage-6/6B/round-1/review.md). **PASS**. Final sign-off at 22:26:54 UTC. All 707 stable fields delivered. Both measured full-bandwidth and narrower-taper GPU discrepancies retained. Only the reduced-bandwidth preparation passed.

### 6C rounds

1. Started 2026-12-30 01:21 UTC, fbaceaa, six_c_first. [AreTomo3 native delivery, geometry, CTF, reconstruction, recovery and transfer](../../../evidence/stage-6/6C/assignment1.md). [Evidence](../../../evidence/stage-6/6C/README.md). [Independent report](../../../evidence/stage-6/6C/round-1/review.md). **PASS**, signed at 01:41 UTC. Verified 50 stable settings, actual device work, native and saved fits, corrected results, reload and targeted retry. Native optical and detector failures remain in scope limits.

### 6D rounds

1. Started 2026-12-30 03:39 UTC, 6b666d8, six_d_first. [Warp native delivery, motion, optics, refinement, reconstruction, wrapper traces, direct coordination and reliability](../../../evidence/stage-6/6D/assignment1.md). [Evidence](../../../evidence/stage-6/6D/README.md). [Independent report](../../../evidence/stage-6/6D/round-1/review.md). **PASS**, signed at 04:03 UTC. The reviewer verified all 359 stable settings, regenerated the direct coordination example and checked both wrapper families, motion, optical fields, reconstruction and recovery. Limits on calibration, sampling and hardware remain in the guide.

### 6E rounds

1. Started 2026-12-30 06:20 UTC, 7b0f653, six_e_first. [RELION parameter delivery, optics and geometry, motion, corrections, alignment, real-space and Fourier reconstruction, actual workers, device activity and reliability](../../../evidence/stage-6/6E/assignment1.md). [Evidence](../../../evidence/stage-6/6E/README.md) and [independent report](../../../evidence/stage-6/6E/round-1/review.md). **FAIL**. The recipe reported an explicit Fourier `lambda` penalty as a default. Native delivery and replay used the requested value. The other 6E criteria passed within their approved scope.
2. Started 2026-12-30 06:46 UTC, 0053961, six_e_second. [Saved-recipe defaults, typed and CLI preparations, Fourier replay and applicable regressions](../../../evidence/stage-6/6E/assignment2.md). [Independent report](../../../evidence/stage-6/6E/round-2/review.md). **PASS** signed at 06:54 UTC. Eleven new replays agreed with direct RELION over 6,553,600 voxels. Both accepted spellings and omission have the correct provenance. Earlier unaffected findings stand. Qualification of the external MotionCor2 worker alone is deferred with Justin's approval.

### 6F rounds

1. Started 2026-12-30 08:42 UTC, 9349d2a, six_f_first. [Independent archive, settings, QC, two direct alignments, delegated recipes and release checks](../../../evidence/stage-6/6F/assignment1.md). [Candidate evidence](../../../evidence/stage-6/6F/README.md), [expectations](../../../evidence/stage-6/6F/round-1/expectations.md) and [signed review](../../../evidence/stage-6/6F/round-1/review.md). **PASS** at 09:11 UTC. The reviewer reproduced the archive, checked every setting and quality definition, independently fitted the same 31 views with both direct aligners and verified the 2,664-case union. Both previous projects passed upgrade and rollback. The approved MotionCor2 worker deferral and measured IMOD bandwidth limits remain in force.

The local WedgeTomo 0.6.0 archive was delivered on 30 December 2026. SHA-256 `5f77db1c8b35d95ba6408b314f2e47ac7fdb1b21548a91bb40e7ada452b1b4be`. See the [Ubuntu quickstart](../../../STAGE_6_UBUNTU_QUICKSTART.md), [qualification limits](qualification.md) and [local completion report](STAGE_6_MORNING_REPORT.md).
