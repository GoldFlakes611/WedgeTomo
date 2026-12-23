# Stage 5 development plan

**Review scope.** Before assigning, conducting or resuming a review, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md). Apply its release-blocking criteria and five-review stop to every milestone. Historical examples and evidence do not expand the assignment.

## Comprehensive compatibility and production readiness

**Planned · 22 December 2026 · Depends on Stage 4 delivery**

[Checklist](STAGE_5_DELIVERABLES.md) · [Implementation prompt](STAGE_5_OVERNIGHT_PROMPT.md) · [Stage 4 contract and milestones](../stage-4/STAGE_4_DEVELOPMENT_PLAN.md) · [Development library](../README.md)

## 1. What completion looks like

A researcher brings a heterogeneous project of 30–100 tilt series. Some series start with raw EER movies, others with TIFF or MRC movies, existing aligned stacks or external results. They discover the relevant options of each installed backend, preview which results can be reused and understand exactly what a proposed conversion changes. They compare global, fiducial, patch and local fits, preserve alternative reconstructions and process selected branches in one batch. After a move to another machine they can still inspect every model and identify missing dependencies before rerunning anything.

Stage 5 targets all scientifically relevant tomogram construction features of the pinned IMOD, WarpTools, AreTomo3 and RELION builds. Freeze the exact builds and inventory at H0 after Stage 4. The plan is comprehensive about coverage, with evidence required separately for every support claim. A native option may work even when no other package can consume its result.

Keep the [Stage 4 scientific and service contracts](../stage-4/STAGE_4_DEVELOPMENT_PLAN.md#3-scientific-contract-to-freeze-before-adding-producers). Keep the CLI and reusable Python services as the interfaces. GUI, TUI, interactive pipeline design, picking, extraction, subtomogram averaging, segmentation, new PyTorch kernels and production cluster deployment remain outside the release.

## 2. How to measure coverage

Build two linked inventories. The first tracks what each producer and consumer can do. The second tracks what can pass between them. Generate user documentation from the same records used by preview and execution.

| Inventory | Key | Required evidence |
|---|---|---|
| Operation | Package build, executable, actual engine, operation, mode, scientific parameter and dependency | Source or help reference, default, units, allowed values and interactions, effective native setting, fixture, measured result and limitation |
| Transfer | Source and target profiles, role, model family, frame, correction history and parameter predicates | Field mapping, independent evaluator, round-trip tolerances, counterexample, loss report, verdict and evidence for these builds |

Treat a profile as a documented set of input and option conditions that use the same scientific representation. Test boundaries and interacting options explicitly. A family of conversions can share evidence only when the implementation and invariant are the same. Include non-default options, negative cases and both directions. Never infer the reverse from the forward result. Test representative end-to-end combinations in addition to individual transfers.

Report counts by backend and operation, including the denominator, excluded items and reasons. Separate format recognition, native execution, semantic import, downstream export and successful reuse. An unimplemented in-scope feature is a gap. A demonstrated inability of a target to express a model is a valid unsupported conversion. Unknowns remain unverified. Never improve a coverage percentage by reclassifying missing work. Resolve outstanding in-scope gaps or obtain a documented scope decision before declaring parity.

## 3. Milestones and acceptance criteria

### H0 · Freeze the qualification inventory · requires G8

- Replay the Stage 4 demonstration from its released archive, verify the checksum and collect its matrix, evidence and performance measurements. Confirm every Stage 4 gate passed. Reconcile upgrade differences before reusing evidence.
- Compare help, manuals, source where available and executed commands. Include delegated and coupled operations. Track separate roles for motion, assembly, CTF estimation and refinement, alignment, geometry application, dose and CTF correction, reconstruction and quality assessment.
- Freeze required profiles, known gaps, test data permissions, numerical thresholds and performance budgets. Require one direct execution control per claimed native operation and documented boundary tests per profile. Set project query and memory budgets using the G7 measurements on declared hardware before optimizations.

### H1 · Advanced scientific models · requires H0

- Keep a frozen set of Stage 4 snapshots in the format selected at G1. Read, validate, export and import them with Stage 5 without changing their bytes. Compare IDs, correction history and physical mappings with the original reader. Test newer unsupported schemas and record explicit compatibility limits.
- Extend versioned records for backend-specific trajectories, fiducial tracks and rejection masks, local patch fits, spatial and temporal grids, tilt refinement, anisotropic sampling, defocus surfaces and per-view weighting as found in H0. Preserve original coefficients and model validity domains. Never substitute a global approximation for the canonical model.
- Provide a small backend-independent reader and evaluation examples. Test transforms at knots, between knots, at boundaries and beyond the valid field. Check coordinate composition, interpolation, handedness, precision and any declared inverse. Use independent expected coordinates and deliberate transposition, sign and unit errors.
- Migrate Stage 4 projects containing mixed branches. Verify unchanged IDs, equivalent mappings, selective array reads, missing evidence handling, rollback, corruption detection and backup recovery. Unknown model revisions remain inspectable with dependent operations blocked.

### H2 · Comprehensive entry and interchange profiles · requires H1

| Family | Expansion beyond Stage 4 | Proof required |
|---|---|---|
| TIFF and MRC | Inventory detector layouts, supported pixel modes, multi-frame ordering, header axes, gain and defect conventions, corrected images and stacks | Independently known frame values, physical orientation, metadata joins and rejection of ambiguous or malformed headers |
| EER | Cover the pinned readers' grouping, upsampling, render scale, gain orientation, frame selection, incomplete groups and dose policies | Independent event or frame totals, known render coordinates, image sampling and exposure history for each supported variant |
| Native metadata | IMOD transforms, angles and tracks, AreTomo3 tables and exact stack partners, Warp XML/settings/tomostar and RELION STAR optics, views and projections | Reopen the exported result with the actual target reader. Detect stale rows, disabled views, prior transformations, missing sidecars and mismatched identities |
| Aligned stacks | Global and local geometry, resampled pixels, aligned frames and externally applied corrections | Show which operations remain possible when originals are absent. Detect double alignment and unjustified inversion |
| Tomograms | Standalone volumes and linked external results with origins, axes, filtering, sampling and known reconstruction history | Compare physical landmarks after export and relocation. Distinguish reference-only use, inspection and reproducible reconstruction |

Transfer a multi-series alignment snapshot with local models to a separate project without the source database or producer. Test conflicting IDs, moved or missing assets, mismatched hashes and downstream reuse after verified relinking. Exercise actual files for each claimed profile. Import existing results without rerunning the producer. If a package file changes, require a new import with explicit lineage. Validate staged copies against their original digests before and after native execution.

### H3 · Backend functionality and advanced parameters · requires H1 and H2

- Expose the scientific parameter inventory through typed configuration, discovery and concise CLI help. Show ordinary defaults, advanced options and effective values. Test invalid dependencies, coupled steps, implicit overrides, build drift and reproducibility from recorded settings. Do not rely on an unchecked pass-through string.
- Cover IMOD bead and patch workflows including available local fits, AreTomo3 local alignment and reconstruction modes, Warp motion grids, CTF and tilt refinements, reconstruction and native wrappers, and RELION tomography operations supported by its actual build. Verify every claimed GPU path with device evidence. Test direct and delegated configurations separately where both exist.
- For each actual engine compare a direct native run with the adapted run on identical pinned inputs. Check estimates and corrected pixels or volumes within predetermined numerical bounds. Validate quality metadata and model reuse after clean reload. Detect wrapper-triggered refitting, forced exclusions, hidden filtering and altered defaults.
- Record a verdict for each H0 inventory item. A mode available only as a coupled operation must identify its inputs and products precisely. Unavailable scientific parameters and unaccounted output fields remain explicit gaps.

### H4 · Directional compatibility and informed loss handling · requires H2 and H3

- Populate all applicable producer-to-consumer entries using the Stage 4 four statuses. Include transitions between versions and native reimports. Test lossless transfer, representable approximation, impossible conversion and unknown build. Verify mixed findings and status precedence against the actual resulting model.
- For a fixture with nonzero local displacement, evaluate the exact and reduced mappings over the field. Report the dropped component, affected views, spatial distribution and maximum displacement in physical units. Confirm the report bounds observed error. Distinguish irreversible image resampling from dropping descriptive metadata.
- Preserve default refusal of lossy execution unless an explicit product decision permits it. If authorized, bind consent to exact revisions, affected members, conversion, build, parameters and disclosed losses. Reject stale consent on change. Test refusal, cancellation and audit replay. Never treat a prior run as blanket consent. No UI work is required.
- Prove that a consumer sees only the intended derived data, that the source model remains available for faithful routes and that a later conversion cannot silently restore discarded information. Regenerate matrix documentation and compare it programmatically with service verdicts.

### H5 · Measured qualification · requires H4

Use complementary data selected for distinct risks. Record acquisition conditions, rights, checksums, independent expectations, exclusion rules and what each dataset cannot establish. Reuse one series across categories where it actually provides the evidence. Two or three representative series per dataset are a planning estimate.

| Evidence | Question to answer |
|---|---|
| Asymmetric synthetic phantom and known distortions | Are scale, hand, axis order, deformation, CTF convention and landmark positions correct under each conversion? |
| EMPIAR-10491 TS_1 documented preparation | Do previous measured results and view identities survive the new format and adapters? |
| Fiducial-rich acquisition | Are bead identities, missing tracks, residual trends and held-out projections consistent across fits? |
| Low-contrast fiducial-less cellular or lamella series | Do patch coverage, excluded views, local shifts and reprojections explain differences between global and local models? |
| Alternative detector or acquisition including real EER | Are event grouping, gain, sampling and dose preserved through reconstruction? |

Compare native and WedgeTomo runs separately from cross-algorithm comparisons. Record discrepancies, investigate unexplained systematic changes and keep failed cases. Published volumes are independent context. Differences in cropping, filtering, normalization or proprietary processing preclude using pixel correlation as ground truth. Require synthetic controls to catch deliberately wrong but plausible results. Mark missing required data as blocked.

### H6 · Scale, recovery and operator experience · requires H4

- Create reproducible projects with 5, 30, 100 and a proposed 500 series. Include at least two competing alignments, mixed selections, repeated attempts and shared inputs. Use generated records for scale and representative real GPU jobs for device measurements. Report which workloads were synthetic.
- Measure job snapshot size and duplication across retries and branches, standalone read time and total project storage including all snapshots. Compare compressed and uncompressed arrays for numerical equality.
- Measure database, model blocks, indexes, retained native evidence and images separately. Report bytes per series, incremental branch cost, peak RAM and VRAM, cold and warm query timings, submission, retry, backup and restore. Compare with H0 budgets and the proposed typical 1 MB per series target. Investigate costs approaching gigabytes of metadata. Avoid hard-coded project limits.
- Exercise cancellation, memory pressure, disk exhaustion in disposable storage, interrupted publication, worker disappearance, concurrent readers and competing GPU jobs. Verify no orphan reservations, overwritten products, duplicate dispatch or incorrect preferred results. Restore to a different path with some external assets absent.
- Have an independent reviewer perform discovery, preview, mixed selection, partial export, failed-member diagnosis and retry from the CLI guide alone. Verify JSON schema stability, exit status, actionable errors and identical scientific decisions via Python. Document any breaking change and migration.

### H7 · Release and coverage audit · requires H0–H6

Reconcile both inventories against actual validation records. Require every in-scope native capability to pass or carry an explicit approved scope change. Every required transfer needs a substantiated verdict. Do not count unverified cells as qualified. Run the full portable, CPU, physical GPU and measured regression suites, including earlier Stage 4 recipes. Repeat clean installation, archive checksum, upgrade, rollback from backup, relocation and missing-dependency checks. Publish the format specification, parameter catalog, compatibility matrix, measured report, resource guidance, limitations, migration guide and reproducible CLI examples. Keep private evidence and third-party software outside the release.

## 4. Review ledger

| Gate | Status | Evidence to record |
|---|---|---|
| H0 | Planned | Frozen inventory, baselines and budgets |
| H1 | Planned | Model evaluation and upgrade |
| H2 | Planned | File profiles and native reloads |
| H3 | Planned | Parameter audit and execution controls |
| H4 | Planned | Directional matrix and loss tests |
| H5 | Planned | Measured qualification and negative controls |
| H6 | Planned | Benchmarks, recovery and operator review |
| H7 | Planned | Coverage audit and release verification |

Record links to independent per-criterion verdicts under evidence/stage-5/Hn/ using each actual gate ID. Follow [repository instructions](../../../AGENTS.md). Review material changes within the remaining rounds. Outstanding prerequisites, required skips or missing sign-off prevent PASS. Apply the five-review stop even if checks remain blocked. Revisit this plan after G8 with observed capability and performance data.
