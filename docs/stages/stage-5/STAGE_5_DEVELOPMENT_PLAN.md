# Stage 5 development plan

## Scientific metadata and data ingestion

**H0–H5 passed · 0.5.0 · 29 December 2026** · [Ubuntu guide](../../../STAGE_5_UBUNTU_QUICKSTART.md) · [Qualification](qualification.md) · [Contracts](contracts.md) · [Inventory](inventory.md) · [Checklist](STAGE_5_DELIVERABLES.md) · [Implementation prompt](STAGE_5_OVERNIGHT_PROMPT.md)

[Roadmap and shared acceptance rules](../ROADMAP.md) · [Review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) · [Development library](../README.md)

## Researcher demonstration

Open a mixed Stage 4 project, import a native result without repeating its computation, inspect scientific fields offline and recover the same physical mappings after transfer. Researchers choose files and supply evidence. The importer determines the verified processing state.

## Milestones

The shared acceptance rules apply at every gate. Follow the listed dependencies. The final gate requires all preceding gates, the demonstration above and the shared release checks.

### H0 · Freeze the baseline and entry contracts · requires G8

Replay the accepted archive and inventory the four builds, files, measured fixtures, dependencies and permissions. Record Stage 4 gaps separately from new claims. Hand the option inventory to Stage 6 and the transfer inventory to Stage 7.

- Replay the Stage 4 demonstration from its released archive, verify the checksum and collect its matrix, evidence and performance measurements. Confirm every Stage 4 gate passed. Reconcile upgrade differences before reusing evidence.
- Compare help, manuals, source where available and executed commands. Include delegated and coupled operations. Track separate roles for motion, assembly, CTF estimation and refinement, alignment, geometry application, dose and CTF correction, reconstruction and quality assessment.
- Freeze required profiles, known gaps, test data permissions, numerical thresholds and performance budgets. Require one direct execution control per claimed native operation and documented boundary tests per profile. Set project query and memory budgets using the G7 measurements on declared hardware before optimizations.

### H1 · Scientific models and migration · requires H0

Provide a searchable field dictionary and selective CLI, Python and JSON access organized by series, acquisition, motion, optics, alignment, reconstruction, QC, lineage, conversions and original native records. Include field meaning, units, conventions, source revision, validity, uncertainty where supplied and reasons for missing values. Store QC definitions and processing relationships alongside values.

- Keep a frozen set of Stage 4 snapshots in the format selected at G1. Read, validate, export and import them with Stage 5 without changing their bytes. Compare IDs, correction history and physical mappings with the original reader. Test newer unsupported schemas and record explicit compatibility limits.
- Extend versioned records for backend-specific trajectories, fiducial tracks and rejection masks, local patch fits, spatial and temporal grids, tilt refinement, anisotropic sampling, defocus surfaces and per-view weighting as found in H0. Preserve original coefficients and model validity domains. Never substitute a global approximation for the canonical model.
- Provide a small backend-independent reader and evaluation examples. Test transforms at knots, between knots, at boundaries and beyond the valid field. Check coordinate composition, interpolation, handedness, precision and any declared inverse. Use independent expected coordinates and deliberate transposition, sign and unit errors.
- Migrate Stage 4 projects containing mixed branches. Verify unchanged IDs, equivalent mappings, selective array reads, missing evidence handling, rollback, corruption detection and backup recovery. Unknown model revisions remain inspectable with dependent operations blocked.

### H2 · Detector files and corrected views · requires H1

Test physical pixels and view identity before registration. Distinguish reading an EER stream from qualifying an entire acquisition. Preserve missing calibration and grouping ambiguity as explicit limits.

| Family | Expansion beyond Stage 4 | Proof required |
|---|---|---|
| TIFF and MRC | Inventory detector layouts, supported pixel modes, multi-frame ordering, header axes, gain and defect conventions, corrected images and stacks | Independently known frame values, physical orientation, metadata joins and rejection of ambiguous or malformed headers |
| EER | Cover the pinned readers' grouping, upsampling, render scale, gain orientation, frame selection, incomplete groups and dose policies | Independent event or frame totals, known render coordinates, image sampling and exposure history for each supported variant |

**L1T1 calibration finding.** The transpose and Y reversal in the [frozen H0 fixture](contracts.md#fixture-register) check the arithmetic of the reported 270° rotation. The [physical check on twenty original TIFF frames](../../../evidence/stage-5/H5/gainFrame4.log) established the mapping for stored detector rows. Transpose the original gain and reverse **both** axes before multiplication. The prepared mixed-study windows already have this orientation. See the [index formula and settings](detectors.md#l1t1-gain-in-stored-tiff-coordinates).

### H3 · Native and intermediate entry points · requires H2

Implement every row below with positive, missing-information and contradictory examples. For each pinned native format, verify semantic import and faithful export where representable. Reopen exports in the real reader. Record unrepresentable fields and refuse reductions pending Stage 7.

| Entry | Evidence to validate | Permitted continuation when verified |
|---|---|---|
| Raw movies | Frame order, sampling, gain, dose and detector orientation | Motion correction with required calibration |
| Corrected images | Source views, motion, resampling and weighting history | CTF estimation or alignment as eligible |
| CTF estimates | Optics, convention, units and image identity | Attach estimates to matching views, distinguish correction from estimation |
| Unaligned stacks | Axis order, sampling, angles, exclusions and alignment state | Fit alignment |
| Alignment results | Exact source stack, transform direction, local models and view keys | Apply geometry once or reconstruct with compatible engine |
| Aligned stacks | Applied geometry, resampling and correction history | Reconstruct without applying alignment again |
| Tomograms | Physical axes, origin, sampling, filters and known history | Inspect or compare, replay only with sufficient linked inputs |
| Native projects | Version, sidecars, settings, asset identities and lineage | Recover each supported result at its verified state |

Allow explicit evidence to resolve ambiguity. A stage label alone cannot advance processing. Keep incomplete records inspectable and explain blocked operations. Provide entry-specific diagnostics and next steps.

| Family | Expansion beyond Stage 4 | Proof required |
|---|---|---|
| Native metadata | IMOD transforms, angles and tracks, AreTomo3 tables and exact stack partners, Warp XML/settings/tomostar and RELION STAR optics, views and projections | Reopen the exported result with the actual target reader. Detect stale rows, disabled views, prior transformations, missing sidecars and mismatched identities |
| Aligned stacks | Global and local geometry, resampled pixels, aligned frames and externally applied corrections | Show which operations remain possible when originals are absent. Detect double alignment and unjustified inversion |
| Tomograms | Standalone volumes and linked external results with origins, axes, filtering, sampling and known reconstruction history | Compare physical landmarks after export and relocation. Distinguish reference-only use, inspection and reproducible reconstruction |

### H4 · Portable results and recovery · requires H3

Compare a snapshot import with whole-project relocation. Preserve original identities in provenance when a destination assigns new IDs. Demonstrate QC and field inspection without installed producers.

Transfer a multi-series alignment snapshot with local models to a separate project without the source database or producer. Test conflicting IDs, moved or missing assets, mismatched hashes and downstream reuse after verified relinking. Exercise actual files for each claimed profile. Import existing results without rerunning the producer. If a package file changes, require a new import with explicit lineage. Validate staged copies against their original digests before and after native execution.

### H5 · Ingestion release · requires H4

Deliver the field dictionary, format specification, importer table, example snapshots, standalone reader, migration guide and documented restrictions on downstream use.

## Review ledger

Record each started round, candidate, independent reviewer, scope and evidence link under evidence/stage-5/{gate}/ using the actual gate ID. Read the review boundaries before starting or resuming. Five reviews without PASS stop the run.

| Gate | Status | Started | Evidence required |
|---|---|---|---|
| H0 | [PASS](../../../evidence/stage-5/H0/README.md) | 1/5 | Verify G8, freeze the data profiles, thresholds and small test set, and record build drift. |
| H1 | [PASS](../../../evidence/stage-5/H1/round-2/review.md) | 2/5 | Check Stage 4 byte preservation, advanced model evaluation, field discovery, migration, rollback and deliberate coordinate errors. |
| H2 | [PASS](../../../evidence/stage-5/H2/round-2/review.md) | 2/5 | Exercise TIFF, MRC and real EER profiles with dose, gain, order, sampling and malformed-input controls. |
| H3 | [PASS](../../../evidence/stage-5/H3/round-2/review.md) | 2/5 | Test all eight entry points, reader reloads, correction tracking, stale sidecars and blocked invalid next steps. |
| H4 | [PASS](../../../evidence/stage-5/H4/round-2/review.md) | 2/5 | Resolve collisions and relink by digest, reject wrong assets, restore backup and demonstrate independent inspection. |
| H5 | [PASS](../../../evidence/stage-5/H5/round-1/review.md) | 1/5 | Reproduce the mixed import and relocation example on a clean installation. |

### H0 review history

1. 29 December 2026, 06:48 UTC. Reviewer h0_first, 8273085657d687b2e122d02be9ac7d5c9161bd1d. [Full H0 assignment](../../../evidence/stage-5/H0/assignment1.md) and installed import controls. [PASS](../../../evidence/stage-5/H0/round-1/review.md). Both readers reproduced 69 export digests. The generated gain file differs from G8 while oriented pixels and acquisition records match. [Drift control](../../../evidence/stage-5/H0/recheck-gain.log).

### H1 review history

1. 29 December 2026, 07:22:55 UTC. Reviewer h1_first, e3f562fa44ca0827d741093ab9dbbfe95a35e1ad. [H1 assignment](../../../evidence/stage-5/H1/assignment1.md) covering numerical models, fields, legacy bytes, migration and recovery. [FAIL](../../../evidence/stage-5/H1/round-1/review.md). Two different track dictionaries for a shared observation block made rejection identity depend on declaration order. [Reproduced and corrected](../../../evidence/stage-5/H1/fix1.md).
2. 29 December 2026, 07:34:18 UTC. Reviewer h1_second, abf59ab9bcb8ebac0e18aaf1e406da89e0939046. [Focused re-review](../../../evidence/stage-5/H1/assignment2.md) of track and rejection associations, selective inspection, transfer and affected regressions. [PASS](../../../evidence/stage-5/H1/round-2/review.md). All conflicting labels refused. Twelve independent CLI and Python comparisons and 69 frozen file checks agree.

### H2 review history

1. 29 December 2026, 08:32 UTC. Reviewer h2_first, 0cdf79ed39439ae98e5e4fd45e156b6cfb26afe3. [Full detector review](../../../evidence/stage-5/H2/assignment1.md) of raster, event, calibration, association and resource controls. [FAIL](../../../evidence/stage-5/H2/round-1/review.md). MDOC priors omitted excluded dose and the first installed measured replay stopped at the memory guard. [Reproduction and correction](../../../evidence/stage-5/H2/fix1.md).
2. 29 December 2026, 08:42 UTC. Reviewer h2_second, 73f992213629bc75871ed04ff88fc5968806c1e8. [Focused review](../../../evidence/stage-5/H2/assignment2.md) of combined prior doses, excluded exposures and installed measured replay. [PASS](../../../evidence/stage-5/H2/round-2/review.md). Both interfaces rejected the short prior. All 87 RELION groups and ten IMOD samples matched.

### H3 review history

1. 29 December 2026, 09:34 UTC. Reviewer h3_first, 7c18c325fac91aed0bbfe8a85df1f12a72b941ab. [Full H3 review](../../../evidence/stage-5/H3/assignment1.md) of all eight starts, four pinned reader families, recovery, correction boundaries and [installed native results](../../../evidence/stage-5/H3/README.md). [FAIL](../../../evidence/stage-5/H3/round-1/review.md). The scientific and reader checks passed. Unbudgeted browsing copies crossed the configured reserve for both corrected images and an IMOD project.
2. 29 December 2026, 09:53 UTC. Reviewer h3_second, 88c14d738ed8a65596318b1a402f835736acc447. [Focused review](../../../evidence/stage-5/H3/assignment2.md) of the [storage correction](../../../evidence/stage-5/H3/fix1.md), reserve, complete browsing costs, export, interruption, recovery and installed regressions. [PASS](../../../evidence/stage-5/H3/round-2/review.md). Both size controls matched independently predicted growth. All 72 tests passed, with exact native exports and both writable products charged.

### H4 review history

1. 29 December 2026, 11:07 UTC. Reviewer h4_first on 77a0d949c2ba218add4d3ba113259601ab84415a. [Full H4 assignment](../../../evidence/stage-5/H4/assignment1.md) for transfers, identity, relinking, recovery, offline models and QC, staged input verification, native reuse and resource checks. [FAIL](../../../evidence/stage-5/H4/round-1/review.md). A revised IMOD transform published without its earlier revision when the new ledger moved up one directory and referred to the same sidecars with a common prefix.
2. 29 December 2026, 11:18 UTC. Reviewer h4_second on eb712f4cc84c4c03f322da43bd292ae257ee1266. [Focused review](../../../evidence/stage-5/H4/assignment2.md) of [same-path ancestry and transfer regressions](../../../evidence/stage-5/H4/fix1.md). [PASS](../../../evidence/stage-5/H4/round-2/review.md). Both layouts require the parent. Six exports, 152 coordinates and 36 focused tests passed.

### H5 review history

1. 29 December 2026, 14:13:21 UTC. Reviewer h5_first on 9f0ed82ac8fc00f9553dd4cd37ce682d991a633a, 0.5.0 archive SHA-256 da5649cec23326ffd33d4c410c92d0e450aab9d211a67d2d8d618ada651a7a3b. [Independent release review](../../../evidence/stage-5/H5/assignment1.md) of the allowlisted archive, clean installation, upgrade and rollback, mixed native intake, disconnected transfer, physical controls, workspace recovery and cumulative evidence. [PASS](../../../evidence/stage-5/H5/round-1/review.md) at 14:28 UTC. The reviewer reproduced the archive exactly. All 93 mappings and 496 observations per copy agreed to within 2.28e−13 Å. The relocated receiver reproduced all 25 files. The [installed runs](../../../evidence/stage-5/H5/README.md#applicable-regressions) covered 1,457 distinct applicable tests.

The [mixed example](mixed-entry.md) uses the original 0.4.0 demonstration. The [nine-view exercise](../../../STAGE_5_UBUNTU_QUICKSTART.md#transfer-a-native-result-to-a-second-project) works with the 0.5.0 package alone. See the [qualification limits](qualification.md) and [local delivery record](../../../evidence/stage-5/H5/README.md#local-delivery-and-cleanup). Later stages require a separate request.
