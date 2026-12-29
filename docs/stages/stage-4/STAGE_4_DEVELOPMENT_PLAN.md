# Stage 4 development plan

**Review scope.** Before assigning, conducting or resuming a review, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md). Apply its release-blocking criteria and five-review stop to every milestone. Historical examples and evidence do not expand the assignment.

## GPU integration and interoperable tomogram construction

**G0–G8 passed · 25 December 2026 UTC · 0.4.0 from baseline 0.3.0**

[Checklist](STAGE_4_DELIVERABLES.md) · [Implementation prompt](STAGE_4_OVERNIGHT_PROMPT.md) · [Stages 5–8 roadmap](../ROADMAP.md) · [Stage 5](../stage-5/STAGE_5_DEVELOPMENT_PLAN.md) · [Release baseline](../../../SUMMARY.md#release-status)

## 1. Researcher outcome

Start with raw movies, corrected views, an unaligned stack, an aligned stack or a finished volume. Use one project to process two or more series, try competing alignments, inspect the differences and select a different winner for each series. Submit one reconstruction batch from those selections. Repeat a failed member without rerunning its siblings. Reopen the project on a machine without the producers installed and explain exactly how a voxel relates to the original views, to the extent the input evidence allows.

The release demonstration starts with Warp motion correction, compares AreTomo3 global alignment against IMOD patch tracking, then reconstructs the selected geometries in RELION on CPU and a qualified GPU engine. Use the same included views and physical frame for comparison. Demonstrate IMOD fiducial fitting separately. Also demonstrate a route with CTF and dose treatment explicitly enabled. Publish the exact working recipes and the reasons any routes were refused.

This stage covers a tested subset of each operation. [Stages 5–8](../ROADMAP.md) expand ingestion, backend parameters, conversion coverage and quality control. All five stages end at reconstructed tomograms. They defer GUI, TUI, a visual pipeline editor, particle picking, template matching, extraction, subtomogram averaging, segmentation and replacement PyTorch algorithms. The older [Stage 2 roadmap](../stage-2/STAGE_2_DEVELOPMENT_PLAN.md#13-phase-b--nvidia-workstation-and-wsl-ubuntu) supplies research leads. Its downstream tasks and Stage 3 S8 compute sessions remain separate.

## 2. Starting evidence and questions to resolve on the workstation

Baseline 0.3.0, checkout 5dea11a. Read the [import limits](../../imports.md), [measured format](../../measured.md), [execution contracts](../stage-3/execution-contracts.md), [compatibility research](../../../reverse_engineer/compatibility/README.md) and [AreTomo3 report](../../../reverse_engineer/ARETOMO_ALIGNMENT.md). Preserve the original scopes of those results. A local inventory on 22 December found the following leads. Paths below are relative to the developer home directory. They are discovery hints, never installation defaults.

| Evidence | Implication for qualification |
|---|---|
| WSL 2, one RTX 2080, 8192 MiB VRAM, approximately 7.7 GiB WSL RAM at inventory. Driver 610.88. Prior stress test used up to a 2 GiB single allocation. | Recheck available memory and host pressure before each workload size increase. Neither reported capacity nor the stress test determines safe production dimensions. |
| Local wedge-checks/README.md, warp.log and warp/motion.log record WarpTools 2.0.0dev41, help banner 2.0.0 and synthetic fs_motion. | Pin the actual package and worker binaries. Probe fs_ctf, ts_ctf, ts_import_alignments and ts_reconstruct independently. Distinguish ts_aretomo3 from ts_aretomo and the Etomo wrappers. |
| Local at/ contains AreTomo3 2.2.2 and a 2.2.0 manual. wedge-checks/test-at used command 1 with alignment and CTF correction disabled. TIFF loader warning and incomplete-prefix crash reported. | Require an actual alignment run. Stage exact filenames in an isolated directory. Test TIFF separately before enabling it. Do not infer command 2 restoration or standalone CTF support. |
| RELION 5.1.1 checkout under wedge-cpu/relion-e7823d2650c1ee752f819f27ab173c1839a05b47. See src/motioncorr_runner.cpp and src/jaz/tomography/programs/reconstruct_tomogram.cpp. | The motion runner passes GPU IDs to external MotionCor2. The local CUDA smoke test ran relion_refine classification. Neither establishes GPU tomogram reconstruction. Retain the verified CPU path. |
| IMOD 5.1.12 CPU baseline, separate tilt-gpu smoke test in wedge-checks/tilt.log. | Compare with the CPU control. Disable silent CPU fallback and verify actual device execution. |

The historical Warp and AreTomo3 source revisions in the research library have not been matched to these installations. Their full source checkouts were not located during planning. Record exact source paths when available, distinguish manuals from source and test the installed binaries. Report unresolved behavior as unverified. Never modify reference trees.

### Dependency setup and verification

Apply this procedure at G0 and whenever a required dependency or executable is missing, broken or incompatible during G1–G8. This is an implementation task for the agent. Keep normal WedgeTomo previews, missing-backend diagnostics and deliberate absence tests free of installation side effects.

1. Check the selected launcher and environment, including compilers, shared libraries, readers, delegated executables and GPU workers. Reuse a compatible installation after verifying it. Distinguish a missing build component from an operation the upstream software does not implement.
2. Download missing requirements from official upstream sources or trusted package repositories. Pin the version or revision and verify published checksums or signatures when available. Build from source in a separate workspace, resolving build and runtime dependencies as needed. For binary-only distributions, install the official compatible package and document the exception. Keep existing working environments and reference trees intact.
3. Run upstream checks where available and a small functional test through the same launcher and environment the adapter will use. Exercise the required operation with a known input and check exit status and expected output contents. For a library, call the required API. For GPU work, confirm actual device use and exclude CPU fallback. A version banner or successful compilation alone is insufficient.
4. Record the source, version, hashes, build flags, environment, commands, logs and expected versus observed output in the gate evidence. Recheck after changes. A smoke test establishes readiness for integration only. Scientific acceptance still requires the later controls.
5. Proceed with dependent work only after the relevant functional check passes. Diagnose failures, correct the setup and retest. If a genuine blocker remains, record attempts and the exact unmet prerequisite, keep that work blocked and continue independent tasks.

## 3. Scientific contract to freeze before adding producers

Extend the [project catalog](../../catalog.md) and existing revision, role and attempt records. WedgeTomo owns every accepted scientific value. Import a native file into a new validated revision, export from pinned WedgeTomo values into disposable native inputs, then parse and validate native results into new revisions. A changed XML, STAR or ALN file cannot update existing history. Preserve native evidence by digest and record what cannot yet be interpreted. Opaque data alone cannot qualify a conversion.

| Record | Minimum information required when applicable |
|---|---|
| Acquisition and view ledger | Stable series, exposure, movie, frame and view IDs. Record acquisition, stack and tilt order separately, repeat angles, exclusions with reason, gain orientation, detector coordinates, frame groups, original sampling and exposure before each view including excluded doses. |
| Geometry and sampling | Named source and destination frames, axis directions, handedness, pixel centers, volume origin, angle order and sign, physical units, crops, flips, binning and transform composition order. Distinguish a fitted transform from an already resampled image. |
| Motion and alignment | Trajectories, patch or bead tracks, confidence, residual definitions, global transforms, projection matrices and local models. Describe grid domain, basis, knot order, interpolation, boundary behavior, direction and precision. Distinguish absent, unknown and explicitly zero. |
| Optics and corrections | Voltage, Cs, contrast, U/V defocus, astigmatism direction, phase, tilt-dependent gradients, defocus hand, dose units and weighting model. Track estimated, requested and actually applied operations in order, including gain, motion, CTF, filtering and resampling. Preserve weighted and unweighted assets separately. |
| Volume and quality | Dimensions, voxel spacing, orientation, origin, algorithm, filter, included view IDs, parent digests and available half-set history. Store metric units, population, method and uncertainty. Do not infer missing acquisition data from a volume. |
| Execution and transfer | Operation, adapter and schema versions, wrapper and actual producer, resolved defaults, environment identity, native arguments, resource assignment, conversion verdict, losses and artifact hashes. Link each result to one attempt and immutable input pins. |

Keep searchable fields in project-local SQLite. Store compact typed arrays in versioned binary blocks where useful, with shape, axis labels, dtype, byte order, compression, checksum and bounded decoding. Prefer native mathematical coefficients over sampled dense fields when equivalent. Share unchanged blocks across revisions. Keep movies, images, volumes and bulky evidence as managed or tracked assets outside the metadata payload. Define portable relative references and explicit missing-asset states. Document the wire format with independent reader examples that need no backend installation.

Measure the central database and all job snapshots separately and together. Count SQLite plus all required blocks, indexes and revision overhead separately from image and evidence bytes. Proposed planning target is about 1 MB per series for a typical workflow. Measure fixed costs and worst cases too. Never meet a size target by discarding model parameters, reducing precision silently or moving essential metadata into the excluded evidence category.

### G1 snapshot benchmark and format decision

Before freezing the job format, prototype both encodings against the same versioned scientific schema. The authoritative project database stays SQLite.

- **SQLite (.wtmd)** uses typed array blocks and a closed, portable database with no journal dependencies.
- **JSON + NPZ** uses a UTF-8 manifest with optional numeric-only NPZ arrays. Disable pickle, check relative paths and sidecar hashes, and publish the entire staged directory as a unit.

Use identical seeded records for small metadata-only jobs and array-heavy motion and local alignment jobs at 1, 5, 30, 100 and 500 series. Include repeated revisions. Match precision, compression effort and durability guarantees. Require both prototypes to undergo independent readback, exact array and identity checks, physical mapping comparisons, relocation, corruption, missing-component and interrupted-publication tests. Disqualify any candidate with unresolved fidelity or recovery errors.

Before timing, record workload priorities, acceptable budgets and a meaningful difference threshold. Alternate candidate order, separate first reads from warm reads and report repeated trials, medians and spread. Measure complete write and publication, validation, full reload, single-series lookup, array loading, peak memory, total bytes and file count. Include all sidecars and checksum work. Compare independent scripting effort and transfer complexity. Preserve scripts, raw measurements, environment and fixture hashes under evidence/stage-4/G1/.

Obtain independent benchmark review and record the decision and trade-offs in the architecture log before committing to a production encoding. If performance is comparable, prefer the simpler reliable workflow for inspection and transfer. If neither qualifies, fix and retest. Carry only the chosen format into release and Stage 5.

### Job snapshot contract

The existing project database is the sole authority. Publish one immutable snapshot per published scientific job revision. A revision can cover many series. Use a revision-specific location under the job, for example `Alignment/job003/revisions/<revision-id>/`. Preserve earlier snapshots across retries, selections and relocation. Failed attempts publish none. For partial batches include only validated results and identify missing members explicitly.

- Define a standalone, versioned subset of the canonical schema shared with the project. Include source project, job, revision and attempt identities, operation, effective parameters, build identities, pinned inputs, outputs, view ledger, relevant upstream scientific context, models, corrections and provenance. Include the required typed numerical blocks with lossless compression where beneficial. Exclude unrelated history, machine secrets and image data. Reference assets by portable locator and digest.
- Generate from frozen canonical records in staging. Finalize all files and verify schema, integrity and semantic agreement, then record the snapshot digest and location in the project publication record. Reconcile interrupted publication before exposing results or retrying. Never ingest edits automatically or overwrite a published snapshot.
- Provide `wedge metadata inspect FILE`, `wedge metadata validate FILE` and `wedge metadata export FILE --json`. Open read-only without a project or backend. Document typed array export and distinguish internal consistency, verified external digest and asset availability. A standalone file cannot authenticate itself.
- Support explicit cross-project import as new validated records with retained source identities. Resolve collisions without overwrites. Permit inspection with missing assets and require verified inputs before downstream processing. Treat imported files and paths as untrusted. Bound decoding and reject incompatible versions. Verify documented input limits with malformed disposable fixtures under the Scientific Review Boundaries.

## 4. Service and compatibility contract

Extend the typed Python services behind the CLI. Keep numerical transforms independent of storage. Map existing recipes, operations, placement, batch submission and master APIs before adding commands. Supply versioned JSON request and result schemas, stable reason codes, human summaries and saved configurations. The following are proposed service responsibilities, not current commands.

1. **Discover** lists operation, implementation, wrapper chain, build, hardware, parameters, defaults, units, ranges, interactions, required roles and output variants. Flag missing installations separately from scientific incompatibility.
2. **Preview** resolves a recipe against exact series and revisions without writing a project or launching a job. Return per-member conversion checks, missing evidence, effective settings, resource demand and alternatives. A result-dependent check remains pending until that result exists.
3. **Execute** rechecks pins, hashes, executable identity and compatibility before launch. Use the existing stage, validate, publish sequence. Model a coupled executable as one attempt with explicit products. Never imply each internal step is independently callable.
4. **Compare and select** returns like-for-like metrics, coverage and warnings. Save a versioned series-to-revision selection. Freeze it at batch submission. A new selection changes future defaults only. Existing outputs remain queryable with their original dependencies.
5. **Inspect and recover** exposes task status, logs, lineage, cancellation, partial success and targeted retries. A saved recipe can target earlier products by role. The engine validates dependencies and cycles. Interactive chain design and approval dialogs belong to a later UI.

Evaluate each directional conversion for a specific operation, build, model, parameters, actual asset state and downstream requirements. Emit one overall status plus field-level findings with source, destination, affected IDs, preserved values, transformation, discarded information, likely consequence, mitigation and evidence reference. Return every finding even if another already blocks execution.

| Status | Example and proposed dispatch policy |
|---|---|
| Fully supported | A validated global transform round-trips at the required physical coordinates. Eligible after normal resource and input checks. |
| Partially supported | A tested approximation can retain the global fit while dropping a local field. Report the lost displacement and its implications. Block automatic execution by default. |
| Unsupported | The consumer needs original unresampled images and only a resampled stack survives. Block the route. |
| Unverified | A build, convention or parameter range lacks applicable evidence. Block the route. |

A known impossibility takes precedence over unknown behavior, then documented loss, then full fidelity. Separate a missing executable or busy GPU from the scientific verdict. Do not silently omit a blocked series. Let the operator explicitly submit a named eligible subset. Lossy execution and the granularity of consent remain open product decisions. Until resolved, exercise approximations only in isolated validation fixtures. Keep the original canonical revision intact.

## 5. Milestones and acceptance criteria

All gates include the [common checks](STAGE_4_DELIVERABLES.md#common-checks). Dependencies below govern sign-off. Independent research and fixtures can proceed earlier. Record actual verdicts in section 6.

### G0 · Establish the baseline and test oracles

- Apply [dependency setup and verification](#dependency-setup-and-verification) to baseline tools. Record verified launchers and reproducible setup instructions for subsequent gates.

- Reproduce the portable suite, CPU synthetic proof and available measured checks. Inventory exact dataset availability, host resources, package versions, executable hashes, dynamic dependencies, device visibility and known failures. Preserve previous releases and projects.
- Build a table by operation for IMOD, Warp, AreTomo3 and RELION. Separate native, delegated, coupled and unavailable modes. For each in-scope RELION CUDA candidate trace the executable to the actual compute implementation. If available, require its integration and device proof in G5 or G6. If none exists, publish the evidence and limitation. An inconclusive search stays open.
- Freeze fixtures, physical conventions, expected outputs, numerical tolerances with justification and quality failure rules before running candidates. Include asymmetric landmarks, withheld points, fractional shifts, odd/even dimensions, nonuniform doses, repeated angles, frame remainders and a deliberate mirror. Inventory measured movie, gain, MDOC, EER and bead-track inputs and identify missing test data early.

### G1 · Canonical metadata and persistence · requires G0

- Complete the section 3 snapshot benchmark and decision before implementing the selected encoding.
- Publish and independently read a job snapshot from a multi-series alignment. Check CLI inspection, JSON equivalence, corruption detection and explicit import into an unrelated project. Simulate interruption, partial success and retry. Verify original bytes and project authority remain intact.
- Implement section 3, document extensions and unsupported versions. Migrate copies of prior projects transactionally. Verify crash rollback, read-only preview, backup, relocation, missing assets, corrupt blocks and old-client behavior. Preserve all old identities.
- Round-trip one global model and one small nonuniform local model through an independent reader. Evaluate off-grid points, boundaries and inverse direction where defined. Query one series without inflating unrelated arrays. Mutate preserved native copies and demonstrate unchanged canonical values with explicit evidence warnings.

### G2 · Operations and conversion checks · requires G1

- Implement section 4 with a registry shared by CLI, Python and generated matrix documentation. Supply example requests and JSON snapshots for all four verdicts, mixed batches and post-output rechecks. Confirm dry runs create no jobs or native files.
- Reject contradictory corrections, unsupported flags, defaults that change with the build and invalid combinations. Detect stale plans, changed files and ambiguous order even after a successful preview. Verify that rejected conversions never launch.

### G3 · Entry points · requires G1 and G2

| Input | Required demonstration and rejection case |
|---|---|
| MRC and TIFF movies | Process a documented movie profile of each with linked exposure metadata and known gain operation. Check axis mapping, frame count, binning and sums. Reject mismatched gain, ambiguous stack type and truncated frames. |
| EER movies | Decode one actual EER profile through a pinned reader. Compare frame grouping, final incomplete group, rendered sampling and dose accounting with an independent reference. Reject unsupported variants and silent frame loss. A missing sample leaves this gate partial. |
| Unaligned series | Import ordered corrected views and a stack with explicit identity mapping. Enter at alignment. Refuse angle-only joins with duplicate or missing identities. |
| Aligned series | Import a global transform with its exact source or an already resampled stack with its frame and angle ledger. Reconstruct without double application. Refuse unsupported reverse mapping. |
| Reconstructed tomograms | Import standalone and linked MRC volumes, verify physical axes and scale, inspect, export and relocate. Preserve unknown provenance and block operations requiring absent projections. |

### G4 · Physical GPU execution · requires G0 and G2

- Extend local placement, dispatch, worker, master and recovery together. Keep CPU jobs usable without CUDA. Distinguish real devices from Slurm probes. Start with one native GPU task at a time on this workstation. Coordinate reservations across projects sharing the device. Respect inherited visibility and map the selected physical device to the child index.
- Record device identity, available and peak VRAM, system memory, elapsed time, native logs and independent evidence of device activity. Check host pressure before scaling. Use bounded fixtures and controlled failure injection. Reconcile worker descendants and device ownership before reuse after cancellation, restart, memory failure or lost contact.
- Demonstrate contention between two projects, concurrent CPU progress within budget, hidden GPU, unavailable telemetry and attempted silent fallback. Never advertise a CPU run as GPU. Leave production Slurm GPU qualification outside this gate.

### G5 · Movies, assembly and corrections · requires G3 and G4

- Run WarpTools motion on both synthetic and measured movies. Verify shifts, gain, detector orientation, frames, average intensity, sampling and dose with independent sums or known motion. Assemble tilt series with exclusions and preserve acquisition order. Compare an IMOD CPU control.
- Qualify a Warp CTF estimation route, including series estimation after alignment if required. Use synthetic spectra with known anisotropy and measured fit diagnostics. Verify unit, angle, phase and hand conversion. Test dose weighting and retain an unweighted branch. Reject applying the same correction twice. A post-alignment test may use a known imported G3 alignment.
- Evaluate any applicable RELION GPU preprocessing identified by G0. Pin the real producer for delegated work. Compare direct native runs on identical inputs with adapter results.

### G6 · Alignment and reconstruction · requires G5

- Fit known fiducials with IMOD and exercise fiducial-less IMOD patch tracking and AreTomo3 global alignment. Verify trajectory IDs, included views, dark exclusions, tilt signs and residuals. For AreTomo3 command 1 start with an explicit global mode, matching stack, recorded patch settings and acquisition table. Qualify additional export modes independently.
- Transfer the same alignment to RELION CPU and a GPU reconstruction path. Qualify Warp ts_import_alignments and ts_reconstruct on staged inputs, reload XML and check offsets in physical units against original movie identities. Exercise AreTomo3 reconstruction with verified geometry and document whether it can reuse external fits. Test IMOD tilt-gpu against its CPU control. Include any applicable RELION CUDA reconstruction identified by G0.
- Prove one complete CTF-corrected, dose-weighted reconstruction and one uncorrected control. Check orientation, spacing, intensity bounds and withheld landmark errors without post hoc fitting. Record the actual engine behind wrappers. Attempts that refit cannot count as reuse.

### G7 · Branches, batching and scientific demonstration · requires G6

- Deliver section 1 from saved CLI configurations, including a measured mixed-backend run, the same-selection comparison and an independent synthetic round trip. Repeat with changed exclusions, one broken input, a stale selection, cancellation and selective retry. Verify parent pins, successful siblings and previous volumes remain intact.
- Compare independently evaluated physical mappings through producer → WedgeTomo → consumer → readback. Test non-central points in multiple planes. Require the negative controls to fail. Compare native and adapted execution with the same settings. Judge measured data by residual distributions, reprojections, CTF diagnostics and structural checks. Published volumes provide context only. Pixel agreement across algorithms is never a release gate.
- Exercise 5, 30 and 100 series with generated metadata and multiple branches. Report storage breakdown, peak memory, list and selection latency, number of loaded blocks and actual native workload separately. Investigate unexpected growth before G8.

### G8 · Reproducible delivery · requires G0–G7

Run the portable, typing, CPU integration and qualified GPU suites. Reproduce the demonstration from a clean Ubuntu installation on the qualified host with separately installed dependencies. Test missing-backend diagnostics on a CPU-only profile. Publish the format guide, recipes, matrix by build, evidence, limitations, migration and recovery guide, allowlisted archive, checksum and independent review. Record unresolved coverage for Stage 5 without moving failed G gates there.

## 6. Review ledger

Justin resumed Stage 4 on 23 December 2026 at 14:36 UTC and authorized **one reset of the G3 and G4 counters to zero**. That exception has been used. Count every subsequent start, including interruptions, across sessions and candidates. [Five reviews without a valid PASS stop the entire run](../SCIENTIFIC_REVIEW_BOUNDARIES.md#five-reviews-per-milestone). G0–G2 retain their original passes. G4 already passed on the local IMOD profile. The [triage record](../../../evidence/stage-4/resume-20261223T1436Z/triage.md) reconciles the prior outcomes with the current rules.

See the [delivery report](STAGE_4_MORNING_REPORT.md) and [earlier checkpoint](../../../evidence/stage-4/pause-20261223T1220Z/README.md). The independent verdicts cover the named candidates. The approved local 0.4.0 archive comes from 32f373e. See the [archive receipt](../../../evidence/stage-4/G8/resume-20261224T2036Z/pack1.log) and [clean repeat](../../../evidence/stage-4/G8/resume-20261224T2215Z/clean1.log).

| Gate | Status | Evidence to record |
|---|---|---|
| G0 | PASS · r4 independent review, frozen readiness only | [Operation trace](baseline.md), [protocol](verification.md), local [r4 review](../../../evidence/stage-4/G0/r4/review.md) and receipts.sha256 |
| G1 | PASS · a007941 · [independent review 10](../../../evidence/stage-4/G1/production-r10/review.md) after [nine correction rounds](../../../evidence/stage-4/G1/production-r9/review.md) | [Reader and migration](metadata.md), [benchmark re-review](../../../evidence/stage-4/G1/r2/benchmark-review.md), [decision](../../design/ARCHITECTURE_DISCUSSIONS.md#g1-decision--one-closed-sqlite-job-snapshot) |
| G2 | PASS · e62713c · [independent review 11](../../../evidence/stage-4/G2/r15/review.md) after [ten correction rounds](../../../evidence/stage-4/G2/r12/review.md) | [API and replay](services.md), [generated matrix](matrix.md) |
| G3 | **PASS** · 016d55b · [review 1/5 after reset](../../../evidence/stage-4/G3/post-reset/round-1/review.md) | [Earlier verification](../../../evidence/stage-4/G3/verification-136cbf7/review.md) and [readback fix](../../../evidence/stage-4/G3/post-reset/README.md). Independent review covered 126 transfers including all six missing-gain cases. |
| G4 | **PASS** · 136cbf7 · 0/5 since reset · local IMOD linear GPU profile | [Independent verification](../../../evidence/stage-4/G4/verification-136cbf7/review.md) · [physical measurements](../../../evidence/stage-4/G4/verification-136cbf7/logs/numerical.log) · [GPU guide](gpu.md) |
| G5 | **PASS** · bc04921 · [review 1/5](../../../evidence/stage-4/G5/round-1/review.md) · Warp motion, dose, CTF and assembly | [Installed controls](../../../evidence/stage-4/G5/resumed/README.md). [Protocol](../../../evidence/stage-4/G5/protocol.md), [measured gain check](../../../evidence/stage-4/G5/gain_check.log) and [first native motion control](../../../evidence/stage-4/G5/motion1.log), [worker lifecycle test](../../../evidence/stage-4/G5/r1/session.md), [motion and dose](../../../evidence/stage-4/G5/r1/motion-complete.log), [single-plane CTF controls](../../../evidence/stage-4/G5/r1/plane-check.log), [paired queues](../../../evidence/stage-4/G5/r1/queue1.log), [first application comparison](../../../evidence/stage-4/G5/r1/result-check1.log), [full detector comparison](../../../evidence/stage-4/G5/r1/meas-cmp1.log), [application comparison](../../../evidence/stage-4/G5/r1/app-compare2.log), [six measured transfers](../../../evidence/stage-4/G5/r1/app-transfer1.log), [paired dose projection](../../../evidence/stage-4/G5/r1/paired-effect1.log) |
| G6 | **PASS** · 0dad726 · [review 1/5](../../../evidence/stage-4/G6/round-1/review.md) · [geometry trials](../../../evidence/stage-4/G6/resumed/status.md) | [Six maps and ten transfers](../../../evidence/stage-4/G6/restart/README.md), [geometry guide](geometry.md), [geometry controls](../../../evidence/stage-4/G6/protocol.md), [synthetic IMOD patches](../../../evidence/stage-4/G6/r1/global1-imod.log), [AreTomo3 readiness geometry failure](../../../evidence/stage-4/G6/r1/native1-at.log) |
| G7 | **PASS** · 89c9729 · [review 1/5](../../../evidence/stage-4/G7/round-1/review.md) | [/root/g7_review_1, started 24 December 2026 at 20:53 UTC for all G7 and common checks](../../../evidence/stage-4/G7/round-1/assignment.md) · [Mixed recipe](mixed.md), [20 transfers and native measurements](../../../evidence/stage-4/G7/resume-20261224T2036Z/README.md) and [5/30/100 series](../../../evidence/stage-4/G7/resume-20261224T2036Z/scale1.jsonl). Only the explicit reduced-bandwidth L1T1 profile passed the whole-grid comparison. Native metadata exceeded the planning target. |
| G8 | **PASS** · 32f373e · [independent review 1/5](../../../evidence/stage-4/G8/round-1/review.md) | /root/g8_review_1 started [all common, G8 and §1 checks](../../../evidence/stage-4/G8/round-1/assignment.md) on 24 December 2026 at 23:25:40 UTC and signed on 25 December at 00:08:13 UTC. [Protocol](../../../evidence/stage-4/G8/resume-20261224T2036Z/protocol.md) · [Installed suites and monitor interruption](../../../evidence/stage-4/G8/resume-20261224T2215Z/README.md) · [Independent mixed replay](../../../evidence/stage-4/G8/round-1/mixed.status) · [20 offline transfers](../../../evidence/stage-4/G8/round-1/transfers.status) · [Receipt index](../../../evidence/stage-4/G8/round-1/receipts.sha256) |

For each gate with reviews remaining, record each independent review under evidence/stage-4/Gn/ using the actual ID. Follow [repository instructions](../../../AGENTS.md). Record exact candidate, environment, commands, criteria, expected and observed results, failures, skips and reproduction steps. Update this ledger with evidence links during implementation. A missing required test, prerequisite or independent sign-off prevents PASS.

### Historical reviews before the one-time reset

These rows preserve the decisions when the limit was adopted. Justin then authorized one verification per gate under the revised boundaries. The G3 reviewer [confirmed one blocker](../../../evidence/stage-4/G3/verification-136cbf7/review.md) on start 13. The G4 reviewer [signed off](../../../evidence/stage-4/G4/verification-136cbf7/review.md) on start 8. Both preceded the reset.

| Gate | Earlier decisions | Evidence |
|---|---|---|
| G3 | At adoption, **FAIL — review limit reached** (12 reviews) · 77d4c33 tested after [review 1](../../../evidence/stage-4/G3/r2/review.md), [incomplete review 2](../../../evidence/stage-4/G3/r3/review-interrupted.md), [review 3](../../../evidence/stage-4/G3/r4/review.md), [review 4](../../../evidence/stage-4/G3/r5/review.md), [review 5](../../../evidence/stage-4/G3/r6/review.md) and [failed review 6](../../../evidence/stage-4/G3/r7/review.md) · [r8 replay](../../../evidence/stage-4/G3/r8/README.md) passed, [review 7 failed](../../../evidence/stage-4/G3/r8/review.md) on [exclusions](../../../evidence/stage-4/G3/r9/exclusions7-repro.log), [renamed roles](../../../evidence/stage-4/G3/r9/roles7-repro.log) and [volume conflicts](../../../evidence/stage-4/G3/r9/volumes7-repro.log). [Revised replay](../../../evidence/stage-4/G3/r9/README.md) passed. [Review 8 failed](../../../evidence/stage-4/G3/r9/review.md) on fill statistics, impossible exclusion parents, derived stack membership and revised headers. [Corrected 79a486e](../../../evidence/stage-4/G3/r10/README.md) passed replay. [Review 9 failed](../../../evidence/stage-4/G3/r10/review.md) on circular exclusions and generated image statistics. [Updated replay](../../../evidence/stage-4/G3/r11/checked1.log) passed on be69f99, [review 10 failed](../../../evidence/stage-4/G3/r11/review.md) on the retained inputs of individual assembly and resampling jobs. Eight incorrect transfers [reproduced](../../../evidence/stage-4/G3/r12/producer-repro1.log). [Revised checks](../../../evidence/stage-4/G3/r12/checked1.log) passed on e79cd42 including [retained inputs](../../../evidence/stage-4/G3/r12/producer1.log). [Review 11 failed](../../../evidence/stage-4/G3/r12/review.md) on processing stages, omitted images, inconsistent selected views and partial detector evidence. [1977fbd](../../../evidence/stage-4/G3/r13/checked2.log) passed 294 checks and [transfer controls](../../../evidence/stage-4/G3/r13/partial2.log). [Review 12 failed on b98b25a](../../../evidence/stage-4/G3/r13/review.md) on partial detector imports, offline histories and EER frame counts. [14 movie conflicts reproduced](../../../evidence/stage-4/G3/r14/movie-repro.log). Paused before fixes | [Installed replay](../../../evidence/stage-4/G3/r7/README.md), [protocol](../../../evidence/stage-4/G3/protocol.md) and [CPU reference](../../../evidence/stage-4/G3/reference.log) |
| G4 | At adoption, **FAIL — review limit reached** (7 reviews) · [review 1 failed](../../../evidence/stage-4/G4/r1/review.md) on device admission and offline evidence. 3fe3a14 passed [installed replay](../../../evidence/stage-4/G4/r2/checked.log) and [offline controls](../../../evidence/stage-4/G4/r2/offline.log). [Review 2 failed](../../../evidence/stage-4/G4/r2/review.md) on [additional GPU evidence conflicts](../../../evidence/stage-4/G4/r3/import-repro.log). 0640c3c passed the [installed and offline replay](../../../evidence/stage-4/G4/r3/README.md). [Review 3 failed](../../../evidence/stage-4/G4/r3/review.md) on [native allocation](../../../evidence/stage-4/G4/r4/memory-repro.log), trace conflicts and two races. [Corrections](../../../evidence/stage-4/G4/r4/protocol.md) in c4f0425. [Combined replay](../../../evidence/stage-4/G4/r4/README.md) passed on 79a486e. [Review 4 failed](../../../evidence/stage-4/G4/r4/review.md) on FFT precision, allocation order and partial evidence. [Corrections](../../../evidence/stage-4/G4/r5/protocol.md) passed [installed replay](../../../evidence/stage-4/G4/r5/checked2.log) and [late cancellation](../../../evidence/stage-4/G4/r5/drain2.log) on c69c39f. [Review 5 interrupted with failures](../../../evidence/stage-4/G4/r5/review-interrupted.md) on trace length, missing volume and projection ledgers, physical replay and sampling. [35 checks passed](../../../evidence/stage-4/G4/r6/ledgers1.log) on d084a20 including [hardware replay](../../../evidence/stage-4/G4/r6/checked1.log). [Review 6 failed](../../../evidence/stage-4/G4/r6/review.md) on native headers, stale outputs and physical observations. [Review 7 blocked on b98b25a](../../../evidence/stage-4/G4/r7/review.md) by the pause during hardware checks. The producer completed [hardware and controller checks](../../../evidence/stage-4/G4/r7/native1.log) and [native fault tests](../../../evidence/stage-4/G4/r7/orientation1.log) | [GPU guide](gpu.md), [protocol](../../../evidence/stage-4/G4/protocol.md), [first CUPTI calibration](../../../evidence/stage-4/G4/profile-smoke1.log) and [process observation](../../../evidence/stage-4/G4/observe1.log) |
