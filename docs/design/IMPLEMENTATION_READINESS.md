# WedgeTomo 0.1.0 implementation readiness

**Finding.** WedgeTomo is a sound starting point for a local real-data application. Its project and job services already handle branching, retries, history and transfer. Its scientific model describes one particular experiment, the P1 synthetic calibration. The largest change is to let a measured series and its alignment stand on their own, with separate evidence for how they were produced and how their quality was assessed.

**Scope.** Static review of WedgeTomo source, schema, existing test definitions and user documentation on 17 December 2026. The accepted release (local `dist/wedgetomo-0.1.0.tar.gz`) and recorded checksum (local `dist/wedgetomo-0.1.0.tar.gz.sha256`) identify the baseline. No code was run against a project, no Stage 1 checks were repeated and no external backend was evaluated. Difficulty below reflects the parts of Wedge that a change would affect. These findings authorize no development.

| Practical question | Answer in 0.1.0 | Nature of the gap |
|---|---|---|
| Can two series in one project both contain view `e06`? | Yes, each import has its own identity. | Listing and processing a group conveniently would be additional functionality. |
| Can I retain two fits and reconstruct either one? | Yes, by pinning the desired revision. Both fits must satisfy the same P1 method. | New fitting methods require different scientific and evidence rules. |
| Can I revise the selection or tracks, or attach a new CTF estimate? | Selection, tracks and a single defocus value per view are fixed at import. | A different selection requires another valid P1 import. Independently revisable inputs need explicit relationships. |
| Can I supply a calibrated microscope stack and measured tracks without known 3D points? | No. Import, publication and later reuse all require synthetic truth. | This crosses the scientific model, adapters and validation. |
| Can a future GUI call the existing services? | Yes. Python callers already bypass the CLI. | Form descriptions, background execution and client-facing results are missing. |

## 1. Canonical scientific model and database schema

**What is reusable.** The project owns a versioned SQLite database. A replaceable personal registry maps project IDs to locations. Schema 2 has nine application tables. The catalog links jobs, attempts, logs, revisions, artifacts and external references. Series and exposure rows describe the imported measurements. Foreign keys, uniqueness constraints and triggers protect relationships, scientific records and attempt snapshots. Physical files have separate roles, checksums and retention states.

The [importer](../../src/wedgetomo/series.py#L25-L105) keeps the original bytes. It stores calibration and other bundle fields in revision JSON, projects searchable fields into tables, and records acquisition order, stack section and selected order separately. [Reload](../../src/wedgetomo/series.py#L114-L193) reconstructs the typed object and checks it against the managed manifest before scientific use. A repeated tilt angle is never the join key.

**Where P1 defines the model.** An exposure belongs to one prepared revision. Its section and digest describe one source plane. A [transform](../../src/wedgetomo/alignment.py#L79-L158) holds an angle, XY shift, section, identity and aligned-plane digest. The solution also requires an IMOD centroid and calibration errors. [Volume metadata](../../src/wedgetomo/reconstruction.py#L171-L191) records the alignment, source, axes, center, algorithm, applied corrections and measurements. The revision kind identifies the engine. No independent model links a physical exposure to a movie, cropped image and aligned image with different sampling and origins.

**Practical change.** Keep the relational catalog, immutable revisions and original evidence. Distinguish the observation, each pixel representation and the solution estimated from it. Record which representation a transform maps from and to, its direction, units and whether it has already been applied. This becomes essential as soon as two representations of one exposure coexist. There is no demonstrated need to move every structured field out of JSON. See the [schema](../../src/wedgetomo/schema.py#L6-L73) and [project registry](../../src/wedgetomo/projects.py#L97-L178).

## 2. Multiple series, datasets, alignments and results

**Already supported.** Every import creates a new prepared revision. The series label is descriptive. The exposure key is the pair of prepared revision and view ID. Reimporting the same physical series therefore creates a second root with no automatic equivalence to the first. The [reordering test](../../tests/test_series.py#L48-L64) illustrates two such imports in one project. The [fixed RELION name P1](../../src/wedgetomo/readers.py#L38-L51) is local to an attempt and does not limit the project to one series.

For example, a prepared revision P can have alignment children A1 and A2. IMOD and RELION results can both point to A1. Rerunning alignment creates A2 and leaves the A1 results pinned. Further runs of either reader can create more children. The [lineage test](../../tests/test_native.py#L190-L207) captures this distinction. [Compare](../../src/wedgetomo/comparison.py#L30-L97) deliberately accepts one IMOD and one RELION result with the **same alignment ID**. It returns a report. A different fit, a same-engine comparison or a saved comparison revision is outside that operation.

**What is missing.** A revision can represent one scientific result with many files. There is no separately identified dataset with versioned membership, persistent link across reimports or independently selectable track, CTF or view-selection revision. A workspace is a job label. The [example transfer script](../../scripts/verify_transfer.py#L182-L189) expects four revisions. That count is specific to the example and places no limit on project size.

**Structural limit.** [Jobs and attempts](../../src/wedgetomo/schema.py#L9-L29) each have at most one input, a revision has at most one parent, and an attempt can publish just one revision. Running the same job separately for each series would fit today’s model. A reproducible collection needs pinned membership. Combining a separately chosen alignment and CTF estimate needs named input relationships. Publishing multiple independently versioned results in one attempt needs a change to the one-result rule. These relationships must reach snapshots, publication, dependency previews and replay. Hiding extra IDs in parameter JSON would bypass those protections.

## 3. Synthetic calibration versus general metadata

The generator lives in [scripts/phantom.py](../../scripts/phantom.py). Its assumptions also appear in the production path.

| Boundary | Useful scientific rule | P1 restriction enforced today |
|---|---|---|
| [Import](../../src/wedgetomo/series.py#L25-L52) and [reload](../../src/wedgetomo/series.py#L145-L170) | Preserve exact input and verify identity | Two specific files, a 1 MB manifest limit, a 3,277,824-byte stack limit and exactly 31 selected slots on reload |
| [Bundle](../../src/wedgetomo/bundle.py#L39-L154) | Check units, chronology, unique membership, exclusion reasons and applied history | 32 views, 31 selected from −60° to +60° by 4°, fixed optics, vertical axis, 10 Å sampling and only motion correction already applied |
| [Image reader](../../src/wedgetomo/geometry.py#L29-L104) | Bound allocation and check finite pixels, header, axes and sampling | 160 × 160 input planes, specific little-endian float32 headers, no extended header, prescribed origins and native flags |
| [Observations](../../src/wedgetomo/bundle.py#L156-L179) | Check plane-to-exposure association | Eight complete tracks and twelve known 3D landmarks, one integer shift per exposure within five pixels and expected dark spots, including the excluded exposure |

**Practical change.** A real prepared series needs its actual dimensions, sampling, angle list, frame, source-specific calibration and known processing history. Nominal and refined values must remain distinguishable. Tracks may be sparse and need stable point identities. Record whether information was supplied, estimated or unavailable. Reject a particular operation if a required value is unknown.

This is partly a schema issue. [Exposure rows](../../src/wedgetomo/schema.py#L35-L44) require pre-exposure, defocus and tracks. The [shared control writer](../../src/wedgetomo/readers.py#L67-L92) checks positive defocus before branching to a Tilt input that never uses it. The [bundle validator](../../src/wedgetomo/bundle.py#L96-L106) also rejects exposure names with reserved STAR prefixes. These are examples of reader requirements reaching back into common metadata. Keep strict P1 checks separate and use reversible native names when a reader imposes naming rules.

## 4. Job definitions and execution lifecycle

**Reusable behavior.** A job is a persistent, editable definition with a project-local monotonic number. A run freezes the current configuration, effective values, inherited input metadata and digests, commands, software identity, resources and work directory. Edits affect future attempts. A retry uses the current definition after failure, interruption or cancellation. [Cloning](../../src/wedgetomo/jobs.py#L146-L186) gives the definition a new job ID. Hiding a job preserves its history.

[Preflight](../../src/wedgetomo/runner.py#L195-L257) precedes attempt allocation. An unavailable executable can therefore produce a diagnostic with no attempt. Once allocated, only one attempt per job can be active. Native processes run outside the database transaction. A local lease prevents reconciliation while the coordinator or its foreground child is still active. [Publication](../../src/wedgetomo/runner.py#L140-L192) commits the revision, file records, terminal log and success together after rechecking the input and evidence. An abandoned run requires explicit reconciliation. Staged files alone cannot establish success.

**Adding a job.** The [execution context and product](../../src/wedgetomo/execution.py#L39-L177) suit a sequence of local commands returning one validated result. A job of that shape can reuse cancellation, timeout, retries and publication. Today only `probe`, `align`, `imod` and `relion` are declared. The probe exercises execution. Import and comparison are separate services.

A new scientific kind needs coordinated changes to [type, input and primary-output rules](../../src/wedgetomo/jobs.py#L43-L76), planning, execution, validation, provenance and inspection. Keeping these rules together per operation would reduce missed cases as the set grows. There is no requirement for dynamically loaded plugins. Queuing is absent. A detached worker would additionally need a way to prove ownership and completion beyond a local file descriptor.

## 5. Parameters, backend configuration and GUI generation

**Present.** Strict Pydantic models reject extra fields and nonfinite values. [Configuration](../../src/wedgetomo/jobs.py#L15-L94) separates resources and per-kind scientific settings. Saving revalidates a private JSON round trip and [accepts only scalar parameter values](../../src/wedgetomo/jobs.py#L127-L143). File validation checks options and defaults. Saving checks a supplied revision's kind. Run preflight checks actual inputs and tools. A template can legitimately be unconnected.

**P1 limits.** The model allows one thread, a timeout of 1 to 3,600 seconds, global fiducials, binning 1, thickness 64 and no CTF or dose weighting. Both readers share the same parameter class. Native options such as Tilt's radial filter and RELION's weighting mode live in control templates. Allowing thickness 96 in configuration alone would still request 64 in [both native writers](../../src/wedgetomo/readers.py#L23-L117), expect 64 in the [Tilt log](../../src/wedgetomo/readers.py#L230-L254) and read [fixed volume dimensions](../../src/wedgetomo/reconstruction.py#L88-L110).

**GUI readiness.** A template is a filled example. The outer `parameters` field is a dictionary. The per-kind models expose basic types, defaults, enumerations and ranges, but a generic form could show `ctf` as an enabled checkbox when a custom validator always rejects true. A shared description needs units, explanations, groups, advanced options, visibility conditions, inherited values and backend capability limits. Use the same service validation for all clients. Resolve common and backend-specific choices into native controls and expected outputs, retaining both the request and the resolved settings. Structured values will also require revisiting scalar-only persistence.

## 6. Backend adapters, Warp and AreTomo3

**What transfers.** [Diagnostics](../../src/wedgetomo/diagnostics.py#L16-L106) check tool identity and version. [Native planning](../../src/wedgetomo/native.py#L15-L64) freezes argument lists and expected outputs. Each reader stages a private representation of the same already-aligned pixels. Tilt reads a stack and angles. RELION gets per-view images and STAR files with explicit origin offsets. Wedge checks order, digests, controls and native reports and retains evidence. This is a useful pattern for additional adapters.

**Where the interface closes.** Every native job other than `align` is treated as a reconstruction. [Using an alignment for reconstruction or comparison](../../src/wedgetomo/provenance.py#L157-L204) demands a successful Wedge attempt and replays the [IMOD fit](../../src/wedgetomo/alignment.py#L520-L554), including specific models, control files and logs. A correct stack and equivalent shifts from another producer cannot satisfy that contract. [Decoding](../../src/wedgetomo/alignment.py#L431-L454) also rejects refined angles, nonzero X tilt and linear terms outside a tight identity tolerance. Both readers consume an already resampled stack. Neither currently applies a general transform solution to the original projections.

| Possible extension | Relative difficulty in Wedge | Why |
|---|---|---|
| Another reader of exactly the existing aligned pixels | Moderate, if the reader can preserve that interpretation | Add discovery, controls, input mapping, output decoding, evidence replay and reader-specific checks. The existing parent and job shape can remain. |
| Inspect an existing global AreTomo3 solution | Bounded for inspection, substantial for downstream use | Preserve native evidence and map sections, exclusions, angles, units, origins and transform direction. Represent imported provenance honestly. A usable alignment also needs producer-specific validation and a verified path from its transforms to the intended pixels. |
| Run AreTomo3 as an alignment producer | Substantial | Separate alignment from IMOD fit replay. Retain refined geometry or local terms when supported, otherwise reject their use. Distinguish a produced volume from a reusable alignment if both are returned. |
| Exchange an alignment with Warp | Substantial for a verified round trip | Associate ordered exposures with the correct movie or image and processing state. Preserve originals, isolate any mutable XML in a private copy and check the reloaded associations, exclusions and applied corrections. |
| Use Warp for movie processing or CTF estimation | Broader scientific expansion | Requires input representations, trajectories or CTF results with their own units, history and lineage. A new command alone cannot publish those through the present result types. |

These estimates use the [existing scope decisions](ARCHITECTURE_DISCUSSIONS.md#research-implications-already-discussed). They make no compatibility claim. In particular, [execution fingerprints staged inputs](../../src/wedgetomo/execution.py#L107-L177) and rejects changes to them. An operation that edits its own state needs explicitly identified mutable working files with evidence captured before and after the command. Keep the original immutable. Hardware requirements and numerical qualification remain separate questions.

## 7. Scientific validation without ground truth

**The solver and the acceptance test have different requirements.** Wedge supplies [prepared 2D tracks](../../src/wedgetomo/alignment.py#L217-L222), images and angles to IMOD. Tiltalign solves translations and 3D fiducial positions with fixed angles. Wedge derives the frame conversion from the fitted centroid. Known 3D coordinates and ideal shifts serve as controls during import, [fit decoding](../../src/wedgetomo/alignment.py#L408-L478), [aligned-pixel validation](../../src/wedgetomo/alignment.py#L593-L637), reuse and [volume measurement](../../src/wedgetomo/geometry.py#L131-L178). Making the landmark field optional would leave those dependencies in place.

| Evidence | What it can establish for real data |
|---|---|
| Identity and integrity | Keep hard failures for ambiguous view mappings, missing required evidence, conflicting calibration or corrections, invalid shapes, nonfinite data, stale output and broken provenance. Check against the declared input and operation. |
| Fit consistency | Reproject fitted points against the measured observations and reconcile signed residuals and coverage with native reports. Account for missing observations, fitting freedoms and units. The [current report parser](../../src/wedgetomo/fit_report.py#L166-L188) assumes 8 points, 31 views and 248 observations. |
| Reconstruction consistency | [Density checks](../../src/wedgetomo/density.py#L11-L104) predict voxel values from the actual aligned pixels and angles without needing landmark truth. They test the selected algorithms. Their filters, interpolation, grid and bounds are specific to P1. A different operator needs its own justified checks. |
| Specimen quality | Report residual distributions by view and track, coverage and outliers, independently withheld observations where available, reprojection discrepancies and visual review. Mark unavailable evidence explicitly. Predefine dataset-appropriate warning and rejection criteria. |

Keep the P1 truth tests, including peak, handedness and known-shift checks, as calibration regressions. For a microscope series, distinguish a valid recorded execution from adequate scientific quality. Small fitted residuals and agreement between readers cannot independently establish absolute scale, handedness or landmark accuracy when both inherit the same erroneous geometry. A real-data claim needs independent calibration or reference evidence appropriate to the claim.

## 8. Storage, artifact management and scale

**Keep.** [Managed artifacts](../../src/wedgetomo/storage.py#L237-L310) use project-relative paths and checksums on [supported local storage](../../src/wedgetomo/storage.py#L49-L66). [Backups](../../src/wedgetomo/projects.py#L202-L282) refuse unresolved attempts, copy the database and retained files, compare records and verify bytes. External references are audited pointers. [Cleanup](../../src/wedgetomo/retention.py#L23-L104) previews affected consumers and descendants, protects originals and active inputs, and records removal or archival before unlinking a primary file. The history survives. Clearing an aligned stack prevents a new comparison even while both volumes remain.

**Scaling risks inferred from the code.** Actual resource usage on microscope data remains unmeasured.

- **Copies and retention.** Each [reconstruction](../../src/wedgetomo/reconstruction.py#L121-L168) copies `aligned.mrc` into its attempt directory. It is absent from the returned product, so [successful cleanup](../../src/wedgetomo/runner.py#L267-L276) leaves that copy under `runs`. RELION also publishes one file per view. Clearing the volume leaves the other files. A hypothetical 100-view, 4,096 × 4,096 float32 stack is 6.25 GiB before headers. Two such private copies alone would occupy 12.5 GiB. Current P1 rejects that size.
- **Memory.** The [MRC reader](../../src/wedgetomo/geometry.py#L29-L104) loads the full array. The weighted density check creates double-precision intermediates and a full predicted volume. Peak memory would grow with both stack and volume size.
- **Responsiveness.** [Project transactions](../../src/wedgetomo/storage.py#L200-L234) take an exclusive file lock and `BEGIN IMMEDIATE`, including for reads. [Inspection](../../src/wedgetomo/projects.py#L42-L76) hashes retained files. Publication, backup and numerical comparison can hold the lock through substantial I/O or computation. Other status and cancellation requests can wait behind them.

**Practical change.** Measure peak memory, copied bytes, scratch growth and lock time on representative sizes before choosing storage changes. Separate lightweight listings from full integrity audits. Bound array processing and define safe disposal of terminal scratch. Preserve final identity checks and atomic visibility if expensive work moves outside the lock. A backend that produces a directory tree also needs a reversible mapping to today's flat file roles. None of these findings establishes a need to replace SQLite or qualify shared storage.

## 9. Application services and CLI

**Reusable now.** [CLI dispatch](../../src/wedgetomo/cli.py#L71-L123) and [job dispatch](../../src/wedgetomo/job_cli.py#L52-L81) handle arguments, path defaults, JSON presentation and exit codes. Python callers can invoke project, series, job, runner, retention and comparison functions directly. [Existing tests](../../tests/test_jobs.py#L34-L88) show that interface. Geometry and density calculations can run on arrays or files without a database. The [demo script](../../scripts/demo.py#L41-L92) sequences the P1 workflow through CLI subprocesses. The services themselves do not require that script.

**Missing client features.** Many responses use [dictionary records](../../src/wedgetomo/storage.py#L22-L25) and exceptions with text details. Runs block the caller. Logs are captured and retrieved as whole strings. The [status listing](../../src/wedgetomo/jobs.py#L189-L213) combines the current definition's input with the latest attempt's state and output. After an edit those can describe different inputs. A GUI should display the executed snapshot separately from the editable definition.

Stable result and error types, a shared validation response, bounded log access and background coordination would make a browser client easier to build. These are additions to a usable service boundary. Generating forms also requires the parameter work in section 5. Moving scientific logic into a web server would provide no advantage here.

## 10. Changes with the widest impact

| Trigger | What would need coordinated change | What can stay |
|---|---|---|
| First microscope series without known truth | Separate observation metadata, representable geometry and quality evidence from P1 in import, reload, fit, readers, publication and comparison. | The calibration profile, association checks and immutable history. |
| First non-IMOD solution used downstream | Distinguish the shared solution, the producer's evidence and the pixel representation consumed. Verify which corrections have already been applied. | Direct adapters, private staging and evidence preservation. |
| First independently chosen second input or separately versioned co-output | Extend revision relationships, pins, attempt snapshots, publication and retention traversal together. | Existing single-input jobs and stable IDs. |
| First incompatible change to defaults, commands or file semantics | Interpret historical records using their recorded contract. Distinguish historical inspection from eligibility for new processing. | Original metadata bytes, digests, logs and stricter checks for unsafe reuse. |

**The easiest debt to overlook is historical replay.** The database has a schema version, the bundle has a version and the runner records Wedge's version. Yet [loading a prepared record](../../src/wedgetomo/series.py#L114-L170) checks the exact current field set, and [replaying an attempt](../../src/wedgetomo/provenance.py#L44-L129) recomputes effective settings, commands and expected versions using today's code. A new optional field or changed default can make a sound historical record fail. The [earlier fit-file exception](../../src/wedgetomo/alignment.py#L510-L517) illustrates the issue. Because the [seal](../../src/wedgetomo/provenance.py#L17-L35) covers exact serialized text, rewriting old JSON to adopt new defaults would also break the evidence. Preserve a version-aware reading path before changing these meanings.

## Assessment

**Yes, the foundation is suitable for incremental expansion.** A useful first scope would be one calibrated, prepared microscope series with measured tracks, explicit exclusions and agreed quality criteria. The decisive question is whether Wedge can preserve and assess that geometry without synthetic answers or applying a correction twice. That work can build on the existing project, job and local execution services. The scientific model and its validation rules need the most attention.
