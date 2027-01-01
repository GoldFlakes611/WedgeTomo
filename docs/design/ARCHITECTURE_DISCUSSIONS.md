# WedgeTomo architecture discussions

**Stage as of 2026-12-17** — The user authorized initial planning. [DEVELOPMENT_PLAN.md](../stages/stage-1/DEVELOPMENT_PLAN.md) is awaiting review. No production implementation has been authorized.

## How to read this record

- **Review policy approved 23 December 2026.** Read the [Scientific Review Boundaries](../stages/SCIENTIFIC_REVIEW_BOUNDARIES.md) before using any review example below. Earlier investigations explain existing safeguards. They do not authorize new testing or impose additional release conditions. Justin set a limit of five reviews per milestone. A fifth review without PASS fails the milestone and stops the run.

- **Approved** identifies explicit user decisions. **Requirement** identifies a direct user constraint.
- **Draft** refers to [initial_description.md](initial_description.md), an AI-assisted starting description supplied by the user for refinement. Its details are design inputs unless independently confirmed. **Proposed** identifies recommendations or examples still open to discussion.
- Research findings inform feasibility and risk. A report's suggested implementation, priority or test is not an approved product decision.
- Update this record and [project summary](../../SUMMARY.md#release-status) incrementally when a discussion closes, a decision is approved, rejected or changed, a requirement arises, consequential uncertainty changes or the development stage changes. Preserve superseded positions, the evidence or correction that changed them and the resulting implications. Keep the handoff focused on resumption.

## Product vision and scope

The user wants a cryoSPARC-like browser experience for cryo-electron tomography. WedgeTomo (Wedge) primarily orchestrates jobs and owns scientific metadata independently of the software doing the computation. Researchers should be able to deploy jobs from the browser to HPC resources through SLURM. Existing optimized packages do the expensive computation initially. Native algorithms are a longer-term opportunity.

The motivation is the burden of transferring data between tools with incompatible formats, conventions and project state. The user has reverse engineered WarpTools, RELION, AreTomo, IMOD and PyTom Match Pick, and studied nextPYP, Relay and Scipion-tomo. The draft also includes M as an eventual backend. Support for any particular combination depends on scientific compatibility. The user has not claimed that every combination works.

### Scope from the initial description

- **First scientific milestone** — Reconstruct the same prepared tilt series in two different packages from one independently maintained canonical alignment solution. This tests whether two actual consumers can use the same scientific interpretation. Simply launching two executables would leave that question unanswered. The second reconstruction backend is still open.
- **Initial release direction** — Installable standalone CLI, local execution, independent project metadata, persistent jobs and revisions, prepared tilt-series import, geometry, configuration, validation, reproducible tests and documentation. The draft starts with IMOD alignment and reconstruction and adds qualified cross-backend support. Motion correction is assumed complete. Existing CTF information may be imported as needed. Additional AreTomo3, RELION and Warp capabilities depend on qualification.
- **Longer horizon** — Microscope movie import, motion correction, CTF estimation, alignment, reconstruction, denoising and filtering, template matching, particle picking and inspection, extraction, subtomogram averaging, classification, particle and imaging geometry refinement, iterative reconstruction and refinement. Sophisticated downstream processing, advanced visualization and new native algorithms are outside the draft first release.
- **Development philosophy** — Favor incremental scientific demonstrations, practical installation, explicit conventions and reproducibility. Distinguish foundations needed immediately from future capabilities that only need room to grow. The risk is building a large workflow platform before proving one scientifically meaningful handoff. The draft considers broad reverse engineering substantially complete. Address remaining gaps through focused verification when needed.

## Product discovery before the numbered discussions

### What should the researcher see?

A job-centric canvas makes branches and computational dependencies easy to follow but can become crowded. A data-centric explorer makes objects easier to find across runs but gives workflow construction less prominence. A hybrid offers both views at the cost of maintaining coherent navigation and state.

The assistant initially favored a data-centric foundation with a hybrid interface. The user clarified that the entire product goal is a cryoSPARC-like experience for cryo-ET. This establishes the interaction reference. The proposed project manager, workspaces, job cards, typed connections, parameter sidebar, queue, logs, data explorer, metadata inspector and visualization views remain subject to UX design. No exact UI replica or particular widget set was agreed.

### How should software packages appear in the job builder?

| Alternative | Benefit | Cost |
|---|---|---|
| Group jobs by software | Familiar package terminology and full native options | Researchers must understand several ecosystems and find equivalent jobs themselves |
| One generic scientific job with a backend selector | Discoverable by intent and convenient for switching | Risks hiding method differences or implying false equivalence |
| Group by scientific purpose with distinct implementations | Common inputs where compatible, advanced native parameters and specialized jobs where needed | Requires explicit compatibility rules and more interface work |

The assistant recommended the third approach. The draft favors independent scientific operations, direct integration where practical and a backend choice when supported. Exact job definitions and UI remain open. Native algorithms could eventually use the same application interfaces as external implementations.

### What relationships must the platform represent?

The assistant proposed separating the visible workspace graph, scientific provenance graph and execution graph. A single visible job can create several revisions, spawn many tasks and require retries. Collapsing them simplifies the first implementation but makes scheduler recovery, branching and historical interpretation ambiguous. This conceptual separation is a recommendation. The user explicitly requires projects to own the corresponding records.

A related proposal separates project, workspace, job, scientific dataset and physical artifact. The draft distinguishes physical objects, digital representations and scientific interpretations. One exposure can have an original movie and several processed images with different frames and processing histories. Multiple alignment solutions, CTF fits or reconstructions can coexist. This motivates identity independent of names, paths, row positions and stack indices.

## 01 — Deployment, authority and project independence

**Question** — Who runs WedgeTomo, where does its state live and what survives losing the original installation?

### Deployment alternatives and correction

| Model | Benefits | Costs and constraints |
|---|---|---|
| Personal service on HPC | Uses the researcher's existing permissions and nearby storage | Host policies, service lifetime and remote access need consideration |
| Local service connecting to HPC | Familiar local environment | Remote connectivity, path mapping and data access become harder |
| Shared laboratory or institutional service | One service to administer and potential shared projects | Accounts, permissions, scheduler identity and isolation add complexity |
| Shared software with personal instances | Administrators can distribute software while users own their state | Each user still manages an instance and configuration |

The user initially described a lab installing WedgeTomo once. The assistant inferred a shared multi-user server, discussed service accounts versus per-user or lane-specific execution identities and leaned toward centralized PostgreSQL for concurrency. **Superseded interpretation** — The user clarified that the institution can distribute one installation, just as an HPC module might expose RELION. Each researcher starts their own server as at their existing cryoSPARC site. A shared running service and cluster-wide researcher database were never approved. The rationale for favoring central PostgreSQL therefore fell away.

**Approved** — Personal installations first. Independent personal servers, no WedgeTomo user management and no shared authoritative database across researchers. System-wide distribution and environment modules are optional later possibilities. A module could expose the executable independently of starting the service. Actual module behavior has not been verified. Use of the existing Linux and SLURM identity is the expected operating model. Access protection, hosting location, SSH tunneling and server lifecycle details remain open. The original reference to shared memory still needs clarification regarding shared filesystem access and within-node memory.

### Storage alternatives and refinement

| Model | Advantages | Tradeoffs |
|---|---|---|
| Standalone project directories only | Natural portability and archival | Less convenient global project discovery and configuration |
| Central installation database | Unified queries and administration | Couples projects to the installation and complicates recovery |
| Personal environment plus independent projects | One personal dashboard and portable scientific histories | Requires clear ownership and registration rules |

The user leaned toward the hybrid. A second comparison distinguished **A**, a personal authoritative database with explicit exports, from **B**, self-describing projects with a disposable personal registry. A simplifies cross-project queries but database loss can affect every project and copying a directory may omit history. B needs registration and recovery semantics but lets researchers move projects independently. The assistant recommended B. The user explicitly chose B and made its ownership rule stronger and more precise.

**Approved division of authority**

| Scope | Owns |
|---|---|
| Software installation | Application and bundled capabilities, potentially distributed by an administrator |
| Personal environment | Project registration, preferences, backend configuration, compute lanes and rebuildable indexes only |
| Individual project | Independent authoritative scientific database, scientific metadata, job IDs, processing history, execution attempts, dataset revisions, parameters, provenance and artifact relationships |

There must never be two independently authoritative copies of scientific metadata. The personal view should show all registered projects and their jobs. Initially a lightweight registry can locate projects for direct queries. Sophisticated cross-project indexing is deferred. A future index must be disposable.

**Recovery expectation** — If the personal database disappears after three years and 30 intact projects remain, a fresh installation should recover each project's scientific history by registering it again. Personal settings may require reconfiguration. Researchers must be able to detach, transfer, archive and restore one project without its former installation. Retaining scientific history cannot recover intentionally removed physical data.

**Approved sequencing** — Start with project-local databases and a lightweight personal registry for the standalone CLI. Logical project ownership must survive changes in physical database placement required by HPC filesystem constraints.

**Proposed only** — SQLite is a candidate for simple personal installations and local project storage. Shared-filesystem locking, concurrency, access from CLI and server, and writer ownership need evaluation. PostgreSQL provides concurrency but introduces administration. A central database with portable exports does not meet the selected authority model. No engine is selected. Earlier examples used ~/.wedge/registry.db, per-project .wedge/project.db and J001 directories. Paths, project descriptors, globally unique internal IDs, registry-local P numbers, workspace numbering, ID collision handling and transfer mechanics are open.

## 02 — Language and application architecture

**Question** — How can WedgeTomo support rigorous scientific development without building an unnecessary compiled runtime?

| Alternative | Advantages | Costs |
|---|---|---|
| Python first | Fast iteration, scientific libraries, accessible to researchers, straightforward external tool integration | Requires disciplined typing, runtime checks and profiling |
| Rust first | Strong compile-time guarantees and native performance | Higher initial integration and contribution costs for this workload |
| Python plus a custom compiled core immediately | Fast native paths behind accessible APIs | Two toolchains, packaging and interface maintenance before a bottleneck is known |

**Approved** — Python first. TypeScript and React for the browser frontend. Strong typing, explicit scientific models, runtime validation and comprehensive numerical testing. The user emphasized that initial work is metadata, geometry conversion, interoperability, validation and orchestration. Existing optimized tools perform the expensive operations. No Rust-first approach or custom compiled core at this stage. Introduce C++, CUDA or other compiled components through Python interfaces when actual requirements and measurements justify them. This does not permanently exclude any language.

**Proposed** — A modular monolith with shared application services, a scientific core usable without a running server, persistence and execution infrastructure, and backend adapters. Internal Python calls simplify early deployment and testing. Module boundaries still require discipline, and external workers have separate lifetimes. The exact topology is unapproved. The CLI, web API and future programmatic interfaces should share behavior under the draft. A standalone geometry library usable from a notebook was an example.

**Unselected tooling** — NumPy, SciPy, Pydantic, SQLAlchemy, Alembic, Typer, FastAPI, React Flow, TanStack Query, uv, pyproject.toml, Pyright strict mode, Ruff, pytest and Hypothesis were suggested. No minimum Python version, specific library, strict checker configuration or migration strategy is approved. HPC compatibility matters. Distinguish structural schema checks, scientific consistency and numerical accuracy. Explicit types for units, frames, transforms and identities could reduce errors, balanced against excessive wrappers and friction with numerical arrays.

## 03 — Scientific metadata and persistence (open)

**Question** — How should independent project databases represent scientific objects, relationships and complex metadata?

| Alternative | Strengths | Risks |
|---|---|---|
| A. Relational first | Referential integrity, transactional changes and efficient filtering | Extensive schemas and migrations, awkward complex numerical structures |
| B. Document first | Flexible evolving models and convenient serialization | Harder cross-object queries and relationship enforcement, duplication risk |
| C. Relational foundation plus typed structured records | Queryable identity, revisions and provenance alongside evolving complex and backend-specific models | Must define field ownership, schema versions, query boundaries and validation across representations |

**Approved — Option C, with tables as the default.** The user chose hybrid persistence within each project. Use documents selectively when the metadata would be difficult to store in tables or when a complex workflow's scientific meaning cannot be represented accurately in tabular form. Workflow complexity alone does not require a document. This preserves the relational model's strengths for ordinary data while allowing more expressive representations where needed. The project's single-authority rule applies in either representation.

**Still proposed** — The assistant favors relational fields for frequently queried properties, typed and versioned documents for complex records and potentially separate versioned artifacts for large numerical payloads. The database engine, document format, field placement and query scope remain open. This choice is separate from the approved hybrid deployment model.

### 03.2 — Scientific object accessibility

**Question** — Should researchers query individual exposures, tilt series, tomograms and particles by metadata across the entire project independently of producing jobs, or access them primarily through job input and output datasets?

**User preference** — Job-centric navigation is preferred. The user sees potential benefits in object-centric navigation but has not requested a separate explorer or approved project-wide queries. Job navigation preserves workflow context. Object lookup can reveal related results across branches without manually opening each job.

**Earlier open question** — The assistant initially favored both views, then suggested tracing objects from a job result to related jobs and revisions. Project-wide metadata search could also support discovery but adds interface and query scope. This differs from cross-project indexing. The initial plan proposes inspection through jobs and defers broader search. The user's move to planning superseded the request to decide this now.

## Scientific and operational requirements carried forward from the draft

These details preserve the inputs for later discussions. They do not settle schemas, infrastructure or implementation order.

### Scientific meaning and interoperability

- Preserve series and exposure identity, acquisition chronology, microscope and detector information, calibration, dose history, motion trajectories, CTF estimates and models, nominal and refined angles, tilt axes, global and local alignment, projections, included and excluded views, frames, transformations, dimensions, applied pixel operations, reconstruction history, particle coordinates and orientations, extraction and refinement history.
- Translate native formats such as STAR, XML, ALN, XF and MDOC through the canonical model. Pairwise converters multiply integration paths. A canonical model can itself lose meaning if reduced to a lowest common denominator. The proposed mitigation is to retain original native evidence and explicitly represent specialized semantics while keeping WedgeTomo authoritative.
- Classify conversions by whether they preserve meaning, require additional processing, introduce approximation or are unsupported. Do not silently drop information. Account for handedness, axes, rotation conventions, transformation direction, origin, units, sampling, binning, view order, acquisition order, exclusions, CTF and weighting conventions. Distinguish estimated transformations from operations already applied to pixels.
- Check input and output identity, row membership, completeness, finite values, units, geometry, sampling, artifact integrity, compatibility and provenance. Detect partial, stale and contradictory results. Process exit and file existence alone do not establish validity. The draft calls for synthetic numerical ground truth, real consumer checks and eventually real biological data.

### Jobs, publication and retention

- Draft job behavior includes creating, configuring, connecting, queuing, monitoring, cancelling, clearing, editing, requeuing, cloning, deleting and inspecting history. Project-local J001-style IDs increase monotonically, survive clearing and requeueing and are never reused after deletion. Deletion removes the active workspace entry while retaining appropriate history.
- Separate permanent job identity, editable configuration, execution attempt and immutable published result. Pin downstream inputs to exact revisions. If J012 is rerun, existing consumers retain their original inputs while new consumers can choose the new result. Replacing previous outputs in place would obscure comparisons and reproducibility.
- Capture exact inputs, requested and resolved settings, native parameters and commands, software versions, logs and resulting metadata per attempt. Keep inherited scientific values, common processing options, backend-specific options and resource requests distinguishable. The draft calls for typed parameters, units, defaults, descriptions, constraints, enumerations, groups, advanced options, conditional visibility and dependencies shared by interfaces.
- Separate metadata retention from storage consumption. Track available, missing, intentionally removed, archived and corrupted artifacts. Explain downstream impact and regeneration needs before clearing files. Historical records should survive removal. Policies for dependent jobs, external raw files, archive contents and restoration are open.

### Interfaces, execution and operation

- Draft CLI capabilities include configuration templates, persistent structured configurations, parameter and metadata inspection, validation, execution and job management. Keep it available for scripting, testing and headless use after the browser arrives. Avoid interface-specific scientific behavior.
- Browser goals include backend selection, dynamic forms, job connections, diagnostics, interactive tilt and volume inspection, motion and CTF plots, alignment review, picking, classification and refinement results. Show intermediate progress where supported. A preview is distinct from a validated downstream result.
- Draft execution goals include configurable local CPU/GPU and SLURM lanes, resource requests, independent tasks across nodes and GPUs, supported multi-node workloads, cancellation, retry and reconciliation after server restarts. Scientific task IDs outlive scheduler allocations. Workers should not control authoritative metadata. A personal server still needs an appropriate access boundary.
- Optional future programmatic interfaces and MCP should use the same application rules and permissions. Normal operation must remain independent of AI. Installation should minimize mandatory infrastructure and diagnose missing software, versions and resource configuration. Document conventions, supported operations, limitations, native commands, validation and compatibility.

## Research implications already discussed

The following summarizes previously reviewed material, not a fresh audit or verification of every report. Links point to the full investigations. The scope and limitations in each report matter when selecting integrations.

| Report | Consequence for discussion |
|---|---|
| [R1 RELION](../../reverse_engineer/RELION_ALIGNMENT.md) | Separate input ordering, backend exchange, completion, geometry and actual reader interpretation. Alignment evidence alone does not qualify a second reconstruction backend. |
| [R2 WarpTools](../../SUMMARY.md#warp) | Successful imports can associate the same transforms with different movies. A failed import may overwrite XML. Preserve original state, ordering, exclusions and geometry evidence and check reloaded results. |
| [R3 AreTomo3](../../reverse_engineer/ARETOMO_ALIGNMENT.md) | The report narrows its initial recommendation to interpreting existing global-only results with verified provenance and matching artifacts. Producer execution, local alignment and automatic downstream use remain outside that evidence. |
| [R4 IMOD](../../SUMMARY.md#imod) | The report identifies a handoff between alignment and reconstruction. Retain source identities, exclusions and effective geometry, and distinguish already aligned pixels from pending transforms. A failed method should not silently trigger a different one. |
| [R5 PyTom Match Pick](../../reverse_engineer/PYTOM_MATCH_PICK.md) | Limited synthetic and reader checks show why matching dimensions alone cannot establish identity. Candidate provenance, coordinate frames and target-specific meanings matter for later particle support. |
| [R6 Relay](../../reverse_engineer/RELAY_ARCHITECTURE.md) | Distinguish job, attempt, submission receipt and later scheduler observations. Ambiguous submission creates duplicate-work risk. Typed ports, shared validation, immutable publication and preview independence are relevant proposals. |
| [R7 nextPYP](../../reverse_engineer/NEXTPYP_ARCHITECTURE.md) | Scheduler completion, file availability and application visibility can diverge. Live per-series inspection is valuable. Expected membership, child task coverage and missing callbacks complicate recovery. A rebuildable index must not become a second scientific authority. |
| [R8 Scipion-tomo](../../reverse_engineer/SCIPIONTOMO_METADATA.md) | Separate stable IDs from revisions and native aliases. Repeated angles, row maps, selections, calibration, dose, frames, applied operations and publication evidence motivate explicit relationships. The report's proposed records are candidates, not an adopted schema. |

## Discussion sequence and continuity

The assistant originally proposed eight discussions. The remaining topics below are preserved as a map of design questions. The user's delegation of technical decisions supersedes a sequential series of user consultations. Resolve these topics at the relevant milestones. Discussion 08 has begun.

| Remaining discussion | Topics to resolve |
|---|---|
| 03 Scientific metadata and persistence | Query scope, schema and model boundaries, engine, project portability, filesystem and writer constraints |
| 04 Projects, jobs and provenance | Workspaces, identity, branching, retries, artifact retention and lifecycle |
| 05 Backend and parameter architecture | Job definition, discovery, isolation, compatibility, parameter schemas and versioning |
| 06 Execution and HPC | Local processes, SLURM, shared resources, server lifetime, worker authority and recovery |
| 07 CLI and browser experience | User-facing workflows, inspection, configuration, visualization and shared services |
| 08 Development roadmap and verification | Actionable milestones, initial backend pair, tests, acceptance evidence, packaging and documentation |

## 08 — Transition to planning and engineering responsibility

**Question** — Is there enough information to plan, and who should resolve outstanding scientific and engineering questions?

The assistant judged the vision, deployment, project ownership, language choices, persistence philosophy, initial scope and existing investigations sufficient for an initial plan. Resolving every choice in advance could reduce some uncertainty but would postpone learning from actual readers and impose technical decisions on the user. Leaving decisions undocumented would make scientific claims hard to reproduce. The user approved planning and delegated technical judgment with explicit verification responsibilities.

**User direction** — The user owns product vision, scientific requirements, desired functionality, usability and long-term goals. The AI takes primary responsibility for engineering and mathematical choices, including scientific data models, schema, geometry, coordinate conventions, persistence and internal architecture. Ask only when a decision materially affects functionality, scientific capabilities, UX, scope, operational requirements or established principles. No user vote is required on a library, convention or data structure within those boundaries.

**Decision method** — Compare realistic alternatives against the same requirements and R1–R8 evidence. Choose the simplest adequate solution. Where reasoning is insufficient, use a focused prototype or comparative test. Verify consequential assumptions reproducibly, seek independent verification where appropriate and document the alternatives, evidence, limits and rationale. Favor measured needs over premature optimization. Future Persistent sessions should carry authorized work to measurable completion, avoid repeated planning and continue independent tasks around concrete blockers.

**Proposed plan, pending approval** — A high-level roadmap surrounds a detailed standalone release. M0 tests the common scientific case early because R1 and R4 do not establish end-to-end cross-package reconstruction. M1 tests installation and project recovery. M2 validates import and geometry. M3 covers jobs and failure recovery. M4 produces an IMOD alignment and reconstruction. M5 requires a second real engine using the same canonical revision. M6 repeats the workflow and tests project transfer. RELION is the preferred candidate to investigate, not a verified route. R4's limited reconstruction evidence motivates a constrained first geometry. M0 reader success cannot substitute for M5 volume checks.

**Next interaction** — Review the existing draft. Preserve the plan when answering questions and summarize requested changes when made. No production work, prototypes or scientific experiments before explicit implementation authorization. Record new decisions and stage transitions here and in the handoff.

## 2026-12-17 · Standalone implementation authorized

The user instructed development to begin overnight under OVERNIGHT_PROMPT.md, superseding the planning hold. M0–M6 only. Started 09:30:51 UTC, handoff target 17:30:51 UTC. Keep evidence and independent reviews per milestone. No change to scientific acceptance or later-stage boundaries.

### M0 and M1 · 2026-12-17

Both real CPU readers are viable on an independent 160² synthetic target. Use tilted full frames in one order, one selected copy of a repeated angle, and per-image STAR for RELION. Offsets convert the pixel-center convention, with no post-fit. See evidence/M0. R4's source fixture directory is absent. Use eight prepared fiducial contours and the direct global Tiltalign solver, with four holdouts. This avoids requiring Java and automatic seeding for a calibration target with supplied annotations. No tracking claim. Native corrections are applied by Newstack only. Retain original files and native controls.

Use Python 3.11+, direct SQLite statements, a path-only personal JSON registry keyed by project UUID and separate immutable project-relative files. SQLite BEGIN IMMEDIATE and a local lock serialize file and database changes. Sealed backups use SQLite backup and digest-checked retained assets. Restore to a new path only. The seal is distinct from the project marker to detect a raw file copy. Disposable attempts and unreferenced crash remnants are outside published history. No shared mount qualification.

### IMOD origin trial before M4

An initial native XF differed from the declared centroid frame by 0.300 pixel at zero tilt, beyond the 0.2 target. No change to bounds. IMOD_5-1-12 flib/tiltalign/tiltalign.cpp:1583–1631 optimizes horizontal coverage and subtracts mean vertical shift even with AxisXShift zero. Lines 650–658 encode the translation in output XYZ. Use the eight fitted fiducials' exported centroid minus (80,80,0) as a native frame origin. Subtract its projection (cx cos θ + cz sin θ, cy) from each XF before resampling once. This uses neither known 3D truth nor reconstructed data. Validate against the independent target. Retain both frames, XY shifts and the native files.

### M2 and M3 · Durable identity and recovery

Each import stores original bytes in the project and projects the manifest into series and exposure records. Join by source revision and exposure ID. Keep section, acquisition and selected order independent. Compare against original metadata and per-plane checksums when reading for use. Optional absolute source audit references are separate from managed copies.

Each job pins an immutable revision. One live attempt per job. Processes inherit a lease file descriptor. Reconciliation requires the lease and cannot launch or salvage. A terminal publication includes the catalog, parent, result, evidence, checksums and log in a single commit. A tombstone precedes clearing a verified primary file. Previous consumers retain their pins. These decisions favor safe rejection and possible leftover bytes over uncertain resubmission or silent replacement.

### Native evidence and the shared revision

Direct Tiltalign, Newstack and Tilt on 5.1.12 accepted global prepared contours. Newstack creates the sole resampled aligned stack. A private copy for Tilt carries an attempt label through its header. Both reconstructions inherit identical ordered plane digests and immutable history. RELION 5.1.1 double reads one float file per view plus explicit STAR offsets and unweighted DC-removed real-space reconstruction. Each engine has its own native frame, contrast and filter. Compare landmarks at sample precision. Never fit volumes after reconstruction. RELION needs HOME for logging even on a CPU run. Supply the attempt directory, preserving the isolated process environment.

Audit found cases where native calibration and correction metadata disagreed with the otherwise correct coordinates. For this profile enforce exact model units and transformations, XYZ headers, IMOD stamp, flags and version (IMOD_5-1-12 include/b3dutil.h:47–52, libiimod/mrcfiles.c:126–131, mrc/ctfphaseflip.cpp:298). Reject a prior CTF correction or a legacy origin interpretation. Source, staged input and catalogued bytes must agree before import can commit. Copy success alone allowed a silent short write to become the new expected digest. Independent reproducers and fixed runs live in evidence/M2 and evidence/M4.

The upstream RELION tag 5.1.1 still defines RELION_SHORT_VERSION as 5.1.0 in src/macros.h. The Bioconda build he832cf0_1 exhibited this at runtime on Ubuntu. Keep the version check. Use the read-only reference's later e7823d2650c1ee752f819f27ab173c1839a05b47 snapshot in a separate build tree.

### Independent density and recovery controls

Per-vector reprojection exposed plausible inconsistencies beyond the aggregate residual. Compare the signed residual of every association against the fitted native point and transform. Check both reported statistics against both sets. Use closed-form checks derived for P1 only to verify all detector pixels and both native outputs, including their edges. The independent NumPy backprojections never generate published volumes. The native process still has to run, produce fresh files and pass the other criteria. See evidence/M4/consistency.md, weighted-plan.md and evidence/M5/signal-plan.md.

Recheck the complete managed file group and database identity after copying, before publishing a seal or restore marker. A single-bit change to a valid SQLite text field evaded integrity_check. A frozen Pydantic object can also hold a mutable dict or contain a Python value whose JSON representation changes type. Validate the exact persisted representation before creating or editing a job. Keep JSON scalar settings interoperable with the future browser.

### Initial copy and directory identities

Compare every row, sequence, schema object and schema version of an SQLite snapshot against the locked original via a fresh read connection. A bit changed before the first destination checksum can alter a valid job parameter undetected. Separate diagnostic stdout and stderr even when no newline terminates the first stream. Reject conflicting native release information.

On the local APFS volume, resolve() preserves aliases in capitalization and Unicode spelling. Compare existing ancestor directories by filesystem identity and reserve each new project directory exclusively before creating its registry. This keeps transfer destinations separate and prevents an archive from being stored under disposable staging. Never remove nonempty directories on a rejected reservation.

### Reconstruction and offline evidence

One changed exposure could disagree with its managed manifest while still generating a syntactically valid STAR row. Recheck the source records against the manifest for prepared inspection, planning, execution and replay. If the manifest is missing or damaged, report unverified metadata on inspection. Refuse scientific processing. The external-source audit is opt-in with a strict Boolean.

An observed RADIAL override, +0.25° offset or SNR change can still yield identical peak locations. Require the actual settings in native output and verify correction declarations, commands and output receipts. Bind successful native transcripts to SHA-256 of exact attempts, snapshots, result metadata and role digests. This catches single-bit changes that leave SQLite structurally sound. Check every saved measurement against the new calculation as described in evidence/M5/lineage.md. Keep comparison independent of current executable availability. The external SHA-256 report still covers the whole sealed example.

### Printed observations and scientific evidence

Tiltalign reports the same residuals by bead, by view and globally at different precisions. A correct volume could coexist with a contradictory mean. Check the rounding intervals of all three groupings, reprojected vectors and individual printed vectors. Require the expected files and exact table membership. Newstack input headers and Tilt summaries and titles must agree with the actual files. The separate post-fit surface recommendation has no effect on these fixed-angle transforms. The [protocol](../../evidence/M4/consistency.md) gives the versioned IMOD references and limits. No density or landmark tolerance changed.

### Ubuntu transfer and distribution boundary

On Ubuntu amd64 Newstack describes an absolute path for canonical.xf, where the Mac build used the relative name. Reject any unrelated file with the same basename. Accept only the relative name or the exact current attempt path. Require the same sampling, cell angles and origin regardless of the displayed sign of zero. Tested in the unprivileged Ubuntu pilot.

Keep the two recorded native paths as historical facts. Reopening a portable comparison calls no tools. Report verification also checks the original inputs, saved program inventory, summary, every limit, sample index and numerical field against the restored records. Package only source and evidence on the explicit release list and a P1 backup whose 59 paths and digests match the supplied example inventory. No registry or backend installations. Keep the review of the exact archive, its outer hash and the report outside the archive to avoid circular hashes.

### Publication transaction and rounded residuals

The original metadata and pixels remain prerequisites for replay even after the alignment is frozen. An M5 fault injector deleted a source file after successful native validation. Checking only the immediate parent before copying would let a fresh, unreplayable revision commit. In the same locked transaction, write provisional rows and terminal status, then verify source, all ancestors, staged receipts, log, attempt, new managed files and metadata using the same checks that protect reopening. Any discrepancy rolls back the successful state and the revision together. Traces and failed working data stay separate from successfully published records. The cooperating-writer contract still applies. Nothing prevents an unrelated process from deleting a file after the transaction.

Residual means at different printed precisions need joint bounds. Use the RMS inequality within each equally sized group and the sum and variance identity for the printed standard scores. Check translation-independent lengths by projecting the stored 3D coordinates and centering per view. This is a validation pass on the same measured solution with no new alignment or transform. See [the derivation](../../evidence/M4/consistency.md).

### Verifying retained native fits on reuse

A prior validator accepted an outlier score inconsistent with its own bead and view. The log checksum then correctly identified the inconsistent report. Both real engines reconstructed accurate locations, so geometry and byte integrity alone could not detect this. Check the identity and length of each reported observation against a joint range of possible moments. Limit the pinned Tiltalign angle conversion to residual projection. The specimen geometry, fitted transform, detector simulation and both engine inputs retain their original conventions. The [interval calculation](../../evidence/M4/consistency.md#joint-intervals-for-individual-scores) includes IMOD source references.

Reapply the current fit checks to retained evidence before using an alignment for a new reconstruction or a common-frame comparison. This allows offline replay after moving a project, even if the original programs and working directories have disappeared. Reject invalid parents without editing the original attempts or changing any consumers. Reproduction (local `evidence/M5/prior-parent-fixed.log`) used a disposable copy that actually passed the older validator. A cancellation after the final child exited already rolled back, but the previous diagnostic described a missing row. The terminal detail now identifies the cancellation.

### Tiltalign cross-validation and complete report tests

The first Ubuntu negative test sometimes failed to find the transform report. Splitting that line across two reads reproduced the same assertion on macOS. Change the fault injector to use the full child output before adapter validation. Keep the captured bytes and live log identical, preserve the command and receipts, and assert exactly one injected report. A second case caps each physical read at eight bytes. These are test-only changes.

A separate Ubuntu repetition trial showed a reason the next command can legitimately be absent. With the original fit.in, Tiltalign occasionally ran 83 leave-out searches after its normal surface report. The strict parser declined to publish those attempts and Newstack was never launched. At IMOD_5-1-12, flib/tiltalign/tiltalign.cpp:109,355–377 reads crossValOption without initializing it when the option is absent. The new adapter writes CrossValidate 0 explicitly. Do not ignore the additional report. A deliberate run of CrossValidate 1 must fail the profile and the next ordinary attempt must succeed. Recognize the exact earlier input file only on replay of sealed single-solve results. This preserves historical IDs and consumers. Require identical aligned samples and transforms on repeated runs within a platform. No new fit, specimen correction or validation exemption.

### Release boundary and independent installations

The Ubuntu trial (local `evidence/M6/repeat-ubuntu-before.log`) refused 9 of 120 alignments before the change. The pinned setting (local `evidence/M6/repeat-ubuntu-fixed.log`) yielded 120 successful alignments and exactly the hashes of the 111 earlier successes. The independent IMOD review (local `evidence/M4/pinned.md`) also observed 120 explicit requests on macOS. Both engines (local `evidence/M5/pinned.md`) recovered an earlier valid alignment and refused to consume a contradictory history even where the reconstructed samples agreed. Continue to check native evidence on reuse. A digest alone cannot catch an error admitted by an older validator.

The transfer unit for the example is a sealed project backup accompanied by the original two input files and three reports. The [source allowlist](../../release-files.txt) and [example digest list](../../evidence/M5/example.sha256) are disjoint. The [packager](../../scripts/package_release.py) constrains the second list to known P1 artifact roles and checks every digest. It writes regular files in sorted order with fixed timestamps and permissions. The archive can be rebuilt without a registry, a running backend or paths in the original working tree. Record subsequent M6 results in the checkout so the object under review remains byte-identical. The checksum is useful for detecting corruption. A trusted transfer channel is still required.

Separate the numerical question from the storage question. A relocated project must preserve the database records, artifact digests and saved positions. A new native run on a different CPU can yield different low-order bits. For the latter, compare the measured detector translations, aligned samples and corresponding landmarks in the same frame, then test the volume change against the independently predicted effect of the detector changes. Cross-platform bounds (local `evidence/M6/README.md#additional-comparison-across-platforms`) use linearity of the fixed operators and keep every original per-volume limit. This check does not license arbitrary geometry or post-reconstruction fitting.

The Ubuntu to Mac (local `evidence/M6/resume.log`) and Mac to Ubuntu (local `evidence/M6/resume-ubuntu.log`) trials each retained the original alignment, attempts and artifacts. A later run of each reader on that alignment kept the same job ID and added its own attempt, executable digest and result. This made it possible to compare all four original and new pairings offline. All 12 landmarks agreed at the sampled centers. For identical aligned pixels the largest change in an IMOD voxel was 0.0000247955, below 0.008. RELION samples agreed exactly in these trials. Keep independent numerical checks for new executions and exact identity checks for historical records. Qualifying a different specimen, geometry, software release or hardware profile requires new evidence.

## 2026-12-17 · Accepted baseline and implementation readiness

The user accepted 0.1.0 as a synthetic CPU proof of concept and reserved further development for a separate decision. The [readiness review](IMPLEMENTATION_READINESS.md) found that project ownership, immutable branches and local job recovery extend beyond P1. The requirements for known truth and IMOD-specific fit replay reach into scientific records and downstream processing. Future changes to defaults or representations must preserve the meaning and sealed bytes of historical records. No change to the architecture, release or scientific scope was authorized.

## 2026-12-18 · Measured TS_1 tilt series

The TS_1 experiment (local `evidence/real-data/10491/README.md`) kept the P1 contract intact and processed the 41 measured views separately. The same image stack and global fit worked with both native engines. Two concrete dependencies for a future profile emerged. Measured patch tracks need residual evidence independent of P1 landmark truth. The IMOD density prediction also needs to account for angular intervals when measured tilts depart from a uniform grid. A matched weighting test (local `evidence/real-data/10491/results/densweight.json`) isolated that effect without changing any measured angle or relaxing a tolerance. The test creates no new project format or release commitment.

## 2026-12-18 · Beginning Stage 2 on the Mac

The user requested the start of Stage 2. The [A0 compatibility assessment](../../reverse_engineer/compatibility/README.md) preserves the distinction between a direct measured experiment and a project job. Its independent replay (local `evidence/stage-2/A0/review.md`) reproduced both volumes from the existing aligned stack. That makes the stack a useful control for testing a later project adapter. No new alignment or biological accuracy follows.

The [measured v1 contract](../measured.md) has its own versioned reader. Removing required truth from the P1 parser would weaken a calibration control and change interpretation of sealed records. The new profile instead separates the estimator, fitted transforms, pixel history and reader-specific evidence. An explicit ordered ledger retains repeated tilts, exclusions and acquisition chronology. The only accepted model is global rigid alignment with fixed tilt angles. Unknown handedness stays unknown. Digest verification of the original JSON matters because a structurally valid record can describe different data. Independent checks of the actual mapped arrays are also needed because an incorrect header or plane can be rehashed.

The measured record is usable without a server or project. Project persistence will need to pin the serialized original and versioned asset roles together. Keep migration separate from historical interpretation and preserve the project as the authority for which inputs each consumer used.

The first profile review (local `evidence/stage-2/A1/review.md`) exposed a gap between authenticating a file and identifying its scientific role. A volume could substitute for a movie with a correct digest. The corrected contract (local `evidence/stage-2/A1/review2.md`) requires distinct content for source movies, detector gain and stack and disallows reuse of those bytes as reconstructed outputs. Distinct output branches may legitimately agree byte for byte. A future catalog needs both content identity and typed relationships.

## 2026-12-18 · Phase A overnight authorization

The user invoked the [Stage 2 overnight prompt](../stages/stage-2/STAGE_2_OVERNIGHT_PROMPT.md) at 04:46:30 UTC. This supersedes the initial foundation-only scope for CPU work through A7, including packaging and isolated Ubuntu CPU verification. Reserve 11:46:30–12:46:30 UTC for delivery. The reviewed A0 and A1 candidates remain the starting point after digest checks. Keep TS_1 original data and native controls local, preserve 0.1.0 and leave all GPU work and workstation deployment for separate authorization.

### Schema 3 and versioned scientific roles

Keep one published revision per successful attempt. Give collections their own revisions and pin independently produced members by ordered role. The previous revision of a collection, a revised source, a changed selection and each branch are explicit edges. A user may expose an already associated volume as its own revision without executing another reconstruction. Keep imports, prior consumers and all exact input pins. This covers the Phase A relationships without inventing a multi-output execution protocol.

The [catalog](../catalog.md) adds tables without rewriting any P1 record. Versioned scientific job definitions are immutable. Changing input membership calls for a new definition. Rerunning a definition produces a distinct attempt. History reads the original metadata and sealed bytes without regenerating a current plan. Eligibility inspects all pinned parents, their files and exact version. New publication faults (local `evidence/stage-2/A2/copy-before.log`) showed that a digest row could outlive the copied file before commit. Repeat the managed-file verification immediately before committing. Retain staging and original outcomes separately.

### Ubuntu CPU build

The old x86_64 distribution's Tilt binary includes dynamic requirements for the CUDA runtime and FFT libraries. Phase A excludes their installation. Use the [IMOD findings](../../SUMMARY.md#imod) tagged IMOD_5-1-12 in a disposable guest build with GPU support explicitly disabled and no GUI targets. Preserve the earlier release evidence. Treat this compiler and numerical route as unverified until the full Linux checks pass.

### Browsing copies and read-only previews

A folder is an index into one project's catalog. A mutable file chosen by name cannot define a scientific connection. Repeated results require an explicit attempt or revision. A projection into an operation directory exposes separate copies, a machine-readable command list and a digest inventory. Links or shared writable inodes would let a manual edit change retained bytes. Accept the extra storage cost, omit copies of bulk input movies and reconstruct the view on restore. The attempt's committed state survives an export failure. [CLI guide](../jobs.md) and replay (local `evidence/stage-2/A3/replay.log`).

Read prior database versions through an in-memory migrated copy during previews. A live open still migrates atomically. The A2 review (local `evidence/stage-2/A2/review.md`) demonstrated that a missing seal can be mistaken for legacy evidence. Restrict that fallback to known original kinds and require complete catalog entries on project inspection and transfer. Verify scientific role sets and snapshots on unpublished attempts as well, including after a crash or cancellation.

### Import dependencies and partial records

The original A3 review (local `evidence/stage-2/A3/review.md`) exposed file reuse across revisions. Saving a consumer of a browsing copy creates a real obligation to protect the selected path. Deriving it again at cleanup time failed with an offline sidecar (local `evidence/stage-2/A3/review2.md`). Freeze the complete source path inventory at definition time, including for a job with zero attempts. Preserve both the exact scientific revision pins and the filesystem obligations on cleanup.

[A4](../imports.md) distinguishes SerialEM's format from its unrecorded application version. Join one exact TIFF inventory against section keys and time order, verify the complete acquisition and any later association. Only the measured profile describes applied corrections. A recorded all-zero dose series cannot justify dose weighting. Keep the supplied gain unmodified pending reader-specific verification. The map association uses a centered numerical grid and an exact mask-to-reference pin. No unrequested coordinate transform, intensity conversion or absolute hand claim follows from import.

### Scientific qualification on reuse

The first three A4 reviews (local `evidence/stage-2/A4/review3.md`) demonstrated that an intact digest can faithfully preserve conflicting data. Do not edit those records on reopen. Pin a measured intake version in the catalog seal. Require the current verification marker for processing and selection. Preserve old imports as historical predecessors so a corrected import can name its source. Check retained map geometry on new use, including a mask's reference. Inspect both on-disk TIFF structure and decoded frames. A grayscale display mode alone cannot distinguish unsigned bytes from signed or packed samples.

### TS_1 as a measured processing profile

Use common measured records between adapters. The checked inputs (local `evidence/stage-2/A5/protocol.md`) restrict native eligibility to a known experimental preparation and the separately imported original global result. A typed fingerprint fixes calibration, source identities, ordering, corrections and native evidence for these two starting points. The new global solution is estimated from the unaligned stack and admitted by its measured model, logs, numeric checks and sealed lineage. There is no post-fit registration. Every other measured v1 import remains available for its separately qualified catalog operations.

Newstack retains the input sampling grid after changing the field of view. Tilt uses a perpendicular native depth axis. Validate these specific native layouts before exporting canonical MRCs. Preserve the original native files and distinguish their digests from the canonical digests. An attempt label on the IMOD staging copy can prove its origin while leaving all samples intact. RELION takes individual float32 planes with no second transform. A defocus-gradient convention required in the disabled-CTF header has no bearing on physical hand. Keep the latter unknown.

### Uncertainty in measured processing reports

The coarse shift challenge (local `evidence/stage-2/A5/replay.log`) established that all later outputs can agree after a substituted intermediate translation. Reconstruct the differences from the printed cumulative shifts with the nominal axis and cosine adjustment before reuse. Check all interior prealigned and final pixels and unambiguous exterior fill. Keep the full same-platform direct comparison for the transition band. The first review (local `evidence/stage-2/A5/review.md`) established that matching file hashes alone also allow impossible native report contents. Require a single fully checked robust fit, all model positions, exact image histories and feasible diagnostic planes. Retain the native advice without applying any of it.

The next independent calculation (local `evidence/stage-2/A5/review2-statistics.log`) distinguished the robust objective, which uses raw weights, from the reported residual mean, which uses their square roots. Supersede the initial raw-weight mean bound. Use signed observations in the physical frame as before, plus [a separate calculation](../../src/wedgetomo/patch_metrics.py) of the pre-robust least-squares optimum, native binary residuals, grouped means, reported outliers and feasible weight assignments. The limits are documented (local `evidence/stage-2/A5/intermediate-evidence.md`). Keep a separate measured processing verification version so that snapshots from an earlier development attempt remain historical. When Newstack reports an absolute transform location, bind the original validated directory to the report and compare it as text after relocation. Never use that path to open an asset on the receiving system.

### CPU-only Ubuntu tools

The earlier vendor package has a dynamic CUDA dependency. Build the required IMOD 5.1.12 programs from the tagged Mercurial export in a disposable directory. The GCC build exposed an uninitialized previous scale in the binary MINX records during the second measured pilot (local `evidence/stage-2/A7/measured-pilot2.log`). Use zero-initialized storage for the newly allocated reference in putimageref. This preserves strict calibration checks and avoids carrying uninitialized bytes. Side-by-side results (local `evidence/stage-2/A7/model2.log`) show unchanged positions, fit and transformations. The local source reference remains pristine. Use RELION 5.1.1 BASE double with the CPU build options in the [new recipe](../../scripts/build_ubuntu_cpu.sh). Commercial hardware, GPU paths and WSL remain outside this verification.

### Joint feasibility of IMOD summaries

The third numerical challenge (local `evidence/stage-2/A5/review3-physics.log`) proved that two individually possible statistics can require different robust weights. A published fit must support both reported values using one set of weights. Add joint upper and lower bounds (local `evidence/stage-2/A5/corrections3.md`) derived from the two equations with conservative rounding and histogram constraints. These are necessary conditions only. The adapter cannot recover the unpublished per-point weights. Keep the numerical density checks independent of the fit summaries. Earlier development marker 3 is read-only for processing.

The versioned reader test (local `evidence/stage-2/A5/review3-alias.log`) showed that the command name on PATH and the resolved file can have different basenames. Keep both identities for an alias. Probe, hash and launch the same resolved file. Offline verification uses the sealed record and checks the exact command, logical identity and executable digest without opening the former installation.

### Render results by command

The first package walkthrough failed after a successful publication (local `evidence/stage-2/A7/mac-pilot.log`). When the newer jobs returned an eligibility field, the terminal mistook them for compatibility queries. The database (local `evidence/stage-2/A7/mac-pilot-ledger.log`) retained the completed attempt. Distinguish commands in presentation code, leave the returned scientific record unchanged and test both default and JSON modes. Check published history before considering a retry after any terminal failure. All three ordinary guide examples (local `evidence/stage-2/A3/display-replay2.log`) now verify their own job counts.

The acquisition preview (local `evidence/stage-2/A3/dose.md`) now distinguishes the count of known exposure doses from the count of known priors. A microscope can record the former while omitting the latter. The original JSON dose_records key counts known priors and remains usable by existing consumers. Explicit names in the preview describe both fields. Stored exposures, priors and scientific qualification remain unchanged.

### WedgeTomo 0.2.0 portability and retained evidence

Keep the [distribution](../../release-files.txt) small and explicit. Pin the accepted synthetic backup as individual file hashes verified against the pristine 0.1.0 distribution, including its original schema. Restore into a private directory, migrate there and compare the normalized history. Run the [new transfer exercise](../../scripts/transfer_demo.py) on a generated copy of that project. The collection pin must survive a second successful selection attempt and a pair of new reader jobs. Retain the earlier history and verify all files with the source images offline.

The two NumPy typing changes (local `evidence/stage-2/A5/numpy.diff`) preserve arithmetic and byte layout on the declared Python range. Use a float64 result annotation on the same angle normalization, and read the public memoryview of the C-contiguous little-endian float32 array for the output receipt. Positive and adversarial checks (local `evidence/stage-2/A5/numpy.md`) cover layouts, negative zero, source integrity and unequal angular intervals. These changes introduce no new metadata field, native algorithm or conversion, so the same verification markers apply.

The first Mac-to-Ubuntu transfer (local `evidence/stage-2/A7/transfer-pilot.log`) retained every SQL row and all 140 managed files before starting a separate reader on the same 41-view alignment with the original paths unavailable. Keep the guest, package-installation inputs, local CPU toolchain, measured raw files, backups and return channel outside releases. Distribute only the source recipe and shell instructions. The CPU build logs and final distribution checksums stay outside the package to avoid circular evidence. The receiving workstation still needs independent hardware and deployment verification.

### Comparing a transfer with a new fit

Use three separate comparisons for portability. A moved project (local `evidence/stage-2/A7/mac-receive.log`) preserves every prior SQL value, ordered identity, role, seal and retained digest exactly. Re-evaluating the same data in another build allows a 10⁻⁹ absolute difference in floating diagnostics. A fresh reconstruction is a distinct job. Even with the same alignment and canonical sampling, the CPU RELION builds produced two one-step float32 differences (local `evidence/stage-2/A7/same-linux-mac-detail.log`) in 12,866,256 values. Both passed the independently predicted intensities. These small arithmetic differences never justify updating a stored digest.

A new native alignment is a separate scientific estimate. In the 41-view run (local `evidence/stage-2/A7/fit-displacements.json`), independent Mac and emulated Ubuntu fits differed by 0.025432° about the global axis. Mapping five preselected detector positions per tilt differed by up to 0.08935 px. The residual tables (local `evidence/stage-2/A7/fit-residuals.csv`) show the corresponding differences in patch agreement. Keep each estimate and validate each downstream operation in the declared frame. To repeat a reconstruction use the pinned solution from the transferred project. No registration, scaling or tolerance changes were introduced to enforce inter-platform agreement.

### Stage 3 · Preview placement independently of device availability

The earlier 19 December 2026 request covered initial Stage 3 development and a separately approved temporary CPU reader build. The [subsequent overnight authorization](#stage-3--isolated-scheduler-qualification) expanded that scope. The [resource planner](../../src/wedgetomo/placement.py) keeps the task, fixed allocation and eligible host capacities separate. Compute single-host feasibility before multiplication by node count. Count GPUs once per task across all ranks. Treat an array as independent allocations with a concurrency ceiling, so even four concurrent elements do not prove distinct hosts. The [execution contracts](../stages/stage-3/execution-contracts.md) document the current schema and recovery boundaries before master changes. Simulated devices apply to planning probes only.

### Stage 3 · Opt-in local ownership and durable admission

Use [one private local master](../stages/stage-3/local-master.md) for one selected project per WEDGE_HOME in S1. Installation authority uses a private home lock and kernel peer credentials over a Unix socket. A lock on the open project directory spans short marker-locked transactions. Each worker thread carries the owning context only within the master process. Native children inherit an attempt lease and receive staged inputs. They do not receive directory authority or write the project DB.

Reserve schema 4 for explicit enrollment. A pre-Stage 3 client already refuses newer schema versions, closing the path around the new lease. Ordinary foreground projects stay compatible with schema 3. Keep the waiting queue and maintenance flag in the project so registration loss or a new master instance cannot erase either. Use the ticket as the future attempt ID and move the ticket to started in the same transaction as inserting the attempt. A stale pending directory cannot be adopted. On restart, reconcile active leases before dispatch. Keep earlier attempt and revision tables intact for single-series local jobs. Independent queues of saved jobs are the first implementation step. Array submissions, selective retries of frozen task sets and verified group termination have separate acceptance gates.

### Protect control files and preserve export outcomes

The first S1 review found an unrelated file overwritten during startup and missing export warnings on a successful managed run. Publish a private versioned address record exclusively before enrollment. Reject unknown files, check for a live socket before stale recovery and compare the original inode and content before cleanup. Clean up only the owned socket. This leaves unrelated directory contents alone.

An attempt can succeed while its browsable copy fails. Preserve the immutable publication and independently record the browsing folder, eligibility and any export warning. A synchronous caller waits for that report. After a crash between commit and reporting, recover the committed result, flag an unconfirmed folder export and never repeat the calculation. Include the existing P1 fixture hashes in the source allowlist so the native probe can validate an isolated checkout.

### Preserve inspection during local processing

Opening an older project can apply migrations. The second S1 review showed that using this same writer path everywhere made a healthy live project look unavailable. Project listing and inspection now fall back to a read-only connection when the master owns the directory lease. The fallback applies only when entering the transaction. Errors during inspection still propagate. Standalone opens retain migration behavior and writes still require authority.

### Stage 3 · Isolated scheduler qualification

The 19 December 2026 06:46:09 UTC instruction to find the HPC overnight prompt and begin implementation authorizes S0–S7 through the [overnight plan](../stages/stage-3/STAGE_3_OVERNIGHT_PROMPT.md). Resume from the independently reviewed S1 snapshot. The original Ubuntu disk is unavailable. Use a new disposable copy of the verified Ubuntu Noble amd64 image, two emulated CPU slots and guest-local storage. Keep the host, private projects and earlier releases unchanged. Simulated GRES can demonstrate scheduler allocation only. Actual CUDA, institutional networking, parallel filesystems and S8 remain outside this run.

### Stage 3 · The scheduler's allocation unit matters

The [isolated lab](../stages/stage-3/slurm-lab.md) uses multiple compute daemons on one kernel. Use distinct slurmd names, ports, spools, PID files and logs. The guest has only a loopback interface. An additional documentation-range /32 on that interface lets glibc resolve IPv4 addresses without adding an external route. Slurm 23.11.4 rejected plain placeholder files for device identification. Mode 000 aliases of the guest null device let the GRES plugin assign integer slots. Record SLURMD_NODENAME and SLURM_STEP_GPUS. The hostname substitution in an output pattern referred to the common physical host and merged the two step logs. Keep one path per task.

In direct experiments on the same package, adding name and user filters to a targeted scancel removed the other pending elements sharing one scheduler record. A bare element cancellation left the other elements running but accounting still listed the selected pending element. Holding the exact element first gave it its own Slurm job record and accounting then confirmed that element as cancelled. See local evidence/stage-3/S3/probe-{client,plain,split}.log. Verify owner, cluster, submission name, comment, time, receipt and exact element against live records. Materialize a pending element with a targeted hold and recheck identity before scancel. Do not send the name-filtered form. Verify terminal records independently. Never treat an array root, step ID, acknowledgement or disappearance from the queue as a terminal receipt for a different element.

### Stage 3 · An array index is a lookup

An enrolled project opts into schema 5 when it first accepts a batch or applies a job reset. Schema 4 remains sufficient for the standalone local master. Keep each existing project job, definition, attempt number, input revision and native transcript. A batch adds an ordered, immutable series list. Each submission records its own zero-based map, UID, absolute staging path, correlation token and requested resources. Series IDs carry the association across selective retries. Preserve the actual arguments, launch digest, receipt and timestamped observations separately. No Slurm process opens the project database.

The first real array on 19 December 2026 returned the literal string `(null)` as SLURM_CLUSTER_NAME. Independently, scontrol and sacct both returned wtlab. The worker accepts this specific placeholder only after checking the guest identity and protected Slurm configuration. Preserve the literal value as evidence. A named srun step also replaces the inherited SLURM_JOB_NAME. Its name is the attempt token. The master still checks allocation ownership, step, node, resources, file identity and timing before publication. If accounting supplies a duplicate or ambiguous record during an array split, wait for another observation. Record an explicit controller rejection separately from a lost receipt. Never repeat a submission based on a missing ID.

### Stage 3 · Local termination and usable partial work

Each command runs in a new session under a small, lease-holding parent. That parent keeps the leader waitable until the group is empty. It alone may signal the group. An interrupted coordinator can request a stop without reading a PID and acting on it. Retain TERM, escalation and verified exit times. A missing terminal record keeps an owned attempt unresolved. This is limited to the qualified local engines and probes. Arbitrary daemonization is outside their contract.

A frozen selection pins successful output revisions and records missing, failed and excluded series separately. The checksum consumer actually reads a private copy of a selected primary artifact. It can detect changed bytes without adding a new scientific operation. Snapshot pins block revision cleanup. Whole-job reset starts a new generation at the same job number. Keep immutable history and revision-level clear as distinct operations. A single project transaction changes which attempt is current, so a crash cannot leave the old result half removed.

### Stage 3 · Observe the controller separately from accounting

The paired cancellation and receipt-loss trial on 19 December 2026 revealed two rows for array element 270_0 in Slurm 23.11.4. Its live record ran under raw ID 272. Accounting also expanded the unallocated root record 270 into pending rows for both 270_0 and 270_1. Treating the overlap as an unconditional conflict kept the cancellation blocked until 270_0 finished. The candidate correctly quarantined that late product but missed the opportunity to terminate the work.

Retain both observations. Only recognize this pattern when another pending sibling still shares the root ID, the expanded row has no allocation or timestamps for execution, the active record has a distinct numeric raw ID, and a unique live row agrees on identity, submission time, start and node. Reconfirm that exact raw ID in scontrol immediately before cancellation. Conflicting terminal rows still cannot authorize publication. Every received scheduler identity is verified against the immutable submission. Report mismatched fields to the operator. The diagnostic trace (local `evidence/stage-3/S4/g-pair1-detailed.log`) and independent recovery runs stay outside the release.

Separate work awaiting validation from live reservations in batch status. At one point the 100-member exercise had five tasks in the running category, including validation after release. Report distinct observed Slurm allocations and count validation separately. A fixed allocation can contain multiple steps. Preserve task-level progress and disclose the age of observations.

### Stage 3 · Recheck the project at the point of change

An operator can disconnect a master while its work continues independently. During that interval a prior successful attempt might still have a removable output. On 19 December a disposable test showed that revision cleanup could remove that primary after an unconfirmed cancellation of the next attempt. Keep the preview available. Require the producing job to be idle in the transaction that applies cleanup. Store archive state before unlink. A backup respects a committed retention change even if a crash left bytes on disk.

A retry plan can become stale before the master receives it. Direct service tests found that a changed account broke the site identity checked on reopen. They also reproduced a lost retained result between preview and reservation. Recheck the original site, ordered bindings, compatible scientific definitions, attempt identities and every retained product in the reservation transaction. A changed resource request is allowed only for the exact remaining set. Revalidate mutable Python lists even when the containing model is frozen.

### Stage 3 · Validate selection before changing a job

Python dictionary keys and equality treat `True`, `1.0` and `1` as equal. The CLI accepted only integer job numbers, while a direct batch cancellation or snapshot call could select job 1 unintentionally. The batch services now apply the existing positive job-number check before grouping, pinning or recording a cancellation. Only an explicit empty list selects all successful members. Only `None` omits a retry identity or resource override. Empty strings and other false values cannot silently create a new calculation. Live preview requires a real boolean so that a string such as `"false"` cannot initiate a scheduler query.

Two distinct questions arise after a selected Kill. The immediate response counts selected targets still awaiting confirmation. An independent batch poll counts every task with an unverified outcome, including unaffected siblings. Keep both answers and document their scopes. In both researcher runs, a first terminal state with five outcomes meant four successes and one cancellation. A one-task retry completed the missing coverage.

### Stage 3 · Keep scheduler history separate from local capability

A local reset and a first batch both create schema 5. The Zeta reviewer reproduced a misleading cluster name after a local reset and after moving that project to a new registry. All four scheduler tables were empty. Cluster identity now requires an eligible lab account or an actual saved submission. An imported scheduler project keeps its history while an ineligible account reports the lane disabled. Controller availability requires a live observation. Schema migration alone establishes none of these facts.

### Stage 3 · Verify both the pinned revision and its working copy

On 19 December the independent S3 reviewer removed a probe input after preview and reservation. Job 853 reached the scheduler because the ordinary probe did not read its declared input during staging. The publication check quarantined the result. The reviewer then paused after checksum staging and removed either the original or the private copy. Both 863 and 864 reached Slurm, wasting an allocation even though neither result could publish.

A validated preview and a saved invocation represent earlier observations. Before the first authorized scheduler call, verify the complete inherited revision data against the attempt snapshot. Also verify the sealed manifest, private working directories, actual input inventory, planned executable and free space. Apply the same checks to saved preparations after a pause. Share the inventory and executable checks with the worker. Keep the worker startup and publication checks because a file can still change after dispatch. Perform file checks before the short transaction authorizing the send. Once a send might have happened, keep the original token and reconcile its outcome. An input problem must never turn uncertainty into permission to submit a second time.

### Stage 3 · Invalidate a check across pause and resume

On 19 December the independent S3 reviewer observed scheduler job 1039 after moving a staged file during a confirmed pause. At the time of the move, only the prepared call existed. Validation had read the staged copy before the move, and an immediate resume left the final Boolean flag identical to uninterrupted dispatch. The worker failed and nothing published. A saved preparation, a valid digest at an earlier instant and an enabled flag at commit were insufficient.

The scheduler now observes SQLite `PRAGMA data_version` on a single read-only autocommit connection before checking inputs and again under the coordinated writer transaction. A project commit during validation, including pause and resume, discards the observation and defers the call to a fresh cycle. Treat a transitory negative check the same way. This keeps the writer transaction short and leaves the command loop responsive. The conservative choice can require another check after an unrelated project write. It needs no migration, persistent counter or change to scientific identities. After a possible send only reconciliation is allowed. Worker and publication checks still protect against filesystem changes outside coordinated maintenance.

### Stage 3 · Reconcile each completed step after a stopped allocation

On 19 December an independent cancellation test delayed only the active worker’s response to its own stop marker. Another step had already exited successfully. Slurm kept that step as COMPLETED and cancelled the allocation. Wedge had fetched step history only for successful allocations and misreported both tasks as stopped. An independent replay confirmed the loss. Ordinary cooperative cancellation had hidden the failure because its parent finished normally.

For a fixed allocation that started and then stopped, use the allocation to prove release and identify the enclosing job. Query named step accounting separately, keeping both records. Check the step ID, attempt, timestamps, resources, staged digests, launch and completion receipts and original pinned inputs before publishing. A missing step with local evidence, conflicting step IDs or incomplete terminal times keeps that member unresolved. Verify the other members independently. An allocation cancelled before any start needs no synthetic step receipt. A verified completion before the durable request remains usable. Later results stay quarantined. This corrects recovery of fixed allocations without changing submission identity, resource requests, array semantics or the schema.

### Stage 3 · Confirm a cooperative stop during allocation teardown

On 19 December a second delayed-listener trial showed a separate race. Slurm 23.11.4 recorded allocation 1116 cancelled at 11:58:58 UTC and step 1116.0 failed at 11:58:59 with exit 1:0. The worker had stopped its child with SIGTERM in response to the exact cancellation marker. Slurm stopped the batch process before it could record the return from `srun`. The other step had finished before cancellation and its result remained valid.

For that specific stop, verify the worker start against both records and its end against the named step. Require a terminal cancelled parent, exact task and step identity, resource agreement, the persisted request and matching marker, and the worker's cancellation exit. Only this cancellation path can proceed without a local return receipt. Reject contradictory receipts. The exception cannot publish any result. Preserve both levels of Slurm accounting, the worker and the verified disposition. Replay evidence (local `evidence/stage-3/S4/README.md#cancellation-during-step-teardown`).

### Stage 3 · Check every fixed step before resolving it

The next independent review on 19 December replayed records from real Slurm allocation 1347. With a COMPLETED parent and one cooperative cancellation, missing step times, reversed times or duplicate step IDs could cause immediate acceptance of both outcomes. An operator could retry before checking the contradictory evidence.

Keep every numbered accounting row until the master compares names, displayed IDs and raw IDs. Resolve each member only when all three are unique, the two IDs agree on this non-array allocation, the step is terminal and its interval is consistent with its parent. Check successful and cooperatively stopped workers against their own step times. A terminated allocation can close while a worker is exiting. The exception for that case still requires independent stop evidence. Hold ambiguous members for recheck, block conflicting reset or retry and preserve an independently verified sibling. A confirmed record with an invalid product stays quarantined. Failure and replay (local `evidence/stage-3/S4/README.md#step-identity-and-timing-after-a-completed-allocation`).

### Stage 3 · Reconcile the allocation summary with step accounting

On 19 December 2026 the independent Xi trial (local `evidence/stage-3/S4/review-xi/parent-live.log`) replayed two readings of real Slurm allocation 1311 in the same poll. Its first accounting query returned a completed allocation. A second query returned the steps under an allocation that was running again, had different raw identity, or lacked a valid end time. Wedge used the first summary with the later steps, released both tasks and allowed retry. Repeated failures of the second query also kept resetting the miss counter.

For a started fixed allocation, compare all returned allocation fields across both observations before resolving any member. Validate raw identity and the submit, start and end interval. Even a legitimate update to the accounting signal or cancellation actor should settle on a later check. A contradictory or unavailable second observation holds all remaining members and counts as a miss. Only a complete poll resets the counter. A queued allocation withdrawn before launch has no steps. Accept that case only without a start, assigned node, execution resources or worker files.

Once the allocation agrees, keep every step row until checking for duplicate names and IDs. Require the correct cluster, account, terminal interval and exit record. Slurm may omit step owner, UID or partition in the qualified version. When present those fields must agree with the allocation. A defective step holds only the affected member. Keep successful siblings available. Neither recovery path submits another job.

## 2026-12-22 · Interoperability through reconstructed tomograms

The researcher wants to select providers for individual operations, compare competing branches, choose results per series and submit those choices as a batch. The [Stage 4 draft](../stages/stage-4/STAGE_4_DEVELOPMENT_PLAN.md) establishes an end-to-end subset. The [Stage 5 draft](../stages/stage-5/STAGE_5_DEVELOPMENT_PLAN.md) extends coverage across pinned backend capabilities. This sequencing takes priority over the earlier proposal to include picking with preprocessing. Neither plan has been invoked.

### Confirmed direction

- WedgeTomo owns the scientific description. Preserve the full model even if only its producer can presently reuse it. Native metadata remains evidence and a means of exchange. New implementations should be able to evaluate documented scientific records without installing the original suite.
- Use operation-level adapters. Identify both a calling package and the actual algorithm when alignment is delegated. Expose scientifically relevant options including advanced ones. A coupled workflow can expose several results without promising separate execution.
- Distinguish native capability from directional conversion fidelity. Evaluate actual models, options, view identities and correction histories. Describe every loss or approximation. Preserve canonical values and record derived changes separately.
- Test equivalent mappings at independently chosen physical coordinates. Use synthetic truth and direct backend controls. External tomograms from different pipelines provide independent context. Pixel agreement with them cannot establish accuracy.
- Support MRC, TIFF and EER movies, corrected and aligned series, and completed tomograms. Design for five to hundreds of series, typically 30–100. Keep compact scientific metadata separate from large assets. Preserve immutable branches and selections.
- Keep a reusable service layer and CLI. Leave visual chaining, warning dialogs, GUI and TUI work for a later project. Defer downstream particle workflows, segmentation and independent PyTorch implementations.

### Proposed details for review

Use versioned typed numerical blocks alongside SQLite. Measure a typical budget near 1 MB per series and stress-test 500 generated series before setting limits. Treat unverified transfers separately from demonstrated incompatibilities. Keep partial conversions out of automatic dispatch until consent rules are decided. The GPU qualification target depends on each installed operation, particularly for RELION. The local classification smoke test does not qualify tomogram reconstruction.

### Earlier proposal · Job-level SQLite snapshots (encoding decision superseded)

Use a standalone SQLite snapshot per published scientific job revision. The central project database remains authoritative for scientific records, selection and lineage. Immutable snapshots let researchers transfer a single job without copying unrelated project history. Include required numerical models and use lossless compression where beneficial. Keep movies, images and volumes external. Provide CLI inspection, validation and JSON export. Stage 4 G1 establishes the contract and Stage 5 qualifies compatibility, portability and scale.

### Confirmed · Benchmark job formats before choosing

Stage 4 G1 will compare SQLite (.wtmd) with JSON plus optional NPZ arrays on identical records. The SQLite candidate uses .wtmd for WedgeTomo Metadata. The encoding remains open pending independent review of fidelity, recovery, speed, storage and usability. Keep SQLite as the central authority and publish one immutable portable snapshot per scientific job revision. Stage 5 qualifies the selected format.

## 2026-12-23 · Stage 4 implementation authorized

The user invoked the [overnight prompt](../stages/stage-4/STAGE_4_OVERNIGHT_PROMPT.md) for G0–G8, including isolated dependency setup and independent reviews. The 0.3.0 release remains the starting point. Stage 5 and automatic lossy execution remain outside this work.

The [operation trace](../stages/stage-4/baseline.md) resolves the RELION question for e7823d2. No native CUDA movie-to-tomogram operation was found. Keep the double CPU consumer. GPU options in wrappers identify delegated work and require their own producer evidence. Classification has no bearing on reconstruction.

The IMOD 5.1.12 GPU path directly samples a linear texture. The default CPU path interpolates twice. The first cross-check exceeded the predeclared like-for-like tolerance. A fresh matched pair with COSINTERP 0 passed the original limits and an independent direct interpolation calculation. Preserve both profiles, require explicit GPU error actions, and use the matched CPU profile for claims about GPU arithmetic. A CUDA device reservation alone is insufficient. Kernel activity recorded by CUPTI identified WarpWorker2 as the motion producer, and showed physical backprojection by both IMOD and AreTomo3.

### G1 decision · One closed SQLite job snapshot

Choose a single SQLite .wtmd file per scientific revision. This follows the preregistered comparison in local evidence/stage-4/G1/protocol.md. Both initial readers accepted contradictory identities and science. Keep that failed candidate and review. The revised readers cross-check the scientific ledger, field shapes and axes, affine and grid values, eligibility of each input type, unique inventory, standalone missing assets and recovery. Independent benchmark re-review of G1/r2/benchmark.sha256 (00def240aa3c8bed4d33d9933f64ec93813d6561d3656a023e79636d01b2ab17) reported PASS for both prototypes, including all 240 measurements replayed, 25,440 numerical checks and 68 invalid-artifact variants. See G1/r2/benchmark-review.md, comparison.md, trials.jsonl and summary.json.

At 100 series a verified warm local-member read took a median 0.92 ms for SQLite versus 7.53 ms with the JSON manifest and numeric NPZ. At 30 the difference was under 2 ms. No difference cleared all applicable absolute and proportional thresholds at both sizes in this trial or its independent replay. JSON saves space on tiny jobs and human readers can inspect it directly. For local and motion records, a second file adds binding, ZIP and NPY checks. SQLite keeps one transferable component, indexed member access and lossless typed blocks with a reader that needs only standard SQLite and ordinary array tools. Use JSON for explicit export. Maintain the project database as the sole source of authority. Readers must distinguish intrinsic consistency, a digest supplied by a trusted party and external asset availability.

### Project publication and backward compatibility

Use schema versions 6, 7 and 8 to preserve the original standalone, local queue and scheduled operating modes respectively. Earlier writers would otherwise publish revisions without metadata. A project can preview the upgrade and create a separate verified backup first. The migration extends the existing roles and immutable revisions. Existing scientific attempts gain snapshots from frozen project records, where the historical product type is recognized.

A private job file is read back against the new canonical values before committing the publication digest. The transaction also commits a pending token. Under the same project coordinator lock, an exclusive filesystem link installs the staged file. The next authorized writer can finish either side of the link and unlink sequence after a crash. Readers report a pending decision until resolved. An unexpected destination is never replaced. Backups include all immutable revisions and compare files to the canonical records.

A portable array key hashes both semantics and bytes. Header and member documents remain queryable independently of the shared blocks. Asset paths are relative, and external paths are opened only with a supplied root. Snapshot import runs through the existing job, attempt, catalog and managed-file path. A new revision retains foreign identities and prior producer records without granting permission to execute their commands. Unknown evidence and missing files stay explicit.

### G2 decision · Freeze choices as scientific revisions

The [service contract](../stages/stage-4/services.md) needs an enduring answer to which alignment a batch consumed. A selection is a published scientific revision with one explicit choice and reason per series, a previous-version pin and one role per distinct parent. The consumer pins the selected version. A compare-and-swap check prevents publishing two successors from the same named head. Scientific results aggregate validated task revisions using the same mechanism and keep an explicit missing list.

The existing project transaction owns ordered science_batches, science_tasks and append-only science_events. Registration binds the request, current receipt, selection revision, omitted IDs and all selected job configurations before the first launch. The ordinary runner remains responsible for attempt identity, staging, cancellation, logs, late checks and publication. The placement preview estimates demand. A Stage 3 local queue ticket or Slurm probe cannot establish a physical GPU result. The CLI and Python use one registry for both discovery and the generated matrix, with separate runtime availability and scientific verdicts. This keeps provisional profiles inspectable while qualification is underway.

### G3 decision · Give every input an explicit physical interpretation

A file suffix and array dimensions cannot distinguish movie time from projection order or specimen depth. The [intake contract](../stages/stage-4/intake.md) binds a typed ledger, source bytes, ordered identities and reader builds. Keep the original file alongside every derived image. A fitted alignment may retain both original and resampled pixels. A resampled-only source has no implied inverse. Stack assembly follows selected IDs while the exposure ledger retains excluded views and their doses. A standalone volume makes no claim about its history. Transfer carries the physical origin of the first voxel center.

Static movie sums, resampling and CPU reconstruction use the same request, guarded attempt and publication paths as the other scientific services. The fixed IMOD profile reads its actual projections back before accepting a tomogram. The adapter checks a physical prediction, voxel layout and native command evidence, then records the signed axis change. The native files and canonical volume are distinct products. Calibration and dose assumptions remain visible separately from what a detector measured.

For the qualified EER encoding the general-purpose decoder can return an array after an incomplete input. Validate each skip symbol against the rendered hit positions, including the exact final gap and padding. Store detector counts and readout details without assigning tilt-series eligibility. The depositor's nominal fluence, header fluence, frame tags and observed event counts answer different questions. Preserve each value. Do not apply the unmatched gain.

### G3 review · Bind ordered pixels through transfer

The first independent review demonstrated that a valid SQLite layout and recomputed member checksums can describe the wrong projection order. Capture the scientific series and its role-to-content relationships in the producing execution. Recheck intrinsic order, retained fit membership and original profile settings in the standalone reader. At transfer, compare available original declarations and detector histograms to the record before accepting them. Paths stay replaceable. The original snapshot and its externally supplied digest remain the trust boundary.

A seven-row sample missed a specimen lying wholly between two rows. Keep the original physical comparison and add every row using bounded strips. Model single-precision angle conversion and padded filter cutoff at the same intermediate boundaries as the qualified native program. Preserve the predeclared peak and RMS limits.

The second review found that even checking all rows at a subset of X and Z coordinates missed a depth reversal in the outer quarter of the field. Predict every voxel and retain both earlier RMS tests. Use a half-open detector interval, linear interpolation and independently computed zero-frequency fill outside the detector. A bounded accumulator limits memory, while the extra CPU time scales with the number of projections and voxels. Keep the reference calculation cancellable and publish only the verified native result.

### G3 review · Preserve declared sampling and verify derived image roles

MRC records cell lengths in float32. Even an exact acquisition calibration of 4.265 Å can become a different decimal after dividing the recorded length by the axis size. Check all three header measurements against the supplied value and retain the declared pitch for explicit intake records. Keep header bytes and sampling provenance so the check is reproducible. The general map reader retains its original behavior.

The resampling job, its retained projections and its original source can each supply independent evidence. Compare its member resources with the producing operation and the original output record. Resolve the requested settings against the producer profile and check the stored controls. A results collection carries its own membership record. When the source stack and fitted mapping are present, replay the aligned sections against that source across both individual job and collection transfers. This also protects consumers that subsequently reconstruct directly from the aligned stack.

### G3 transferable evidence for entire result sets

Readback of an individual image task can use its own output bindings. A set may keep the images while its immediate outputs describe the collection. Review reproduced a reversal of integrated images and a depth reversal through that route. Every intake and subsequent scientific job now places content and execution checksums in the independently stored product record. They exclude local paths to allow relocation. Verify those bindings against the original producer even after repeated imports. Also compare the exposure, correction and physical pixel ledgers to original files when present, including the exact native depth permutation. A metadata-only transfer remains inert. Check the pinned detector profile and the recorded build identities without loading optional libraries just to inspect the metadata.

A later review found two ways for conflicting evidence to survive. A new adapter version could bypass checks for collections and the product record could contradict its own binding digests. Select a supported adapter using the operation and reject unknown producer contracts when the job carries intake evidence. Bind the completed product record to the execution once its staged bytes have been checked. Reconstruct the expected intake summary, task status and ordered collection choices from the scientific payload, input pins and settings. Perform these comparisons even if the sender supplies matching new file hashes. This preserves verification through relocation and allows metadata-only inspection without external detector libraries.

The sixth intake review preserved the original raw exposures while reversing both the derived pixels and their recorded hashes. Similarly, reversing both tomograms preserved the native-to-canonical permutation. Treat detector roles as fixed and replay the gain-corrected sums, EER frame counts and group locations when originals are available. Verify the selected operator exclusions and coordinate products. Check both the permutation and the full signed reconstruction against the retained projections. The same physical tolerances apply during publication and transfer. Repeated computations of reported scalar errors allow 1e−8 relative or 1e−12 absolute roundoff. This allowance is far below the 0.0002 RMS bound on normalized voxel values. Standalone inspection remains independent of optional readers. Missing assets remain explicit and block dependent operations.

The fixed IMOD CPU and GPU profiles share a native log reader. The 5.1.12 source sorts its view map by angle at flib/tilt/tilt.cpp lines 3968–3976 and prints that order at line 4287. The supplied angles and images remain paired in the original order, including descending acquisitions. Match all normalized lines of this supported mode and compare the header values at the actual four and five significant figures in libiimod/unit_header.c. This rejects an additional angle, wrong mode, contradictory statistics or a second native message declaring the accelerator unavailable.

### G4 local GPU ownership and evidence

A master owns its project. Independent projects under the same account can still compete for one physical board, even when the personal registries differ. A single-device profile therefore resolves the inherited visibility to a physical UUID and uses a shared account-level lock. The supervisor and its native process hold that lock. An outstanding attempt is also recorded on disk. The owner must establish group termination, correct device identity and drained compute contexts before clearing that record. An absent process alone cannot establish this after a controller dies. A queued job can retain its ticket while the device is busy. CPU work does not initialize CUDA.

The evidence combines a process supervisor, NVML observations and per-operation CUDA activity collected by a pinned CUPTI library. The worker must match the measured executable, session, parent and active allocation interval. The selected IMOD control requires native GPU filtering and backprojection. A native message and successful process exit cannot establish these. The workstation driver can omit per-process VRAM. Record this as unknown and keep sampled board occupancy, task RSS and traced device allocations distinct. A missing observation prevents GPU publication. Stage 3 Slurm probes continue to simulate device slots.

Two controlled series of serial launches showed that successful NVML process enumeration on the WSL host can omit the worker even for a context held open over ten seconds. The board and process queries are still required on every sample, and conflicting compute PIDs block publication. Each task must also show the exact Linux worker holding the kernel GPU character device during the measured CUDA allocation interval. This check applies whether the PID is present or absent in the NVML table. Report omissions explicitly and preserve the process table as returned. Exclusivity applies to coordinated WedgeTomo jobs for this account. External processes invisible to the host driver cannot be ruled out.

The first physical execution review found that an unqualified board could pass admission and that offline transfers could preserve a native fallback warning next to a valid kernel trace. Match model, driver, capacity and device indices before reservation and again during offline validation. Record the capture interval, elapsed monotonic time and timeout. Check live worker samples against the supervised process lifetime and reconcile board and process memory. Apply native log and CUDA checks to each physical result even when a results collection supplies it. This keeps scientific compatibility separate from availability and prevents a CPU fallback from being presented as a verified GPU result.

The second review found that the first and last memory events can enclose long periods with zero allocated bytes. Reconstruct the running balance from the raw trace on both execution and transfer. Count a live driver observation only at a positive balance. Every kernel must lie wholly within an interval of positive balance. A final release ends the interval at its timestamp. The trace records byte sizes without addresses, so require each release to match an outstanding allocation of that size. The fixed IMOD profile must also have consistent edge and interior launch counts per slice. These checks supplement direct numerical readback and the complete native log.

### Portable exclusion history and reconstructed volumes

The seventh intake review showed that matching the final reasons could attribute a removal to a view already absent on input. Keep the existing series representation and add one small immutable metadata artifact per accepted exclusion on an intake series. Its digest links the exact prior ledger, parent revision, intake and previous exclusion. The standalone reader can verify the latest request against this digest. A receiver with the files can walk the changes back to the source, including through collection and relocation. Include these metadata files in storage accounting.

A change of file role could also skip validation of individual images or of a collected map. Keep the logical roles fixed independently of paths. Require the original job record for recognized operations, verify the complete derived product inventory and distinguish historical volumes from generated ones. For generated volumes, enforce the density grid and compare the native map with the canonical result whenever both are available. Losing access to a different external file cannot invalidate an observed contradiction.

### IMOD memory, kernel sequence and interrupted observers

The third physical review found contradictions that survived a count of backprojection calls and a positive memory balance. The fixed command and supplied geometry let us predict the host buffers, rounded device report, filter dimensions and 16-pixel edge regions from IMOD 5.1.12. Check them against the worker transcript and a timestamp-ordered trace in both publication and transfer. The launch check covers cuFFT plans with multiple kernels per transform and accepts unsorted profiler buffers. It checks both the pitched slice and the two filter buffers through computation. A logical memory report can round to zero for small images even while the actual allocation is positive.

A requested stop can race with natural exit during a loss of telemetry. Start the same 15-second clearance period from verified exit in either case. If Linux revokes process information late in shutdown, confirm exit before treating the observation as absent. Permission failures for a live process still interrupt the run.

Independent noise probes showed the signed numerical check can reject a completed GPU reconstruction. IMOD's CPU interpolation excludes the last detector sample where a second neighbour is unavailable. The GPU texture lookup includes that endpoint and rounds fractional positions. Preserve the original error bounds and both native outputs for investigation. The P1 control still passes every numerical and physical check.

### G5 · Calibrate before Warp and keep one worker per pass

The measured TIFF and the saved gain have transposed dimensions. The storage order also differs from the display convention used for native TIFF loading. Keep the detector transformation explicit. Apply it once in stored coordinates, then give WarpTools a calibrated float32 MRC stack without another gain. Preserve the original samples, calibrated plane hashes, view and exposure identities, detector frame and chronology. Estimate motion for all exposures, including excluded tilts. Select only the requested unweighted planes for CTF fitting and stack assembly.

On this Warp build the default manager can exit without a complete activity record for its worker. Use the supported external provisioner with a private queue and one owned WarpWorker2 per pass. Verify completion and device activity against that child. The same reservation covers an optional second pass. Preserve the unweighted image, both independent parity sums, native settings, sampled shifts and grid, logs and trace. The within-movie dose calculation restarts with each movie. Accounting for the earlier tilts, including excluded exposures, is a separate responsibility of the reconstruction profile.

Readback compares the full and parity images with independently interpolated calibrated frames. At small doses the interpolation residual can exceed the expected attenuation. Check both absolute predictions and isolate the signed change by subtracting the matched unweighted export. A projected change of one corresponds to a single application. Keep weak-signal cases explicit and retain settings, frame order and absolute checks.

The 30–5 Å fit could start at the wrong mean defocus for strongly anisotropic synthetic input. The 30–10 Å band recovered both directions on independently generated controls and supports a bounded per-view estimate with optional phase fitting. Store the two positive underfocus values in Å and rotate the axial direction by 90° when swapping principal axes. Phase is in radians. A single-view power spectrum provides no evidence for the sign of the through-volume gradient or the specimen hand. Carry those unknowns forward.

### G6 · Compare fits in a common physical frame

A markerless fit determines relative detector shifts but leaves a common specimen translation free. Remove the least-squares projection of that translation from the shifts and record the origin of any map reconstructed in the native frame. This choice depends only on fitted geometry. Held-out landmarks stay independent of the origin choice. Keep the AreTomo3 weighted backprojection attached to the fit that produced it. Its command 1 always fits the data, so it cannot demonstrate reuse.

For uncorrected comparison, use one explicit mean subtraction, edge taper and bilinear alignment for IMOD and RELION. A hard border on bright images caused the IMOD GPU and CPU edge interpolation to disagree beyond the declared limits. Keep the untapered option and the original limits. For Warp, return to original sums and import the physical pose with the half-sample center conversion. Read back each named section and its prior exposure. Reconstruct only when the source has a known defocus gradient convention and compatible optical estimates. Never infer depth hand from a fitted power spectrum.

### G7 · Reuse a verified source within each selection check

Profiling two branches of 30 series showed 243 project metadata loads for a single selection. Per-series loads repeatedly parsed the same parent header and decoded shared array blocks. Each transaction still needs to confirm current inputs. Within a single validation or gather step, group choices by immutable revision and query only the named members. Verify the complete ordered header against the publication, require the exact requested membership and validate every selected member, block and asset. Restore choice order when publishing, even when consecutive choices come from different source revisions. Repeating the profile reduced project metadata loads to 19. No state is cached between checks. The on-disk format and numerical models are unchanged.

### G7 · Separate a reduced-bandwidth comparison from default alignment

The L1T1 detector window failed the IMOD GPU whole-volume check on the same pose and unweighted projections that passed on CPU. A standalone native repeat reproduced the difference. The native interpolation conventions differ at the detector endpoint and at fractional coordinates. Smoothing alone left a peak at the last column. Keep the full lattice and original limits. Preserve each failure and the successful siblings.

Use a separate, explicit [structural control](../stages/stage-4/mixed.md#what-the-structural-control-changes) for comparing the three consumers. It reduces signal near Nyquist and near both target edges. All consumers receive the same bytes. Apply the filter once after the rigid pull and before the 64-pixel output taper. Track its coefficients, order and boundary independently from the native volume filter. Pose validation still uses the original unweighted stack. A receiver with those source pixels can replay even an absent aligned derivative and must still report it missing. Retain the original options for users who need unfiltered interpolation. Neither a change of pose nor an interior-only error estimate can qualify a rejected map.

### G8 · Keep each synthetic backup with its own inventory

The Stage 4 archive ships a fresh P1 backup produced by 0.3.0 so a receiver can exercise a real schema upgrade without native tools. Repeating the same numerical experiment creates different project, job and attempt identities. The historical M5 inventory still describes its original files.

The [release builder](../../scripts/package_release.py) checks the new backup against the [Stage 4 inventory](../stages/stage-4/example.sha256) before creating the archive. Repacking uses the exact supplied example. A new experiment is evaluated separately against the physical bounds. This keeps byte-for-byte archive reproduction and numerical reproducibility independently testable.

## 29 December 2026 · Split Stage 5 into four releases

The [roadmap and decision record](../stages/ROADMAP.md) supersedes the December 22 proposal and earlier references to Stage 5 owning all remaining compatibility work. G8 passed on 0.4.0. The expanded requirements made one release too broad to implement and review reliably. Each stage now delivers a usable release. No implementation is authorized by this revision.

- **Stage 5** validates eight entry points using evidence of processing history. Preserve native details and organize portable records for researchers and software. The observed 6 MB per series is acceptable. Retire the 1 MB target.
- **Stage 6** exposes all documented nonexperimental options within tomogram construction. Inventory experimental and undocumented features separately. Study Warp’s calls to IMOD and AreTomo3 to implement independent coordination. Investigate IMOD CPU/GPU differences proportionately. Compare different algorithms using physical evidence.
- **Stage 7** documents supported and blocked workflows through a queryable compatibility tensor. Justin resolved the open loss policy. Preserve originals and the richest derivative possible, disclose consequences and obtain fresh affirmative authorization every time. Missing per-tilt CTF may be acceptable for viewing and critical for later correction. Only the researcher decides.
- **Stage 8** integrates the QC and comparison capabilities developed throughout the earlier releases. Formalize CLI and Python services for a future GUI. Use small real inputs on the gaming PC and generated metadata for scale.

Planning choices include separate decisions per lossy batch member, optional documented wrapper routes, researcher-controlled final selection and standalone graphical reports. HTML is one possible format. Reassess Stage 6 size after inventory without changing scope or review limits unilaterally.

### Resource limits belong in the installed package

Justin reported prior disk exhaustion and wants ordinary computers to remain usable. The [runtime requirements](../stages/ROADMAP.md#runtime-resource-and-cleanup-requirements) apply across releases. Limit resource use, preserve free space, automatically remove partial files including after interrupted runs and avoid repeated validation of unchanged data. Measure user-visible latency and I/O alongside scientific correctness.

### Share unchanged large files across workflows

Justin prioritizes scientific metadata and provenance, followed by disk efficiency and a smooth researcher experience. Use [shared artifact references](../stages/ROADMAP.md#large-files-and-researcher-experience) for unchanged pixels. Preserve distinct results, isolate writers and make extra storage visible before processing. Routine branching should require no manual deduplication.

## 29 December 2026 · Stage 5 ingestion baseline

Start H0 from the approved G8 archive. Freeze [profiles and boundaries](../stages/stage-5/contracts.md) before changing readers. Save the original closed SQLite bytes alongside a digest of the scientific JSON export. Both checks are needed because re-encoding a file can preserve its numbers while changing its identity, and retaining bytes alone cannot demonstrate that a new reader interprets them correctly. Use a small two-member synthetic snapshot in Git and keep measured snapshots local.

Separate the [option index](../stages/stage-5/inventory.md) from execution authority. Help, source, manuals and actual commands disagree on some names and on the handling of incomplete EER groups. Preserving each observation with its version and origin allows later stages to investigate those differences without enabling an unverified conversion. Never use a common grouping integer as evidence that two readers retained the same electrons.

### H0 · Reserve space once and publish the imported files together

A portable import must remain usable after disconnection. Keep one private copy per verified asset in the receiver. Share identical calibrations referenced by several series when their roles, kinds and correction branches agree. Keep separate locators for physically equal files used for different purposes within a series. A mixed test with equal weighted and unweighted pixels showed why content alone cannot determine the identity of an image.

For the local workstation a single active import per account and destination filesystem avoids two writers spending the same capacity. Report peak and retained bytes in preview. Keep headroom for metadata, logs, the project journal and other users. Copy in bounded chunks and check for pressure and cancellation. Same-filesystem directory rename avoids a second copy and makes the staged asset set visible together. Persist an ownership receipt with each attempt before writing pixels. The project transaction decides whether recovery finishes publishing a metadata snapshot or removes an abandoned import. Restrict cleanup to that attempt's known directory identity, names and private pending snapshot. Report a failed cleanup and let reconciliation retry.

A direct import already validates the source and has no project pins. Save the checked definition in a short transaction. Recheck on launch because a saved job can outlive its source. Reuse that binding plan during copying, then compare original and published digests before success. The preview performs a single binding pass. A deliberate transfer from mutable external files still costs a verified read. Ordinary project listing and status have no reason to revisit those files.

### H1 · Preserve the original member contract and add named models

A researcher may open a job with historical calibrations, a global fit, a revised local fit and a rejected marker. Selecting the global fit by accident can produce a plausible but wrong mapping. The [new member form](../stages/stage-5/models.md) keeps the original observations and identifies the additional numerical models, revisions, native roles, domains, directions and masks. The envelope is stable across numerical revisions. Unknown models remain inspectable and cannot silently authorize a simpler operation. The six mathematical families do not add a new execution route to the native matrix.

Keep the original SQLite container and its canonical version 1 JSON. Version 1 series have no model key, including no null placeholder. Only version 2 series add the catalog. A full JSON export preserves stored block encodings, original bytes and measurement precision. All 69 baseline files reconstructed from their exports reproduced the original file digests with the qualified SQLite build. Require the logical checks even if another SQLite build lays out pages differently.

A [project upgrade](../stages/stage-5/migration.md) advances the minimum writer version in the transaction that introduces named models. A separate explicit migration audits published records and snapshot availability before enabling the newer writer. Both routes keep the project ID, queue mode, immutable scientific rows and previous files. Publishing an unrecognized new member under an old writer version would make later reads or backups unsafe. An interruption before commit leaves the old version readable.

Keep field discovery, lookup, evaluation and audit separate. Looking up a dose or a missing calibration reads the indexed member and provenance without reading a movie or inflating any numerical arrays. A named evaluation checks and decodes just its referenced blocks once per selection, with no cache across jobs. Whole-file checksums, validation of unrelated blocks and asset audits are explicit. A complete JSON import reserves memory before materializing a full document. SQLite remains the selective interchange format.

### H1 · Bind marker rejection to the index dictionaries

The same numerical observations can belong to two different track dictionaries. The first review reproduced a rejection which changed from marker b1 in v1 to marker-12 in v0 when only the order of those dictionaries changed. Require one interpretation for each rejection mask's source block and frame. Check the kind, ordered track IDs and ordered view IDs at member validation and use the same resolver on evaluation. Several uses of an identical dictionary still share the observation block. Earlier jobs without a mask keep their original representation. No additional array read or pixel scan is needed.

### H2 · Keep detector inspection separate from acquisition qualification

A valid event stream can have an unmatched gain, contradictory dose evidence or no associated tilt. Keep raw counts, sampling evidence, optional calibration statistics and original exposure order separate. An integer such as 40 can mean a group count or a frame count. The pinned Warp writer also reverses setting signs in XML. Store the grouping rule and exact intervals. Refuse implicit tail loss.

For 4× Falcon sampling a dense count plane alone uses 512 MiB. Accumulate native counts directly. At higher resolution index sorted per-frame events by row bands and spill at most one group when the sparse addresses exceed 40 MiB. The first comparison to 87 RELION images and ten selected IMOD sections was exact. The largest WedgeTomo process in these comparisons used under 130 MiB. Full stacks are explicit exports only. Publish an anonymous file once inputs and output validate, so interruption has no named partial to reclaim.

### Stage 5 intake · Keep inspection offline and stage one private copy

A researcher may have an incomplete set of files before creating a project. The entry report validates evidence without giving a proposed stage label authority. A verified entry identifies scientifically plausible next steps. The named engine still checks its geometry, hardware, settings and asset requirements. A missing file and a demonstrated contradiction have separate outcomes.

The Stage 4 intake path staged every external file, then copied the staging tree a second time during publication. Intake now shares the metadata importer’s filesystem reservation and owned incoming directory. A same-filesystem directory rename retains a single managed copy. Failure and recovery use the recorded directory identity, revision and expected names. Published object digests and original inputs are still checked. Test controls interrupt immediately after the snapshot write and exercise rollback after the directory move.

### H3 · Separate the source ledger, the preserved native files and the verified result

The source ledger gives a view key to each exposure, including retakes. A native result can contain just the selected planes. The second intake schema therefore keeps the complete acquisition history while requiring the profile's exact stored subset and order. Inspect loose files in place, import through the existing immutable job service and keep the full original layout for export. Preserve native version, treatment state, aliases, grid evidence and hashes. External processing during intake would change the result under review.

Three representations have distinct meanings. An IMOD total XF pair uses the printed origin directly. The linked global patch and AreTomo3 tables also supply the information needed for the Stage 4 origin convention. A Warp tilt project supplies motion-corrected averages, an angle convention and a half-pixel center offset which must agree with the saved project XML. Applying either origin change to the other representation would move off-axis landmarks. For a resampled-only result retain any reported forward geometry, including its local field. Original samples cannot be recovered from such a mapping.

For a complete Warp motion input, the first numerical check compares the normalized average and its parity images to the measured trajectory over the actual calibrated frames. Reuse successful checks in a bounded process-local dictionary keyed by pitch, dimensions, frame and movie hashes, sample block and three image digests. Every inspection still checks the original file and frame bytes, settings, XML, trajectory and identities. On 192 simulated frames two unchanged reads fell from 2.01 and 2.03 s to 0.51 and 0.52 s. A different parity partner caused a fresh comparison and refusal. No pixels or durable cache are retained.

Reader acceptance needs a positive output control. On the installed AreTomo3 build a reload with the ALN in the output directory returned zero and wrote no reconstruction. Staging the same ALN beside the exact inputs produced the expected volume. This test establishes external readback only. The supported import remains offline. Historical settings and native paths are evidence, never a command to execute.

### H3 review · Count the whole project and separate browsing from access

The first Stage 5 intake preview counted the managed payload correctly. A later folder export then duplicated all 32 corrected images or the entire IMOD stack and its companions, exceeding a 64 MiB reserve in both bounded trials. A researcher needs the original files and their portable names. Keep their identities in the job inventory and restore a separate writable package on explicit export. Preserve the historical volume and generated count-map browsing copies used for analysis. Include their logical bytes in admission and preview, with a fresh filesystem reservation and free-space checks when copying.

The browsing step can fail after a successful database commit. Keep the managed result, issue a folder warning and make the optional view recoverable by job reconciliation. A small ownership record and expected filenames let a retry remove only an abandoned working copy for that attempt. Avoid overwriting a published view or an analyst’s changes.

### Stage 5 · Explicit movement of file partners

A metadata-only transfer keeps the source of a resource but gives it an unavailable locator. A later identical stack can have a different name. Reusing a directory layout or matching only its basename cannot resolve that case. The typed [link list](../stages/stage-5/transfer.md) binds the original source and each selected role and digest. Check every explicit file under one user-chosen root. Preserve named roles even for byte-identical branches. Revalidate the relocated members and original output groups together so the transfer cannot separate an image from its order, corrections or producer evidence.

Create a new local revision for each transfer. Keep the earlier snapshot and every upstream identity. Stored member receipts refer to the selected source before relocation. A saved recipe also pins the selected link document, file states and digests. This adds no model or pixel pass to an import without movement. In the H4 synthetic trials the two series shared one managed calibration. The relinked mixed series supported reconstruction of the same 33,554,432 RELION samples with no new resampling. A changed native package requires a separate intake.

A changed native transform previously passed as an unrelated first import when its ledger was updated in place. Support an explicit previous intake pin, including a local receipt for a transferred intake. Keep that pin in requested and effective scientific settings and the exact prior publication digest in provenance. Verify the prior identity and series with the existing revision graph. Detect re-use of a local native ledger or its sidecar paths through saved intake receipts. Do not walk the filesystem or infer relationships between unrelated series by name. Check contradictory optics, angles and other evidence before requesting a lineage decision. The updated job leaves all earlier revisions, working results and their consumers intact.

The first H4 review reproduced a second case. An operator can move the ledger up one directory and add a shared prefix to its relative paths. The ledger and assets root then both change while every sidecar remains at the same absolute path. Filtering the query by either directory hid the earlier revision. [The regression](../../tests/test_stage5_transfer.py) now exercises both locations. Compare the saved file sets of prior native intakes for the same series and profile, newest first. This reads local receipt metadata only and stops at the first matching package.

### Stage 5 · Space and recovery for project copies

Losing space in the middle of the earlier backup or restore left three incomplete files at the requested destination. A second try then failed because the directory already existed. Stage the complete new project privately and publish the directory once, after checking the database, retained assets, closed snapshots and recovered job folders. Reuse transfer ownership records, bounded writes and local filesystem coordination. Keep a separately verified seal for the backup. A subsequent copy can remove a proven abandoned stage while preserving any unrecognized files and all completed destinations.

A backup carries one managed copy of each retained artifact. A restored live project also needs writable job folders. Account for those independently in the preview using the same visibility rules the folder builder uses. Read sizes from the project records and check the destination filesystem. During copying, check the reserve at bounded intervals and verify each new copy. This avoids reading all the images just to predict the storage cost. The [recovery checks](../../evidence/stage-5/H4/work.md) include both the failing and repaired cases.

### Stage 5 · Bind the first native read to the selected input

A file can disappear or change after staging and before a native reader starts. The prior first-launch inventory accepted whatever remained, including an accidentally replaced RELION projection. Check for every expected filename and compare direct copies and control documents with their source digests. For generated MRC stacks keep the header and ordered section digests produced by the writer. Check those in the same bounded pass that makes the whole-file receipt. The existing post-worker and publication checks then cover exactly those bytes.

This also avoids rereading previously sealed files twice at each launch. The [11-view staging measurement](../../evidence/stage-5/H4/preflightCost1.log) reduced the median for generating and checking the same files from 62.5 to 39.3 ms. That small control measures preparation only. The [real CPU replay](../../evidence/stage-5/H4/staged1.log) separately confirms projection identity and the final volume.

### Stage 5 · Retire private scientific work at publication

In the mixed 0.4.0 replay the three RELION runs left working volumes and single-plane inputs after success. Fit and Warp jobs retained more staging data. A failed stack job also left its partial result in the attempt directory. Preserve historical projects and apply the fix when making new scientific attempts.

Reserve the attempt and its publication directory by identity. Derive names from the actual job plan and native inventories. Once workers have exited, move the validated results into the managed directory on the same filesystem. Check the published bytes against the verified job and use the existing SQLite decision and snapshot journal. A writable browsing copy remains an independent analysis product. The attempt ID, process records, device proof and log remain available after temporary files are removed.

A failure before commit can leave the private directory on either side of its rename. Check its identity and the absence of a committed revision before removing its planned payload and provisional snapshot. Keep unrecognized files. A later recovery must prove worker exit before touching working files. A failed view export leaves the managed publication intact. Surface it in the returned batch and allow reconciliation to build a missing view without overwriting edits. See the [interruption and native controls](../../evidence/stage-5/H4/work.md).

### Stage 5 · Charge scientific jobs for shared resources before reuse

A valid, relinked stack may be scientifically ready while the proposed result would consume the project's remaining space. The previous science preview gave no estimate for the additional files. A simulated drop in disk space or host memory just before publication still allowed completion. The [processing checks](../../evidence/stage-5/H4/work.md) separate these operational limits from the pinned scientific verdict.

Use the verified geometry, selected roles and native layouts to price a serial batch on its project filesystem. Recheck the selected subset before creating jobs. Match existing transfer exclusion with short admission decisions for concurrent CPU and GPU workers. Each attempt holds a local descriptor through native supervision. The next admission can recover a stale claim once the final holder exits. Count estimates conservatively even after writing has begun and include the largest requested reserve once. Keep the existing device lease independent.

The worker checks available memory and storage during work, audits actual scratch growth and repeats the checks before publication. The supervisor constrains the isolated worker's file size and checks the floor until its children stop. Drain stdout and stderr through a bounded pipe into the attempt log. This avoids an unbounded second file if a tool produces excess text. These controls apply to supported local jobs. They cannot reserve capacity against other applications.

### Stage 5 · Reuse successful read-only previews in one client

A second science preview of the same 31-view RELION input opened 36 verified objects and hashed 65,069,959 bytes again. A publication listing separately materialized unrelated model arrays. Repeated inspection is common when deciding which transferred result to use.

The application still resolves the current runtime, selection and immutable dependency graph. For a small successful member, keep a detached serialized assessment and storage estimate in process memory. Match the request, resolved profile and runtime, adapter revision, exact database version, dependency binding, any decoder identity and each readable managed file's local identity and change times. Recheck free workspace, reserves and current claims. Any changed or unavailable dependency requires fresh validation. Bound the store to 32 assessments, each up to 128 KiB and 128 files. No images or model arrays remain in the store.

The overview now checks the publication index and the individual snapshot states. A client can reuse up to 512 file digests while the same readable local files remain unchanged. Explicit recovery and backup still check the complete model records. The [repeated preview measurement](../../evidence/stage-5/H4/measure2.log) records a warm median of 12.3 ms and zero managed file opens, compared with [80.6 ms](../../evidence/stage-5/H4/measure1.log) before this change. Each new CLI process starts cold. Job submission, worker input checks and result publication use their own validation paths.

### Stage 5 · Preserve acquisition history when reusing a fit

The [mixed-study exercise](../stages/stage-5/mixed-entry.md) needs the acquisition record as well as the native alignment. An XF alone cannot tell a reader which exposure was omitted, how much dose preceded the next view or whether the input pixels had already been corrected. Rerunning a fit would create a different observation and would require the original tools. The example reads the pinned acquisition ledger and the original fit archive. It checks the stack, selected planes, tool version, prior operations and fit metrics, then gives the recovered files to the same intake service a researcher would use. The published result carries the prior corrections. Motion samples and optical estimates absent from the evidence stay unknown.

Keep this preparation specific to the 0.4.0 synthetic IMOD patch job. The [nine-view example](../../STAGE_5_UBUNTU_QUICKSTART.md#transfer-a-native-result-to-a-second-project) works with the release alone. Shipping the mixed project would require private detector images and several gigabytes of managed files. The [local migration trial](../../evidence/stage-5/H5/README.md#installation-and-upgrade) uses the complete 40-job project. It compares the alignment with separately calculated coordinates before and after relocation.

### Stage 5 · Keep the declared gain frame explicit

The [frozen detector test](../stages/stage-5/contracts.md#fixture-register) exercised the reported 270° rotation as an array operation. The [detector comparison](../../evidence/stage-5/H5/gain-frame.md) showed that the L1T1 flat field and the **stored TIFF rows** require an additional X reversal. In this frame, transpose and reverse both axes of the original gain. The [reader guide](../stages/stage-5/detectors.md#l1t1-gain-in-stored-tiff-coordinates) gives the index formula. Leave that choice explicit for each acquisition. The prepared windows already have the oriented reference.

### Stage 5 · Retire only the native logs of a stopped job

The [geometry and mixed replays](../../evidence/stage-5/H5/cleanup.md) showed three spellings of the same two AreTomo3 auxiliary CSVs, including a raw byte that cannot enter the UTF-8 attempt record. Detect the marker during the existing cleanup visit, only for the verified AreTomo3 work plan. Require a matching marker on each file and its immediate log directory. Retire only the two named CSVs, even if an interrupted worker left just one. Retain other files. Escape undecodable bytes in the diagnostic if deletion fails so that recovery can report the path, size and cause. Warp import can also create an empty log directory without a log file. Include that directory in the same bottom-up removal of empty folders. Run logs, published scientific products and GPU evidence remain available.

## 29 December 2026 · Stage 6 backend integration

### 6A · Keep native discovery separate from execution eligibility

A native manual can list a switch missing from the installed binary. A command can also start a second engine or change parameters implicitly. Key discovery by package, build, command and option. Keep source references, conflicting defaults, test depth, deferred settings and recorded limitations alongside the typed fields. Show the restricted execution profiles separately. An option in the catalog by itself grants no execution support. Generate executable recipes only from the project preview and the same plan functions used for processing. Recheck the pinned request and its settings through the existing job service at replay. Avoid a second dispatch path or a user-supplied command string.

### 6A · Retain the AreTomo3 stack control as a separate comparison

Justin approved retaining the existing 2.2.2 stack-only comparison on 29 December, subject to direct verification. The [initial probe](../stages/stage-4/baseline.md) ran CTF estimation at 300 kV even with correction off. The [controlled fit](../stages/stage-4/geometry.md) supplied zero as an engine switch while preserving the true acquisition voltage. The scoped exception covers that profile's `-kV 0`, `-DarkTol 0`, isolated `-LogDir` and zero third `-McPatch` field. Verify the actual included views, absence of optical fitting, logs and coupled output again at 6C. Treat the bypass as build-specific, never as measured voltage. Keep optical estimation and correction distinct. No approval extends to a wrapper or another mode or version.

### 6B · Retain native results alongside their original inputs

IMOD's local fiducial model carries spatially varying corrections, ordered omissions and refined coordinates. Replacing it with a global transform missed the held-out tolerance. Keep one compact, validated result beside an archive of native controls, logs and products in the existing immutable job snapshot. Keep the original projection and dose record intact. A user can inspect that result offline and apply the saved solution to its original grid after transfer. Require the original selection, angles, sampling and source identity. No automated cross-engine reuse follows. Stage 5 exports still distinguish metadata-only attachments from complete ones.

A fitting program can return success after changing a requested scan. A narrow mtffilter table could leave the X Nyquist column untouched. Check each condition near its native reader or planner. Use the analytic and direct replay tests for expensive diagnostics. The [installed measurement](../../evidence/stage-6/6B/combined1/cost.log) shows one compact model load on the first apply preview and none on warm previews. Account for private writable staging and an independent browsing copy, while sharing unchanged managed inputs. Keep option rendering offline for controls that need file-dependent validation or lack a project profile.

### 6B · Preserve the bandwidth boundary on the measured GPU case

The [three full-lattice repeats](../../evidence/stage-6/6B/tilt1/bandwidth.json) reproduced the two failing peaks and the passing filtered preparation on the same hardware. The endpoint and interpolation diagnostics do not isolate a single cause. Preserve the existing CPU alternative and the explicit low-pass revision. Keep the failures visible and avoid changing pixels automatically for a performance target.

### 6C research · AreTomo3 2.2.2 documents the optical bypass

The [official 2.2.2 release notes](https://github.com/czimaginginstitute/AreTomo3/releases/tag/v2.2.2) clarify a gap in the 2.2.0 manual and executable help used in 6A. Zero voltage is an explicit request to skip CTF estimation and correction. The [release source](https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/AreTomo/FindCtf/CFindCtfMain.cpp#L32-L49) checks for zero kV or zero Cs before estimating. The command parser initializes voltage to zero despite the built-in help listing 300. Specify the true voltage explicitly for fitting. Keep the approved bypass confined to the historical comparison, where it remains a processing flag. Record true calibration separately and compare actual CTF activity on both routes. [Retrieved reference](../../evidence/stage-6/6C/at-prep/ref1.log) identifies the version and source hashes.

### 6C · Keep the fitted model, reconstruction and view ledger together

A new AreTomo3 fit estimates optics at the recorded voltage and reconstructs immediately. Retain native projection history, patch targets and validity, CTF rows, selection, maps and GPU evidence alongside the original series. Keep the historical comparison available with its recorded bypass. For a different reconstruction of a native fit, use Cmd 2 with the same signed list, three unweighted stacks, ALN and CTF table. Refuse ambiguous partners or evidence of a fresh fit. A user can still choose the original revision to fit again.

Two observations make this distinction material. In the [local experiment](../../evidence/stage-6/6C/volume8.log) all four landmark positions survived reuse, while corresponding voxel values changed beyond the native-repeat limits. Also, [changing four views outside a requested SART interval](../../evidence/stage-6/6C/at-volume/sart1-sart-change1.json) changed the reconstruction. The initial backprojection sees those views. Show both the initial set and the update set. Never describe the update range as removing exposures.

### 6C · Keep estimation independent from correction

The [2.2.2 parser](https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/CAtInput.cpp#L77-L78) initializes the correction pair to 1,15. The second value controls a low-pass filter even when a user supplies only the documented first value. The native session and [filter comparison](../../evidence/stage-6/6C/at-optics/correct-movie1-phase.json) expose the effect. The [calibrated movie](../../evidence/stage-6/6C/at-volume/correct-movie1.json) passed the original landmark bounds with correction. The [weak optical fit](../../evidence/stage-6/6C/at-volume/correct-local1.json) missed them. Preserve measured defocus, astigmatism, phase, quality and the distinct estimates of handedness. Justin approved the implicit filter for this version on 29 December 2026, with disclosure in previews and results. Keep `correct_ctf` off by default and request only the documented argument. When enabled, show how the filter attenuates fine detail and check the observed value against the pinned setting. Refuse publication for missing correction activity or a different filter setting. The second parameter remains unavailable for editing. This approval applies only to AreTomo3 2.2.2.

### 6C · Scale device evidence with the actual fit

The [full patch fit](../../evidence/stage-6/6C/local2.log) used 3,578,178 CUDA launches and over eleven minutes on this host. Store events compactly while preserving the original device stream, process association and per-kernel checks. Limit larger evidence to these supported operations and keep the earlier operation limits. Use a 1,800-second default for the two new fitting profiles. Preserve explicit operator caps and the previous 120-second default for reconstruction and existing jobs. The original short test and [active cancellation](../../evidence/stage-6/6C/cancel1.log) remain evidence for cleanup and retry.

### 6D · Separate Warp alignment from direct physical CTF processing

Justin approved the WarpTools 2.0.0dev41 to AreTomo3 2.2.2 alignment wrapper on 30 December 2026 with the restrictions below. Keep the [Warp worker's invocation](https://github.com/warpem/warp/blob/9984e1ec1b825d5c9f87c6a104239ad63f0cae4e/WarpWorker2/Commands/TomoExternal.cs#L75-L122) visible. It forces `-CorrCTF 0 0` and `-DarkTol 0`, omits kV and pitch and requests no output volume. The second correction operand and the zero threshold are outside the documented parameter surface. On 4 Å inputs the session reports 1 Å and 0 kV. This route bypasses CTF estimation and correction. Its native acquisition-order table was incomplete. Preserve WedgeTomo's true calibration and acquisition history, verify every section and use the measured alignment pitch for offsets. A different software build requires a new check. Do not reuse the placeholder sampling, infer dose or equate the wrapper with a fresh direct fit at recorded kV.

[Matched calls](../../evidence/stage-6/6D/atpair3c.json) gave identical sample values in their stacks and agreed on native transforms. Keep the fitted model and original sidecars separately from the values Warp imports. A rounded XF changes the axis, and a rigid table cannot represent a local correction field. No loss is authorized. The [older AreTomo2 comparison](../../evidence/stage-6/6D/atpair2a.json) gave an all-zero exported tilt list despite a −2° change in its ALN. Warp kept the input angles. Preserve this as a diagnostic. Approval covers the stated AreTomo3 route only.

On reading the [native measurements](../../evidence/stage-6/6D/trials/wat3/text/proc/tiltstack/S4/TiltSeries_Metrics.csv) we distinguished the session default from the loaded image. [CTsPackage.cpp](https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/DataUtil/CTsPackage.cpp#L106-L122) reads the MRC sampling. Metrics and the exported IMOD stack retained 4 Å. Record both values in every delegated result and preserve the CTF bypass disclosure. [The 2 × 2 case](../../evidence/stage-6/6D/atlocal2.json) retained 124 native local observations. Applying their field changed an off-axis probe by 1.72 pixels. The separately imported Warp metadata carries only the rigid solution.

### 6D · Require evidence of completed work

A Warp supervisor may finish successfully when [the requested volume already exists](../../evidence/stage-6/6D/trials/texisting/record.json). A failed IMOD batch may also return zero. Use new, isolated attempt directories and reconcile the actual admitted tasks, worker exits, native logs and measured products. A claimed CUDA operation must show the corresponding kernels and live device allocation. Keep independent evidence for each CUDA child. The CPU manager remains device-masked. The IMOD route records stack preparation on WarpWorker2 and CPU alignment separately.

[The native mask comparison](../../evidence/stage-6/6D/tomo-runs/mask1.json) showed the documented mask switch did not prevent dirt replacement when a mask was present. Reconstruction stages only the original verified inputs in a private directory without masks. The optical and spatial model, physical calibration and original exposure order stay with the input revision. Optional native deconvolution keeps a second full map but replaces split maps. Identify those products separately. The full-coverage trim at 4 Å caused memory pressure. Keep that project control to the [measured smaller case](../../evidence/stage-6/6D/tomo-runs/tcrop8b-support.json) at 8 Å and no more than 31 views.

### 6D · Keep Warp results separate from detector corrections

An attached [transfer of the wrapper result](../../evidence/stage-6/6D/transfer1.log) exposed an assumption in the original reader. Every `warp-` resource used to describe the motion, dose or optical preparation of the selected images. The new native reports have separate, complete sets of roles. Count those sets in native result checks and exclude only their known roles from the detector history check. Continue to verify the original movie, gain and corrections. An unexpected file or incomplete companion set remains an error.

The AreTomo3 child log calls its exported stack aligned. The pinned source (`CAreTomoMain.cpp` lines 633–675 and `CImodUtil.cpp` lines 173–196) and [plane comparisons](../../evidence/stage-6/6D/series-pairs1.json) resolve that ambiguity. OutImod 2 keeps the preprocessed stack with separate XF and ALN transforms. The worker runs spike removal and linear mass normalization. Mode 3 would save the aligned stack. Name the mode 2 digest `unaligned_stack_sha256` and keep all three artifacts. A completed wrapper fit does not authorize a second resampling or discard of a local field.

### 6D · Keep generated Etomo controls and runtime files inside their owner

In [the attached Etomo transfer](../../evidence/stage-6/6D/transfer2.log), WarpWorker2 left a temporary file and a generated directive next to the persistent attempt log. Its headless Java child already used private scratch. Give that worker the same temporary directory. Keep the submitted directive, native call record, inputs and results in the archive. Never delete files from an attempt by matching a generic temporary filename.

A [sparse-marker failure](../../evidence/stage-6/6D/wefails1.log) also left a [socket and two debugger pipes](../../evidence/stage-6/6D/efail-diagnostic.json) after the worker stopped. Disable the [documented .NET IPC and debugger endpoints](https://learn.microsoft.com/en-us/dotnet/core/tools/dotnet-environment-variables#dotnet_enablediagnostics_ipc) only for the supervised Warp process tree. The scientific logs, process supervisor, lease and native GPU traces stay active. No change to the host runtime or anyone else's process.

The [installed preview](../../evidence/stage-6/6D/cancel1.log) rejected a disclosure when its text alone exceeded the 512-character summary field. Keep the public schema. Use the same concise disclosure in status, preview and retained results. Check the complete summary with realistic batch counts for all nine new profiles.

### 6E · Preserve measured RELION geometry and acquisition identity

The 5.1.1 build e7823d2 identifies the optical group, dose, nominal acquisition geometry and measured projection with separate labels. A tilt angle alone cannot recover the image or its exposure ranking. Keep both STAR files and bind rows to the selected source views. Preserve measured X, Y and Z angles, shifts in Å, the two hands and exposure history. The [one-series example](../../scripts/stage6/relion_example.py) uses 21 projections acquired around zero, tilt-sorted with a +13° axis. The [analytical reconstruction](../../evidence/stage-6/6E/projection_oracle.py) keeps the integer image centre and the input origin explicit. A wrong shift sign, hand or scale can give a plausible map.

A researcher can supply the right two half-image names in the wrong view. Verify calibration and their sum against the immutable full image at intake using bounded strips. Retain the inputs, stage only the branch the native worker reads and reuse verified checks on unchanged revisions. The comparison catches inadvertent mismatches. A sum alone cannot determine acquisition parity. Require complete pairs for split volumes or Fourier Wiener estimates. [Reconstructed pairs](../../evidence/stage-6/6E/recon-runs/app-direct2/replay1.json), [transfer checks](../../evidence/stage-6/6E/transfer-runs/check1.json) and [validation costs](../../evidence/stage-6/6E/resilience-runs/metrics.json) cover reload and sharing.

The projection option sums an inclusive interval. An even thickness actually includes one more plane. The [Fourier test](../../evidence/stage-6/6E/recon-probes/slab1/metrics.json) demonstrated that rounding to the stored float32 volume before summation changes some values. The worker sums at working precision. Bound the comparison using the range of pre-rounded values that could produce each stored voxel. Preserve both products and reject clipped intervals.

### 6E · Disclose two different CTF weighting conventions

Real-space reconstruction is the default, with CTF processing off. At `reconstruct_tomogram.cpp` lines 744–813 and `ctf.h` lines 184–251, RELION fixes the CTF factor at one below the first peak, then applies either the input CTF scale or the cosine of the adjusted Y tilt. This branch has no corresponding user switch. The [paired prediction](../../evidence/stage-6/6E/recon-runs/first1/probe.json) differed by 8.994 × 10⁻⁸ of peak with that convention and 26.6% with an ordinary sine throughout. Justin approved the pinned optional mode on 30 December 2026 with explicit disclosure and a phase check. Require phase in degrees for each participating view, including a stated zero. Missing phase has no implied value. `skip_wiener` still applies CTF. `ctf` requests division even with `no_weight`. [Scale and preweight controls](../../evidence/stage-6/6E/recon-runs/scales1/results.json) separate these effects.

In Fourier inversion the same source lines 19–79 and 322–391 return an objective with half the stated smoothness penalty, but the gradient corresponds to a different relative penalty. The fitted per-shell signal-to-noise ratios affect the final map. The [independent component checks](../../evidence/stage-6/6E/recon-probes/fft1/observed.json) and [volume estimates](../../evidence/stage-6/6E/recon-runs/tom1/fourier/scientific.json) isolate this difference. At `--lambda 7`, the difference from the mathematical solution reached 2.95% of peak. Using the native weights and support boundary reproduced the worker to within 4 × 10⁻⁸ of peak. This observation is specific to the control. It supplies no bound for other data.

Justin approved offering that solver as an option on the same date. Show the numerical caveat in preview, status and result. Use paired halves and unit scale, distinguish full-image Fourier premultiplication and leave real space as the default. Keep RELION's own solution and record its controls. The Python and request field `regularisation` maps to `--lambda`. The project also accepts the native spelling. The [zero-penalty pair](../../evidence/stage-6/6E/recon-runs/app-direct4/replay1.json) verifies the documented lower boundary. No smoothing near CTF zeros can give unstable signal estimates.

### 6E · Select the CTFFIND worker and verify its actual prompts

The manager in `src/ctffind_runner.cpp` lines 738–796 generates a shell script that can exit successfully even when the worker fails. The 4.1.14 executable has no sample tilt prompt and consumes the first trailing “no” as its expert answer. Keep the [unchanged 4.1.14 exchange](../../evidence/stage-6/6E/ctffind4-runs/paired1/summary.json). The [unmodified 5.0.2 run](../../evidence/stage-6/6E/film-runs/initial2/g5/stdout.log) ran out of answers.

On 30 December Justin approved a separate 5.0.2 profile and an explicit prompt adapter. Without a phase search, disable tilt and thickness, then append one “no” for expert options. When searching phase, 5.0.2 omits the tilt prompt. Its 22 answers already disable thickness and expert options. [Direct and delegated results](../../evidence/stage-6/6E/film5-runs/reload1/summary.json) support these two exchanges only. The fit is on unweighted sums. Verify version, worker status, literal questions, echoed values, calibration, diagnostic images and corresponding STAR fields. Preserve both input streams, original fit columns, radial averages and reported fit limits. Keep estimates distinct from applied corrections. [Installed controls](../../evidence/stage-6/6E/approved1.json) include the wrong-worker refusal. A [tilt diagnostic](../../evidence/stage-6/6E/film5-runs/variants1/tilt/diagnostic.json) returned nonzero tilt on a nominally flat control. RELION did not preserve those columns. Neither project profile runs a tilt search.

### 6E · Identify the manager and actual alignment worker separately

A RELION manager and a standalone engine have different responsibilities. Preserve generated directives, arguments, measured transforms and logs. Use the original IMOD model when the manager's STAR differs across the field. The C++ and Python managers also round physical patch sizes differently. At 4 Å, 24.6 nm and 2× binning, one used 31 pixels and the other 30. The [zero-overlap pair](../../evidence/stage-6/6E/align-runs/overlap1.json) gave different tracks and residuals. Report the computed patch size and weak fits. Do not transfer an unchecked fit.

Keep the supported RELION to AreTomo2 1.1.2 routes separate from Warp and from AreTomo3. Require complete exposure ranks, direct controls and worker-specific CUDA activity. The WBP completion message incorrectly says SART. [Source and device traces](../../evidence/stage-6/6E/README.md#pinned-alignment-worker-and-device) identify the actual algorithm. Apply the physical scale of the reconstructed volume. Preserve sidecars with their placeholder calibration. The [reuse control](../../evidence/stage-6/6E/align-runs/reuse1.json) and [optical diagnostic](../../evidence/stage-6/6E/align-runs/phase3.json) exposed lost X tilt, a radians-to-degrees error and a constant resolution field. Keep those combinations diagnostic. Preserve rejected GPU traces. Require the supervised worker to finish cleanup before returning the device.

### 6E · Keep licensed MotionCor2 qualification open

On 30 December Justin authorized deferring only the external MotionCor2 worker qualification. The [automatic](../../evidence/stage-6/6E/device-handoff/observe1/auto/comparison.json) and [explicit device](../../evidence/stage-6/6E/device-handoff/observe1/ordinal/comparison.json) checks verify 42 outbound command records and the gain orientation. They supply no MotionCor2 pixels, local fits or evidence of its GPU activity. The [native RELION CPU comparison](../../evidence/stage-6/6E/join2.json) has its own evidence. A later test of another external executable must name its actual engine and retain the distinction.

Justin asked whether a MotionCor3 clone could serve as a replacement. On the [pinned 1.2.4 source](https://github.com/czimaginginstitute/MotionCor3/tree/dd8b6831ae66ef016fb7ef3b9b6172f8b56c79aa) we compared a direct executable and the same worker under the RELION manager. All [shared image samples](../../evidence/stage-6/6E/mc3-runs/check1/summary.json) matched. The manager could not read its expected patch log. The worker produced weighted halves and an extra CTF result. Changing the starting dose by 20 e⁻/Å² left even its dose-selected sum unchanged. Both image correlations missed the planned target. Keep this experiment diagnostic. A matching file digest across wrappers alone cannot establish equivalent corrections between workers.

### 6E · Preserve the origin of an explicitly selected setting

The [first review](../../evidence/stage-6/6E/round-1/review.md) found that the native spelling `lambda` was retained in the request and sent correctly, yet the saved recipe simultaneously called its value a default. The recipe builder compared raw input names with canonical option names. The actual default is 10. Omitting an explicit value of 7 changed 202,399 of 204,800 voxel values in the 21-view example. This error could mislead a researcher carrying over only the settings they changed.

Read the set of explicitly supplied fields from the validated model, using the same canonical names as its output. Preserve the original request and native command. The [comparison](../../evidence/stage-6/6E/defaults2.log) found one input alias among the registered models. The change requires no additional validation, data reads or launches. Even an explicit 10 is an intentional choice. Earlier unpublished drafts with the inconsistent default entry require preparing a fresh recipe from the existing request. No 0.5.0 operation used this setting.

### 6F · Separate operation readiness, evidence and definitions

A catalog row can be an experimental value, a control passed to a manager or an input to several workers. An available program can still be unsuitable for a particular revision. A single support flag on an option would obscure these distinctions.

Keep the existing catalog and profile contracts. Add [two offline reports](../stages/stage-6/backends.md#read-the-evidence-for-a-setting) without a project schema change. `wedge.backend-coverage/1` uses the package, build, command and canonical name as its key. It retains the register ID, line, digest, verdict, measurement depth and usage limits. Join these to the current catalog when requested. Report both the manager and actual route. For example, all three MotionCor2 choices can be observed on the manager side while external pixels and device work remain unverified.

`wedge.qc-fields/1` describes results by profile, population, retrieval location, field path and selector. Preserve quantities in the units actually reported. Include a separate physical interpretation when a label is misleading. Keep contextual fields, nulls and placeholders distinct from observations. A field definition alone supplies no value or assurance of a good fit. Read observations from the original task, member, fit diagnostics or published native result. Both CLI and Python use the same typed models.

The [coverage generator](../../evidence/stage-6/6F/build_coverage.py) and [quality generator](../../evidence/stage-6/6F/build_quality.py) run against the local measurement records. Package only the resulting indexes, definitions and guides. This keeps raw qualification records and native dependencies outside the release and avoids project reads or native launches during lookup. Each new build needs regeneration. Retrieving a raw control requires access to the research workspace. The [release reader](../../evidence/stage-6/6F/reports.py) checks the join, including availability and restrictions, across the operator and Python interfaces.

## 30 December 2026 · Subtomogram averaging before interoperability

Justin requested subtomogram averaging as Stage 7 after 6F. The [revised roadmap](../stages/ROADMAP.md) supersedes the earlier numbering. Interoperability and its single-use consent procedure move to Stage 8. Comparative QC and production readiness follow in Stage 9. Completed release records retain their original numbering.

### Stage 7 scope revision

Justin requested full RELION subtomogram averaging coverage, working M support and extensive documentation of interoperability in both directions. This supersedes the draft limited to supplied coordinates and one backend. Justin will provide the RELION tutorial data. The tutorial anchors measured validation while the pinned RELION feature inventory defines completeness. Stage 7 owns these specific transfers under the existing refusal policy. Stage 8 generalizes them and introduces consent for reduced derivatives.

## 31 December 2026 · Particle metadata across pickers

WedgeTomo owns particle records, complementary selection merging and duplicate removal. Preserve each native observation so a retained particle can be traced to several pickers. Stage 7 integrates PyTom Match Pick, Warp template matching, native RELION picking and coordinate imports. Justin's proposed WedgeTomo AI picker is a future producer of these records. Its implementation and additional picking packages remain deferred.

### Stage 7 priority

Justin prioritized a direct RELION subtomogram averaging workflow and minimal picking. Keep particle metadata, basic merge and duplicate removal. Supplied particles must suffice for the RELION workflow. Qualify basic PyTom and Warp inputs separately. Defer expanded picking functionality.

### RELION continuation boundary

Justin selected individual job results as the Stage 7 import boundary. Users choose a result and WedgeTomo resolves its required dependencies. Starting the next job and restarting an interrupted job have distinct prerequisites. Automatic discovery and synchronization of entire RELION projects are deferred.

### Stage 7 compute priorities

Justin prioritizes native GPU acceleration wherever RELION supports it. CPU execution satisfies CPU-only jobs. A local build without acceleration leaves supported GPU paths unverified. Assess each job and mode independently.

### Multi-GPU execution

Justin approved multi-GPU support in Stage 7 for applicable RELION jobs. Require working device selection and native dispatch paths with local tests. Physical multi-device validation and scaling remain deferred until suitable hardware is available.

### Particle extraction storage

Justin requires automatic reuse of scientifically valid particle extractions. Jobs reference shared immutable observations and retain their own metadata. A new job or selection alone does not justify duplicating data. Regenerate only affected observations at the smallest safe granularity the native format permits.

### User-controlled intermediate retention

Justin requested a CryoSPARC-style action to reclaim workspace storage on demand. Users choose which unused retained intermediates to remove. Keep shared extraction dependencies, scientific history and benchmark evidence intact. Automatic cleanup continues for disposable scratch and incomplete writes.

### Iteration inspection for the future GUI

Justin wants resolution trends visible after each iteration. Stage 7 supplies incremental iteration history, FSC curves where valid, class information, convergence and access to retained earlier results. Keep compact measurements independently of bulky intermediates. Distinguish native resolution estimates from derived FSC crossings and final post-processing.

### M iteration inspection

Justin requested the same monitoring experience for M and RELION. Share the history interface and retain native definitions, species identity and links between branches. Display FSC and other diagnostics only at the granularity supported by the recorded evidence.

### Reference volumes and masks

Justin confirmed native RELION preparation and external import. WedgeTomo tracks each reusable asset’s geometry, symmetry and transformation history. A job binds a specific revision. Later changes create derivatives and preserve the inputs used for earlier scientific results.

### Project asset library

Justin confirmed that researchers should be able to browse and reuse scientific assets independently of their producing jobs. The project database supplies identity, scientific metadata, lineage and availability to every interface. Stage 7 delivers the services that the future GUI will consume.

### Complete tutorial workflows

Justin requires both the RELION 5 and WarpTools example workflows to run through WedgeTomo. Each starts from the selected raw data in its own project. Native backends perform the calculations and WedgeTomo manages all handoffs and records researcher choices. Individual job continuation remains a separate test.

### Choice of extractor

Justin requires both RELION and Warp particle extraction. A researcher can compare alternative extractions without overwriting results or changing the selection. Document the benefits and limitations of each route with measured costs, scientific evidence and downstream compatibility.

### Workflow-wide comparisons

Justin wants documented alternatives throughout processing. Particle extraction is one example. Trace results backward to actual job choices and test candidate explanations with matched branches before recommending a workflow for a particular specimen and objective.

### Conversion losses in workflow comparisons

Justin requested explicit documentation of information lost during conversions. Trace each limitation to the handoff that introduced it, distinguish retained project data from what the receiving engine can use, and explain the effect on subsequent comparisons. The existing Stage 7 refusal and Stage 8 consent boundaries remain in force.

### Stage 7 scope reduction

This decision supersedes the earlier Stage 7 requirements for a standalone asset browser, continuous iteration history, comparison experiments and detailed conversion loss reports. Prioritize reproducing the RELION 5 and WarpTools tutorials. Extend existing revision, artifact and metadata services with stable particle identities, inherited fields and typed scientific outputs, drawing on the [cryoSPARC design references](../stages/stage-7/STAGE_7_DEVELOPMENT_PLAN.md#extending-project-metadata). Protect in-use files and restart state. Retain final scientific results and benchmark evidence. Defer conversion loss analysis to Stage 8 and live monitoring and comparative analysis to Stage 9.

### Reconstruction metadata before STA adapters

Justin prioritizes recovery of reconstruction metadata from WedgeTomo itself. At 7A verify that the project can supply per-view angles, cumulative exposure, fitted defocus, microscope optics, phase, defocus hand and the actual reconstruction CTF treatment without the original producer project. Generate consumer-specific inputs from this record. Preserve any richer information that a consumer cannot represent. Unknown source values remain explicit.

### Stage 7 validation scope

Justin limited experimental validation to the RELION 5 and WarpTools tutorials. This supersedes the requirement to demonstrate every discovered tomography mode. Keep parameter coverage for implemented operations, share small fixtures across equivalent cases and defer uncommon features when warranted. Revisit deferred operations when future specimens such as whole phages motivate them.

### Functional support outside the tutorials

Justin approved small synthetic tests for additional native STA operations. Prioritize symmetry expansion and masked classification where supported for tomography. A successful native run with verified settings, outputs and scientific relationships establishes functional support within the tested scope. Experimental validation stays with the two tutorials.

## Stage 7 implementation decisions · 31 December 2026

### 7A · Resolve the selected density from its project revision

The Stage 6 native jobs keep their input view member and publish an archive plus a checked WedgeTomo report. The member alone cannot identify the fitted geometry or distinguish which density received CTF correction. Preserve the checked, operation-specific measurements in the member at publication. Bind the archive and report by role. Keep the original files. Resolve legacy results from the existing WedgeTomo report when available, with a specific diagnostic when that report is missing. A producer's software, project and metadata files are unnecessary for a newly published result. Processing still needs pixels.

Use a third version of the series record only when carrying a new result. Omit the new fields on older records so their original checksums and exports remain usable. The same project revision, pin, job, attempt and snapshot services now carry STA results. An explicit correction is a new pinned revision. It retains the original irradiation ledger, fit or optics in the parent and preserves the historical treatment of the images. A CTF estimate cannot establish that an image received CTF correction. Compute dose on the acquisition ledger before filtering by contributor or sorting by tilt.

### 7A · Particle identity, program modes and replay

The series choice represents one revision per series. A particle selection can contain many observations in one series. Keep those concepts distinct. Use source-scoped observation identities independent of row order and a separate particle identity. Record ancestry, retained coordinate and pose source, immutable subsets and changes to individual fields. Native particle names can recur in separate projects and on symmetry copies. Preserve native values and link every derived representation to its source and frame. Store Å-centred coordinates with a signed grid transform. Apply the subtomogram-frame origin shift once.

Keep earlier parameter receipts stable. Extend the backend option record with a mode-specific STA inventory. Serial and MPI programs, new runs and optimiser restarts can have different parsers. Record program availability, parameter coverage, job execution and hardware qualification separately. Record measured runs by content ID independently of disposable arrays so a comparison can identify which inputs, selections, builds and conditions changed.

The 5.1.1 symmetry expansion utility accepts tomography particles. The masked classifier has an actual stack reader. Assign those paths to 7C. The subtraction utility's single-image path lacks a per-visible-frame projection loop. The accelerated multi-body stack branch explicitly reports unsupported input. Defer the separate 3D weight-layout and body-residual qualification for future component or flexible-body work. See the [mode evidence](../stages/stage-7/backend-inventory.md#physical-compatibility-and-validation-allocation).

### 7B · Selections own membership and extraction owns pixels

One observation records its source, frame, reported coordinate, optional pose and optional score. A new selection stores ordered membership, explicit parent per retained particle, changed fields and exclusion reasons. An expanded particle has a distinct identity and shares its physical root. Half-set checks follow that root. An input observation can still be traced to its unchanged source after merging, pose editing, extraction and transfer.

Native managers can change metadata during a job and Warp can write to the processing folder. Give each attempt a private native layout with copies of writable inputs. Preserve original bytes in the project and bind immutable products by role. The authoritative project database indexes extraction signatures and file references in the same transaction as the published result. A second extraction writer resolves reuse after obtaining the project writer lock. Preserve native indexing and write small consumer tables that can name products from more than one revision. Compare effective pixel dependencies separately for each producer and representation. Class, selection order and labels alone cannot change pixels.

Warp's normalized export applies N−1 and the unbinned sampling on each axis. Retain that convention separately from fractions of the full extent. A physical origin shift is applied once when computing the centre. Warp's 2D export also writes a placeholder tilt stack for RELION. Bind it to the refinement tables, keep the actual exposure ledger and corrected projections, and require those measured inputs for re-extraction. Use a separate 3D path for Warp subtomograms and their CTF volumes.

### 7B · Inspection and memory on a shared workstation

On a 7.7 GiB host, reading a complete tilt series quickly for verification can cause memory pressure before a native worker starts. The optional `WEDGE_STA_READ_MIB_S` limit bounds large sequential verification reads. Drop completed pages from those reads when supported. One attempt can share a verified digest through publication while its file version agrees. A later attempt or an independent interactive inspection verifies again. Preserve the pressure stop and count a resource failure even when it preceded worker launch.

Retain a structurally complete, finite but flat detector sum for review. In TS_01 the even product of one −60° exposure was blank. The native CTF fit still returned numbers. Require explicit exclusion of the unusable tilt before alignment and keep its irradiation in the chronological dose calculation. Missing, truncated, non-finite and incorrectly sampled files fail validation before publication.

Keep large native stacks off the Python heap. Stream calibrated float32 motion views one plane at a time in nominal tilt order to the private IMOD batch directory. The pinned RELION manager joins the completed solution with `--only_do_unfinished`. Retain the original transforms and qualify the reported geometry at all four detector corners. This reduced the measured peak of TS_01 alignment preparation from an interrupted 4.49 GiB to 232 MiB. The full-field projection comparison still exceeded 0.001 detector pixel, so the original result could not serve as a projection model.

The CPU tomography reader retains a double stack when making the working float copy. Include both in reconstruction and extraction planning. On this workstation TS_01 at the original motion sampling would exceed the working allowance. Offer an explicit revision after tilt review to sample all selected views and both halves at twice the pitch before fitting. Centre on integer N/2, crop equally to a multiple of four, remove frequencies at and above each new Nyquist line, and decimate by two. Keep the source motion, dose, defocus and CTF evidence unchanged. This is a new reduced input with a separately fitted alignment and a lower spatial frequency limit. No validation thresholds change.

### 7B · Separate Warp virtual and detector frames

WarpTools exports centred particle stacks with a placeholder tilt series. Its virtual projections omit detector translations and use a rounded grid. Keep those files intact as native records. A researcher who chooses RELION extraction on a fitted Warp series needs the motion averages, the tilt fit and the physical particle centres. Provide a separate `warp-relion-views` revision for the rigid, pre-M model. Reduce the detector and specimen grids together by two with a centred Fourier filter to fit the qualified workstation. Exclude disabled views and retain their contribution to the irradiation history. Frame weighting during a movie and accumulated prior exposure over the tilt series are distinct. The CTF and dose treatment of the reconstructed volume applies only to that volume.

For detector planes, RELION 5 adds hand times rotated depth in Å at unit defocus slope. The pinned Warp tilt fit adds rotated depth for noflip, and subtracts it for flip. Compute the detector hand from those equations. Keep the native virtual stack convention separate and check the actual consumer at the handoff.

Native tables are serializations. Replacing high-precision project coordinates with printed values changed the extraction key on six of six measured picks by roundoff alone. Keep the inherited field unless an origin or rotation is actually absorbed. Derive the next centre, orientation and reuse key from the same physical transform. Keep missing poses unknown even when the native table requires numeric placeholders.

### 7B · Release of retained intermediates

An IMOD input stack can be regenerated from the motion records. Treat it separately from required files such as Warp’s placeholder, geometry, masks, checkpoints, images, weights and FSC. An unused intermediate stays with its owner. Carry it into a descendant only if explicitly bound. A new consumer, a change on disk or a live reservation invalidates the removal preview. In particular a queued consumer can select shared images at launch. Use the existing project coordinator and hold off removal while the queue or workers are active. Validate large files outside the project lock, recheck under the lock, commit retention before unlink and report any outstanding path and size for a repeat preview. Cleanup never scans arbitrary directories for files to remove.

### 7B · Local dispatch and limited-dose Warp exports

A saved GPU job must consume capacity even if it moves to another host. Count slots from its request in the local queue and resolve physical IDs again on the worker. The existing private local coordinator has a one-GPU contract. Run a larger supported assignment directly within the allocated devices. Check available memory before the worker creates an attempt directory.

For a limited-dose export, Warp selects by prior exposure then returns to native order before masking visibility. This is a change to the observations. Bind the chosen IDs and physical limit to the extraction, preserving existing full-series reuse. In the pinned 3D source the use flag is indexed by dose rank while the corresponding weight is indexed by tilt. Prevent a disabled view from changing another projection’s contribution by refusing that combination. See the [source references and checks](../../evidence/stage-7/7B/README.md#warp-limited-dose-export-check).

### 7B · Preserve detector treatment separately from tomogram history

A dose-corrected reconstruction may have been made from unweighted detector images. RELION extraction reads the latter and applies a per-tilt dose factor during premultiplication. A free-text history cannot identify the affected array reliably. Require a structured record for previously applied tilt weighting and CTF correction when consuming imported detector images. Record the evidence, including which branch the correction applies to. Leave unknown treatment readable and block dependent extraction until resolved. Preserve within-movie weighting separately.

A relink can preserve width and height while changing the physical field of view. Read the small in-plane detector header on intake and before sampling. Compare both pitches against the calibrated grid. A pseudo-subtomogram can lack visibility metadata even though its pixel key is valid. Evaluate missing visibility from geometry, selected planes, dose and tracked motion before filtering. A change in minimum acceptable views affects membership alone. Share only the surviving groups and keep the original revision intact.

### 7C · Model, checkpoint and fitted particle revisions

A reference has a selected revision and name on a physical XYZ grid. The reference basis is distinct from the specimen frame and the acquisition's defocus hand. Keep the C1 fit from a de novo run distinct from the derivative reoriented into its expected point group. For gradient mini-batches RELION can leave class zero on untouched observations. These retain their prior poses and explicit absence of assignment in the new model. The original labels remain available in the parent. Other fitting modes require valid class numbers.

Keep the optimiser, sampling, linked class or half models, maps, moments, masks, optics and particle observations for the chosen restart. Resolve only required inputs. For a 2D stack the reader uses the first detector header even with image loading disabled. A joined optimiser has no pair of independent models to resume. Its two unfiltered halves and final average are separate usable products. A model FSC records a native optimiser statistic, separate from an explicitly paired post-processing calculation. Terminal results share observation files. Use the stored observation centre with the fitted residual on subsequent model jobs. Recompute sample dependencies separately before changing an extraction.

The pinned Warp stack exporter and RELION reader have opposite signs for the defocus depth in the original rigid pre-M case. A native [reader control](../../evidence/stage-7/7C/reader1.log) found up to 2075 Å signed-defocus discrepancy before correcting that sign and removing the rounded-box origin shift. Keep both the literal and converted STAR. Do not reuse this conversion for arbitrary deformed geometries.

RELION allocates the balance of the device memory on each worker. Distinguish the admission threshold in MiB from the native amount to leave free in decimal MB, which applies to each worker's share. Derive a reserve for automatic dispatch and retain explicit settings, checks and actual worker measurements.

### Detector updates, pose changes and external model building

Reconstruct a new unfiltered half pair when fitting from detector views. Bind each fit to that reconstruction, its matching FSC and an alignment mask. New geometry and motion invalidate the old sampled observations for the next extraction. Keep the prior revision and its pixels. The next run can re-evaluate physical compatibility. A signed contrast scale from a native fit remains signed. Report affected views and preserve the native fit and convergence logs.

Warp volume and stack exports absorb the selected origin in the extraction centre. In a later selection a pose shift is relative to this fixed position. Express the residual in specimen axes and compose the local and alignment rotations once. An already rotated RELION 3D pseudo-volume requires its original local frame. These rules keep measured observations tied to their actual sampling when researchers edit pose priors.

A masked postprocess and its unmasked companion can be exported as a ModelAngelo handoff with a sequence if supplied. Preserve the selected half pair, FSC binding, launcher and dependency state. Keep an external inference distinct from publishing the inputs. See [the averaging guide](../stages/stage-7/averaging.md).

### 7D · M source, particle and reference revisions

MTools binds a source to the name and part of the first raw movie. On Linux a linked movie produced a path-length-dependent key. Copy this one file into private staging, verify its full project identity, and share the original calibrated tilt averages read-only. Keep mutable tilt XML, population, species, maps and correlations independent on each branch. Preserve native version links and GUIDs alongside the project revisions. The MCore task carries the active settings even when the population retains defaults.

Require a complete full-tilt Warp stack fit and the original Warp source. The pinned MTools reader uses unbinned XYZ, so fold the RELION local axes and origin into one physical position and global orientation. Validate the source optics, projection order, full particle visibility, half labels and registered binary mask before import. M has no equivalent of the per-particle RELION omissions and gives disabled tilts a nonzero weight. Do not restore an intentionally excluded observation silently.

Keep the latest M source binding through selection and symmetry copies. A static unchanged import can reuse its stack. New rigid centres and defocus fields flow through a new Warp source revision and fresh extraction. Retain stage adjustments, magnification, aberrations, image warp and weights natively when a static tilt table cannot carry them. Two time samples describe a trajectory at normalized dose. Store both samples and the dose coordinate of each tilt. Keeping the original branch available permits a smaller representable experiment without discarding the richer model.

### 7E · Tutorial replay and qualification

Keep the recorded choices and the ordered job recipes in the distribution. Resolve an asset or a native filename against the current project's pinned revision at the step that needs it. A fixed decision can be unsafe when a different run changes the available views, labels or particle population. Check the inputs against the documented decision before launching. Use the same recipe for Python and CLI preview. On restart, reuse only a successful job with matching parameters and parents. A failed attempt remains attached to the saved job for explicit recovery.

Keep installation evidence separate from the component experiments. Reopening an earlier publication checks compatibility and preserves its scientific value. It cannot demonstrate that the current distribution can recreate that product from raw inputs. Keep the last approved archive available while a release replay is incomplete.

### 7E · Repeated tool checks at preview

An M preview hashed 206,306,722 bytes of unchanged software again when a researcher inspected the same plan. The build check already caches verified digests, but the delegated CUDA worker, profiler and M libraries did separate full reads. The same duplication affected RELION on GPU. Use the bounded native cache for these dependencies during interactive preview. Match resolved path, device, inode, size, modification time and change time. Re-evaluate the device layout and all inputs. Keep the full worker and activity checks for submission and execution. No project pixel digest or GPU telemetry is retained by this change.

[Measurement](../../evidence/stage-7/7E/relocationCheck1.log) on the original revisions found identical settings, bindings and storage estimates. The only command difference between installations was the path of the same Python interpreter. Repeating a preview required no additional binary hashes on either accelerated fit. In the same client the M median fell from [724 ms](../../evidence/stage-7/7E/warppreview1.json) to [615 ms](../../evidence/stage-7/7E/warppreview3.json). A separate CLI process starts cold.

### 7E · Preserving release evidence on a resource stop

The release evidence must identify the archive that ran each job. The [installed replay](../../evidence/stage-7/7E/README.md) on 780d4eb reached TS_01 job 5 and TS_1 job 2. Both stopped after the permitted reduction in read demand. The later build on 44ddd29 can inspect those attempts and reuse the five successes. The user still needs a clean qualification of that build, or its reviewed successor, on suitable hardware. Keep the earlier maps with their actual component studies. Do not import them into the stopped projects to fill the release gaps. [Independent 7E decision](../../evidence/stage-7/7E/round-1/review.md).

The installed Stage 4 service example checks the current profile matrix. A new profile label can change that table even when the earlier commands remain valid. Preserve the frozen Stage 6 table, update the [current table](../stages/stage-7/matrix.md) and [exercise the example](../../tests/test_release.py) through the partial retry in the distribution tests.
