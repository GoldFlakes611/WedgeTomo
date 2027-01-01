# WedgeTomo roadmap for Stages 5–9

**Planning revision · 30 December 2026** · [Development library](README.md) · [Architecture record](../design/ARCHITECTURE_DISCUSSIONS.md)

Stage 4 delivered [0.4.0](../../SUMMARY.md#stage-4) with a tested subset of tomogram construction workflows. Five releases now cover the original Stage 5 scope and subtomogram averaging. Each starts from the preceding accepted archive. The split isolates importer errors, backend behavior, conversion loss and research decisions so each can be tested against independent evidence.

| Release | Depends on | Researcher acceptance demonstration |
|---|---|---|
| [5 · Scientific metadata and data ingestion](stage-5/STAGE_5_DEVELOPMENT_PLAN.md) | G8 | Open a mixed Stage 4 project, import a native result without repeating its computation, inspect scientific fields offline and recover the same physical mappings after transfer. |
| [6 · Comprehensive backend integration](stage-6/STAGE_6_DEVELOPMENT_PLAN.md) | H5 | Discover documented settings, save a reproducible recipe and run each backend directly. |
| [7 · Subtomogram averaging](stage-7/STAGE_7_DEVELOPMENT_PLAN.md) | 6F | Run both the RELION 5 and WarpTools tutorials from selected raw data through final maps within WedgeTomo. Verify individual job continuation separately. |
| [8 · Interoperability and compatibility](stage-8/STAGE_8_DEVELOPMENT_PLAN.md) | 7E | Preview a workflow for a particular series, see exactly what can be reused, and run a supported combination without repeating corrections. |
| [9 · Quality control and production readiness](stage-9/STAGE_9_DEVELOPMENT_PLAN.md) | 8E | Compare two candidate processing branches, inspect outliers, choose results per series, submit a mixed batch, recover a failed member and move the project while retaining the evidence behind each choice. |

**Final workflow.** A researcher brings a mixed project of raw EER, TIFF or MRC movies, existing aligned stacks and external results. They inspect what can be reused, compare global, fiducial, patch and local fits, preserve competing reconstructions, choose per series and submit one batch. After relocation they can inspect every model and identify missing dependencies before rerunning anything. Target the everyday needs of researchers with 30–100 series. Demonstrate real computations on small subsets and measure large project behavior with generated metadata alone.

## Where the original Stage 5 requirements went

Old gate names here refer only to the December 22 proposal. Use the new plan ledgers for assignments. No original Stage 5 review had begun.

| Former gate | Current owners | Change |
|---|---|---|
| H0 inventory | H0, 6A, 8A, 9D | Establish baselines early and freeze detailed inventories before each implementation |
| H1 advanced models | H1, H4 | Add field discovery, QC schema and independent inspection |
| H2 formats | H2–H4, 8B | Separate native reload and portability from cross-package reuse |
| H3 native parity | 6A–6F | Review each package separately and prove independent coordination |
| H4 compatibility | 8A–8E | Require directional evidence and fresh consent for each lossy conversion |
| H5 measured qualification | 6B–6E, 8B–8D, 9B | Test at source, at transfer and on complementary measured cases |
| H6 scale and recovery | H4, 9C–9E | Bound resource use and replace the size target with diagnostics |
| H7 release | H5, 6F, 7E, 8E, 9F | Require five clean releases with cumulative regression checks |

## Shared acceptance rules

These rules apply to each linked plan, checklist and implementation prompt. Stage 7 extends reconstruction into subtomogram averaging. Cover the full RELION subtomogram averaging workflow, M refinement and documented transfers in both directions, including Warp where required. Prioritize individual RELION job import, execution and native continuation. Defer project-wide discovery and synchronization. Keep picking to coordinate import, native selections and basic PyTom and Warp template matching. Stage 8 generalizes compatibility across packages. A WedgeTomo GUI, TUI, visual workflow design, deep-learning particle picking and new WedgeTomo picking algorithms, segmentation, replacement PyTorch algorithms and production cluster deployment remain deferred.

### Balancing scientific fidelity and everyday use

Preserve scientific meaning, provenance and original data first. Make disk efficiency the next priority. Keep ordinary workflows responsive and the implementation simple enough to maintain. Prefer the least expensive design that provides equivalent protection. If resources are insufficient, explain the constraint and pause safely. Never silently reduce precision, discard metadata or change processing to meet a performance target.

For consequential trade-offs, ask which realistic failure the change prevents, how likely it is and what a researcher would lose. Compare storage, computation, latency and maintenance costs. Check whether a simpler design provides the same protection and whether a production check, a test or documentation best addresses the risk. Record the rationale in the architecture log when it affects the product. This is a design guide, with no additional runtime validation or review gate.

For example, keep the full local alignment model, share its unchanged image stack and rerun only checks affected by a changed transform. Use independent numerical tests to verify the mapping. Keep exhaustive diagnostics off the normal project-open path.

Stage 7 retains native inputs, revisions and settings for the two tutorial workflows. Stage 8 handles [conversion loss](stage-9/WORKFLOW_COMPARISONS.md#information-loss-at-each-handoff). Stage 9 handles [workflow comparisons](stage-9/WORKFLOW_COMPARISONS.md) and [iteration monitoring](stage-9/ITERATION_MONITORING.md).

### Scientific coverage

For Stage 7, document prerequisites and validate the supported handoffs. Full transfer inventories and loss reports start in Stage 8. Build two linked inventories. The first tracks what each producer and consumer can do. The second tracks what can pass between them. Generate user documentation from the same records used by preview and execution.

| Inventory | Key | Required evidence |
|---|---|---|
| Operation | Package build, executable, actual engine, operation, mode, scientific parameter and dependency | Source or help reference, default, units, allowed values and interactions, effective native setting, fixture, measured result and limitation |
| Transfer | Source and target profiles, role, model family, frame, correction history and parameter predicates | Field mapping, independent evaluator, round-trip tolerances, counterexample, loss report, verdict and evidence for these builds |

For Stage 7 apply the [tutorial and fixture scope](stage-7/STAGE_7_DEVELOPMENT_PLAN.md#validation-scope). Experimental validation is confined to the two tutorials. Small synthetic tests can establish functional support for additional native modes. Report the tested scope separately from experimental evidence. Reuse prior evidence and small fixtures for regressions. Deferred uncommon operations are outside Stage 7 release criteria.

Cover every documented nonexperimental parameter of every in-scope operation in pinned IMOD, WarpTools, AreTomo3 and RELION builds. Apply the [Stage 6 coverage rules](stage-6/STAGE_6_DEVELOPMENT_PLAN.md#parameter-coverage) to distinguish access from depth of testing. Investigate and document experimental and undocumented options separately. Obtain Justin’s approval before officially supporting undocumented behavior. Record exclusions and reasons. Recheck build identities at each handoff. A missing implementation or a blocked test remains a gap. Require explicit approval for scope changes. A demonstrated inability to represent a model is a valid unsupported verdict except where a successful workflow is required. Never infer reverse support.

Use independent controls with predeclared tolerances, physical coordinates, asymmetric fixtures, held-out landmarks where applicable and deliberate plausible errors. Compare a WedgeTomo run to direct execution of the same engine on identical inputs. Across algorithms compare hand, scale, orientation, structures, correction history and diagnostics. Investigate systematic differences in light of filtering, cropping, normalization and reconstruction choices. Pixel equality across algorithms is unnecessary. Published maps supply context, never ground truth.

At 6B use a bounded repeat of the [Stage 4 IMOD CPU/GPU comparison](stage-4/qualification.md). The unfiltered and narrower-taper peak errors were 0.00241 and 0.00143 against 0.001. Only the explicit reduced-bandwidth control passed at 0.000978 on L1T1. Check endpoint interpolation, frequency content and effective settings. Retain the full lattice, peak and RMS bounds and rejected cases. Document residual uncertainty and restrict claims to passing profiles. Do not spend unbounded effort matching distinct algorithms.

### Researcher control and service contracts

Keep the project database authoritative, published job snapshots immutable and original native evidence intact. Preserve as much information as possible. Stages 5 through 7 retain refusal of lossy execution. From 8C onward only the [single-use consent procedure](stage-8/STAGE_8_DEVELOPMENT_PLAN.md) permits a lossy derivative. A viewing use case never implies approval.

Implement each capability as a typed Python service with thin CLI and versioned machine-readable results when it first appears. Preserve stable identifiers, units, schemas, error codes, exit status, examples and migration guidance. Verify equivalent scientific decisions through both interfaces. Extend existing Stage 4 services progressively.

| Owner | Required service surface |
|---|---|
| 5 | Validated intake, field lookup, correction history, lineage, artifact relationships, QC records and eligible next operations |
| 6 | Operation discovery, parameter types, defaults, dependencies, effective values, resource estimates, execution and backend diagnostics |
| 7 | First recover per-view geometry, exposure, optics and reconstruction CTF treatment from project revisions. Extend existing metadata for particles, maps and masks. Deliver RELION and Warp extraction, RELION averaging, M refinement, final results and both runnable tutorial recipes. |
| 8 | Workflow validation and preview, compatibility verdicts, consequences, alternatives, approval records and conversion history |
| 9 | Comparative QC, user selections, job progress, cancellation, partial results, retry, recovery and end-to-end contract tests |

From Stage 7, support [user-controlled workspace cleanup](stage-7/STAGE_7_DEVELOPMENT_PLAN.md#user-controlled-workspace-cleanup) of unused retained intermediates. Require a preview and explicit selection and confirmation before deletion.

### Runtime resource and cleanup requirements

These are shipping requirements for WedgeTomo on every supported computer, including installed CLI, Python services, background workers and backend adapters. Apply them from Stage 5 onward to new and existing paths exercised by each release. Stage 9 verifies the integrated system. Development workstation precautions are separate.

- **Keep the computer usable.** Detect available capacity at runtime. Use conservative, adjustable worker counts, native thread limits, memory and GPU budgets with headroom for other applications. Bound queues, buffers and caches. Stream large inputs. Throttle or defer work under pressure and explain unavailable hardware or limits. Keep status and cancellation responsive during processing.
- **Protect free space.** Estimate peak scratch, output, log and staging growth per filesystem before launch. Account for concurrent reservations, maintain a configurable free-space reserve and monitor actual consumption during writes. Bound unknown expansion and external process output. If safe limits cannot be enforced, defer the job. Stop safely before exhausting available space and report the shortfall.
- **Remove partial files automatically.** Track owned scratch files, temporary copies and unpublished outputs per attempt. Publish only complete results atomically. After success, error, cancellation or low-space stop, release writers and remove all remaining temporary and partial files. After a crash reconcile ownership and publication on recovery before admitting new work. Remove abandoned partials, retry failed cleanup and report unresolved paths, sizes and causes. Protect active work, original inputs, user files, completed batch members and committed recovery records. Restart incomplete work from a verified checkpoint or clean inputs.
- **Keep routine validation cheap.** Validate at intake and at consequential changes. Reuse verified results tied to immutable revisions and dependencies. Invalidate affected checks when inputs, settings, tools or rules change. Avoid repeated full-file hashing, project scans and model loading on list, status, preview or polling. Recheck mutable inputs where identity cannot be trusted. Keep required scientific, consent and publication checks. Reserve exhaustive diagnostics for explicit audits and qualification tests.

At H0 establish measurable latency, validation I/O, peak resource and cleanup budgets using a constrained machine profile. Each release must exercise those limits on its affected workflows and explain regressions before acceptance.

### Large files and researcher experience

Preserve scientific metadata and provenance first. Keep disk use low by default. Researchers should be able to compare branches, inspect history and retry a job without managing redundant copies by hand.

- Keep one safe physical copy of an unchanged movie, stack, tomogram or particle extraction wherever practical. Reference immutable artifacts from job revisions, QC records, selections and retries. Keep portable metadata snapshots independent of bulk pixels. Record external dependencies and distinguish a metadata-only backup from a self-contained export.
- Create separate files for genuinely different results, requested independent backups or exports, and necessary isolation of writers. Never expose a shared original to a backend that can modify it. Use safe copy-on-write where supported or a private temporary copy when needed. Release scratch promptly. Avoid routine copies for integrity checks.
- Show incremental disk cost, peak scratch, retained bytes and shared data in the existing preview. Explain large copies and alternatives before execution. Reuse recorded artifact identities without scanning entire volumes on each interaction. Count shared storage once and label estimates where physical allocation is uncertain.
- Removing one reference must leave other consumers intact. Never automatically discard original data, requested results or scientific history to recover space. When space is tight, explain what can be safely reclaimed and stop before exhausting the reserve.

### Future optimization of Stage 4 code

Keep a separate profiling backlog outside the release gates. Begin with ordinary project open, listing, status polling, preview, submission and retry. Measure latency, file reads, validation calls and memory on a small representative project. Trace repeated checks to their callers. Prefer removing redundant work and simplifying ownership before adding caches or new infrastructure. Compare the same workflows before and after each change, including changed inputs, invalid geometry and protection of completed results. Record measured gains and any remaining cost. This planning note authorizes no code removal.

### Workstation limits

Use Justin’s Linux gaming PC conservatively. The [Stage 4 host](stage-4/qualification.md) had one 8 GiB RTX 2080. Recheck the actual environment. Reuse existing data with known permissions. Use one or a few real series and serialize GPU work. Never process hundreds of tilt series. For scale, generate lightweight metadata for 5, 30 and 100 series, with an optional 500-record workload only if resources permit. No corresponding image or volume sets. Separate simulated measurements from real throughput. Use bounded fault injection in disposable storage.

Check disk, RAM and VRAM before downloads, builds and processing. Estimate peak temporary space, monitor long runs and pause before exhaustion or instability. Automatically clean temporary artifacts as soon as safe, including after failures and cancellation. Preserve user files, evidence, outputs and resume state. Report cleanup failures with paths and sizes.

The [Stage 4 demonstration](stage-4/mixed.md) used 5,914,624 database bytes and 5,939,200 snapshot bytes across two series. This is acceptable. Retire the proposed 1 MB target. Optimize field access, interpretation and avoidable duplication while preserving fidelity. Investigate unexpected growth toward hundreds of MB or GB, distinguishing individual records, series, repeated attempts and whole projects from external image storage. Report causes and mitigations without silently truncating models.

### Review and release

Follow [repository instructions](../../AGENTS.md) and [scientific review boundaries](SCIENTIFIC_REVIEW_BOUNDARIES.md). Preserve all started rounds across resumes. Stop the entire run after a fifth review without PASS. Each gate needs all prerequisites, evidence for every criterion and independent sign-off. Required skips block acceptance.

For each release reconcile the applicable inventory and gaps, run typing, portable, CPU, physical GPU and measured regression suites as applicable including Stage 4 recipes. Record build and hardware limits. Independently verify an allowlisted local archive, checksum, clean Ubuntu installation, previous-project upgrade, backup rollback, relocation, missing dependencies and the stage demonstration. Keep private evidence and third-party tools outside the archive. Deliver guides, CLI examples, migration notes, evidence links and a completed checklist copy. Preserve prior releases. Leave remote synchronization and publication to Justin. Each subsequent stage needs explicit invocation.
