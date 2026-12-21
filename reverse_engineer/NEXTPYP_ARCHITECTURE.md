# R7 · nextPYP architecture for WedgeTomo

**Make a run recoverable at three separate boundaries.** The scheduler can finish, the files can exist, and the website can know about them at different times. Relay’s collectors already illustrate the gap between execution and publication. nextPYP adds a second writer of execution plans (PYP requests child jobs) and a second record of scientific progress (worker callbacks populate MongoDB). The valuable capability is live, per-series inspection. The engineering cost is proving completeness when either channel fails.

## Decisions against R6

1. **Retain immutable publication, refine the unit of recovery.** Freeze the expected series and requested products before dispatch. Record verified per-series products provisionally. Publish one version only after coverage, identities, geometry, sampling and required halves agree. Replay a missing index entry from durable metadata without repeating the computation. A preview never releases a dependency.
2. **Retain reconciliation, extend it to child jobs.** Persist an explicit task graph or a durable end-of-submission record. Match retries by logical task and covered series. A quiet interval, common display name or missing queue row cannot prove completion.
3. **Retain shared validation and permissions, separate worker authority.** Run the same command checks for UI, client and MCP. Give workers expiring rights over one attempt and its declared outputs. Authorize requesting more compute separately from reporting progress.

### Evidence key

Source findings below use Git objects under `external_source/`. Each compact reference gives a root, path, inclusive lines and a searchable symbol or literal after the at sign. Additional ranges on a line within the same reference use the same file.

| Root | Checkout and revision |
|---|---|
| N | next · `9a92b36d4fa362b0b91c8c2c5a85d972fe33e2a8` |
| P | pyp · `20981c2efe055cf35646b0ecafba6ed90530ac9a` |
| B, C, F | N/src/{backendMain,commonMain,frontendMain}/kotlin/edu/duke/bartesaghi/micromon respectively |
| S | P/src |
| R6 | [Relay report](RELAY_ARCHITECTURE.md) by section, SHA-256 `1bc352a755588e7bb4bd53d0fee478305e86de957f148401992aceb8862dfca4`, relay · `1214ce44cc95c5fb81df1a669d64471f25ca8cd1` |

## One project run from raw stacks to inspection

### A · Registration and scheduling

The raw node advertises TiltSeries. The current Pre-processing node consumes that port and emits Tomograms for Particle picking. A connection stores job ID and port ID. A series within that output has a different identity. Creating the preprocessing job checks project write access and stores its input and pending TOML. The job document distinguishes next and finished values and the latest series pointer.

`C/nodes/TomographyRawDataNodeConfig.kt:6-19@tiltSeries` `C/nodes/TomographyPurePreprocessingNodeConfig.kt:4-17@tomograms` `C/nodes/TomographyPickingNodeConfig.kt:4-17@tomograms` `C/services/projects.kt:515-519@DataId` `B/services/TomographyPurePreprocessingService.kt:16-53@addNode` `B/jobs/TomographyPurePreprocessingJob.kt:27-69@inTiltSeries`

Project runs save a topological order. The readiness check considers unfinished ancestors and running consumers. Launch marks descendants stale. Success clears the job’s stale flag, while failure or cancellation skips waiting descendants across active runs. This protects mutable inputs during scheduling but supplies no historical version to a later reader.

`B/jobs/JobRunner.kt:91-133@isReadyToRun,317-355@stale,386-454@skipDownstreamJobs`

Raw launch runs the gain check. PYP expands the path pattern, produces a preview and saves parameters locally on the successful path. An empty match fails. The web finish hook allows 15 seconds for image visibility and warns on delay. The work list comes later. On a fresh stack import PYP discovers names under raw, deduplicates and sorts them, writes the dataset’s .micrographs list and rejects an empty list. Existing lists and retry subsets affect subsequent selection.

`B/jobs/TomographyRawDataJob.kt:155-189@gyp` `S/pyp_main.py:9019-9032@pypgain,9188-9228@save_parameters` `S/pyp/system/project_params.py:1948-1970@create_micrographs_list,2010-2090@files`

### B · What actually crosses the process boundary

The website image embeds PYP’s parameter catalog. The two block definitions select different tabs and preprocessing forwards data and scope. The server parses the catalog at startup, folds the newest ancestor values into launch arguments with visibility and default rules, sets the block ID and points data_parent at the first input job directory. Preprocessing recreates the web cache, replaces exclusion files by series and index, invokes tilt-scheme staging and launches in tomo mode. It promotes pending arguments to finished and resets the latest pointer **at launch**. That field cannot certify success.

`N/nextPYP.def:10-29@pyp_config.toml` `P/config/pyp_config.toml:190-193@tomo_import_raw,231-235@tomo_pure_preprocess` `B/Backend.kt:26-39@fromToml` `B/jobs/Job.kt:418-456@launchArgValues,488-518@dataParent` `B/jobs/TomographyPurePreprocessingJob.kt:81-127@MovieTiltSchemeJobs` `C/services/projects.kt:422-427@finished`

The job directory is keyed by block type and job ID. The launcher writes pyp_params.toml as the project OS user, passes its path and records the TOML with the cluster command. The execution owner includes job and run. PYP parses the file, can inherit and link parent data, saves effective settings in .pyp_config.toml and runs its own consistency checks before distributing work. The website also accepts a sanitized parameter report, skipping incompatible fields with a warning. Preserve the requested and resolved configurations plus catalog digest for reproducibility.

`B/jobs/Job.kt:540-562@JobOwner,738-742@pyp_params.toml` `B/pyp/Pyp.kt:74-109@CommandsScript` `S/pyp_main.py:954-1012@parse_params_from_file,1174-1204@link_from_data_parents,9940-9945@split,2075-2081@check_parameter_consistency` `S/pyp/system/project_params.py:2393-2406@save_parameters` `B/pyp/PypService.kt:233-267@writeParams`

### C · One launch becomes several scheduler jobs

1. The web service checks maintenance and compute availability, creates a cluster record and Submitted log, and wraps the command with host, RPC token, web ID, start callback and exit trap. SLURM submission parses the scheduler ID from sbatch output, then persists the receipt. The receipt includes the login, scheduler ID, console and command.
2. PYP creates per-series swarm commands with individual logs, requests bundled split work and then a dependent merge. In web mode it posts commands, resources and dependencies through slurm_sbatch. A missing submission ID triggers an assertion in the normal Python path. The service rejects a canceled parent, inherits owner, login and code/container paths, and returns a child **web ID**. SLURM resolves those IDs to scheduler IDs and uses afterany. Merge therefore has an opportunity to repair failures.
3. The worker loads retained inputs into series scratch, aligns tilts and conditionally schedules reconstruction and CTF work. For the IMOD route the Python adapter invokes tilt on the binned aligned stack with angles and thickness to produce a .rec. The same function can select AreTomo. Scientific orchestration and external execution are interleaved.

`B/cluster/Cluster.kt:244-295@Submitted,329-354@NEXTPYP_WEBID,387-405@launchResult` `B/cluster/slurm/SBatch.kt:162-167@afterany,208-255@sbatchId` `S/pyp/system/slurm.py:107-128@swarm,639-688@submit_commands` `S/pyp_main.py:2118-2124@create_pyp_swarm_file,2632-2672@dependencies` `S/pyp/streampyp/jobs.py:254-277@slurm_sbatch,415-433@CommandsScript` `S/pyp/streampyp/web.py:219-254@array_size` `B/cluster/Commands.kt:23-27@isArray` `B/pyp/PypService.kt:140-212@submitClusterJob` `B/cluster/ClusterJob.kt:672-707@dependencies`
`S/pyp_main.py:3286-3325@PYP_SCRATCH,3516-3526@align_tilt_series,3599-3633@reconstruct_tomo` `S/pyp/merge/core.py:383-417@tomo_rec_method`

### D · Files, scientific records and live updates

PYP generates slice montages and middle frames from the volume, packs local metadata, transfers selected products and then reports the series. The web save list includes .rec, optional halves, binned alignment, WebP/PNG derivatives and .pkl. Stack retention depends on input and settings. The transfer enumerates matching files, keeps targets that pass filecmp.cmp and removes changed targets before copying. This is a sequence of file operations with a possible visibility gap.

`S/pyp_main.py:3824-3850@tomo_slicer_gif,3906-3923@save_tomo_results_lean` `S/pyp/analysis/plot/core.py:1409-1426@output_mid` `S/pyp/system/db_comm.py:657-698@save_tomo_results_lean` `S/pyp/inout/utils/core.py:10-35@load_files,37-70@transfer_files`

The callback carries web ID, series ID, CTF, transforms, drift, tilt information and optional coordinates. For project jobs, owner resolution reduces job/run to **job ID**. MongoDB writes the series under that job and series ID, with separate spectral, drift and automatic particle-list writes. Particle IDs are assigned by position within the received list. The service advances the latest pointer, sends a project update on the first series and emits series events. A WebSocket with project read authorization pushes metadata to an initially loaded view, updating plots and navigation. A delayed report can target the same keys as a rerun. Treat arrival order as display state.

`S/pyp/streampyp/web.py:335-366@write_tiltseries` `B/cluster/owners.kt:21-26@ClusterJobOwner,62-67@jobOwner` `B/pyp/PypService.kt:533-566@particleId,601-663@sendTiltSeries` `B/services/RealTimeService.kt:375-404@UpdatedTiltSeries` `F/views/TomographyPurePreprocessingView.kt:145-155@loadForProject,286-321@UpdatedTiltSeries`

**Failure inference.** The Python reporting wrapper rethrows exceptions it sees, but the lower RPC helper catches request and response errors, prints them and can return normally. The worker can then log success. Merge searches for the success string in each log, writes a missing subset and retry counter, resubmits that subset or fails on exhaustion. This test cannot establish that every MongoDB record exists or every requested file is readable. Conversely, a preview can lag a callback. Recover by comparing the frozen expectation, worker product records and actual files, then rebuilding missing projections.

`S/pyp/system/db_comm.py:203-211@write_tiltseries` `S/pyp/streampyp/web.py:68-123@_request` `S/pyp_main.py:6843-6889@tomo_swarm,1911-1994@missing_files` `S/pyp/system/project_params.py:165-195@get_missing_files`

### E · Inspection and downstream discovery

The live panel uses a middle-frame preview and a playable sprite with slice navigation and particle overlays. The authorized montage route resolves WebP with PNG fallback and can return missing. Sized gallery images have a separate cache keyed by datum, size and format, checked against source mtime with timestamp ETags and placeholder handling. The raw volume route resolves mrc/{series}.rec and offers a channel reader with a range overload. Slice browsing therefore avoids a full volume transfer. Picking resolves the Tomograms port, fails on missing input and stages optional filters and manual picks before launching through §B. Merge writes a separate .films list for nonempty selections. With picking enabled it can drop empty series and reorder by particle count. Preserve acquisition order, work membership and selection order separately.

`F/views/TomographyPurePreprocessingView.kt:368-385@TomoMultiPanel` `F/components/TomoParticlesImage.kt:38-49@spriteUrl,137-155@previewSrc,227-240@playableSprite` `B/services/JobsService.kt:196-213@respondSized,412-434@reconstructionTiltSeriesMontage,724-735@recPath` `B/pyp/TiltSeries.kt:48-50@recPath,69-82@webp` `B/images.kt:50-62@timestampEtag,75-139@cacheMtime` `B/services/services.kt:55-69@readFrom` `B/jobs/TomographyPickingJob.kt:18-26@inTomograms,84-111@upstreamJob` `S/pyp_main.py:1996-2010@get_new_input_list` `S/pyp/inout/metadata/core.py:663-698@newinputlist`

**Separate refinement example.** CSP sends an iteration-suffixed name, FSC, plots and metadata. Python parses class and iteration from the numeric suffix. The service writes by job and reconstruction ID, updates the latest pointer and emits an event. Live mode can follow that result. The 3D tab asks for a cropped map by job/class/iteration. The server rebuilds a filename from block, job, padded class, optional iteration and map type. The viewer buffers the response and passes it to the renderer. Unlike Relay’s Class3D scan (R6 §5), this avoids polling for discovery but still couples display to filenames. A reported class does not certify the whole iteration. Store an expected class set and explicit full, cropped and half-map roles.

`S/pyp/refine/csp/particle_cspt.py:1189-1207@save_reconstruction_to_website` `S/pyp/streampyp/web.py:368-383@class_num` `B/pyp/PypService.kt:426-454@writeReconstruction,496-522@sendReconstruction` `F/views/IntegratedRefinementView.kt:309-321@UpdatedReconstruction` `F/components/refinement/ThreeDeeTab.kt:30-46@CROP` `B/pyp/Reconstruction.kt:30-35@filenameFragment` `B/services/IntegratedRefinementService.kt:69-90@mapsDir` `B/services/services.kt:76-94@MRC-FILE-SIZE` `F/components/IsoViewer.kt:213-245@ARRAYBUFFER`

## Recovery and operations

### F · What completion means

- **Execution.** End callbacks combine output, failure signals and exit status. Per-element completion increments persisted counts and emits progress events. Missing array results count against the job unless canceled. The owner waits for terminal records, with a one-time five-second recheck for successful launch-only work. It groups retries by cluster name, web name and array flag, takes the most recently submitted result per group and combines the worst. This lets another array supersede a failed array without proving which series it repaired.
- **Single-series retry edge (inference).** For a multi-line tomography split PYP can send an array size. A retry with just one line takes the script path without an array size. Even if that repair succeeds, its grouping key differs, so an earlier recorded array failure can still fail the owner. Test both one-series and multi-series repairs against the same expected set.
- **Before submission (inference).** Both scheduler modes persist Running before launching. A crash before cluster-record creation can strand the block. The scheduler selects waiting blocks and the owner repair returns on an empty job set. Commit a durable dispatch request with the transition, so recovery can distinguish work never sent from work with an unknown receipt.
- **After submission.** Startup starts reconciliation and can resume scheduling when maintenance and container checks permit. A scheduler pass can repair missed owner notifications. The minute loop checks nonterminal parent logs after two minutes of inactivity, requires a scheduler ID, skips unknown observations and synthesizes exit 1 when the queue probe returns false (empty output or the recognized invalid-job line). This is conservative for a lost success event. A submission exception can instead mark the log ended with no usable receipt. An accepted submission whose response was lost remains a duplicate-work risk. Python limits retries to errors it considers unsent.
- **Cancellation.** SLURM receives scancel by login and ID. A launched job without a start callback may be marked ended immediately. A started job can enter Canceling and a subsequent cancellation can resend and abandon it. Record requested, confirmed and unresolved outcomes separately. Keep the workspace leased until ownership is settled.

`B/cluster/Cluster.kt:512-541@applyExitCode,553-592@onEndArray,656-685@ownerResultType,696-733@scheduleOneTimeOwnerRecheck,85-151@synthesizeLostEnd,194-224@recoverFailedSubmit,797-835@Abandoned` `B/cluster/ClusterJob.kt:982-987@rollUpAttempts` `B/main.kt:323-325@resumeAfterRestart` `B/jobs/JobRunner.kt:180-200@recoverStuckRunningBlocks,221-256@waitingJobs,284-315@launchJob,660-700@resumeAfterRestart,763-776@resultType` `B/cluster/slurm/SBatch.kt:266-272@isActive,334-369@scancel` `B/cluster/slurm/SQueue.kt:150-171@invalidJobLine,195-205@isActive` `S/pyp/streampyp/web.py:77-106@_request_not_sent`

### G · Reuse and deletion

Series scratch is cleared unless kept, with a cleanup path on failure. A rerun can copy back metadata, exclusions, previews and volumes. A .rec file check participates in reuse. Comparing previous metadata against the edited exclusion list can force reconstruction and dependent processing. Thus a small human edit can invalidate expensive outputs. An explicit wipe can rename the workspace for asynchronous removal, recreate it and restore notes, while the preprocessing database wipe deletes series, filters and exclusions. These edits deserve independent retention. Keep raw references, annotations, transforms, executable versions and effective settings. Evict derived images first. Reclaim scientific intermediates only after checking live readers, linked parents, reproducibility and retention policy.

`S/pyp_main.py:3294-3306@working_path,6860-6866@rmtree,3603-3611@tomo_is_done` `S/pyp/system/db_comm.py:509-540@load_tomo_results,599-605@load_results` `S/pyp/merge/core.py:26-28@has_files` `S/pyp/system/project_params.py:2755-2786@need_tomo_rec_force,3053-3058@tomo_rec_force` `B/jobs/Job.kt:294-320@wipeFilesNonBlocking` `B/jobs/TomographyPurePreprocessingJob.kt:143-159@wipeData`

### H · Three interfaces

KVision shares serializable service types. Project run is explicitly exported with ProjectControl, while the preprocessing service shown here declares UI routes without equivalent per-method export annotations. App authentication checks token endpoint grants and strips admin unless granted. The run handler also checks project write access and launch readiness. The Python release script generates bindings, copies the parameter catalog and documents major/minor alignment. These mechanisms do not establish identical operation coverage. Worker JSON-RPC uses a server token and web ID for both scientific reports and child submission. Bind every report to its attempt and reject superseded writers.

`C/services/tomographyPurePreprocessing.kt:10-37@KVService` `C/services/projects.kt:62-68@ProjectControl` `B/auth/login.kt:343-371@authorizedEndpoints` `B/services/ProjectsService.kt:249-275@authProjectOrThrow` `N/scripts/release-client.sh:2-9@major.minor,68-82@genPythonApi` `B/jsonrpc.kt:47-76@getOrMakeToken,115-119@token` `B/pyp/PypService.kt:73-98@slurm_sbatch`

### I · Install, upgrade and direct reuse

The web image includes Java, MongoDB, SSH tooling and Apptainer. The Rust installer separates local database/socket storage, shared work and executable paths, with scratch and user helpers. CLI help covers config.toml, diagnostics, container fetch and recovery. The fetch path compares SHA-256 with the release manifest. SLURM and standalone execution share a cluster interface. The upgrade records phases around maintenance, stop, optional database snapshot, switch and health check. Recovery can roll forward, restore or require an operator. Startup rejects unknown applied migration IDs. A database snapshot alone cannot restore shared files or undo external jobs. Test restoration with the matching catalog, binaries and artifact references.

`N/src/cli/src/install.rs:703-736@shared_exec` `N/src/cli/src/main.rs:72-105@doctor` `N/src/cli/src/container.rs:499-514@sha256_file` `B/cluster/Cluster.kt:71-82@PseudoCluster` `N/src/cli/src/upgrade.rs:697-744@Snapshotting` `N/src/cli/src/txn.rs:245-285@NeedsOperator` `B/mongo/mongo.kt:188-189@Migrations` `B/mongo/migrations/migrations.kt:85-121@appliedIds`

Both pinned roots carry BSD three-clause terms covering source and binary notices, disclaimers and endorsement. Review bundled software, assets and tool licenses separately. No implementation was copied. The small retry reducer and upgrade decision function are inexpensive to model or port with tests. The former needs explicit task IDs. The latter needs site-specific snapshot and health adapters. Direct UI, scheduler and pipeline extraction is expensive given Kotlin/KVision, MongoDB, OS helpers, Python globals, MPI and layout assumptions. Prefer a process adapter for a required PYP workflow. Keep R6 §8’s conditional .NET runner option independent of that choice.

`N/LICENSE:1-26@Redistribution` `P/LICENSE:1-26@Redistribution`

## Decision matrix and implementation order

R7 letters refer to the pinned findings above. The last column gives a proposed acceptance test.

| Decision | Relay evidence | nextPYP advantage and remaining gap | WedgeTomo action |
|---|---|---|---|
| Dataset identity and versioning | §2 settings and latest paths | A–B typed edges and stale propagation still resolve mutable directories | P0 · Independent · Freeze IDs, inputs and product roles. Rerunning a parent leaves existing readers unchanged. |
| Scientific metadata authority | §§2,5 files and collectors | B,D queryable series updates can be missing or late | P0 · Adapt · Rebuild the index from versioned sidecars. Drop and replay a callback without changing results. |
| Job and backend contract | §3 reflected job definitions | B–C common catalog enables forms, inheritance changes effective values | P0 · Adapt · Save resolved plan, units, tool and schema digests. Replay after a default changes. |
| Scheduler reconciliation | §4 attempt receipts and polling | C,F afterany enables repair, group names lose coverage | P0 · Avoid · Replace heuristic completion with task receipts and sealed membership. Lose a child receipt without duplicating work. |
| Visualization and caching | §§5–6 Bakery and range responses | E cheap middle-frame browsing, time-based invalidation and buffered 3D | P1 · Adapt · Key previews by version and render settings. Browse slices without downloading the volume. |
| Artifact lifecycle | §§5,8 reset and stage | D,G selective reuse saves compute but links and edits outlive caches | P0 · Adapt · Track references and invalidation. A changed exclusion invalidates its reconstruction and preserves the original. |
| API, MCP and permissions | §6 shared server with interface differences | H exported grants narrow access, worker authority spans multiple operations | P0 · Adopt · Enforce command parity and scoped worker grants. Reject stale reports and unauthorized child requests. |
| Deployment and upgrades | §7 coordinated runtime and renderer dependencies | I recorded recovery phases still depend on snapshot scope | P1 · Adapt · Interrupt an upgrade and recover a compatible service, index and artifact set. |
| Native and external processing | §§3–5 local tasks and runner | C,I Python coordinates tools efficiently but assumes their layout | P1 · Independent · Require identical validation of native and process products. Reject a truncated volume from either. |

**Build sequence.** First freeze the manifest and validate one series end to end. Then add attempt-scoped commands, task receipts, callback replay and publication under injected failures. Exercise the same contract with a second executor before investing in richer viewers or cluster scaling.

## Verification and limits

Local observations cover the pinned checkouts and source inspection. The separate Python client and MCP repositories were absent from the workspace. Client evidence is limited to the producer and release contract. MCP behavior and client-side validation remain open, so interface parity is an acceptance test. No live cluster, container upgrade or browser experiment was needed to establish the ordering and identity gaps. Filesystem visibility delays, actual HTTP range negotiation and recovery frequency remain site-dependent. Benchmark these before selecting cache budgets or reconciliation intervals.

Independent review 1 confirmed the callback and merge analysis. The revised report includes the single-series retry edge, the gap before dispatch and the distinction between work and selection lists. I checked each against the pinned sources. No second attempt was needed.

Mechanical check passed for 143 ranges in 59 files. All three checkout revisions and the R6 report digest matched. Each R7 path resolved at its pinned commit, each range was in bounds and each listed symbol or literal occurred in its range. These checks establish traceability. The failure scenarios are source inferences.
