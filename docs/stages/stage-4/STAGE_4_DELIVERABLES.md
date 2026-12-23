# Stage 4 acceptance checklist

**Before scoring this checklist**, read the [Scientific Review Boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md). Record the review round out of five. Separate release-blocking defects, missing required evidence and advisory observations. Stop the run if the fifth review ends without PASS.

Use with the [plan](STAGE_4_DEVELOPMENT_PLAN.md). Keep this file unchecked. Copy it into the delivery report and link every verdict to its evidence.

## Common checks

- [ ] Apply the [dependency procedure](STAGE_4_DEVELOPMENT_PLAN.md#dependency-setup-and-verification) to newly discovered requirements. Download, build and install missing tools, documenting any binary-only exceptions.
- [ ] Verify each prerequisite with a functional test before dependent work. Retain source and build details, expected and observed outputs and GPU evidence where applicable. Recheck changed dependencies.
- [ ] Identify the exact candidate, input digests, builds, hardware, commands and disposable test location.
- [ ] Record prerequisites, expected results, conventions and tolerances before measuring. Include negative controls and skipped checks.
- [ ] Preserve source files, immutable revisions, prior consumers, native evidence and earlier releases.
- [ ] Obtain fresh independent verification for each gate and focused re-review after material fixes within its remaining rounds. Update plan section 6.

## G0 · Baseline

- [ ] Reproduce portable and CPU controls. Inventory missing datasets and verify baseline dependencies with reproducible setup and test logs.
- [ ] Record operation ownership, actual installed versions and source discrepancies. Resolve the in-scope RELION CUDA question with evidence.
- [ ] Freeze asymmetric, measured, EER and failure protocols with independent expectations.

## G1 · Metadata

- [ ] Benchmark SQLite (.wtmd) and JSON + NPZ under section 3. Record both results, independent review and the decision before freezing the format.
- [ ] Publish one standalone snapshot per published scientific job revision. Check immutable retries, partial results, interruption recovery and digest agreement.
- [ ] Independently inspect, validate, export JSON and transfer a multi-series alignment without its source project. Check missing assets, corruption and incompatible versions.
- [ ] Document and round-trip every applicable record in plan section 3. Evaluate global and nonuniform local mappings without producer software.
- [ ] Demonstrate migration rollback, backup, relocation, old-client behavior, missing assets and corrupt-block detection.
- [ ] Prove native edits cannot change canonical history and unrelated arrays remain unloaded.

## G2 · Services

- [ ] Verify discovery, resolved parameters, versioned JSON and read-only preview via Python and CLI.
- [ ] Exercise all four statuses, per-field consequences, mixed batches and late checks. Match generated matrix entries.
- [ ] Block stale, ambiguous and incompatible requests before dispatch. Detect cycles and missing roles.

## G3 · Entry points

- [ ] Verify MRC and TIFF movies separately, including gain orientation, frame identity and malformed inputs.
- [ ] Decode real EER with independently checked grouping, sampling, exposure and remainder behavior.
- [ ] Validate corrected views, unaligned stacks and global aligned inputs with explicit identities and no repeated transform.
- [ ] Inspect, export and relocate standalone and linked tomograms. Reject unsupported provenance assumptions.

## G4 · Physical execution

- [ ] Verify device assignment, visibility, memory accounting and independent activity traces. Detect CPU fallback.
- [ ] Exercise two-project contention, CPU coexistence, hidden devices, pressure, telemetry loss, cancellation and restart.
- [ ] Confirm cleanup before reuse. Keep Slurm simulations distinct from physical evidence.

## G5 · Preprocessing

- [ ] Verify Warp motion and assembly against known shifts, independent sums and measured controls.
- [ ] Check CTF estimates, hand, units, exposure and weighting. Preserve unweighted results and reject repeated corrections.
- [ ] Verify applicable GPU preprocessing and distinguish the wrapper from its worker.

## G6 · Geometry and volumes

- [ ] Verify IMOD bead and patch fits, AreTomo3 global fits and exact stack partners, exclusions and ordering.
- [ ] Reload staged Warp metadata and test original identities, physical offsets and sampling. Demonstrate Warp and AreTomo3 reconstruction.
- [ ] Compare RELION CPU and qualified GPU reconstruction from identical geometry and views. Check IMOD tilt-gpu and applicable RELION GPU capabilities.
- [ ] Verify corrected and uncorrected paths, landmarks, orientation and physical bounds. Detect refits and double application.

## G7 · Combined workflows

- [ ] Reproduce the section 1 demonstration with distinct per-series choices, measured data and synthetic round trips.
- [ ] Test changed preferences, old pins, failed siblings, partial results, cancellation, retries and successful result reuse.
- [ ] Report independent native and measured checks, negative controls and 5/30/100-series scale results.

## G8 · Delivery

- [ ] Pass applicable typing, portable, CPU, GPU and integration checks with each environment identified.
- [ ] Verify archive checksum, clean installation, CPU-only diagnostics and mixed CLI replay outside the checkout.
- [ ] Deliver guides, recipes, matrix, evidence, remaining limitations, independent release review and Stage 5 handoff.
