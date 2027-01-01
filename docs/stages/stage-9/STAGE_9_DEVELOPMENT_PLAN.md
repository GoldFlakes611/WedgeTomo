# Stage 9 development plan

## Quality control and production readiness

**Planned · requires 8E PASS** · [Checklist](STAGE_9_DELIVERABLES.md) · [Implementation prompt](STAGE_9_OVERNIGHT_PROMPT.md)

[Roadmap and shared acceptance rules](../ROADMAP.md) · [Review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) · [Development library](../README.md)

## Researcher demonstration

Compare two candidate processing branches, inspect outliers, choose results per series, submit a mixed batch, recover a failed member and move the project while retaining the evidence behind each choice.

## Milestones

The shared acceptance rules apply at every gate. Follow the listed dependencies. The final gate requires all preceding gates, the demonstration above and the shared release checks.

### 9A · QC and comparison reports · requires 8E

Use the deferred [workflow comparisons](WORKFLOW_COMPARISONS.md) and [iteration monitoring](ITERATION_MONITORING.md) designs when planning the QC services.

Implement the measurement and comparison contract below. Verify reported values independently and exercise missing metrics, incompatible definitions and deliberate outliers.

| Area | Candidate measurements where supported |
|---|---|
| Acquisition | Missing views, angle coverage, dose consistency |
| Motion | Frame shifts, accumulated displacement and local motion |
| Optics | Defocus trends, astigmatism, fit quality and estimated resolution |
| Fiducials | Track completeness, rejections, residuals and held-out reprojections |
| Patches and geometry | Coverage, displacement, residuals, axis stability and magnification |
| Reconstruction | Intensity statistics, Fourier diagnostics, common physical landmarks |
| Conversion | Retained fields, dropped components, coordinate discrepancies and loss bounds |

Provide per-view, per-series and batch comparisons across branches, packages and settings. Link each figure to input revisions, methods, units, sampling, masks, thresholds, uncertainty where available and limitations. Flag incompatible definitions and missing values. Export machine-readable tables and plots with side-by-side views and a standalone report. Static HTML is a suggested format. Explain flags and any recommendations. Leave final choices to the researcher.

### 9B · Measured scientific qualification · requires 9A

Reuse the smallest qualifying acquisitions. Document coverage by risk and preserve negative results. Validate the complete path from real EER to reconstruction on a small eligible example.

Use complementary data selected for distinct risks. Record acquisition conditions, rights, checksums, independent expectations, exclusion rules and what each dataset cannot establish. Reuse one series across categories where it actually provides the evidence. Prefer one series per distinct risk and reuse existing data.

| Evidence | Question to answer |
|---|---|
| Asymmetric synthetic phantom and known distortions | Are scale, hand, axis order, deformation, CTF convention and landmark positions correct under each conversion? |
| EMPIAR-10491 TS_1 documented preparation | Do previous measured results and view identities survive the new format and adapters? |
| Fiducial-rich acquisition | Are bead identities, missing tracks, residual trends and held-out projections consistent across fits? |
| Low-contrast fiducial-less cellular or lamella series | Do patch coverage, excluded views, local shifts and reprojections explain differences between global and local models? |
| Alternative detector or acquisition including real EER | Are event grouping, gain, sampling and dose preserved through reconstruction? |

Compare native and WedgeTomo runs separately from cross-algorithm comparisons. Record discrepancies, investigate unexplained systematic changes and keep failed cases. Published volumes are independent context. Differences in cropping, filtering, normalization or proprietary processing preclude using pixel correlation as ground truth. Require synthetic controls to catch deliberately wrong but plausible results. Mark missing required data as blocked.

### 9C · Researcher selection and service contracts · requires 9B

Exercise mixed preferred branches, alternative reconstructions, progress, cancellation, partial export and selective retry. Preserve siblings and prior selections. Run the operator exercise below.

- Have an independent reviewer perform discovery, preview, mixed selection, partial export, failed-member diagnosis and retry from the CLI guide alone. Verify JSON schema stability, exit status, actionable errors and identical scientific decisions via Python. Document any breaking change and migration.

### 9D · Storage and bounded performance · requires 9C

Use the workstation rules in the roadmap. Freeze query, memory and storage measurement protocols before tuning. Include at least two competing alignments, mixed selections, shared inputs and repeated attempts.

- Measure job snapshot size and duplication across retries and branches, standalone read time and total project storage including all snapshots. Compare compressed and uncompressed arrays for numerical equality.
- Measure database, model blocks, indexes, retained native evidence and images separately. Report bytes per series, incremental branch cost, peak RAM and VRAM, cold and warm query timings, submission, retry, backup and restore. Compare with the recorded H0 and 9D baselines. Explain growth by branch and retry. Avoid hard-coded project limits.

On constrained CPU-only and GPU-capable profiles where applicable, measure status, preview and cancellation latency under load, worker and thread counts, bytes read and validation calls. Compare cold and repeated requests against H0 budgets. An unchanged status poll must never reread the image stack. Change one dependency and prove stale results are rejected without rescanning unrelated series.

Use one small representative volume across ten references, including branches, selections, QC and retries. Measure actual disk growth separately for metadata, scratch and retained pixels. Require no additional full-volume copies for reference-only actions. Verify that a distinct reconstruction remains separate, a writable backend cannot alter the original and removing one reference leaves other readers working. Compare the preview estimate with observed storage.

### 9E · Failure recovery and portability · requires 9D

Use disposable quotas and fault injection for disk exhaustion, memory pressure and contention. Simulate competing requests without concurrent heavy workloads. Check worker loss, cancellation, interrupted publication, concurrent readers and interrupted restore.

Test competing reservations, unexpected native output growth, separate scratch and destination filesystems, low-space refusal and forced termination during writes and publication. Inventory files before and after recovery. Verify the reserve survives, abandoned files are removed, cleanup failures are reported and retried, and live jobs, user files and completed siblings remain intact.

### 9F · Production readiness release · requires 9E

Reconcile both inventories, test all mandatory workflows and document hardware limits. Deliver measured reports, QC examples, resource guidance, recovery instructions, stable service schemas and a clean operator walkthrough.

## Review ledger

Record each started round, candidate, independent reviewer, scope and evidence link under evidence/stage-9/{gate}/ using the actual gate ID. Read the review boundaries before starting or resuming. Five reviews without PASS stop the run.

| Gate | Status | Started | Evidence required |
|---|---|---|---|
| 9A | Planned | 0/5 | Check metric definitions, physical units, plots, missing values, outliers and export reproducibility. |
| 9B | Planned | 0/5 | Verify synthetic controls, TS_1, fiducial-rich, fiducial-less and real EER evidence with stated limitations. |
| 9C | Planned | 0/5 | Verify CLI, JSON and Python agreement, recorded choices, dependency explanations and independent operator use. |
| 9D | Planned | 0/5 | Report metadata growth, latency, peak resources, snapshot reads and lossless compression on bounded fixtures. |
| 9E | Planned | 0/5 | Prove no orphan reservations, overwritten products, duplicate dispatch or changed preferences. Restore elsewhere with missing assets. |
| 9F | Planned | 0/5 | Replay prior recipes, verify both inventories and release the reviewed local package with limitations. |
