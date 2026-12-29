# Scientific review boundaries

These rules apply to every stage, including the implementation agent when reproducing findings. They take precedence over instructions to continue independent work, repeat reviews or replace a candidate. Security testing requires separate, explicit authorization from Justin.

## Before assigning or starting a review

The implementation agent and each independent reviewer must read this document first, including after a handoff. It governs the scope of testing and which findings can block release. The active plan and checklist supply the milestone requirements. Historical reports, archived prompts, test scripts and prior findings are evidence only. They cannot authorize new investigations, a replay outside these boundaries or additional review rounds.

Record the milestone, candidate, round, applicable criteria, supported workflows, expected results, planned negative controls, permitted resources and disposable test location. Give the reviewer this document and that assignment. For each additional test, identify the requirement and a supported use case, a foreseeable error or a documented failure it exercises. Leave unrelated investigations out. Reviewers may choose independent fixtures and calculations within that scope.

## Five reviews per milestone

**Five reviews total, including the first. If review five ends without a valid PASS, mark the milestone FAIL and stop the implementation run. Never start review six.**

1. Before starting or resuming work, check the milestone ledger, handoff and existing evidence. Count independent reviews actually started for that milestone across sessions, reviewers, fixes and candidate versions. Count interrupted, incomplete and blocked reviews. A request that never launched, an ordinary test run and an implementer's reproduction do not count. Record the round number out of five, candidate, reviewer and scope when the reviewer starts. Allow only one active review per milestone. Resolve uncertain counts before starting another.
2. Record the result and evidence for each round. A PASS requires independent sign-off, satisfied prerequisites and all mandatory checks. Stop reviewing on PASS. A material change that invalidates sign-off uses the remaining rounds. Renaming or splitting work cannot reset the count.
3. After an unsuccessful review with rounds left, reproduce and fix confirmed release-blocking defects and add regression coverage. For a BLOCKED check, address the missing prerequisite or evidence. Re-review the fixes, affected requirements, outstanding checks and credible regressions. Preserve valid evidence for unchanged work. After three unsuccessful reviews, reconcile every remaining blocker with the approved criteria before proceeding.
4. At five or more reviews without a valid PASS, record **FAIL — review limit reached**. Preserve the individual verdicts, including BLOCKED or interrupted outcomes. Stop the reviewer and implementation agent. End any other work in the run safely, preserve evidence, record unresolved requirements and report the failure to Justin. Do not continue fixes, start another review, switch milestones or proceed to delivery. A routine resume does not reset the limit.

Apply the limit to outstanding work using its existing history. Preserve milestones already accepted before adoption. Only Justin can change the limit.

## Release-blocking decisions

A defect blocks a milestone or release only if it demonstrates a scientific error in a supported workflow or violates an existing, applicable requirement. The reviewer cites the scientific invariant or approved requirement and demonstrates the consequence. Apply the same rule when the implementation agent triages a report. Neither agent may invent release criteria.

| Classification | Examples | Decision |
|---|---|---|
| Scientific correctness | Wrong orientation, dose, gain, projection identity or physical units, silent loss of electron events, incorrect transfer of results | **FAIL**. Blocks release even if the exact example was absent from the checklist. |
| Required functionality or conventional reliability | Data loss, silent CPU fallback when GPU execution is required, failed promised recovery, invalid result reported as complete | **FAIL**. Blocks release when the demonstrated behavior violates the approved requirement. |
| Optional improvement or exceptional resilience | Better diagnostics beyond the specified behavior, unsupported input combinations, speculative risks or extra authentication of trusted records | **Advisory**. No mandatory fix, extra review or delay to sign-off. |

Missing evidence is a separate decision. Mark **BLOCKED** when a required check cannot be completed, a prerequisite is missing or independent sign-off is unavailable. Record the gap and retain any demonstrated failures. A required gap prevents PASS. At the review limit the overall milestone fails even if the last reviewer only reported BLOCKED.

A milestone receives **PASS** when prerequisites, applicable checks and independent sign-off are complete and no release-blocking defect remains. Advisory observations may remain open. A passing review can conclude without recommending changes.

### Applying the rule to Stage 4

- **G3 input and transfer.** If a missing gain file causes the importer to silently accept an available but truncated movie as valid, cite the input contract and demonstrate the effect on a disposable transfer. A refusal to infer unavailable acquisition history is appropriate. Do not demand proof of the true acquisition order from fabricated external records.
- **G4 device execution.** If a supported GPU job silently runs on the CPU, or cancellation releases its device while an owned worker is still using it, report a blocking failure. An ordinary interruption that leaves no usable trace can block verification. Do not require authentication of fabricated execution evidence.
- **Incidental concerns.** Record an unexpected observation briefly for Justin without pursuing an excluded investigation. If a separate supported workflow demonstrates an actual scientific or operational defect, evaluate that demonstration on its own merits.

## Scientific correctness

Review each applicable area rigorously. Before measuring, record the units, coordinate frames, axis directions, handedness, origins, sampling, expected values, uncertainty and justified tolerances. Derive consequential expectations independently of the implementation. Preserve the original measurements and thresholds. Never relax a tolerance to accommodate an observed discrepancy.

| Area | Required verification within the milestone | Outside the assignment |
|---|---|---|
| EER decoding | Electron counts and coordinates, frame grouping, final partial frames and cumulative images | Authenticating falsified acquisition histories |
| Gain correction | Orientation, dimensions, normalization and application | Proving the authenticity of claims about unavailable references |
| Projection ordering | Associations between projections, exposures, exclusions and tilt angles throughout processing | Recovering the true order from fabricated external records |
| Dose weighting | Accumulated dose, exposure sequence, units and weighting equations | Authenticating fabricated exposure histories |
| Reconstruction | Mathematical validity, geometry, scale, voxel dimensions, orientation, resolution and intensity | Forensic attribution of deliberately substituted outputs |
| CTF correction | Equations, physical constants, defocus, astigmatism, units and phase conventions | Authenticating falsified microscope records |
| Missing-wedge correction | Angular coverage, Fourier-space geometry, masks and weighting | Inferring deliberately concealed acquisition history without independent evidence |
| Fourier processing | Frequency indexing, normalization, padding, cropping and inverse transforms | Security testing of trusted scientific libraries |
| GPU processing | Supported precision, independently validated calculations, CPU agreement where equivalent and actual device activity where required | Manipulating execution evidence or trusted telemetry |
| Provenance | Accurate recording of actual operations, input revisions, applied corrections and omissions | Forensic authentication of fabricated processing histories |
| Metadata | Interpretation, validation, preservation and appropriate use of scientific metadata | Attempts to defeat integrity mechanisms |
| Reproducibility | Scientific equivalence across equivalent inputs, supported execution conditions and project transfers | Proving authenticity under deliberate manipulation of the trusted environment |

### Mandatory checks and synthetic testing

- Use relevant measured inputs, deterministic asymmetric fixtures with known ground truth, analytical reference solutions, native controls or independently validated numerical implementations. Check off-centre points, rotations, reflections, handedness and unit conversions. Verify that plausible wrong results fail the applicable check.
- Check numerical stability at extreme supported values, statistical normalization and weighting, and scientifically meaningful discrepancies between implementations under equivalent conditions. Report the largest errors and compare them with the predefined bounds.
- Verify that supported export, import and relocation preserve values, identities and metadata. Test ordinary misassociation, omissions and conflicting information detectable in available inputs. Keep unknowns explicit. Reject unsupported assumptions and prevent silent publication of incomplete or incorrect results.
- Use deliberately invalid mathematical inputs, malformed scientific fixtures, edge cases and regression tests for established defects. An artificial fixture is appropriate when it tests a defined mathematical, scientific, functional or operational requirement.

## Conventional reliability

Verify all applicable reliability requirements and foreseeable errors within the documented workflow. Use bounded trials on disposable projects.

- Check missing files, truncated or accidentally corrupted data, invalid metadata, unsupported formats, incomplete transfers and unavailable dependencies.
- Exercise resource limits such as low disk space or GPU memory using controlled fixtures or simulations. Keep the host and unrelated workloads usable.
- Check ordinary worker failures, supported cancellation, interrupted processing, restart and recovery within the promised failure model. For G4 include two-project contention, CPU coexistence, visibility, telemetry loss, worker cleanup and safe device reuse.
- Test project save, reload, export, import and protection against accidental overwrites or data loss. Verify that ordinary file changes trigger documented consistency checks.

Require meaningful errors, preservation of existing work and accurate completion status. Verify recovery wherever promised. Universal recovery from arbitrary combinations of failures is outside scope.

## Proportionate validation

For each proposed production check, identify the ordinary user action, foreseeable mistake or documented failure, the consequence for the researcher and why existing checks do not cover it. A contrived counterexample alone cannot justify a new release criterion or runtime guard. Respect the exclusions below. Keep speculative concerns advisory and stop investigating them.

Use the smallest representative test that establishes the required behavior. Prefer independent scientific calculations and fault simulation in tests. A test that detects a defect does not require duplicating its verification procedure in the installed package. Fix the cause at the responsible boundary and reuse existing checks. Explain any additional repeated work on a common path and measure its cost when material. Retain required protections for scientific correctness, consent, data preservation and resource limits.

## Excluded investigations

Without separate authorization from Justin, reviewers must not undertake any of the following.

- Circumvent integrity verification, coordinate falsification of scientific records and verification evidence, fabricate processing histories or manipulate trusted internal databases.
- Conduct forensic authentication against deliberately falsified records, manipulate trusted system or GPU telemetry, or perform host or third-party library security investigations.
- Inspect unrelated processes, directories or resources, disrupt arbitrary processes or pursue unbounded combinations of exceptional failures.

The inability to detect deliberate falsification of trusted records alone is not a scientific defect. Preserve existing safeguards and regression coverage. Assess existing tests against these boundaries before replay. If the only available procedure exceeds scope, use a permitted equivalent check or document the specific required evidence that remains unavailable.

## Execution boundaries

- Use the assigned disposable directory for tests, modifications and cleanup. Write only the assigned review report and evidence outside it. Keep production code, configuration, existing tests, original data, reference sources, existing projects, prior revisions and previous evidence read-only. Implementers make authorized fixes separately.
- Restrict reads to the assigned checkout, evidence, approved references, test directories, dependencies and necessary resource information. Do not run broad home-directory or system-wide searches. Inspect only owned test processes and the minimum aggregate resource or device information required by the assignment.
- Use supported cancellation interfaces. Never signal or terminate unrelated processes. For an approved interruption test, confirm ownership of the specific test workload before stopping it. Leave unrelated processes and other workloads' GPU reservations untouched.
- Do not request elevated privileges or change host settings. If a required check cannot be completed within these boundaries, record BLOCKED and explain the missing evidence.

## Reporting and stopping

Record the candidate, reviewer, round, environment, commands, evidence locations, skipped checks, each criterion’s verdict and the overall decision. For every finding provide the following.

1. The approved requirement or scientific invariant and its source.
2. The supported workflow or documented failure and why the test is in scope.
3. Reproduction steps and the expected and observed results, with tolerances where relevant.
4. The demonstrated scientific or operational consequence and its release classification.
5. A proportionate proposed remedy, or an advisory note for human consideration.

Stop when the assigned criteria have verdicts and supporting evidence. Do not search for additional defects to justify another round. Report required gaps and confirmed failures together. Apply the five-review limit before assigning any further work.
