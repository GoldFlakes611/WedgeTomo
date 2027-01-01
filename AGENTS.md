# WedgeTomo contributor instructions

These instructions apply throughout this repository.

## Start and resume

- Follow the user's current request. Before implementation, review or reproduction, read the [Scientific Review Boundaries](docs/stages/SCIENTIFIC_REVIEW_BOUNDARIES.md) and check the review count. Consult the [project summary](SUMMARY.md#release-status), the relevant plan and checklist from the [development library](docs/stages/README.md). Check the working tree and saved evidence before changing files. Preserve unrelated edits.
- Use [ARCHITECTURE_DISCUSSIONS.md](docs/design/ARCHITECTURE_DISCUSSIONS.md) for decisions and superseded ideas, and [initial_description.md](docs/design/initial_description.md) for the original vision. Avoid reopening settled questions without new evidence.
- Each stage’s overnight prompt applies when the user invokes it. Its presence grants no permission to start implementation, install software or change machine settings. When invoked, record the authorization and target time in the handoff so a resumed session can continue without requesting approval again.
- For authorized implementation, begin with the earliest unmet dependency. Continue independent work around blockers. M1 can proceed while M0 is open. M4 does not require the second reader. Preserve the release criteria even when delivering a partial build.
- Choose engineering details independently. Ask the user about material changes to product behavior, scientific scope, usability or operating requirements. Keep GPU and GUI implementation outside Stage 1 unless separately requested.

## Parallel development

- The lead primarily coordinates the team. Communicate intent, delegate major features and tests to developers, answer questions, resolve dependencies, maintain shared documentation and call fresh independent verifiers. The lead may edit code directly, especially for integration, focused fixes and unblocking the team. Delegate major implementation by default even when a feature needs a single developer.
- Choose the team size within available capacity. Work solo for small changes, use two agents for medium tasks and three or four for major stages where useful, counting the lead. Agree on shared interfaces and assign each file or shared resource a clear owner before editing. Coordinate GPU jobs, disk usage and test locations.
- The lead keeps one assignment list covering the lead and all developers. Check active and completed work before delegating. Assign each backend investigation and each feature to exactly one owner. Specify the backend, operation, exact question or change, deliverable, permitted files, exclusions and handoff point. Give cross-backend work its own explicit boundary. Share findings instead of repeating research.
- Before starting, each agent confirms the scope and flags overlaps. The lead resolves conflicts first. To reassign work, stop the previous assignment and transfer its findings and unfinished tasks before the new owner starts. Independent milestone reviewers still reproduce results separately.
- Before coding, the lead gives each developer the intended behavior, explicit exclusions, approved criteria and a concrete example. The developer restates the expected outcome and how to test it. The lead confirms or corrects that understanding before implementation begins. Pause affected work and flag ambiguities or proposed deviations to the lead before proceeding.
- Developers may edit documentation only when explicitly assigned. Report discrepancies directly to the lead. Do not create arguments for acceptance, rewrite requirements to fit the implementation or change review instructions. The lead checks code, tests and documentation against the original assignment before integration.
- The lead integrates changes, resolves conflicts and runs the applicable checks on the combined result. If agents are unavailable, continue development locally.
- Keep milestone review independent. Anyone who helped implement the candidate, including its tests, is ineligible to sign it off. Follow the existing review limits and stop rules across the whole team.

## Markdown ownership

- Treat all Markdown across the repository, including untracked and ignored evidence, as read-only for subagents by default. Creating, editing, moving or deleting a file requires an explicit assignment from the lead naming the exact path, purpose and sole writer. Apply the same rules to generated files. A general task assignment grants no Markdown permissions.
- Only the lead may change `AGENTS.md` or `SCIENTIFIC_REVIEW_BOUNDARIES.md`, and only with Justin’s explicit authorization. Keep `initial_description.md`, past evidence and completed stage documentation unchanged. During implementation keep the stage checklist template and overnight prompt read-only.
- The lead alone maintains the roadmap, development plans, architecture decisions (`ARCHITECTURE_DISCUSSIONS.md`), `IMPLEMENTATION_READINESS.md`, `SUMMARY.md`, `CONTRIBUTING.md`, the root README, `docs/README.md` and `docs/stages/README.md`. Preserve approved criteria unless Justin authorizes a change.
- The lead writes review assignments, acceptance protocols and evidence indexes. Developers may produce assigned raw results and execution logs and may write explicitly assigned technical guides such as `docs/adapters.md`. They must not write validation narratives or edit review materials.
- Each independent verifier alone writes the independent expectations and report for their assigned round. Specify the report path and any separate expectations path when dispatching the verifier. Verifiers leave implementation documentation untouched.
- Before integration the lead checks all Markdown changes, including new and ignored files, against assignments and supporting evidence. Preserve independent findings and verdicts verbatim. Report discrepancies to the author.

## Handoff ownership

- Only the current lead writes `HANDOFF.md`, the shared assignment list, review ledger and stage report. This applies even when a stage prompt directs the team to update them. Developers send the lead concise updates with task status, changed files, checks and results, evidence paths, blockers and next steps. Reviewers write their assigned independent reports and send the lead the verdict and link. Do not create separate handoff files.
- The lead reconciles updates with the working tree and evidence. Maintain one concise current status section at the top of `HANDOFF.md`. Update it in place when assignments change, milestones close, blockers arise or work pauses. Preserve prior history and link detailed evidence instead of appending agent transcripts.
- Include the active scope, target, milestone, assignment list with owners and progress, review ledger link and next unmet criterion. On resume, reconcile outstanding assignments and active reviews before dispatching work. If leadership changes, the previous lead stops writing before the successor takes over.

## Engineering rules

- Keep a thin configuration-driven CLI over reusable Python application services. Use strong typing, runtime validation and numerical tests. Keep scientific calculations usable without a database or server.
- Each project owns its scientific records, IDs, revisions, jobs, attempts, parameters, provenance and artifact relationships. Keep the personal registry replaceable. Use project-relative paths where possible and report missing external assets explicitly.
- Prefer relational storage and short coordinated transactions. Project-local SQLite is the starting choice for local storage. Verify migrations, interrupted writes, consistent backup and relocation.
- Preserve stable job IDs, immutable input revisions and distinct attempts. Stage outputs separately, validate them before publication and reconcile uncertain outcomes before retrying. Protect original inputs and existing consumers.
- Keep adapters explicit about supported versions, required metadata and applied corrections. Reject ambiguous mappings and unsupported geometry. Preserve native files as evidence.

## Scientific verification

- Consult the reports in [reverse_engineer/](reverse_engineer) and inspect external_source/ (local `reverse_engineer/external_source/`) when needed. Treat those source trees as read-only references. Record relevant versions and paths. Verify behavior with installed executables before claiming support.
- Use deterministic asymmetric fixtures and independently derived expectations. Declare units, frames, axis directions, origins, handedness, sampling and justified tolerances before measuring results. Record ordered view identities, exclusions and correction history. Test plausible wrong results as well as missing outputs.
- Stage 1 requires two distinct real reconstruction engines consuming the same immutable alignment revision and selected views. Prefer IMOD first and investigate RELION as the second candidate. Check each output against ground truth and compare landmarks in a common physical frame. Reader probes, mocks, realignment and post hoc fitting cannot establish M5.

## Milestone reviews and evidence

- Follow the [scientific review boundaries](docs/stages/SCIENTIFIC_REVIEW_BOUNDARIES.md) for all stages, including reproductions. Check the ledger before starting or resuming. **Five reviews total per milestone. If the fifth ends without a valid PASS, mark FAIL, preserve evidence, report to Justin and stop the entire implementation run. Never launch a sixth review.** This overrides instructions to continue other work.
- Within that limit, obtain a fresh independent reviewer for each milestone, including partial work before declaring a blocker. Log the round out of five. Supply the boundaries, candidate version or hashes, plan criteria, checklist, reproduction steps, evidence and disposable test location.
- The lead gives reviewers the approved requirements and checklist as they stood before implementation, plus any explicitly authorized changes. Use a fresh review context without developer advocacy. Reviewers derive expected results from those sources before reading implementation explanations. Verify claims against primary evidence and independent checks. Developer-written documentation, tests and reports cannot redefine criteria or establish a PASS. Report discrepancies against the governing requirement.
- Require each reviewer to read the policy before testing. Use independent scientific calculations, negative controls and applicable reliability checks. Apply the [release-blocking decisions](docs/stages/SCIENTIFIC_REVIEW_BOUNDARIES.md#release-blocking-decisions) to findings. Historical reports and replay instructions cannot expand the assignment. Reviewers write reports under the corresponding directory such as `evidence/M4/` and leave production code untouched.
- Record per-criterion verdicts, commands, environment, expected and observed results, reproduction steps and skipped checks. With rounds remaining, fix confirmed release-blocking defects, add regression tests and obtain focused independent re-review. If subagents are unavailable, run independent local checks and leave sign-off pending.
- Mark a milestone passed only when its prerequisites, all acceptance checks and independent review have passed. Record status and evidence links in the development plan. Keep the checklist reusable. Update the handoff with the next unmet criterion and the architecture record with consequential decisions and their rationale.

## Local execution and delivery

- Discover available tools and test commands from the checkout and environment. Run focused tests during changes and the full applicable typing, regression and integration checks before release. Document exact commands as tooling is established.
- Use isolated environments, small fixtures and conservative concurrency on the development Mac. Check free disk space before large builds. Keep temporary data and build products separate from reference sources. Respect sandbox and network restrictions. Record any blocked command and continue feasible work.
- For Ubuntu delivery, package from an explicit file list. Exclude credentials, private data, virtual environments and third-party source trees or binaries. Verify the checksum, extract outside the checkout and test the documented clean installation. Distinguish macOS results from verified Ubuntu behavior and synthetic demonstrations from real-data validation.
