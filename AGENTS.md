# WedgeTomo contributor instructions

These instructions apply throughout this repository.

## Start and resume

- Follow the user's current request. For implementation or milestone work, read [project summary](SUMMARY.md#release-status), the relevant plan and checklist from the [development library](docs/stages/README.md). Check the working tree and saved evidence before changing files. Preserve unrelated edits.
- Use [ARCHITECTURE_DISCUSSIONS.md](docs/design/ARCHITECTURE_DISCUSSIONS.md) for decisions and superseded ideas, and [initial_description.md](docs/design/initial_description.md) for the original vision. Avoid reopening settled questions without new evidence.
- Each stage’s overnight prompt applies when the user invokes it. Its presence grants no permission to start implementation, install software or change machine settings. When invoked, record the authorization and target time in the handoff so a resumed session can continue without requesting approval again.
- For authorized implementation, begin with the earliest unmet dependency. Continue independent work around blockers. M1 can proceed while M0 is open. M4 does not require the second reader. Preserve the release criteria even when delivering a partial build.
- Choose engineering details independently. Ask the user about material changes to product behavior, scientific scope, usability or operating requirements. Keep GPU and GUI implementation outside Stage 1 unless separately requested.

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

- At the end of every milestone in the active stage, including partial work before declaring a blocker, call a fresh independent reviewer subagent. Give the reviewer the candidate version or hashes, plan criteria, checklist, reproduction steps and a disposable test location.
- Require independent feature verification and adversarial tests beyond the existing suite. Reviewers should use separate calculations for consequential numerical claims and disposable copies for failure and cleanup tests. Reviewers write reports under the corresponding directory such as `evidence/M4/` and leave production code untouched.
- Record per-criterion verdicts, commands, environment, expected and observed results, reproduction steps and skipped checks. Fix defects, add regression tests and obtain independent re-review. Repeat affected reviews after material changes. If subagents are unavailable, run independent local checks and leave sign-off pending.
- Mark a milestone passed only when its prerequisites, all acceptance checks and independent review have passed. Record status and evidence links in the development plan. Keep the checklist reusable. Update the handoff with the next unmet criterion and the architecture record with consequential decisions and their rationale.

## Local execution and delivery

- Discover available tools and test commands from the checkout and environment. Run focused tests during changes and the full applicable typing, regression and integration checks before release. Document exact commands as tooling is established.
- Use isolated environments, small fixtures and conservative concurrency on the development Mac. Check free disk space before large builds. Keep temporary data and build products separate from reference sources. Respect sandbox and network restrictions. Record any blocked command and continue feasible work.
- For Ubuntu delivery, package from an explicit file list. Exclude credentials, private data, virtual environments and third-party source trees or binaries. Verify the checksum, extract outside the checkout and test the documented clean installation. Distinguish macOS results from verified Ubuntu behavior and synthetic demonstrations from real-data validation.
