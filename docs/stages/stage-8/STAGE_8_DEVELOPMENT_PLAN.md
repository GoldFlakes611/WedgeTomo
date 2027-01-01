# Stage 8 development plan

## Interoperability and compatibility

**Planned · requires 7E PASS** · [Checklist](STAGE_8_DELIVERABLES.md) · [Implementation prompt](STAGE_8_OVERNIGHT_PROMPT.md)

[Roadmap and shared acceptance rules](../ROADMAP.md) · [Review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) · [Development library](../README.md)

## Researcher demonstration

Preview a workflow for a particular series, see exactly what can be reused, and run a supported combination without repeating corrections. Explain a refusal and authorize a specific reduced derivative while retaining the faithful branch.

## Milestones

The shared acceptance rules apply at every gate. Follow the listed dependencies. The final gate requires all preceding gates, the demonstration above and the shared release checks.

### 8A · Compatibility rules and discovery · requires 7E

Use the recorded Stage 7 tutorial handoffs to build the [conversion loss records](../stage-9/WORKFLOW_COMPARISONS.md#information-loss-at-each-handoff), including Warp-mediated routes. Freeze the directional inventory below. Give each verdict a rule ID, version, explanation, required files, missing prerequisites, evidence and affected downstream operations. Expose valid next steps through Python, CLI and stable JSON.

Treat the compatibility tensor as a query over rules and evidence. Key it by source and target package, build, actual engine, operation, format, model family, frame, sampling, parameters, applied corrections, metadata completeness and intended use. Generate readable slices by package, workflow and data state. A viewing purpose can change the explanation of loss. It cannot waive consent.

Treat a profile as a documented set of input and option conditions that use the same scientific representation. Test boundaries and interacting options explicitly. A family of conversions can share evidence only when the implementation and invariant are the same. Include non-default options, negative cases and both directions. Never infer the reverse from the forward result. Test representative end-to-end combinations in addition to individual transfers.

Report counts by backend and operation, including the denominator, excluded items and reasons. Separate format recognition, native execution, semantic import, downstream export and successful reuse. An unimplemented in-scope feature is a gap. A demonstrated inability of a target to express a model is a valid unsupported conversion. Unknowns remain unverified. Never improve a coverage percentage by reclassifying missing work. Resolve outstanding in-scope gaps or obtain a documented scope decision before declaring parity.

At 8A test the rule system on representative fixtures. Complete measured coverage across 8B–8D and reconcile at 8E.

- Populate all applicable producer-to-consumer entries using the Stage 4 four statuses. Include transitions between versions and native reimports. Test lossless transfer, representable approximation, impossible conversion and unknown build. Verify mixed findings and status precedence against the actual resulting model.

Use the Stage 4 status vocabulary and precedence. Explain lossless, partial (lossy), unsupported and unknown (unverified) results. Only verified lossless routes proceed automatically. Block unsupported and unknown routes. A local or downstream change requires fresh evaluation.

### 8B · Faithful transfers · requires 8A

Validate representable mappings against independent coordinates, reload in the target, compare consumed pixels or landmarks and test actual downstream reuse. Preserve correction order, view identity, exclusions and dose. Reject double application, stale sidecars and hidden refits.

### 8C · Loss measurement and consent · requires 8B

Implement the single-use authorization contract below. Exercise global-only derivatives of local geometry and a viewing export omitting per-tilt CTF. Distinguish omission from the exported file from destruction of the scientific record.

- For a fixture with nonzero local displacement, evaluate the exact and reduced mappings over the field. Report the dropped component, affected views, spatial distribution and maximum displacement in physical units. Confirm the report bounds observed error. Distinguish irreversible image resampling from dropping descriptive metadata.

Before each lossy conversion show source and target revisions, affected series and views, build, parameters, proposed derivative, retained and dropped fields, error bounds where measurable, irreversible effects, intended use, downstream restrictions and available faithful alternatives. Preserve the richest representable result, original files, full canonical model and links to both branches.

Ask “Authorize this conversion? [y/N]” immediately before execution. Only an explicit affirmative authorizes this exact occurrence. Bind the decision to the displayed plan and losses, revalidate and consume once. Require a new decision for each member undergoing loss, each retry, repeat, resumed execution or changed plan. No remembered approval, blanket batch flag or implicit permission from workflow selection. Python clients must obtain the same explicit decision. Without an interactive decision pause or refuse before conversion. Record disclosure, decision, time, identity where available, attempt, provenance and outcome. Verify refusal on empty input, EOF, stale or replayed approval. Check cancellation, concurrent reuse and independent audit replay without renewed execution.

- Prove that a consumer sees only the intended derived data, that the source model remains available for faithful routes and that a later conversion cannot silently restore discarded information. Regenerate matrix documentation and compare it programmatically with service verdicts.

### 8D · Mixed workflows · requires 8C

Run both required Warp routes below. Compare alternate alignments, choose different branches per series, reconstruct from pinned choices, cancel and retry one member. Include a blocked route and a separately authorized derivative.

Require Warp preprocessing → direct IMOD alignment and Warp preprocessing → direct AreTomo3 alignment through WedgeTomo. Validate outputs through a compatible reconstruction for each path. Demonstrate Stage 4 reuse of identical geometry by IMOD and RELION. A coupled fit must be labeled and cannot prove reuse. Test IMOD → AreTomo3 geometry, AreTomo3 → Warp local fits, Warp → RELION optics/geometry, RELION → IMOD geometry and IMOD → Warp fiducial results as directional questions. Require substantiated verdicts without assuming support. Exercise reverse directions where applicable.

### 8E · Compatibility release · requires 8D

Deliver generated compatibility tables, searchable rules, route recipes, negative examples and a consent guide. Compare published verdicts programmatically with previews and execution checks. Every required transfer needs evidence.

## Review ledger

Record each started round, candidate, independent reviewer, scope and evidence link under evidence/stage-8/{gate}/ using the actual gate ID. Read the review boundaries before starting or resuming. Five reviews without PASS stop the run.

| Gate | Status | Started | Evidence required |
|---|---|---|---|
| 8A | Planned | 0/5 | Verify rule boundaries, directionality, mixed findings, build changes and unknown combinations. |
| 8B | Planned | 0/5 | Prove lossless routes by native consumption and reject plausible wrong transformations. |
| 8C | Planned | 0/5 | Measure lost information and verify refusal, single-use consent, cancellation, retries, changed inputs and immutable originals. |
| 8D | Planned | 0/5 | Demonstrate both direct routes, mixed selection, downstream reuse, refusal and an audited derivative. |
| 8E | Planned | 0/5 | Audit coverage, test documentation agreement and replay the required workflows independently. |
