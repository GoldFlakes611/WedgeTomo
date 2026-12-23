# Choosing and running an operation

Use the [matrix](matrix.md) to find an operation. Its row describes the maximum qualified scope for one build. Preview evaluates the actual members, inputs and settings. See [entry points](intake.md) for movie integration, stack assembly, resampling and fixed CPU reconstruction. The service also supports [Warp motion and CTF estimation](warp.md), coordinate evaluation, rigid export and exclusion. Native processing remains subject to the workstation and scientific qualification gates. The older CPU jobs remain available with their original input restrictions.

## Try the two-series example

Run from an extracted source tree with the package installed. Use a new directory on a local disk.

~~~bash
python scripts/stage4/service_demo.py /tmp/wedge-demo
cd /tmp/wedge-demo
wedge science discover --profile wedge.coordinates
wedge science preview project mixed-request.json --human
wedge science preview project forward-request.json > current.json
receipt=$(python -c 'import json; print(json.load(open("current.json"))["receipt"])')
wedge science execute project forward-request.json --expect "$receipt" --save > run.json
batch=$(python -c 'import json; print(json.load(open("run.json"))["batch"])')
wedge science status project "$batch" --human
wedge science resume project "$batch"
wedge science logs project "$batch" s1
wedge science submission project "$batch"
~~~

The script runs the installed CLI with no producers on PATH and writes the complete JSON transcript next to a private project. Its marker files have known digests and carry no usable image content. It exercises real mappings on synthetic fits. The first series uses only a rigid transform. The second adds a nonuniform bilinear field.

| Saved request and preview prefix | Expected verdict | Meaning |
|---|---|---|
| forward | fully-supported | Both mappings cover the requested points. |
| mixed | partially-supported | A rigid-only export would drop the local field on s2. Inspect LOCAL_FIELD_LOSS for each affected view and the maximum omitted displacement in Å. |
| inverse | unsupported | The inverse of this local field is undefined. |
| unknown | unverified | The request names an unqualified build. The local loss is still reported. |

Compare refused.json and subset.json. With a mixed verdict, submitting the whole group fails before creating a job. A user may submit a subset by repeating **--only SERIES** for each eligible series. The response records every omission. In Python, pass **only** as a nonempty list of distinct series names and **save** as a boolean. Retry always requires explicit names. Omitting **only** on execute or cancel applies to the entire batch. There is no automatic lossy mode. A known incompatibility takes precedence over missing qualification, followed by partial support and full support. Installation and device readiness are separate. No eligible task can start with an unverified executable identity.

## Saved requests

These commands return versioned JSON by default. Use **--human** for summaries where available. **wedge science schemas** prints the response and request schemas, including the settings for each installed profile. **wedge science matrix** writes the generated Markdown table. **wedge science discover** lists required roles, builds, binary pins, wrappers, defaults, hardware and coupled outputs. For native executables the binary variable, when present, names an environment variable for the exact absolute path. A worker path must be configured separately where the launcher delegates. Discovery checks paths and bytes without invoking a producer.

This request reads a previous selection and evaluates two source pixels per included projection.

~~~json
{
  "format": "wedge.science-request/1",
  "profile": "wedge.coordinates",
  "selection": {"name": "current"},
  "parameters": {"direction": "forward", "points_px": [[6.0, 9.5], [32.0, 31.5]]}
}
~~~

Alternatively replace selection with inputs. The example ID below stands for a published revision in the same project. A pin is always a full revision identity. Substitute the role reported by discovery for other profiles. Series identifiers are case sensitive. The order in the list is the intended processing order.

~~~json
{
  "format": "wedge.science-request/1",
  "profile": "wedge.exclude",
  "inputs": [{"series": "s1", "pins": {"series": "0123456789abcdef0123456789abcdef"}}],
  "parameters": {"ids": ["v0"], "reason": "Low contrast on inspection"}
}
~~~

Both forms accept an optional exact build and timeout_s between 1 and 3600 seconds. Defaults are resolved against the declared build. Scalar settings have strict types. Unknown keys, duplicate keys, duplicate series or views, missing roles and cyclic inputs are refused. Use portable series and view identifiers. A slash between words or a slash surrounded by spaces is allowed. A leading machine path or parent-directory prefix cannot be recorded as a setting. The request limit is 8 MiB and the membership limit is 4096. Input files can be shared by digest. A series cannot have two competing sources for the same role. Exclusions remove projections from future use, retain earlier dose, and invalidate attached reconstructions.

Use [metadata project](metadata.md) to find local revisions. **wedge science compare PROJECT SERIES LEFT RIGHT** compares a series on two revisions. A difference in projection coverage, exposure identity, pixel digest or frame prevents direct comparison. The comparison uses the source stack when available. A resampled-only source is identified by the aligned pixel digest, frame and section mapping. A matching tilt or plane label alone cannot establish that the inputs agree. Linked movie, gain and image digests, acquisition metadata, detector windows, frame grouping and doses even for unavailable movies, all declared track and view identities including those with no observations, observation identities, residual definitions and calibration landmarks must agree. An exclusion made after fitting keeps all observations and their source identities in this check because the original metrics survive. When a fit cites native tracks, compare the track file digest and all declared exposures. A summary without decoded observations cannot establish which retakes contributed. Compare linked calibration and motion evidence even when the settings of a historical correction remain unknown. Instrument optics, nominal axis, hand evidence, known motion coefficients, observation positions, per-view and per-observation confidence, section and tilt order also have to agree. For a volume, the shape, sampling, signed axes, known first-voxel center, input identities and stored landmark coordinates must agree. Any attached mask, reference or half-set file must have the same role, branch and digest. Compare the parent digests and active half-map pair in order on the primary volume and check each assignment on associated volumes. A parent digest can select one mask from several available files. Inventory order is immaterial. The density interpretation and sampling source must agree. The output density itself can change. Only matching methods, units, populations, thresholds and sample counts give numerical deltas. A reported delta is right minus left. The tool does not rank unrelated residuals. A missing comparable measurement is a warning.

**wedge science select PROJECT choice.json** publishes a selection using wedge.science-selection/1. See choice.json and selection.json in the generated example. Include the exact previous revision in the next choice file to update a name. Repeated updates against an older version fail. Each choice gives a series, a fitted or resampled revision and the reason. A selection stores the full member and a pinned dependency on its source. Name lookup uses the latest sealed version. Specify selection.revision to use an earlier version explicitly. Changing a name leaves existing jobs and consumers at their original pins.

## Validation and recovery

The rigid-table export requires the unresampled stack even when the imported record also carries a volume. Treat the original, unweighted and weighted products separately. An unweighted source can have an independent weighted sibling. Repeated corrections are checked on the selected pixels. Excluding views detaches dependent reconstructions, half maps and their density description from the new selection. The original revision and independent references remain available. The Warp motion preview detects repeated or omitted calibration for each included movie and the CTF preview reports missing exposure and weighted inputs separately. These checks run even when the native build still needs qualification.

Preview is read-only. It reports a receipt over the project, request, selection version and individual assessments. The assessments bind the resolved defaults, profile declaration, executable identity, original pins, data digests, order, findings and asset state. Runtime identity covers the installed WedgeTomo Python source tree and a separate digest of the interpreter and numerical runtime, including NumPy and Pydantic versions and core libraries. A worker captures the package source inventory at startup and checks it against the current installation. The WedgeTomo package loads each implementation module directly from these verified source bytes, skipping timestamp and unchecked bytecode caches. External packages retain their normal loaders. Restart workers after replacing a build. Absolute installation paths do not affect the hashes. Each assessment also binds the database header and its ordered member and block digests across the input lineage, in addition to the original publication hashes. A new code build invalidates saved execution plans even if the package version is unchanged. Use **--expect** with the exact receipt on execution. A changed preview, including a new default selection, requires inspection again. An explicitly saved job stays bound to its original request. Material changes to that job's inputs or code block it before dispatch. Create a new request after inspecting the change.

The local synchronous coordinator creates one normal job per selected series. **--save** freezes the jobs together and defers dispatch. **resume** starts new members only. Each attempt uses a fresh staging directory. VALIDATE_PRODUCTS and RECHECK_INPUTS remain pending at preview. Before releasing any revision the coordinator rechecks the inputs and validates the actual files and scientific payload against the frozen operation. A task reports passed only for a committed success. Unconfirmed checks after failure remain explicit. Processor outputs and their [metadata snapshots](metadata.md) remain distinct from disposable browsing copies.

~~~bash
wedge science cancel project "$batch" --only s2
wedge science status project "$batch"
wedge science logs project "$batch" s2 --number 1
wedge science reconcile project "$batch" s2
wedge science retry project "$batch" --only s2
wedge science lineage project "$revision"
~~~

Choose the applicable command for the observed state. Cancel outstanding jobs from another terminal. A local queue cancellation or refusal and its scientific task event are recorded in one transaction. Resume skips those tasks. Use an explicit retry for a cancelled or blocked member. Reconcile only after an abandoned attempt, once its coordinator and child processes have stopped. A cancellation or preflight block before launch has no attempt or log. A failed, interrupted or cancelled attempt retains its number and log. **retry** targets named unsuccessful members only. A successful sibling keeps its revision. A partial result set identifies missing members and the reason. The coordinator verifies the managed task output files again when publishing their set. Both selection and result publication check the complete member index against each input’s frozen job snapshot. A missing snapshot or a discrepancy blocks publication until the project has been recovered. Status reserves publication for a revision matching the current task results. If publication_pending is true, the task states are final but the set still needs publication. A previous_publication remains available separately. Retrying creates a new version linked to the previous result. After a coordinator interruption between publishing a member and its set, use **resume** to complete the set. The original submission, status and lineage remain available even if a job is hidden.

Execution, resume, retry and reconcile return exit 2 for a terminal failed, partial or cancelled group. Request or storage errors return 1 with the error on stderr. Previewing a blocked route returns the assessment normally. The refusal codes STALE_PREVIEW and INELIGIBLE_MEMBERS distinguish changed plans from membership errors. See the per-field findings for scientific causes and mitigations.

## Python interface

~~~python
from pathlib import Path
from wedgetomo import requests, services

project = Path("project")
request = requests.read(Path("forward-request.json"), requests.Request)
preview = services.preview(project, request)
print(preview.summary)
if all(item.eligible for item in preview.members):
    saved = services.execute(project, request, expected=preview.receipt, save=True)
    result = services.resume(project, saved.batch)
    print(result.model_dump_json(indent=2))
~~~

The scientific coordinator shares project locks, job roles, attempts, receipts, logs, input guards and snapshot publication with the existing runner. The group tables track immutable submissions and preflight events. [Local IMOD reconstruction](gpu.md) and [Warp processing](warp.md) reserve the same physical device. Slurm allocations are outside the scientific service. Respect the existing master ownership rules for a managed project.
