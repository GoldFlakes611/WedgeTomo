# What the Stage 4 controls establish

Read the [operation matrix](matrix.md) alongside these measurements. Each row in the matrix describes an operation and a build. The installed commands, workers, required files and device must also pass the local preview. A successful preview cannot predict the quality of a fit or certify a future result.

The workstation used Ubuntu 26.04.1 on WSL 2, Python 3.12.16, one 8 GiB RTX 2080 and driver 610.88. See the [build and operation inventory](baseline.md) and [predeclared scientific limits](verification.md). The earlier Slurm exercise used simulated devices. There is no production cluster GPU qualification here.

## Input and transfer controls

The [entry guide](intake.md) separates raw movies, corrected views, stacks with or without applied alignment, and existing volumes. The input trials included L1T1, TS_43, TS_025 and a detector-only EER sample. Evidence for reading a detector does not establish that the same movie can use a particular alignment or reconstruction recipe. A missing gain must be reported even if the raw movie can be decoded. Available frames still have to pass their own checks.

The [format guide](metadata.md) describes the SQLite job snapshot, a standalone reader, typed blocks, project migration and recovery. A snapshot can describe a missing external asset. Copy its matching files as well for a pixel-level replay. Use project backup to retain the complete branch history. When importing, expect a new local identity and the original job, revision, attempt and parent references in the provenance. Never infer an unrecorded dose, orientation or correction from the presence of a file.

The supplied [synthetic example inventory](example.sha256) covers 59 files from a separate 0.3.0 P1 run on the qualification host. It includes an older project so the new reader can demonstrate offline restoration. The original Stage 1 inventory in evidence/M5 belongs to its earlier example. The two jobs have different identities. Always use the inventory shipped for the particular archive.

## Physical controls

These are example observations from the qualification runs. Repeat the checks against the original bounds. Runtime, fitted values and byte-level outputs can vary between runs.

| Control | Observation | Interpretation |
|---|---|---|
| IMOD fiducials and CPU readers | In the G6 P1 replay, all 248 observations were assigned to their expected tracks. The largest registration shift error was 0.000446 px against 0.2 px. Both readers located all 12 landmarks, including four held out of fitting. | An asymmetric geometry with known hand and 10 Å sampling tests the signed conventions independently of measured data. |
| Warp motion, dose and optics | The [preprocessing controls](warp.md) checked frame order, calibration, trajectory interpolation, paired sums and a separate CTF estimate. In the G6 tilted synthetic run the largest defocus errors in U and V were 113.33 and 91.07 Å against 1,000 Å. | Estimation leaves the inputs uncorrected. The [Warp reconstruction control](geometry.md) explicitly enables CTF correction and dose weighting on original sums. |
| Imported alignment and reconstruction | In G6, the maximum reloaded Warp offset discrepancy was 0.00000151 Å against 0.0005 Å. IMOD CPU and GPU differed by 0.0003674 peak and 0.0000511 RMS, each relative to the CPU peak. RELION consumed the same views. | A reconstruction can use a pinned geometry without fitting it again. The AreTomo3 global operation includes its own native reconstruction. It cannot stand in for reuse of another fit. |
| Two-series comparison | In the [G7 workflow](mixed.md), all 540 measured frames matched their original detector windows. The maximum discrepancy in the independent filter prediction over 115 projections was 5.69 × 10⁻⁸ of peak, below 2 × 10⁻⁶. Each direct CPU repeat matched all 33,554,432 voxels of its corresponding output. | Both series used the explicit structural filter. The alternate synthetic selection kept 30 views and retained dose from the omitted exposure. |
| Device activity | In the G7 run, three WarpWorker2 operations, two AreTomo3 fits and two IMOD tilt workers had individual device records. Each IMOD worker issued 512 filter and 512 backprojection kernels. | [CUDA activity and worker evidence](gpu.md#evidence-and-recovery) support local execution. The RELION tomogram operation tested here is CPU-only. |

The G7 synthetic IMOD CPU/GPU peak and RMS differences were 0.000263 and 0.00000703 of the CPU peak. L1T1 gave 0.000978 and 0.0000999. Both met the unchanged limits of 0.001 and 0.0002 over the entire grid. L1T1 is close to the peak limit. The earlier unfiltered result exceeded that limit at 0.00241. A narrower target taper also failed at 0.00143. Neither failed map qualifies. The [explicit reduced-bandwidth profile](mixed.md#what-the-structural-control-changes) changes the experiment. It preserves the original inputs and records the filter. It gives no resolution estimate.

For L1T1, 864 patch observations gave median and 95th-percentile residuals of 2.75 and 7.42 nm. The median leave-one-out image correlation was 0.284 against 0.212 for a shifted comparison. These checks can expose inconsistency. They cannot establish the specimen’s absolute hand, alignment accuracy or resolution. The full detector [optical diagnostics](warp.md#interpreting-the-measurements) are separate. Use the analytic and native expectations of each algorithm for density checks. Different reconstruction filters can legitimately give different intensities.

## Repeat the checks

Read the [scientific review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) before reproducing an evaluation. Use the tested dependencies in the [Ubuntu quickstart](../../../STAGE_4_UBUNTU_QUICKSTART.md). Run from the source root. Keep test data and the personal registry in a private temporary directory. Start without the opt-in integration flags set.

~~~bash
python -m pip check
ruff check src scripts tests
ruff format --check src scripts tests
python -m mypy
wedge science matrix | diff -u docs/stages/stage-4/matrix.md -
python -m pytest -q -rs @tests/scientific.txt
~~~

The [pytest selection](../../../tests/scientific.txt) applies to these scientific checks. It leaves the historical tests intact and excludes procedures such as rewriting trusted records or verification evidence. The [physical controls](../../../tests/test_stage4_controls.py) exercise signed depth, detached grid errors, CPU agreement, actual device activity, offline transfer and unavailable hardware. Skips must be accounted for separately. Portable tests do not exercise a physical GPU.

With both calibrated CPU tools, follow the [geometry guide](geometry.md#run-the-two-controls) to generate a fresh P1 project at the path below. Run sequentially. The GPU and Warp commands require the separate local setup and an idle qualified device. Check disk, RAM and device availability before each trial.

~~~bash
WEDGE_INTEGRATION=1 python -m pytest -q -rs @tests/scientific.txt
export WEDGE_GPU_PROOF="$trial/beads"
WEDGE_GPU_INTEGRATION=1 python -m pytest -q -rs @tests/scientific.txt tests/test_gpu_integration.py tests/test_stage4_controls.py
WEDGE_WARP_INTEGRATION=1 python -m pytest -q -rs @tests/scientific.txt tests/test_warp_integration.py
~~~

The [two-series recipe](mixed.md) needs the original deposit. Keep the methods, input identities, previews, attempts, resource observations and numerical reports. After inspection retain only required results and remove disposable copies. For ordinary failures use the [recovery guide](services.md#validation-and-recovery). Avoid dispatching a second copy while the original attempt is unresolved.

## Scope for future qualification

New detector preparations, other local alignment models, changed parameter ranges, additional conversion paths, different builds and other devices need their own controls. Automatic lossy conversions are disabled. Coupled AreTomo3 reconstruction, Warp reconstruction from original movie sums and IMOD reconstruction from supplied projections have different prerequisites. See the matrix before selecting one. CPU RELION support does not establish a GPU tomogram path. Metadata overhead for the full two-series run exceeded the planning target. The [breakdown](mixed.md#storage-and-timing-on-the-qualification-workstation) separates it from the generated metadata benchmark.
