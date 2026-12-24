# Reconstruct on one local NVIDIA GPU

Use **imod.tilt-gpu** with the [fixed-alignment input](intake.md). It consumes the same selected projections as **imod.tilt**. The qualified operation is linear, unweighted, single-axis perpendicular reconstruction without CTF correction. It applies a retained global fit once or reads the aligned images directly. The CPU reference checks every voxel before publication. No silent fallback is allowed. Use **imod.tilt** explicitly for CPU work.

## Check this installation

Qualification is specific to the Ubuntu 26.04.1 WSL 2 workstation, a single RTX 2080 with 8192 MiB, driver 610.88, the 5.1.12 IMOD builds and the pinned CUDA and CUPTI libraries. The [build matrix](matrix.md) records the operation boundary. A different installation needs its own verification. The CLI checks the native launcher, its actual target, the IMOD parameter file, CUDA runtime, cuFFT, observer and profiling library. All software remains separately installed. No daemon or change to system GPU configuration is required.

On the qualified installation use an active WedgeTomo environment, the installed CPU tools and the following private build directory. The script requires a new destination. Reuse the same directory for subsequent jobs.

~~~bash
venv_bin=$(dirname "$(command -v wedge)")
source "$HOME/wedge-env.sh"
export PATH="$venv_bin:$PATH"
wedge --version
export WEDGE_CUPTI_ROOT="$HOME/miniforge3/envs/gpu-test/lib/python3.12/site-packages/nvidia/cuda_cupti"
export WEDGE_CUDA_ROOT="$HOME/miniforge3/envs/wedge-cuda/targets/x86_64-linux"
export WEDGE_TILT_LAUNCHER="$HOME/wedge-bin/tilt-gpu"
export WEDGE_TILT_WORKER="$HOME/imod-build/tilt-gpu"
base=$(mktemp -d "$HOME/wedge-calibration.XXXXXXXX")
bash scripts/stage4/build_profiler.sh "$base/profiler"
export WEDGE_GPU_PROFILER="$base/profiler/wedge-trace.so"
wedge science discover --profile imod.tilt-gpu
~~~

Confirm a verified installation and available device. Discovery and preview are observational. No attempt, reservation or CUDA context is created. An unavailable installation, unavailable device and a busy device have separate diagnostics. The scientific conversion status is independent. Keep inherited visibility settings. Empty, hidden, reordered, partial or ambiguous device selections are refused. The qualified single-board configuration accepts an unset CUDA visibility, ordinal 0 or the full visible physical UUID. The supervised child receives that UUID and uses logical device 0. IMOD uses **UseGPU 1** and **ActionIfGPUFails 2,2**. Production Slurm GPU launches remain outside this profile. Slurm resource probes simulate devices.

## Preview and run

Use a project containing a fitted or resampled alignment. Set **P** to the project directory, **SERIES** to the exact selected member and **ALIGNMENT** to its immutable revision. Use a new working directory for request files.

~~~bash
python - "$SERIES" "$ALIGNMENT" > request.json <<'PY'
import json, sys
print(json.dumps(dict(
    format="wedge.science-request/1", profile="imod.tilt-gpu",
    inputs=[dict(series=sys.argv[1], pins=dict(alignment=sys.argv[2]))],
    parameters=dict(thickness_px=64, ctf=False, dose_weight=False),
    timeout_s=300,
)))
PY
wedge science preview "$P" request.json > preview.json
python -m json.tool preview.json
receipt=$(python -c 'import json; print(json.load(open("preview.json"))["receipt"])')
wedge science execute "$P" request.json --expect "$receipt" > result.json
python -m json.tool result.json
~~~

Preview again if any input, selection, executable, visibility mask or device identity changes. The plan must be current when each attempt starts. A failed native attempt never publishes a scientific revision. Use the saved batch ID to inspect the log or request a targeted retry.

~~~bash
batch=$(python -c 'import json; print(json.load(open("result.json"))["batch"])')
wedge science status "$P" "$batch" --human
wedge science logs "$P" "$batch" "$SERIES"
~~~

## Queue multiple saved jobs

For local queueing use **--save** on execute before enrolling the project. Follow the [local master guide](../stage-3/local-master.md) for backup, the single-writer rule and an owner-only WEDGE_HOME. A master defaults to zero physical GPUs. The example allows a simultaneous CPU reconstruction. Use separate master homes when working on two projects.

~~~bash
wedge science execute "$P" request.json --expect "$receipt" --save > saved.json
job=$(python -c 'import json; print(json.load(open("saved.json"))["tasks"][0]["job"])')
batch=$(python -c 'import json; print(json.load(open("saved.json"))["batch"])')
wedge master start "$P" --gpus 1 --cpus 2 --max-tasks 2 --memory-mib 3072
wedge master enqueue "$P" "$job"
wedge master status
~~~

Inspect the ticket, reserved memory, GPU count and any deferral. A queued GPU request retains its original ticket during temporary contention. Unrelated CPU work can proceed within the task, thread and memory limits. Once the requests are terminal, stop the master and wait for its status to report offline. Run the following resume step to publish the result collection from completed tasks.

~~~bash
wedge master stop
wedge master status
wedge science resume "$P" "$batch"
~~~

Use **wedge plan-resources** for a static plan. Set the task engine to **imod.tilt-gpu**, memory_mib to at least 1536 and gpus to 1. The local budget must include one GPU. The plan reports a concurrency ceiling of one and simulated_gpus false. The job reservation also requires 2048 MiB of device memory and 1024 MiB of headroom each on host and device. Startup checks free disk space and host memory pressure. A lower enqueue memory value cannot reduce the profile minimum. Resource accounting is admission control. Sampling cannot prevent every transient memory spike.

## Evidence and recovery

Admission checks the model, memory capacity, driver and both device indices. A
different board profile remains ineligible even when the requested geometry
can be converted. Recheck these fields when importing a direct reconstruction
or a result set. Both routes also check the native log, including view angles
in order, input and output dimensions, sampling and GPU mode. A contradictory
CPU fallback message invalidates a result even with a valid kernel trace.

The supervisor records its wall-clock interval and a separate monotonic
duration. The two must agree within 5 ms plus 0.1% of the duration for clock
resolution, scheduling and drift. The interval must fit the request timeout.
Samples reporting a worker must fall inside the ownership interval. A
per-process memory measurement cannot exceed the concurrent board total.
Earlier experimental captures without those timing fields need a new run to
qualify. Offline checks establish consistency. Use the original snapshot
checksum to verify a specific publication.

The trace records allocation and release events in nanoseconds. WedgeTomo
orders them by time, pairs releases with outstanding allocations of the same
size and checks the reservation against the peak. At equal timestamps it
counts allocations first for the peak and uses the final balance for worker
observations. A worker seen only after a release and before the next
allocation cannot establish GPU use. Every kernel must run entirely while
the balance is positive. A kernel may end at the final release. The IMOD log
must also agree with the input and output headers and contain a single
affirmative GPU mode without any fallback warning.

For the fixed IMOD mode, readback recomputes the padded row length, load
size, CPU buffers and GPU array dimensions. The native GPU message rounds
logical storage to the nearest MiB. A small case can print zero while the
trace shows the real pitched allocation, both Fourier buffers and other
device memory. The trace must show enough live storage and the correct
sequence of forward transforms, radial filters, inverse transforms and
backprojections. Predicted edge and interior launches depend on the
projection angles, detector width and map depth. Activity buffers may reach
the profiler out of order. The check uses each kernel's device timestamps.

The qualified driver uses a 512-byte row pitch. Readback checks the complete
single-precision cuFFT function names, buffer sizes and release order for the
observed plans. Other plans and runtime allocations need separate qualification.
On a partial transfer, readback compares the native log to any surviving
projections and volume, including IMOD's section order when computing the mean.
It checks both scaling suggestions against the recorded density range. Omitted
files remain unresolved even if those comparisons pass.

A native run can finish successfully and still fail the numerical check.
In particular, some high-frequency images show larger CPU and GPU differences
at the last detector column, where the two interpolation paths use different
boundary rules. WedgeTomo retains the failed attempt and its evidence. No
result is published. Keep the CPU control and inspect the reported peak and
RMS errors before changing a processing choice.

Inspect **gpu.json**, **kernels.cuda.gz**, **tilt.log**, **tilt.in**, the exact projection stack, native perpendicular map and canonical volume in the successful job. The observer checks the session leader, supervisor, start ticks and executable identity against the process holding the WSL GPU character device. That worker must hold the device during the traced allocation interval. NVML must return valid board and process observations. Any reported compute PID must belong to the same worker. It also checks CUDA activity from that process, including the physical UUID, allocation interval, dropped events and filtering and backprojection kernels. Board peak is the highest observed total occupancy including display use. WDDM may omit a worker from a successful process query, even during an active allocation. **nvml_worker_state** distinguishes **observed** from **omitted**. The published table retains the actual driver response. **process_nvml_peak_bytes** is null when no process byte count was available. On this host, monitoring cannot rule out unrelated external programs that the driver omits. An NVML call failure, missing kernel device observation or missing operation evidence prevents publication. Transfers reread the trace, worker, timings and memory accounting without requiring an installed GPU. device_allocation_peak_bytes measures the high-water mark of tracked CUDA allocations. These measurements have different scopes. Memory totals and kernel counts alone cannot establish physical correctness.

A private directory **~/.wedgetomo-devices** in the account's system home coordinates projects sharing the device under that user. Each physical UUID has a file lock and an outstanding ownership record. The supervisor and native process inherit the lock. A new master checks interrupted attempts and verifies the process tree and fresh device observations before releasing a claim. After any stop request or forced termination of a launched worker, the owner holds the reservation for 15 seconds from verified exit and then checks for three clear samples. This includes a worker that exits naturally before receiving the stop signal. If a stop arrives during the three observations, the check discards those observations and starts again after the clearance interval. A cancellation after device release still prevents a pending publication and leaves the completed device record intact. If recovery reports that accounting is still settling, repeat reconciliation after that interval. After the attempt lock is released and the process tree has been verified empty, **pending_gpu** in master status identifies jobs that still need device reconciliation. In this state CPU work can proceed and the master can stop. The affected attempts remain unresolved. Restore visibility of the original device and restart the owning master to complete recovery. Never delete a pending record or infer completion from an idle GPU graph. Failed attempts retain the supervisor events and any available samples under **runs/ATTEMPT.processes**.

For standalone recovery, use the affected project's commands after the worker exits. Never retry successful siblings.

~~~bash
wedge science reconcile "$P" "$batch" "$SERIES"
wedge science retry "$P" "$batch" --only "$SERIES"
~~~

## Repeat the controls

Read the [scientific review boundaries](../SCIENTIFIC_REVIEW_BOUNDARIES.md) and [test selection](qualification.md#repeat-the-checks) first. Run from the extracted source root with a clean test installation. Set WEDGE_GPU_PROOF to the existing [P1 CPU demonstration](baseline.md) directory containing summary.json, input and project. Run the opt-in cases only on an idle qualified device. The tests create disposable projects and exercise controlled errors and loss of observations.

~~~bash
python -m pytest -q @tests/scientific.txt tests/test_local_gpu.py
WEDGE_GPU_INTEGRATION=1 python -m pytest -q @tests/scientific.txt tests/test_gpu_integration.py tests/test_stage4_controls.py
~~~
