# WedgeTomo 0.3.0 on Ubuntu

Start with the local queue. It needs Python, a private directory on a local disk and no administrator access. The optional laptop lab runs real Slurm with two disposable Linux accounts, two logical compute nodes and simulated GPU slots. It is isolated from the network. The scientific comparison uses real IMOD and RELION CPU programs on synthetic data.

| Goal | Start here |
|---|---|
| Try the CLI and disconnect from a running queue | [Standalone](#standalone) |
| Exercise scheduling and recovery on the Mac | [Install the offline guest](#install-the-offline-guest) |
| Replay a collision, a restart and selective recovery | [Two researchers](#two-researchers) |
| Verify geometry through both lanes | [Native CPU comparison](#native-cpu-comparison) |

The guest needs emulation time. It cannot qualify institutional access, distributed filesystems, physical GPUs, CUDA or performance. Run one guest at a time, at most two lightweight probes in total, and one reconstruction at a time with no competing work. The software package contains no credentials, VM images, wheels, native applications, source trees from third parties or private images.

## Standalone

Use a regular account on Ubuntu 24.04 amd64 with Python 3.12, venv, pip, tar and sha256sum available. On the development Mac use Python 3.13 and `shasum -a 256 -c` in place of `sha256sum -c`. Start with the archive and its external checksum in your current directory. Keep them together. Use a new directory outside existing projects.

```bash
set -e
umask 077
DIST=$PWD
D=$(mktemp -d)
sha256sum -c wedgetomo-0.3.0.tar.gz.sha256
tar xzf wedgetomo-0.3.0.tar.gz -C "$D"
PKG="$D/wedgetomo-0.3.0"
cd "$PKG"
sha256sum -c MANIFEST.sha256
python3 -m venv "$D/venv"
. "$D/venv/bin/activate"
python -m pip install -c requirements-tested.txt '.[test]'
python -m pip check
export WEDGE_HOME="$D/personal" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
wedge --version
python -I scripts/demo.py "$D/smoke" --smoke
python -I scripts/verify_transfer.py example "$D/restored-example"
```

Expect version 0.3.0, a successful rejection and retry smoke run, and a verified P1 transfer. The shipped example is the original synthetic calibration. Its old immutable attempt IDs and paths are historical evidence. Restore creates a new working copy. See the [project guide](docs/projects.md) for storage and portability.

Try a saved job with the master. The shell can disconnect immediately after enqueue. In a new terminal, activate the same environment and set WEDGE_HOME and P to the original paths.

```bash
P="$D/local"
wedge project create "$P"
printf '%s\n' '{"kind":"probe","parameters":{"delay_s":4}}' > "$D/job.json"
wedge job create "$P" "$D/job.json"
wedge master start "$P"
wedge master enqueue "$P" 1
wedge master status
wedge job status "$P" 1
wedge master stop
```

Wait for `wedge master status` to report offline and check the successful attempt and log. A normal stop drains admitted work and keeps any waiting requests for restart. For a controlled pause, multiple tasks and restart see the [CPU queue guide](docs/stages/stage-3/local-master.md). Back up projects before first enrollment. The new master and batch features opt a copy into schemas 4 and 5. Retain an earlier backup for rollback with older software.

```bash
python -m mypy
ruff check src tests scripts
ruff format --check src tests scripts
python -m pytest -q -rs
```

The default suite skips native integration. To include it, follow [the CPU build recipe](docs/ubuntu-cpu.md) with D and PKG from above. Activate `. "$D/cpu/cpu-env.sh"` and run `wedge doctor --measured`, `WEDGE_INTEGRATION=1 python -m pytest -q -rs` and `python -I scripts/stage3/p1.py "$D/calibration"`. The measured commands retain the earlier limited profile. The new scheduling exercise uses synthetic P1 only.

## Install the offline guest

These steps run on an arm64 Mac with UTM already installed. A fresh disposable Ubuntu Noble amd64 image has a 16 GiB overlay, two emulated CPUs, 3 GiB RAM, guest-local ext4 and only a loopback interface. Keep at least 12 GiB free on the Mac and allow extra room for optional builds. Do not connect the test guest to a network. Never reuse a private VM. Use the [lab setup](docs/stages/stage-3/slurm-lab.md#start-from-a-clean-image) from the extracted package through the first `bash /root/lab.sh status`. Keep the boot terminal open. In the console terminal preserve LAB, `wt_guest` and `wt_run` from that guide. Use the absolute path to your two release files as DIST and the extracted source root as PKG.

The host downloads exactly the listed CPython 3.12 Linux wheels from the configured Python index. Both sides check their pinned hashes. The guest's pip runs offline. Start with a fresh LAB and no previous installation. This includes test dependencies and the optional MPICH wheel for the native build.

```bash
cd "$PKG"
mkdir "$LAB/wheels"
sed -E 's,^[^ ]+  wheels/([^-]+)-([^-]+)-.*$,\1==\2,' scripts/stage3/guest-wheels.sha256 > "$LAB/versions.txt"
python3 -m pip download --disable-pip-version-check --no-deps --only-binary=:all: \
  --platform manylinux_2_28_x86_64 --platform manylinux2014_x86_64 \
  --implementation cp --python-version 3.12 --abi cp312 \
  -d "$LAB/wheels" -r "$LAB/versions.txt"
(cd "$LAB" && shasum -a 256 -c "$PKG/scripts/stage3/guest-wheels.sha256")
COPYFILE_DISABLE=1 tar cf "$LAB/wheels.tar" -C "$LAB" wheels
wt_guest put "$LAB/wheels.tar" /srv/wheels.tar
wt_guest put "$DIST/wedgetomo-0.3.0.tar.gz" /srv/wedgetomo-0.3.0.tar.gz
wt_guest put "$DIST/wedgetomo-0.3.0.tar.gz.sha256" /srv/wedgetomo-0.3.0.tar.gz.sha256
wt_guest put scripts/stage3/install.sh /srv/install.sh
wt_guest put scripts/stage3/researchers.py /root/researchers.py
wt_run 'chmod 644 /srv/wheels.tar /srv/wedgetomo-0.3.0.tar.gz /srv/wedgetomo-0.3.0.tar.gz.sha256 /srv/install.sh'
wt_run 'cd /home/wta; runuser -u wta -- bash /srv/install.sh'
wt_run 'cd /home/wtb; runuser -u wtb -- bash /srv/install.sh'
```

Each user gets a private source copy, venv and smoke project. Credentials stay inside the disposable guest. These test accounts have locked passwords. Use the following helper for short commands from the same Mac terminal.

```bash
wt_user() {
  case "$1" in wta|wtb) ;; *) return 2 ;; esac
  local body
  body=$(printf '%s\n' '. "$HOME/venv/bin/activate"' 'cd "$HOME/wedgetomo-0.3.0"' 'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1' "$2" | base64 | tr -d '\n')
  wt_run "cd /home/$1; echo $body | base64 -d | runuser -u $1 -- /bin/bash -seuo pipefail"
}
wt_user wta 'id; wedge --version; scontrol ping; sinfo -Nl'
wt_user wtb 'id; wedge --version; squeue --me -r'
```

The driver checks the guest marker and loopback before any test. It uses the guest console for coordination and runs each Wedge command and cross-account challenge with the correct unprivileged identity. Run it only in an otherwise idle lab.

## Two researchers

```bash
wt_run 'bash /root/lab.sh status'
wt_run 'python3 -I -u /root/researchers.py wedgetomo-0.3.0 trial1 --seed 71821'
wt_run 'squeue -ar; scontrol -od show nodes'
```

Read the final `verified` event. Researcher A submits a shuffled array, B submits one competing job and attempts to access A's private project and cancel its first task. Those attempts must be denied. A disconnects, restarts and keeps the original submission. B then cancels one selected pending task, exports and consumes a partial result, restarts and retries just the missing series with more memory. The checksum job reads the pinned bytes while another series runs. The driver checks accounting, worker intervals, output hashes, previous revision IDs and released resources. Observe the actual scheduling order. Slurm decides when B starts.

Use a new trial name for a repeat. Add `--tasks 100` for the longer A array. The [operator guide](docs/stages/stage-3/operator.md) gives individual preview, submit, status, cancellation, partial result, reset, retry and fixed placement commands. Check the original requests without starting another master.

```bash
wt_user wta 'wedge batch list "$HOME/trial1/project"'
wt_user wtb 'wedge batch list "$HOME/trial1/project"; cat "$HOME/trial1/export/snapshot.json"'
```

## Native CPU comparison

This optional build needs the exact inputs in the [CPU recipe](docs/ubuntu-cpu.md). Prepare them on the Mac. Set IMOD_HG to a separate, trusted Mercurial checkout containing the pinned IMOD revision. The CPU recipe gives the upstream clone command. Keep the original checkout read-only. Never stage private projects. Start in the extracted source root at the Mac console. For a long build, first stop the empty lab and start it again afterward. The guest compilers and development libraries were installed during provisioning.

```bash
wt_run 'bash /root/lab.sh stop'
mkdir "$LAB/native"
hg -R "$IMOD_HG" archive -r d671ba5cf0f4dd8d1017d997f0d138b56aeecac0 "$LAB/native/imod-src"
curl -fL https://codeload.github.com/3dem/relion/tar.gz/e7823d2650c1ee752f819f27ab173c1839a05b47 -o "$LAB/native/relion-source.tar.gz"
curl -fL https://codeload.github.com/DEShawResearch/random123/zip/refs/tags/v1.14.0 -o "$LAB/native/random123.zip"
cp "$LAB"/wheels/mpich-*.whl "$LAB/native/"
COPYFILE_DISABLE=1 tar cf "$LAB/native.tar" -C "$LAB" native
wt_guest put "$LAB/native.tar" /srv/native.tar
wt_run 'chmod 644 /srv/native.tar'
wt_user wta 'cd "$HOME"; tar xf /srv/native.tar --no-same-owner; bash wedgetomo-0.3.0/scripts/build_ubuntu_cpu.sh "$HOME/native" "$HOME/cpu" > build.log 2>&1; tail -15 build.log'
wt_run 'bash /root/lab.sh start two'
wt_user wta '. "$HOME/cpu/cpu-env.sh"; wedge doctor --measured; python -I scripts/stage3/p1.py "$HOME/p1" --slurm'
wt_user wta 'sacct -nP --array -u wta -o JobID,JobName%60,User,State,ExitCode,Start,End,NodeList,AllocTRES'
```

Check the four distinct output revision IDs and one shared alignment. The audit verifies 31 selected views and one excluded repeat, immutable digests, correction history, native orientations, contrast, scale and 12 known landmarks. All four outputs and all six comparisons must satisfy the [predeclared P1 bounds](evidence/M0/bounds.md). Use the summary, the two batch reports in `$HOME/p1` and independent accounting together. No refit or measured specimen is used here.

For a quiescent transfer within the guest, the P1 driver has already stopped its master. Use a new destination. Recheck published bytes and lineage without the original registry or native tools.

```bash
wt_user wta 'wedge project backup "$HOME/p1/project" "$HOME/p1-backup"'
wt_user wta 'export WEDGE_HOME="$HOME/other-registry"; wedge project restore "$HOME/p1-backup" "$HOME/restored"; python -I scripts/stage3/audit_p1.py "$HOME/restored" --slurm'
```

## Troubleshooting and teardown

- **Checksum or package mismatch.** Stop at the failing check. Preserve the old files. Verify the sibling checksum from its own directory and the internal manifest from the extracted root. The wheel list is relative to LAB on the Mac. Use a fresh path for retries. Upstream Ubuntu repository changes can require fresh qualification.
- **No response after submit or restart.** Use `batch list`, `batch status --history` and the [reconciliation procedure](docs/stages/stage-3/operator.md#when-status-is-uncertain). Keep the same installation, account and project path. A missing record can mean delayed accounting. An acknowledgement alone cannot authorize reset, replacement or resource release.
- **Failed replay.** Preserve the trial directory. Review `squeue -ar` and `sacct`, check both private masters with the corresponding WEDGE_HOME, then finish or cancel only the identified test work. Use `wt_user wta 'export WEDGE_HOME="$HOME/trial1/home"; wedge master status'` and repeat for wtb. A recovery start needs `wedge master start "$HOME/trial1/project"` under that same identity. Review unresolved attempts before reusing capacity. A fresh name avoids mixing evidence.
- **Missing CPU engine.** Inspect `/home/wta/build.log` and the hashes in the build directory. Activate the CPU environment before starting the master. Follow the precise pinned recipe. The probe replay is usable without these engines.
- **Busy lab.** The lab refuses teardown with pending work or live steps. Drain or cancel via the original master and confirm terminal state. Verify no work remains before stopping the cluster.

```bash
wt_run 'squeue -ar; scontrol -od show nodes'
wt_run 'bash /root/lab.sh stop'
wt_guest poweroff
```

Require zero allocated CPUs, memory and simulated GPUs, an empty queue, stopped services and a clean overlay check in the boot terminal. After shutdown preserve the whole private LAB if you need to resume. Never distribute it. A reboot requires starting the lab again. Keep the host settings and other VMs unchanged.
