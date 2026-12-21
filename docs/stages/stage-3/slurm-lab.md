# A private Slurm lab on a Mac

This exercise uses the real Slurm controller, accounting database and compute daemons on one disposable Ubuntu 24.04 amd64 guest. The two logical nodes share one kernel and an ext4 filesystem. The lab can demonstrate placement and cancellation. It cannot qualify site networking, cross-host locking, device isolation, CUDA or performance. No lab account or cluster credentials are needed.

## Start from a clean image

Use a Mac with the UTM application already installed in /Applications, Apple clang, curl and Python 3.11 or later. The tested setup used QEMU 10.0.12 via UTM's frameworks, arm64 macOS 26.2 and CPython 3.13.9. This script relies on that UTM framework interface. It compiles two small launchers in the new private directory. It neither installs host services nor edits an existing VM. Use an owner-only directory on a local disk. Keep at least 12 GiB free. Check `df -h .`, `memory_pressure -Q` and `getconf _NPROCESSORS_ONLN` first. Allow 3 GiB plus emulator overhead. Run one guest at a time.

From the source root in the first terminal, choose a **new** path and keep this terminal open.

```bash
LAB=/private/tmp/wtlab-$(id -u)-$(date +%s)
echo "$LAB"
python3 -I scripts/stage3/guest.py "$LAB" create
python3 -I scripts/stage3/guest.py "$LAB" boot
```

The launcher verifies a [dated Ubuntu image](https://cloud-images.ubuntu.com/noble/20261215/), matching kernel and initrd against three pinned SHA-256 values, then boots a 16 GiB sparse overlay. The first boot expands only the overlay partition. QEMU uses TCG, two vCPUs, 3072 MiB, no network adapter, no host filesystem mount and two private Unix sockets. The serial console is an administrative shell in the guest. Keep the directory private. Never attach this test disk to a network. The optional guest services and generated authentication material stay inside the disposable image. Do not distribute it.

Wait for `WTLAB ready`. In a second terminal at the same source root set LAB to the path printed above. These functions send commands through the private console.

```bash
wt_guest() { python3 -I scripts/stage3/guest.py "$LAB" "$@"; }
wt_run() { printf '%s\n' "$1" | wt_guest run; }
wt_guest provision
wt_guest put scripts/stage3/lab.sh /root/lab.sh
wt_guest put scripts/stage3/check_lab.py /root/check_lab.py
wt_run 'bash /root/lab.sh prepare'
wt_run 'bash /root/lab.sh start two'
wt_run 'bash /root/lab.sh status'
```

Run provision, both transfers and prepare once on the new guest. The Mac downloads Ubuntu noble and noble-updates main and universe indexes from [the Ubuntu archive](https://archive.ubuntu.com/ubuntu/). APT verifies the signed Release metadata in the guest and chooses the exact package list. The host downloads up to two files at once and checks them against the indexes. Inspect `$LAB/packages.sha256` and APT's transcript. APT installs from the private file mirror with service startup suppressed during installation. This includes the compilers and libraries for the separate CPU recipe. Upstream updates can change package versions. Recheck all results after changes. A failed package download before the package tar was sent can be resumed with `wt_guest provision` against the same verified indexes.

Only the isolated guest accepts `lab.sh`. It requires the WTLAB virtual disk serial, host name wtlab, Ubuntu Noble, and only the loopback interface. It uses the distribution's Slurm 23.11.4 build with multiple-slurmd support. MUNGE and MariaDB start first. The slurm UID authenticates to its own database on the local socket. SlurmDBD starts before slurmctld. The two test users wta and wtb have locked passwords, separate UIDs, private homes and the same lab account and partition. Run commands through `runuser -u wta -- ...` or `runuser -u wtb -- ...`. Do not run Wedge as root. Both slurmd processes use the same physical hostname and different node names, ports, PID files and spool directories. Use SLURMD_NODENAME to distinguish them. The TEST-NET-1 address 192.0.2.1/32 on loopback satisfies address discovery. `ip route` should be empty.

## Exercise the scheduler directly

Use a quiet lab. These tests create unique folders under the two user homes, run cheap jobs and print commands, worker times in nanoseconds, scheduler states, assigned nodes, resource counters and final accounting. Each should end in PASS. Check the actual run order. A waiting smaller request has no guaranteed priority.

```bash
wt_run 'python3 -I -u /root/check_lab.py two'
wt_run 'python3 -I -u /root/check_lab.py array'
wt_run 'python3 -I -u /root/check_lab.py contention'
wt_run 'python3 -I -u /root/check_lab.py failure'
wt_run 'bash /root/lab.sh stop'
wt_run 'bash /root/lab.sh start one'
wt_run 'python3 -I -u /root/check_lab.py one'
wt_run 'python3 -I -u /root/check_lab.py array'
wt_run 'squeue -ar; sacct -X --array -nP -o JobID,User,State,Submit,Eligible,Start,End,NodeList,AllocTRES'
```

- Two hosts each advertise one CPU, 768 MiB and two simulated GPUs. A two-host allocation runs one step task per host. A request for four devices on one host must not start. The same applies to 2048 MiB on either host.
- A four-element array requests one simulated GPU per element at concurrency two. Check distinct IDs for overlapping workers on the same node. ID 0 on two separate logical hosts is expected.
- The smaller competing job must wait while the two slots are occupied. The other user cannot read private files or cancel the first user's running element. Check both return codes and the original task's eventual completion.
- The failure test stops one idle daemon, waits for DOWN, exercises a one-minute timeout, runs a job on the survivor, then restarts the missing node. Detection and terminal confirmation take longer than the nominal time limits.
- One host advertises two CPUs, 1536 MiB and four simulated devices. A whole-host request can run. A separate four-device allocation runs two simultaneous two-device steps. Check their disjoint SLURM_STEP_GPUS values and the empty CPU, memory and GRES counters afterward.

Allocation uses select/cons_tres with CR_CPU_Memory. The schedulable slots and memory are logical admission limits. Slurm uses linuxproc process tracking and task/none. Neither CPU affinity nor hard memory, file or GPU isolation is enforced. Every simulated GRES file is a mode 000 character device alias of /dev/null in the guest. CUDA_VISIBLE_DEVICES is a scheduler observation only. No physical GPU, vendor runtime, distributed reconstruction or MPI job is used. The optional PMIx plugin may log missing runtime warnings. This lab runs non-MPI tasks.

## Shutdown, recovery and teardown

```bash
wt_run 'bash /root/lab.sh stop'
wt_run 'ip -br address; systemctl is-active slurmctld slurmdbd mariadb munge wt-node@wt1 wt-node@wt2 || true'
wt_guest poweroff
```

Stop checks the queue and live steps before draining. It stops both compute daemons, their systemd scope anchors, the controller, accounting, database and MUNGE, then removes the temporary address. Wait for QEMU to exit and its `qemu-img check` in the first terminal. Boot the same LAB again and repeat `wt_run 'bash /root/lab.sh start two'` and status. Previous accounting survives. Rebooting does not automatically launch the test cluster. Stop and power off again when done. Keep the directory for later exercises or discard just this disposable directory after shutdown and copying any wanted results. Never remove a backing image while a guest uses it.

If status fails, inspect `wt_run 'systemctl --failed --no-pager; journalctl --no-pager -n 40 -u slurmdbd -u slurmctld -u wt-node@wt1 -u wt-node@wt2'`. For a lost console response inspect existing state before repeating a command. Use `scontrol show job JOBID`, `squeue -ar`, `sacct --array -j JOBID` and `scontrol -od show nodes` in the guest. Address the exact test identity only. A lost queue entry alone does not establish termination. A root shell in this disposable guest can inspect both users. It is outside the researcher isolation boundary.
