#!/bin/bash
# This script is ONLY for the private, disposable WTLAB guest described in the guide.
# Keep administrative work separate from the unprivileged Wedge clients.
set -euo pipefail
export LC_ALL=C
umask 022
die() { echo "WTLAB: $*" >&2; exit 1; }
[[ $(uname -s) == Linux && $EUID == 0 && $(hostname -s) == wtlab &&
   $(cat /sys/block/vda/serial) == WTLAB && $(findmnt -n -o SOURCE /) == /dev/vda1 &&
   $(ls /sys/class/net) == lo ]] || die 'requires the isolated WTLAB Ubuntu guest'
. /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 24.04 ]] || die 'requires Ubuntu Noble'
[[ -x /usr/sbin/slurmd ]] || die 'install Slurm first'
cd /etc/slurm

accounting() {
    # AI_ADDRCONFIG in glibc requires a non-127 IPv4 address even on an
    # isolated loopback-only guest. TEST-NET-1 /32 creates no outside route.
    ip address replace 192.0.2.1/32 dev lo
    getent ahostsv4 wtlab >/dev/null || die 'check guest hostname and /etc/hosts'
    systemctl start slurmdbd
    for _ in {1..15}; do
        systemctl is-active --quiet slurmdbd || die 'inspect journalctl -u slurmdbd'
        if timeout 4 sacctmgr -n list cluster >/dev/null 2>&1; then return; fi
        sleep 1
    done
    die 'accounting did not respond'
}

prepare() {
    [[ ! -e slurm.conf && ! -e slurmdbd.conf && ! -e /etc/wt-lab ]] ||
        die 'use a fresh, unconfigured disposable guest'
    for user in wta wtb; do
        ! getent passwd "$user" >/dev/null || die "existing user $user"
    done
    systemctl disable --now slurmd slurmctld slurmdbd
    systemctl disable munge mariadb
    systemctl start munge mariadb
    for user in wta wtb; do
        useradd -m -s /bin/bash -U "$user"
        chmod 700 "/home/$user"
    done
    install -d -m 0750 -o slurm -g slurm /var/lib/slurm/wtlab /var/log/slurm
    install -d -m 0755 /var/spool/wtlab
    # The service UID authenticates on MariaDB's local Unix socket. No password file.
    mariadb <<'SQL'
CREATE DATABASE wt_acct;
CREATE USER 'slurm'@'localhost' IDENTIFIED VIA unix_socket;
GRANT ALL PRIVILEGES ON wt_acct.* TO 'slurm'@'localhost';
SQL
    cat >slurmdbd.conf <<'DBD'
AuthType=auth/munge
DbdHost=wtlab
DbdAddr=127.0.0.1
SlurmUser=slurm
PidFile=/run/slurmdbd/slurmdbd.pid
LogFile=/var/log/slurm/slurmdbd.log
StorageType=accounting_storage/mysql
StorageHost=localhost
StorageUser=slurm
StorageLoc=wt_acct
DBD
    chown slurm:slurm slurmdbd.conf
    chmod 600 slurmdbd.conf
    cat > /etc/systemd/system/wt-node@.service <<'UNIT'
[Unit]
Description=WTLAB logical compute node %i
After=munge.service slurmctld.service

[Service]
Type=simple
ExecStart=/usr/sbin/slurmd -D -N %i
LimitNOFILE=65536
LimitMEMLOCK=infinity
Delegate=yes
UNIT
    # sacctmgr needs to locate the DBD before the first controller start.
    cat >slurm.conf <<'BOOTSTRAP'
ClusterName=wtlab
SlurmctldHost=wtlab(127.0.0.1)
SlurmUser=slurm
AccountingStorageType=accounting_storage/slurmdbd
AccountingStorageHost=127.0.0.1
BOOTSTRAP
    systemctl daemon-reload
    accounting
    sacctmgr -i add cluster wtlab
    sacctmgr -i add account lab cluster=wtlab
    sacctmgr -i add user wta,wtb account=lab cluster=wtlab
    touch /etc/wt-lab
}

idle() {
    local jobs
    jobs=$(squeue --noheader --format='%i' --all)
    [[ -z $jobs ]] || die "unresolved jobs remain: $jobs"
    # Each cgroup v2 scope has a permanent "infinity" anchor. A job step
    # must never be mistaken for that system process.
    for pid in $(pgrep -x slurmstepd || :); do
        [[ $(tr '\0' ' ' <"/proc/$pid/cmdline") == "/usr/sbin/slurmstepd infinity " ]] &&
            grep -Eq '^0::/system.slice/wt[12]_slurmstepd.scope/system$' "/proc/$pid/cgroup" ||
            die 'wait for all running steps to exit'
    done
}

shutdown_lab() {
    if systemctl is-active --quiet slurmctld; then
        idle
        scontrol update NodeName=ALL State=DRAIN Reason=lab_shutdown
    else
        ! pgrep -x slurmd >/dev/null || die 'recover the controller and inspect jobs first'
        ! pgrep -x slurmstepd >/dev/null || die 'unverified step remains'
    fi
    systemctl stop wt-node@wt1 wt-node@wt2
    for unit in wt1_slurmstepd.scope wt2_slurmstepd.scope; do
        if systemctl is-active --quiet "$unit"; then systemctl stop "$unit"; fi
    done
    systemctl stop slurmctld
    systemctl stop slurmdbd
    systemctl stop mariadb munge
    if pgrep -x 'slurmd|slurmctld|slurmdbd|slurmstepd|munged|mariadbd' >/dev/null; then
        die 'service shutdown incomplete'
    fi
    ip address del 192.0.2.1/32 dev lo
    echo 'WTLAB services stopped'
}

start_lab() {
    local count cpus mem last
    case $1 in
        one) count=1; cpus=2; mem=1536; last=3 ;;
        two) count=2; cpus=1; mem=768; last=1 ;;
        *) die 'choose one or two hosts' ;;
    esac
    if pgrep -x 'slurmctld|slurmd|slurmstepd' >/dev/null; then
        die 'inspect and stop the current lab before changing layout'
    fi
    systemctl start munge mariadb
    accounting
    cat >slurm.conf <<'CONF'
ClusterName=wtlab
SlurmctldHost=wtlab(127.0.0.1)
SlurmUser=slurm
AuthType=auth/munge
SlurmctldPidFile=/run/slurmctld/slurmctld.pid
SlurmdPidFile=/run/wt-slurmd-%n.pid
SlurmdSpoolDir=/var/spool/wtlab/%n
StateSaveLocation=/var/lib/slurm/wtlab
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd-%n.log
ReturnToService=2
SlurmdTimeout=30
KillWait=3
MinJobAge=300
MaxArraySize=1001
SlurmdParameters=config_overrides
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SchedulerType=sched/backfill
SelectType=select/cons_tres
SelectTypeParameters=CR_CPU_Memory
AccountingStorageType=accounting_storage/slurmdbd
AccountingStorageHost=127.0.0.1
AccountingStorageEnforce=associations,limits
AccountingStorageTRES=gres/gpu
AccountingStoreFlags=job_comment
JobAcctGatherType=jobacct_gather/linux
JobAcctGatherFrequency=5
GresTypes=gpu
DefMemPerCPU=128
CONF
    : >gres.conf
    # Slurm requires character devices to track individual GRES indexes.
    # These private, inaccessible aliases all have the device number of /dev/null.
    install -d -m 0755 /run/wt-sim
    for n in $(seq 1 "$count"); do
        install -d -m 0755 "/var/spool/wtlab/wt$n"
        for i in $(seq 0 "$last"); do
            file="/run/wt-sim/wt$n-gpu$i"
            [[ -e $file ]] || mknod -m 000 "$file" c 1 3
            [[ ! -L $file && -c $file && $(stat -c '%t:%T' "$file") == 1:3 ]] ||
                die "unexpected simulated resource $file"
        done
        echo "NodeName=wt$n AutoDetect=off Name=gpu File=/run/wt-sim/wt$n-gpu[0-$last]" >>gres.conf
        echo "NodeName=wt$n NodeAddr=127.0.0.1 NodeHostname=wtlab Port=$((6820+n)) CPUs=$cpus RealMemory=$mem Gres=gpu:$((last+1)) State=UNKNOWN" >>slurm.conf
    done
    echo 'PartitionName=lab Nodes=ALL Default=YES MaxTime=02:00:00 State=UP' >>slurm.conf
    systemctl start slurmctld
    for n in $(seq 1 "$count"); do
        systemctl start "wt-node@wt$n"
    done
    for _ in {1..45}; do
        if [[ $(sinfo -N -h -o '%T' | grep -cx idle || :) -eq $count ]]; then
            scontrol show nodes -o
            sacctmgr -nP show assoc format=Cluster,Account,User
            return
        fi
        for node in $(sinfo -N -h -t drain -o '%N'); do
            if scontrol show node "$node" | grep -q 'Reason=lab_shutdown'; then
                scontrol update NodeName="$node" State=RESUME
            fi
        done
        sleep 1
    done
    sinfo -Nl
    die 'compute nodes did not register'
}

if [[ ${1:-} == prepare ]]; then prepare; exit; fi
[[ -f /etc/wt-lab ]] || die 'run prepare on a clean guest first'
case ${1:-} in
    start) start_lab "${2:-two}" ;;
    stop) shutdown_lab ;;
    status) scontrol ping; sinfo -Nl; squeue -ar; sacctmgr -nP show assoc format=Cluster,Account,User ;;
    *) die 'usage: lab.sh prepare | start [one|two] | status | stop' ;;
esac
