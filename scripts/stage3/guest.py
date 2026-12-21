"""Control one offline Ubuntu lab through QEMU's private Unix sockets."""

import argparse
import base64
import contextlib
import fcntl
import hashlib
import os
import re
import resource
import secrets
import shlex
import shutil
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

MEDIA = "noble-server-cloudimg-amd64"
IMAGE = MEDIA + ".img"
FILES = {
    IMAGE: "8b30889c4dd7210ebb9a875fb57ea0a678064afcbeea2c73fc921352dacf8757",
    MEDIA
    + "-initrd-generic": "0b16dcd0caa974e76c0cf3db6f8a0e94bcc3a68bd2f1f7672b52e249a706800a",
    MEDIA
    + "-vmlinuz-generic": "83c9ad01c3198d234cdf451e416bb10f969c369b04855be1b5bcf9133b0c13cd",
}
CLOUD = "https://cloud-images.ubuntu.com/noble/20261215/"
UTM = Path("/Applications/UTM.app/Contents")
RUNNER = """
extern void qemu_init(int, char **);
extern int qemu_main_loop(void);
extern void qemu_cleanup(int);
int main(int argc, char **argv) {
    qemu_init(argc, argv);
    int result = qemu_main_loop();
    qemu_cleanup(result);
    return result;
}
"""
IMG = """
#include <dlfcn.h>
#include <stdio.h>
int main(int argc, char **argv) {
    void *handle=dlopen("/Applications/UTM.app/Contents/Frameworks/qemu-img.framework/qemu-img",RTLD_NOW|RTLD_GLOBAL);
    if(!handle) {fprintf(stderr,"%s\\n",dlerror());return 1;}
    int (*run)(int,char **)=dlsym(handle,"main");
    return run ? run(argc,argv) : 2;
}
"""
INIT = """test "$(cat /sys/block/vda/serial)" = WTLAB
test -z "$(ls /sys/class/net | grep -v '^lo$')"
mount -o remount,rw /
growpart /dev/vda 1
resize2fs /dev/vda1
echo wtlab > /etc/hostname
hostname wtlab
echo '127.0.1.1 wtlab' >> /etc/hosts
touch /etc/cloud/cloud-init.disabled
cat > /etc/systemd/system/wedge-console.service <<'UNIT'
[Unit]
Description=Private WTLAB serial console
After=local-fs.target
Conflicts=serial-getty@ttyS0.service
[Service]
ExecStart=/bin/bash --noprofile --norc -c "stty -echo; echo WTBOOTREADY; exec /bin/bash --noprofile --norc /dev/stdin"
StandardInput=tty-force
StandardOutput=tty
StandardError=tty
TTYPath=/dev/ttyS0
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
ln -s ../wedge-console.service /etc/systemd/system/multi-user.target.wants/wedge-console.service
sync
"""
PORT = "/dev/virtio-ports/org.wedge.transfer"


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def verify_media():
    for name, expected in FILES.items():
        p = Path(name)
        if p.is_symlink() or not p.is_file() or sha(p) != expected:
            raise ValueError("missing or incorrect Ubuntu file: " + name)


def fetch(url, dest):
    print("Fetching", url, flush=True)
    subprocess.run(
        [
            "curl",
            "-q",
            "--proto",
            "=https",
            "--retry",
            "3",
            "--retry-all-errors",
            "--connect-timeout",
            "20",
            "--max-time",
            "300",
            "-fsSL",
            url,
            "-o",
            str(dest),
        ],
        check=True,
    )


def create():
    if shutil.disk_usage(".").free < 12 * 1024**3:
        raise ValueError("allow 12 GiB free space for this lab")
    if not UTM.is_dir():
        raise ValueError("expected the tested macOS UTM installation")
    for name in FILES:
        fetch(CLOUD + ("" if name == IMAGE else "unpacked/") + name, Path(name))
        Path(name).chmod(0o400)
    verify_media()
    frameworks = str(UTM / "Frameworks")
    for tool, code, flags in [
        ("qemu", RUNNER, ["-F", frameworks, "-framework", "qemu-x86_64-softmmu"]),
        ("qimg", IMG, []),
    ]:
        subprocess.run(
            ["clang", "-x", "c", "-", f"-Wl,-rpath,{frameworks}", *flags, "-o", tool],
            text=True,
            input=code,
            check=True,
        )
        subprocess.run(["./" + tool, "--version"], check=True)
    subprocess.run(
        [
            "./qimg",
            "create",
            "-f",
            "qcow2",
            "-F",
            "qcow2",
            "-b",
            IMAGE,
            "lab.qcow2",
            "16G",
        ],
        check=True,
    )
    Path("WTLAB").write_text("WTLAB 1\n")


def connect(name, timeout=3600):
    client = socket.socket(socket.AF_UNIX)
    client.settimeout(timeout)
    client.connect(name)
    return client


def raw(line):
    with connect("console") as client:
        client.sendall((line + "\n").encode())
        time.sleep(0.35)


def quote_path(value):
    if not re.fullmatch(r"/[A-Za-z0-9_./+-]+", value) or ".." in value.split("/"):
        raise ValueError("expected a simple absolute guest path")
    return shlex.quote(value)


def command(line, upload=None, download=None, quiet=False):
    """Keep large files off the terminal and verify both sides of every copy."""
    token = secrets.token_hex(16).encode()
    with contextlib.ExitStack() as stack:
        lock = stack.enter_context(Path("client.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        client = stack.enter_context(connect("console"))
        if upload or download:
            pipe = stack.enter_context(connect("stream", 120))
            time.sleep(0.4)
        client.sendall(line.encode() + b"; printf '\\n" + token + b"=%d\\n' $?\n")
        if upload:
            with upload.open("rb") as source:
                while data := source.read(262144):
                    pipe.sendall(data)
        answers = []
        received = False
        stream = stack.enter_context(client.makefile("rb"))
        for part in stream:
            part = part.replace(b"\r", b"")
            if part.startswith(token + b"="):
                status = int(part.split(b"=")[1])
                if status:
                    raise ValueError(f"guest command exited {status}")
                if download and not received:
                    raise ValueError("missing download")
                return "".join(answers)
            text = part.decode(errors="replace")
            if not quiet:
                print(text, end="", flush=True)
            answers.append(text)
            if download and (
                match := re.fullmatch(rb"TRANSFER (\d+) ([a-f0-9]{64})\n", part)
            ):
                remaining = int(match[1])
                if remaining > shutil.disk_usage(download.parent).free:
                    raise ValueError("insufficient space for download")
                with download.open("xb") as out:
                    while remaining:
                        block = pipe.recv(min(remaining, 262144))
                        if not block:
                            raise ValueError("incomplete transfer")
                        out.write(block)
                        remaining -= len(block)
                if sha(download) != match[2].decode():
                    raise ValueError("transfer digest mismatch")
                received = True
    raise ValueError("console lost, inspect state before retrying")


def put(path, dest):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("expected a nonempty regular file")
    name = quote_path(dest)
    command(
        f"(umask 077; set -C; head -c {path.stat().st_size} {PORT} > {name} && echo '{sha(path)}  {name}' | sha256sum -c -)",
        upload=path,
    )


def get(src, path):
    if path.exists() or path.is_symlink():
        raise ValueError("choose a new output path")
    name = quote_path(src)
    command(
        f"test -f {name} && echo TRANSFER $(stat -c %s {name}) $(sha256sum {name} | cut -d' ' -f1) && cat {name} > {PORT}",
        download=path,
    )


def script(body, quiet=False):
    data = base64.b64encode(body.encode()).decode()
    if not data or len(data) > 3400:
        raise ValueError("send a short command, or use put for a longer script")
    return command(f"echo {data} | base64 -d | /bin/bash -seuo pipefail", quiet=quiet)


def boot():
    with Path("boot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_media()
        fresh = not Path("initialized").exists()
        extra = " init=/bin/bash" if fresh else ""
        options = [
            "./qemu",
            "-L",
            str(UTM / "Resources/qemu"),
            "-machine",
            "pc,accel=tcg",
            "-cpu",
            "max",
            "-m",
            "3072",
            "-smp",
            "2",
            "-display",
            "none",
            "-nodefaults",
            "-monitor",
            "none",
            "-nic",
            "none",
            "-no-reboot",
            "-chardev",
            "socket,id=con,path=console,server=on,wait=off,logfile=console.log",
            "-serial",
            "chardev:con",
            "-kernel",
            MEDIA + "-vmlinuz-generic",
            "-initrd",
            MEDIA + "-initrd-generic",
            "-append",
            "console=ttyS0 root=/dev/vda1 rw panic=3 quiet hostname=wtlab systemd.show_status=no systemd.mask=serial-getty@ttyS0.service systemd.mask=systemd-networkd-wait-online.service"
            + extra,
            "-drive",
            "file=lab.qcow2,if=none,id=osroot,format=qcow2",
            "-device",
            "virtio-blk-pci,drive=osroot,serial=WTLAB",
            "-device",
            "virtio-serial-pci,id=sio",
            "-chardev",
            "socket,id=exchange,path=stream,server=on,wait=off",
            "-device",
            "virtserialport,chardev=exchange,name=org.wedge.transfer",
        ]
        log = Path("console.log")
        if log.exists():
            log.rename(f"console-{time.time_ns()}.log")
        start = time.monotonic()
        vm = subprocess.Popen(options, start_new_session=True)

        def wait_for(message):
            while time.monotonic() - start < 200 and vm.poll() is None:
                if log.exists() and message in log.read_bytes():
                    return
                time.sleep(0.5)
            raise ValueError(f"inspect console.log, no {message!r}")

        try:
            if fresh:
                wait_for(b"root@wtlab:/#")
                raw('stty -echo; PS1=""; set +o emacs; set +o vi; export TERM=dumb')
                script(INIT)
                Path("initialized").touch(exist_ok=False)
                raw("exec /sbin/init")
            wait_for(b"WTBOOTREADY")
            script("hostname; ip -br a; df -h /; free -m")
            print(
                "WTLAB ready. Use another terminal for commands and poweroff.",
                flush=True,
            )
        finally:
            while vm.poll() is None:
                try:
                    vm.wait()
                except KeyboardInterrupt:
                    print(
                        "Use the poweroff command in a second terminal for a clean shutdown.",
                        flush=True,
                    )
            print(
                f"exit={vm.returncode} elapsed_s={time.monotonic() - start:.1f} peak_rss_bytes={resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}"
            )
        if vm.returncode:
            raise SystemExit(vm.returncode)
        verify_media()
        subprocess.run(["./qimg", "check", "lab.qcow2"], check=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    sub = parser.add_subparsers(dest="mode", required=True)
    for cmd in ("create", "boot", "poweroff", "provision", "run"):
        sub.add_parser(cmd)
    add = sub.add_parser("put")
    add.add_argument("local", type=Path)
    add.add_argument("remote")
    read = sub.add_parser("get")
    read.add_argument("remote")
    read.add_argument("local", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if hasattr(args, "local"):
        path = args.local.absolute()
    if args.mode == "create":
        directory.mkdir(mode=0o700)
    os.chdir(directory)
    here = directory.stat()
    if (
        not stat.S_ISDIR(here.st_mode)
        or here.st_uid != os.getuid()
        or here.st_mode & 0o077
    ):
        raise ValueError("use a private directory you own")
    if args.mode == "create":
        create()
        return
    if Path("WTLAB").read_text() != "WTLAB 1\n":
        raise ValueError("unrecognized lab directory")
    if args.mode == "boot":
        boot()
    elif args.mode == "poweroff":
        script(
            "if [ -f /etc/wt-lab ] && systemctl is-active --quiet slurmctld; then echo 'Stop the lab first' >&2; exit 1; fi; sync"
        )
        raw("systemctl poweroff --no-block && exit")
    elif args.mode == "put":
        put(path, args.remote)
    elif args.mode == "get":
        get(args.remote, path)
    elif args.mode == "run":
        script(sys.stdin.read())
    elif args.mode == "provision":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from provision import install

        install(script, put, fetch, sha)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
