"""Stage a small Ubuntu file mirror for an offline WTLAB guest. APT verifies signatures."""

import lzma
import re
import shlex
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote

ARCHIVE = "https://archive.ubuntu.com/ubuntu/"
PACKAGES = """slurm-client slurmctld slurmd slurmdbd munge mariadb-server mariadb-client slurm-wlm-basic-plugins
build-essential gfortran cmake ninja-build tcsh csh libfftw3-dev libtiff-dev libjpeg-dev libpng-dev libblas-dev liblapack-dev zlib1g-dev python3-venv unzip"""
GUARD = """test "$(cat /sys/block/vda/serial)" = WTLAB
test "$(hostname -s)" = wtlab
test "$(ls /sys/class/net)" = lo
test -e /etc/cloud/cloud-init.disabled
test ! -e /etc/wt-lab
"""
INDEXES = (
    GUARD
    + """
test -f /etc/apt/sources.list.d/ubuntu.sources
test ! -e /srv/wt-mirror
mkdir /srv/wt-mirror
tar xf /root/indices.tar -C /srv/wt-mirror
chmod -R a+rX /srv/wt-mirror
mv /etc/apt/sources.list.d/ubuntu.sources /root/ubuntu.sources
cat >/etc/apt/sources.list <<'APT'
deb [by-hash=no] file:/srv/wt-mirror noble main universe
deb [by-hash=no] file:/srv/wt-mirror noble-updates main universe
APT
cat >/etc/apt/apt.conf.d/91-lab <<'APT'
Acquire::Languages "none";
Acquire::IndexTargets::deb::DEP-11::DefaultEnabled "false";
Acquire::IndexTargets::deb::CNF::DefaultEnabled "false";
APT
apt-get -q update --error-on=any
"""
)
INSTALL = (
    GUARD
    + """
tar xf /root/packages.tar -C /srv/wt-mirror
chmod -R a+rX /srv/wt-mirror/pool
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l
test ! -e /usr/sbin/policy-rc.d
printf '#!/bin/sh\\nexit 101\\n' > /usr/sbin/policy-rc.d
chmod 755 /usr/sbin/policy-rc.d
trap 'rm -f /usr/sbin/policy-rc.d' EXIT
apt-get -q --no-install-recommends -y -o Dpkg::Use-Pty=0 install """
    + " ".join(PACKAGES.split())
    + """
systemctl disable slurmd slurmctld slurmdbd
dpkg-query -W slurm-client slurmctld slurmd slurmdbd munge mariadb-server
slurmd -V
slurmd -C
df -h /
"""
)


def archive(name, files):
    with tarfile.open(name, "x") as out:
        for p in sorted(files):
            if p.is_symlink() or not p.is_file():
                raise ValueError(f"invalid mirror file: {p}")
            out.add(p, arcname=p.as_posix(), recursive=False)


def index_files(fetch, sha):
    for release in ("noble", "noble-updates"):
        base = Path("dists") / release
        base.mkdir(parents=True, exist_ok=True)
        signed = base / "InRelease"
        fetch(ARCHIVE + str(signed), signed)
        yield signed
        for component in ("main", "universe"):
            suffix = f"{component}/binary-amd64/Packages.xz"
            path = base / suffix
            path.parent.mkdir(parents=True, exist_ok=True)
            expected = next(
                row.split()[0]
                for row in signed.read_text().splitlines()
                if row.endswith(" " + suffix) and len(row.split()[0]) == 64
            )
            fetch(ARCHIVE + str(path), path)
            if sha(path) != expected:
                fetch(ARCHIVE + str(path.parent) + "/by-hash/SHA256/" + expected, path)
            if sha(path) != expected:
                raise ValueError(f"index changed while downloading: {path}")
            yield path


def parse_requests(lines):
    names = set()
    for line in lines.splitlines():
        if not line.startswith("'file:/srv/wt-mirror/"):
            continue
        name = unquote(shlex.split(line)[0].removeprefix("file:/srv/wt-mirror/"))
        if (
            not re.fullmatch(r"pool/(main|universe)/[A-Za-z0-9_./+~:-]+\.deb", name)
            or str(Path(name)) != name
            or ".." in name
        ):
            raise ValueError("invalid package path from guest")
        names.add(name)
    if not names:
        raise ValueError("empty package list")
    return names


def package_hashes(names, indices):
    found = {}
    for path in indices:
        if path.suffix != ".xz":
            continue
        with lzma.open(path, "rt", errors="replace") as index:
            name = None
            for line in index:
                if line.startswith("Filename: "):
                    name = line[10:].strip()
                elif line.startswith("SHA256: ") and name in names:
                    digest = line[8:].strip()
                    if (
                        not re.fullmatch("[0-9a-f]{64}", digest)
                        or found.setdefault(name, digest) != digest
                    ):
                        raise ValueError("ambiguous package digest")
                elif not line.strip():
                    name = None
    if found.keys() != names:
        raise ValueError("package absent from checked indexes")
    return found


def install(script, put, fetch, sha):
    """Use only vendor packages chosen by the disposable guest's signed APT indexes."""
    index_tar = Path("indices.tar")
    if index_tar.exists():
        # Resume interrupted downloads only with the same indexes a guest verified.
        indices = sorted(Path("dists").glob("*/InRelease")) + sorted(
            Path("dists").glob("*/*/binary-amd64/Packages.xz")
        )
        if len(indices) != 6 or any(p.is_symlink() for p in indices):
            raise ValueError("incomplete index cache")
        script(
            GUARD
            + "test ! -f /root/packages.tar; cd /srv/wt-mirror; sha256sum -c - <<'END'\n"
            + "".join(f"{sha(p)}  {p}\n" for p in [index_tar, *indices]).replace(
                "  indices.tar\n", "  /root/indices.tar\n"
            )
            + "END\napt-get -q update --error-on=any"
        )
    else:
        script(GUARD + "test ! -e /srv/wt-mirror; df -h /")
        indices = list(index_files(fetch, sha))
        archive("indices.tar", indices)
        put(index_tar, "/root/indices.tar")
        script(INDEXES)
    request = script(
        GUARD
        + "apt-get --print-uris --no-install-recommends -y install "
        + " ".join(PACKAGES.split()),
        quiet=True,
    )
    hashes = package_hashes(parse_requests(request), indices)

    def download(name):
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_symlink() or any(p.is_symlink() for p in path.parents):
            raise ValueError("unsafe cache link")
        if not path.is_file() or sha(path) != hashes[name]:
            fetch(ARCHIVE + name, path)
        if sha(path) != hashes[name]:
            raise ValueError(f"incorrect package digest: {name}")
        return path

    with ThreadPoolExecutor(max_workers=2) as pool:
        packages = list(pool.map(download, sorted(hashes)))
    archive("packages.tar", packages)
    Path("packages.sha256").write_text(
        "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes))
    )
    put(Path("packages.tar"), "/root/packages.tar")
    script(INSTALL)
