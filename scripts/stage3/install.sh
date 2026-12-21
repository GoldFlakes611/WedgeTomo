#!/bin/bash
# Fresh offline installation for one unprivileged WTLAB account.
set -euo pipefail
umask 077
user=$(id -un)
if ! [[ "$user" =~ ^wt[ab]$ && "$EUID" != 0 && "$(hostname)" == wtlab &&
        "$(cat /sys/block/vda/serial)" == WTLAB && "$HOME" == "/home/$user" &&
        "$(ls /sys/class/net)" == lo ]]; then
    echo 'Run as wta or wtb inside the disposable lab only.' >&2
    exit 2
fi
pkg=wedgetomo-0.3.0
cd /srv
sha256sum -c "$pkg.tar.gz.sha256"
cd "$HOME"
for path in "$pkg" venv wheels; do
    if [[ -e "$path" || -L "$path" ]]; then
        echo "Choose a fresh test account. $HOME/$path already exists." >&2
        exit 1
    fi
done
tar xf "/srv/$pkg.tar.gz" --no-same-owner
(cd "$pkg" && sha256sum --quiet -c MANIFEST.sha256)
tar xf /srv/wheels.tar --no-same-owner
sha256sum --quiet -c "$pkg/scripts/stage3/guest-wheels.sha256"
test "$(find wheels -type f | wc -l)" = "$(wc -l < "$pkg/scripts/stage3/guest-wheels.sha256")"
test -z "$(find wheels -mindepth 1 ! -type f -print -quit)"
python3 -m venv "$HOME/venv"
. "$HOME/venv/bin/activate"
export PIP_NO_INDEX=1 PIP_FIND_LINKS="$HOME/wheels"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$pkg"
python -m pip install --no-compile -c requirements-tested.txt '.[test]'
python -m pip check
wedge --version
python -I scripts/demo.py "$HOME/installation-smoke" --smoke
