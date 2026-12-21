#!/usr/bin/env bash
# Build only the WedgeTomo CPU commands, from separate pinned inputs, as a user.
# Usage and prerequisites are in docs/ubuntu-cpu.md.
set -euo pipefail
umask 077
if [[ $# != 2 || $(uname -sm) != "Linux x86_64" || $(id -u) == 0 ]]; then
    echo 'Run as an unprivileged Ubuntu amd64 user. Supply INPUT_DIRECTORY NEW_BUILD_DIRECTORY.' >&2
    exit 2
fi
inputs=$(realpath -e -- "$1")
build=$(realpath -m -- "$2")
if [[ -e "$2" || -L "$2" || ! $build =~ ^/[A-Za-z0-9_.+/-]+$ || "$build/" == "$inputs/"* ]]; then
    echo 'Use a fresh build path without spaces, outside the input directory.' >&2
    exit 2
fi
for program in gcc g++ gfortran make tcsh python3 cmake ninja unzip tar ldd sha256sum; do
    command -v "$program" >/dev/null || { echo "Missing $program" >&2; exit 2; }
done
rev=e7823d2650c1ee752f819f27ab173c1839a05b47
mpi=mpich-5.0.2-py3-none-manylinux_2_28_x86_64.whl
(
    cd "$inputs"
    sha256sum --check - <<'CHECKS'
fbd979d27d2b2f7672e975f8be00ce99ba07e4215afc37c6e0345fe3fe451c20  relion-source.tar.gz
65583398d24067bf8c3d9541d625866540cc94a6cf1a4c8ef8fe31b7cf0e04a4  random123.zip
8fed465ebff269ea2ebac179a25de02671ddf8df476e0f115be089015015cfd4  mpich-5.0.2-py3-none-manylinux_2_28_x86_64.whl
CHECKS
)
mkdir -- "$build"
cd "$build"
# Only the private copy is ever modified. Reject unexpected source contents.
cp -R -- "$inputs/imod-src" .
python3 -I - <<'PY'
import hashlib
from pathlib import Path

root = Path("imod-src")
if root.is_symlink() or not root.is_dir():
    raise SystemExit("Expected a Mercurial export directory")
digest = hashlib.sha256()
for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
    if path.is_symlink() or not (path.is_file() or path.is_dir()):
        raise SystemExit("Unexpected IMOD source file type")
    if path.is_dir() or path == root / ".hg_archival.txt":
        continue
    digest.update(path.relative_to(root).as_posix().encode() + b"\0")
    digest.update(hashlib.sha256(path.read_bytes()).digest())
print("IMOD source SHA-256", digest.hexdigest())
if digest.hexdigest() != "4b2793262335ac8690ad5d67ce3eee69ae0b35aa70cb834256e4403716c62b98":
    raise SystemExit("Expected pristine IMOD_5-1-12 export, d671ba5cf0f4")
PY
unset CUDA_DIR IMOD_DIR IMOD_USE_GPU IMOD_USE_GPU2
export LC_ALL=C OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$build/imod/bin" "$build/cc"
ln -s "$(command -v gcc)" "$build/cc/cc"
ln -s "$(command -v g++)" "$build/cc/c++"
ln -s "$(command -v cpp)" "$build/cc/cpp"
export PATH="$build/cc:$PATH"
(
    cd imod-src
    test "$(cat .version)" = 5.1.12
    # Omit Qt version checks and GUI configuration in the pinned build script.
    cp setup2 setup2.original
    sed -e '378c set qtVersion = 4' -e '381c set subVersion = 0' \
        -e '846,1105c set qt_libs = ""' setup2.original >setup2
    # Initialize unused previous MINX fields as well as the fields set by putimageref.
    file=libimod/imodel_fwrap.c
    test "$(grep -cF 'sImod->refImage = (IrefImage *) malloc (sizeof(IrefImage));' "$file")" = 1
    cp "$file" "$file.original"
    sed -i 's/sImod->refImage = (IrefImage \*) malloc (sizeof(IrefImage));/sImod->refImage = (IrefImage *) calloc (1, sizeof(IrefImage));/' "$file"
    grep -qF 'sImod->refImage = (IrefImage *) calloc (1, sizeof(IrefImage));' "$file"
    sha256sum setup2.original setup2 "$file.original" "$file"
    export QTDIR=/usr FFTW3_DIR=/usr
    tcsh -f setup -c gnu -no_gpu CPU -no_xlibs -no_shared -i "$build/imod"
    grep 'TILTGPUOBJ.*nogpu' configure
    for lib in libxml libcfshr libimod libiimod libfft libwarp; do make -C "$lib" -j2; done
    make -C flib configure
    make -C flib/subrs -j2 libhvem.a libb3dcmpt.a libwmod.a libb3dlapk.a
    make -C imodutil -j2 point2model imodchopconts
    make -C flib/image -j2 newstack xfproduct xftoxg
    make -C flib/model -j2 model2point tiltxcorr
    make -C flib/tiltalign -j2 tiltalign
    make -C flib/tilt -j2 tilt
    cp imodutil/{point2model,imodchopconts} flib/image/{newstack,xfproduct,xftoxg} \
       flib/model/{model2point,tiltxcorr} flib/tiltalign/tiltalign flib/tilt/tilt "$build/imod/bin/"
    cp .version "$build/imod/VERSION"
    cp -R autodoc/. "$build/imod/autodoc/"
)
python3 -m venv "$build/mpi"
"$build/mpi/bin/python" -m pip install --disable-pip-version-check --no-index --no-deps "$inputs/$mpi"
tar -xzf "$inputs/relion-source.tar.gz"
unzip -q "$inputs/random123.zip"
(
    export PATH="$build/mpi/bin:$PATH"
    cmake -G Ninja -S "relion-$rev" -B out -DGUI=OFF -DFETCH_WEIGHTS=OFF -DCUDA=OFF \
       -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" \
       -DFETCHCONTENT_SOURCE_DIR_RANDOM123="$build/random123-1.14.0" \
       -DCMAKE_INSTALL_PREFIX="$build/prefix"
    grep '^CUDA:BOOL=OFF' out/CMakeCache.txt
    cmake --build out --parallel 2 --target reconstruct_tomogram
)
export LD_LIBRARY_PATH="$build/mpi/lib"
for program in "$build"/imod/bin/* "$build/out/bin/relion_tomo_reconstruct_tomogram"; do
    echo "$program"
    ldd "$program" > "$build/$(basename "$program").ldd"
    if grep -Ei 'not found|libcu(da|fft|dart)|nvidia' "$build/$(basename "$program").ldd"; then
        echo "Unexpected runtime dependency in $program" >&2
        exit 1
    fi
done
"$build/out/bin/relion_tomo_reconstruct_tomogram" --version
sha256sum imod/bin/* out/bin/relion_tomo_reconstruct_tomogram > binaries.sha256
sha256sum -c binaries.sha256
cat > cpu-env.sh <<ENV
export IMOD_DIR="$build/imod"
export PATH="$build/imod/bin:$build/out/bin:\$PATH"
export LD_LIBRARY_PATH="$build/mpi/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset IMOD_USE_GPU IMOD_USE_GPU2
ENV
echo "Activate this CPU build in the current shell with . $build/cpu-env.sh"
