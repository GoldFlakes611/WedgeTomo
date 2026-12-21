# Ubuntu CPU backends for WedgeTomo 0.2.0

These instructions apply to Ubuntu 24.04 amd64 and the specific CPU profile in the [Stage 2 quickstart](../STAGE_2_UBUNTU_QUICKSTART.md). Both tools remain separate installations. You can inspect, import, restore and compare saved results without either tool. The package includes no third-party source, executable, library or wheel.

## Build inputs

Use a regular user account with a local Linux filesystem. Use a new path without spaces for the build. Allow several GiB of free space for the source, scratch and output. The recipe uses two build workers and one thread per processing job. Keep a full Mercurial clone outside the build tree. Source, compiler and platform changes can change numerical results.

The tested build used GCC, G++ and GFortran 13.2, CMake 3.28.3, Ninja, GNU Make, tcsh, FFTW3 single and double including OpenMP, TIFF, JPEG, PNG, BLAS, LAPACK, zlib and Ubuntu Python 3.12 with venv. The corresponding Ubuntu packages include `build-essential gfortran cmake ninja-build tcsh csh libfftw3-dev libtiff-dev libjpeg-dev libpng-dev libblas-dev liblapack-dev zlib1g-dev python3-venv unzip`. Obtain `mercurial`, `curl` and a working Python with pip for input acquisition. The recipe runs without administrator privileges and writes only in its new build directory and normal user temporary storage. Arrange prerequisites under your own software policy.

Use the [IMOD source repository](https://bio3d.colorado.edu/imod/) and the pinned [RELION revision](https://github.com/3dem/relion/tree/e7823d2650c1ee752f819f27ab173c1839a05b47). Obtain [Random123](https://github.com/DEShawResearch/random123/releases/tag/v1.14.0) and the [MPICH wheel](https://pypi.org/project/mpich/5.0.2/) separately. Keep the software licenses with the originals. The commands below use the `D` and `PKG` shell variables from the quickstart. Run them on Ubuntu amd64.

```bash
set -eu
INPUTS="$D/cpu-inputs"
mkdir "$INPUTS"
IMOD_REV=d671ba5cf0f4dd8d1017d997f0d138b56aeecac0
RELION_REV=e7823d2650c1ee752f819f27ab173c1839a05b47
hg clone -U https://bio3d.colorado.edu/imod/nightlyBuilds/IMOD "$D/imod-hg"
hg -R "$D/imod-hg" archive -r "$IMOD_REV" "$INPUTS/imod-src"
curl -fL "https://codeload.github.com/3dem/relion/tar.gz/$RELION_REV" -o "$INPUTS/relion-source.tar.gz"
curl -fL https://codeload.github.com/DEShawResearch/random123/zip/refs/tags/v1.14.0 -o "$INPUTS/random123.zip"
python -m pip download --only-binary=:all: --no-deps -d "$INPUTS" mpich==5.0.2
```

An available, trusted full IMOD repository containing this changeset works with the same `hg archive` command. Our verification used the existing repository and a fresh export. The upstream HTTP server uses Mercurial's static transport. A full clone may take time. There is no dependency on a public checkout of Wedge. For a disconnected build, stage just the three named files and the pristine exported source directory in `$INPUTS`. Keep these outside the project backup and transfer package.

## Build and check

```bash
bash "$PKG/scripts/build_ubuntu_cpu.sh" "$INPUTS" "$D/cpu"
. "$D/cpu/cpu-env.sh"
(cd "$D/cpu" && sha256sum -c binaries.sha256)
wedge doctor --measured
```

The [build script](../scripts/build_ubuntu_cpu.sh) pins the two archive hashes, the MPICH wheel and the exported IMOD source tree. It hashes each sorted relative pathname, a null byte and the file's binary SHA-256, excluding Mercurial's export descriptor. The expected tree digest is `4b2793262335ac8690ad5d67ce3eee69ae0b35aa70cb834256e4403716c62b98`. A mismatch stops the build. Check the download or repository state and choose a fresh output directory for a retry. Do not replace the expected checksums.

The IMOD 5.1.12 CPU build omits Qt setup and GUI targets in the private copy. It uses `-no_gpu CPU -no_xlibs -no_shared`. A one-line change in `libimod/imodel_fwrap.c` zero-initializes a newly allocated image reference. The unmodified Linux build wrote indeterminate values to the previous scale fields of MINX in the binary models. This caused Wedge to reject the fit. The corrected build produced the same active calibration, model coordinates, native residuals and transforms. Its unused prior fields were zero. The script preserves the two original files in the private build and prints their hashes. It compiles the nine IMOD commands required for calibration and measured processing. The separate earlier motion-correction experiment is outside this build.

RELION 5.1.1 uses the single tomography reconstruction target with GUI, model download and CUDA disabled, BASE double and an isolated MPICH 5.0.2 runtime. CMake can report that it found no Conda environment. This target does not use Python model inference. The recipe checks dynamic dependencies and records the binary hashes. Keep the build at the selected location. The activation file contains its absolute paths.

Return to the quickstart for the actual tests. A successful build and version check establish availability. Qualification requires numerical integration and the intended sample profile. The specific Ubuntu execution environment was an isolated amd64 guest emulated on an arm64 Mac. WSL, workstation storage, native workstation performance, GPU paths and other versions remain unverified.
