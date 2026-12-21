# CPU dependencies on Ubuntu amd64

The Python smoke test, inspection and transfer tests require neither package. For the full run, first try your existing tools. Wedge uses `$IMOD_DIR/bin/{point2model,tiltalign,newstack,tilt}` and finds `relion_tomo_reconstruct_tomogram` on PATH. A GPU driver, Java, Python wrappers and a running service are unnecessary for this profile. Use the distribution's runtime libraries and a working /dev/shm. Keep the tools and the project outside each other.

The commands below use Bash, a fresh personal directory without spaces and the active Wedge environment from the [quickstart](UBUNTU_QUICKSTART.md). Run them in the same shell. They make no system changes. Check your site's software and download policies. These vendor downloads are separate from the Wedge archive.

```bash
set -eo pipefail
B=$(mktemp -d "$HOME/wedge-tools.XXXXXXXX")
printf 'Native tools will live in %s\n' "$B"
```

## IMOD

Use the [IMOD download page](https://bio3d.colorado.edu/imod/download.html) for the release and terms. The tested Linux 5.1.12 RHEL8 x86_64 distribution includes CUDA libraries. Only the CPU paths are invoked. To extract a private copy of that particular package, keep the original filename. Verify the bytes before running its extraction option.

```bash
(
  cd "$B"
  package=imod_5.1.12_RHEL8-64_CUDA12.0
  curl -fL --retry 2 "https://bio3d.colorado.edu/imod/AMD64-RHEL5/$package.sh" -o "$package.sh"
  echo "1cb30013c74f34a33313909cbaf293fb50fb07fa3cff71f2dec52d7b948c4da9  $package.sh" | sha256sum -c -
  sh "./$package.sh" -extract
  tar -xzf "IMODtempDir/$package.tar.gz"
)
export IMOD_DIR="$B/imod_5.1.12"
export PATH="$IMOD_DIR/bin:$PATH"
cat "$IMOD_DIR/VERSION"
wedge doctor
```

Expect 5.1.12. Use `python scripts/demo.py "$D/first-imod" --imod-only` to verify this path independently. Missing shared libraries or an OpenMP shared-memory error require a working installation and standard local shared memory. Review the command's captured log with `wedge job logs "$D/first-imod/project" 1`.

## RELION

Wedge qualified the CPU double build of [3dem/relion at e7823d26](https://github.com/3dem/relion/commit/e7823d2650c1ee752f819f27ab173c1839a05b47). A Linux package labeled 5.1.1 from Bioconda (he832cf0_1) reported 5.1.0 at runtime. The upstream tag 5.1.1 also defines 5.1.0 in src/macros.h. Use the pinned later commit below. A different release requires a new validation run and possibly adapter changes. Do not edit the version output.

Prerequisites include curl, unzip, GCC/G++, CMake, Ninja, development headers for FFTW, TIFF, PNG and JPEG, and an MPI implementation with wrappers. The Ubuntu package names for the compiler, build system and image dependencies are `build-essential cmake ninja-build libfftw3-dev libtiff-dev libpng-dev libjpeg-dev`. Use your approved environment or have the necessary packages provisioned. The guest used GCC 13.2, CMake 3.28.3, Ninja 1.11.1 and MPICH 5.0.2. See [upstream build notes](https://relion.readthedocs.io/en/latest/Installation.html) for general prerequisites.

The following uses the MPICH Python wheel in a separate virtual environment, two build workers and the CPU-only reconstruct_tomogram target. CMake normally downloads Random123. Its source is also pinned below. Retain the build and MPI directories.

```bash
python3 -m venv "$B/mpi"
"$B/mpi/bin/python" -m pip install --only-binary=:all: 'mpich==5.0.2'
(
  cd "$B"
  export PATH="$B/mpi/bin:$PATH"
  rev=e7823d2650c1ee752f819f27ab173c1839a05b47
  curl -fL --retry 2 "https://codeload.github.com/3dem/relion/tar.gz/$rev" -o relion-source.tar.gz
  echo 'fbd979d27d2b2f7672e975f8be00ce99ba07e4215afc37c6e0345fe3fe451c20  relion-source.tar.gz' | sha256sum -c -
  curl -fL --retry 2 'https://codeload.github.com/DEShawResearch/random123/zip/refs/tags/v1.14.0' -o random123.zip
  echo '65583398d24067bf8c3d9541d625866540cc94a6cf1a4c8ef8fe31b7cf0e04a4  random123.zip' | sha256sum -c -
  tar xf relion-source.tar.gz
  unzip -q random123.zip
  cmake -G Ninja -S "relion-$rev" -B out \
    -DGUI=OFF -DFETCH_WEIGHTS=OFF -DCUDA=OFF -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG" \
    -DFETCHCONTENT_SOURCE_DIR_RANDOM123="$B/random123-1.14.0" \
    -DCMAKE_INSTALL_PREFIX="$B/prefix"
  cmake --build out --parallel 2 --target reconstruct_tomogram
)
export PATH="$B/out/bin:$PATH"
export LD_LIBRARY_PATH="$B/mpi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
relion_tomo_reconstruct_tomogram --version
wedge doctor
```

Expect RELION 5.1.1, BASE=double and all five diagnostic entries with paths and SHA-256. If a source download fails the digest check, stop and verify the upstream revision and source before proceeding. A network fetch, machine-specific dependencies, GPU capabilities and the user's actual workstation are independent of the offline guest rehearsal. Return to the [full run](UBUNTU_QUICKSTART.md#full-run).
