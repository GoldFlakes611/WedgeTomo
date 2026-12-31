"""Make the optional local M runtime from Warp dev41 and extracted libtorch 2.13."""

import argparse
import shutil
import tempfile
from pathlib import Path

from wedgetomo import sta_builds, storage
from wedgetomo.geometry import require

# linux-64/libtorch-2.13.0-cuda129_mkl_h546cc0b_302.conda
LIBRARIES = {
    "libc10.so": "9775f8e49be62b46079183e5f815c5786560a719bdc58c7a64b853ee81b9b477",
    "libc10_cuda.so": "76f24796fc376da01cb3689bf341c5f3cbdac6bc4ccf91b94ecb157473407ef0",
    "libcaffe2_nvrtc.so": "d82875798db396f8256384a47335900d18ba5bf889bf9e6a13c40c6e849265da",
    "libshm.so": "222a298bfc381728eed3912977fb99d89d75b5b0c2d1698c40db914d7372fe73",
    "libtorch.so": "ddf540516972c60ec4a0b92da682c073995e9458f21a12678ba8e7765903c6b8",
    "libtorch_cpu.so": "a2d09a199e41c575377e760819c9dc07c5c0024490e58db8059271ecba78920c",
    "libtorch_cuda.so": "4f03122c1854f443947396667fa309c0b400ea885b1c469ea7e9da79ab38dbfe",
    "libtorch_cuda_linalg.so": "b21b8f87ca8c5c66993e3e55361b395056ed9058f437c7358a0aa3c09c321024",
    "libtorch_global_deps.so": "d56964a2fd445ce1eeacb81d9a1fa538c51e011e4ec32687f5ddbb375eac7b98",
}
BRIDGE = "4f3b5be9cea031181a2aaa287a2fd9ba457b477953caf1b2a6447d29b6118ea0"


def assemble(warp: Path, torch: Path, output: Path) -> None:
    warp, torch = warp.resolve(strict=True), torch.resolve(strict=True)
    require(
        not output.exists() and not output.is_symlink(), "choose an unused directory"
    )
    require((warp / "lib/dotnet").is_dir(), "missing Warp .NET runtime")
    require(
        shutil.disk_usage(output.parent).free >= 4 * 1024**3,
        "allow 4 GiB free after extraction",
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        prefix = Path(scratch) / "m"
        tools, libs = prefix / "bin", prefix / "lib"
        tools.mkdir(parents=True)
        libs.mkdir()

        def copy(source: Path, target: Path, sha256: str) -> None:
            dest = Path(shutil.copy(source, target))
            require(storage.digest(dest) == sha256, f"check the build of {source.name}")

        for name in ("MTools", "MCore", "EstimateWeights", "WarpWorker2", "WarpTools"):
            copy(warp / "bin" / name, tools, sta_builds.PINNED[name])
        copy(warp / "lib/libLibTorchSharp.so", libs, BRIDGE)
        for name, expected in LIBRARIES.items():
            copy(torch / "lib" / name, libs, expected)
        for f in (warp / "lib").iterdir():
            if (
                (f.name == "dotnet" or ".so" in f.name)
                and not f.name.startswith(("libtorch", "libc10"))
                and not (libs / f.name).exists()
            ):
                (libs / f.name).symlink_to(f)
        prefix.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("warp", type=Path)
    parser.add_argument(
        "libtorch", type=Path, help="extracted package directory containing lib/"
    )
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    assemble(args.warp, args.libtorch, args.destination)
    print(args.destination.resolve())
