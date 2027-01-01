"""Read-only identification of companions for the qualified RELION 5.1.1 routes."""

from __future__ import annotations

import hashlib
import os
import stat
import sys
from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path

from . import native_profiles, profiles, storage
from . import relion_profiles as relion
from . import warp_etomo_env as etomo

_CPP = (
    relion.TOMO,
    relion.MOTION,
    *relion.CTF_ROUTES,
    relion.PATCH,
    relion.FID,
    *relion.AT2_ROUTES,
)
_AT2_ID = "a569e82450c2fb9aa690ad7b388f1b5db4e3e5bfda45062c289d6d77fd1235e1"

# Private DT_NEEDED closure of the serial CPU managers, excluding host libraries.
_LIBS = """
libLerc.so.4 libdeflate.so.0 libfftw3.so.3 libfftw3f.so.3 libgcc_s.so.1
libgomp.so.1 libjpeg.so.8 liblzma.so.5 libpng16.so.16 libsharpyuv.so.0
libstdc++.so.6 libtiff.so.6 libwebp.so.7 libz.so.1 libzstd.so.1
""".split()
_GS_LIBS = """
libICE.so.6 libLerc.so.4 libSM.so.6 libXt.so.6 libdeflate.so.0 libgs.so.10
libidn.so.12 libijs-0.35.so libjbig.so.0 libjbig2dec.so.0 libjpeg.so.8
libopenjp2.so.7 libpaper.so.2 libtiff.so.6 libwebp.so.7
""".split()
_GS_RESOURCES = """
Resource/Init/gs_init.ps Resource/Init/gs_pdfwr.ps Resource/Init/gs_fonts.ps
Resource/Init/Fontmap.GS Resource/Font/NimbusSans-Regular
iccprofiles/default_cmyk.icc iccprofiles/default_gray.icc iccprofiles/default_rgb.icc
""".split()
_QT_LIBS = """
libGLU.so.1 libOpenGL.so.0 libQt5Gui.so.5 libQt5OpenGL.so.5 libQt5Widgets.so.5
libmd4c.so.0
""".split()

# The command packages import these helpers before command selection. In
# particular the alignment CLI imports both IMOD commands and the AreTomo CLI.
_COMMON = """
__init__ _utils/__init__ _utils/file _utils/image _utils/mrc _utils/mdoc
_utils/relion _utils/transformations
""".split()
_IMPORT = """
import_tilt_series/__init__ import_tilt_series/_cli import_tilt_series/serialem
import_tilt_series/stub_alternative
""".split()
_ALIGN = """
align_tilt_series/__init__ align_tilt_series/_cli align_tilt_series/_job_utils
align_tilt_series/imod/__init__ align_tilt_series/imod/_utils
align_tilt_series/imod/align_tilt_series align_tilt_series/imod/cli_fiducials
align_tilt_series/imod/cli_patch_tracking align_tilt_series/aretomo/__init__
align_tilt_series/aretomo/cli align_tilt_series/aretomo/align_tilt_series
align_tilt_series/aretomo/utils _metadata_models/__init__
_metadata_models/relion/__init__ _metadata_models/relion/tilt_series
_metadata_models/relion/tilt_series_set _metadata_models/gui/__init__
_metadata_models/gui/lazy_tilt_series_data _metadata_models/gui/tilt_series
_metadata_models/gui/tilt_series_set
""".split()

# Pin metadata and the modules that interpret commands, scientific arrays and
# tables. Do not scan whole wheels, load extension modules or start Python.
_WHEELS = """
numpy-1.26.1 mrcfile-1.4.3 typer-0.9.0 pydantic-1.10.18 pandas-2.3.3
starfile-0.5.13 click-8.1.8 rich-15.0.0 einops-0.8.2 makefun-1.16.0
typing_extensions-4.16.0
""".split()
_MODULES = """
click/__init__.py click/core.py typer/__init__.py typer/main.py typer/core.py
makefun/main.py rich/console.py einops/einops.py typing_extensions.py
numpy/__init__.py numpy/core/_multiarray_umath.cpython-312-x86_64-linux-gnu.so
numpy.libs/libopenblas64_p-r0-0cf96a72.3.23.dev.so pandas/__init__.py
pandas/_libs/parsers.cpython-312-x86_64-linux-gnu.so
pydantic/__init__.cpython-312-x86_64-linux-gnu.so
pydantic/main.cpython-312-x86_64-linux-gnu.so
mrcfile/__init__.py mrcfile/load_functions.py mrcfile/mrcfile.py
mrcfile/mrcinterpreter.py mrcfile/mrcobject.py
starfile/__init__.py starfile/functions.py starfile/parser.py starfile/writer.py
""".split()
_MDOC = """
__init__.py functions.py mdoc.py global_data.py section_data.py utils.py
""".split()
_WRAPPER = """
__init__.py constants.py fiducials.py patch_tracking.py
utils/__init__.py utils/binning.py utils/etomo.py utils/installation.py
utils/io.py utils/xf.py
""".split()

_CPP_ID = "7bbca05f44418678f2563e1022c08d0373ac7f788e7317b21b1d5be8db7e0dc8"
_GS_ID = "3c3c5f7cb92e62358ef3a1e12acdcf61d35ddd7b560e5e76902c72b11a852d89"
_SERIAL_ID = "8f33879fcbbf4e6123a9464316e44481e0ff157baf899c46874b1cff7637ebf4"
_ALIGNMENT_ID = {
    relion.PYFID: "8ac0c39178366a73ebf895f235646799667bf1ea66e891867c82f17a0a238c06",
    relion.PYPATCH: "8df22f2dcc53c5fe62dc6b7db6b7043b0a51b21c739ddf0b54f0afc4752ab5f5",
}
_IMOD_ID = "ba7c1b3ed5039747107078e758e3c53816fcffc5b63bb661d5d8b7b7194a8060"


def _root(variable: str) -> Path:
    value = os.environ.get(variable)
    if not value:
        raise FileNotFoundError(variable)
    path = Path(value)
    if not path.is_absolute() or os.pathsep in value:
        raise ValueError(f"expected an absolute path for {variable}")
    return path


def _stamp(path: Path) -> storage.FileVersion:
    info = path.stat()
    access = os.R_OK
    if path.parent.name == "bin" and path.name != "etomo.jar":
        access |= os.X_OK
    if not stat.S_ISREG(info.st_mode) or not os.access(path, access):
        raise ValueError("unusable runtime file")
    return storage.FileVersion(
        info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    )


@lru_cache(maxsize=384)
def _digest(path: Path, stamp: storage.FileVersion) -> str:
    # Equivalent to profiles._binary_digest with room for a full Etomo closure.
    if path.name == "pyvenv.cfg":
        # Installation paths and the venv creation command vary by host.
        flags = sorted(
            s.strip()
            for s in path.read_text(encoding="utf-8").splitlines()
            if s.startswith(("version =", "include-system-site-packages ="))
        )
        value = hashlib.sha256("\n".join(flags).encode()).hexdigest()
    else:
        value = storage.digest(path)
    if _stamp(path) != stamp:
        raise ValueError("runtime file changed during verification")
    return value


def _libraries() -> Iterable[Path]:
    root = _root("WEDGE_RELION_LIB")
    return (root / name for name in _LIBS)


def at2_libraries() -> tuple[Path, ...]:
    """Library lookup order for the private CUDA 12.1 worker."""
    gcc = _root("WEDGE_RELION_AT_LIB")
    nvidia = _root("WEDGE_RELION_NVIDIA")
    return (
        gcc / "libstdc++.so.6",
        gcc / "libgcc_s.so.1",
        nvidia / "cufft/lib/libcufft.so.11",
        nvidia / "cuda_runtime/lib/libcudart.so.12",
        nvidia / "nvtx/lib/libnvToolsExt.so.1",
        nvidia / "nvjitlink/lib/libnvJitLink.so.12",
    )


def _ghostscript() -> Iterable[Path]:
    root = _root("WEDGE_RELION_GS").parent.parent
    for name in _GS_LIBS:
        yield root / "lib/x86_64-linux-gnu" / name
    for name in _GS_RESOURCES:
        yield root / "share/ghostscript/10.06.0" / name


def _python(key: str) -> Iterable[Path]:
    align = key in (relion.PYPATCH, relion.PYFID)
    source = _root("WEDGE_RELION_SRC") / "tomography_python_programs"
    env = _root("WEDGE_RELION_PYTHON").parent.parent
    for name in _COMMON + (_ALIGN if align else _IMPORT):
        yield source / (name + ".py")
    yield env / "pyvenv.cfg"
    site = env / "lib/python3.12/site-packages"
    wheels = (
        ["lil_aretomo-0.1.1", "yet_another_imod_wrapper-0.1.2", "packaging-26.4"]
        if align
        else ["mdocfile-0.0.8"]
    )
    for wheel in _WHEELS + wheels:
        metadata = site / (wheel + ".dist-info") / "METADATA"
        if not metadata.exists():
            # A replacement wheel can have a different versioned directory.
            candidates = list(
                site.glob(wheel.rsplit("-", 1)[0] + "-*.dist-info/METADATA")
            )
            if len(candidates) == 1:
                metadata = candidates[0]
        yield metadata
    for name in _MODULES:
        yield site / name
    if align:
        yield site / "lil_aretomo/__init__.py"
        yield site / "lil_aretomo/aretomo.py"
        wrapper = site / "yet_another_imod_wrapper"
        for name in _WRAPPER:
            yield wrapper / name
        # Both commands import eagerly, but only one directive is read for a job.
        directive = "patch_tracking.adoc" if key == relion.PYPATCH else "fiducials.adoc"
        yield wrapper / "batchruntomo_config" / directive
    else:
        for name in _MDOC:
            yield site / "mdocfile" / name


def _headless() -> Iterable[Path]:
    # Preserve the order of warp_etomo_env._required and its approved digest.
    # VERSION is checked by content as well, so a changed release is distinct
    # from a missing or unreadable installation. Keep the override local.
    imod = _root("WEDGE_RELION_BATCH").parent.parent
    roots = {
        f"WEDGE_ETOMO_{k}": str(_root(f"WEDGE_ETOMO_{k}"))
        for k in ("JAVA", "LIB", "QT")
    }
    runtime = etomo.discover({**roots, "WEDGE_ETOMO_IMOD": str(imod)})
    java = Path(runtime.java_home)
    return (
        *(imod / "bin" / name for name in etomo._BIN),
        java / "bin/java",
        Path(sys.executable).parent / "python",
        imod / "VERSION",
        imod / "bin/etomo.jar",
        *(imod / "com" / name for name in etomo._COM),
        *(imod / "autodoc" / (name + ".adoc") for name in etomo._DOCS),
        *(imod / "pylib" / (name + ".py") for name in etomo._PY),
        *(java / name for name in etomo._JAVA if name != "bin/java"),
        *(Path(runtime.qt_lib) / name for name in etomo._QT),
        *(Path(runtime.native_lib) / name for name in etomo._NATIVE),
    )


def _imod() -> Iterable[Path]:
    root = _root("WEDGE_RELION_BATCH").parent.parent
    invoked = root / "bin/imod"
    if not invoked.samefile(root / "bin/3dmod") or not invoked.is_symlink():
        raise ValueError("expected the IMOD discovery link")
    yield invoked
    for name in _QT_LIBS:
        yield root / "qtlib" / name


def _identity(
    name: str, expected: str, paths: Callable[[], Iterable[Path]]
) -> profiles.FileIdentity:
    try:
        actual = hashlib.sha256()
        for path in paths():
            actual.update(_digest(path, _stamp(path)).encode("ascii"))
        result = actual.hexdigest()
        return profiles.FileIdentity(
            name=name,
            sha256=result,
            state="verified" if result == expected else "different-build",
        )
    except FileNotFoundError:
        return profiles.FileIdentity(name=name, sha256=None, state="missing")
    except (OSError, ValueError, RuntimeError):
        return profiles.FileIdentity(name=name, sha256=None, state="unusable")


def identities(key: str) -> list[profiles.FileIdentity]:
    """Check only the selected manager's companions, without executing them."""
    files: list[profiles.FileIdentity] = []
    if key in relion.AT2_ROUTES:
        files.append(_identity("AreTomo2-CUDA-12.1-libraries", _AT2_ID, at2_libraries))
    if key in _CPP:
        files.append(
            _identity("RELION-5.1.1-FFT-and-image-libraries", _CPP_ID, _libraries)
        )
        if key != relion.TOMO:
            files.append(
                _identity("Ghostscript-10.06.0-PDF-runtime", _GS_ID, _ghostscript)
            )
    elif key == relion.SERIAL:
        files.append(
            _identity(
                "RELION-e7823d2-Python-SerialEM", _SERIAL_ID, lambda: _python(key)
            )
        )
    elif key in (relion.PYPATCH, relion.PYFID):
        files.append(
            _identity(
                "RELION-e7823d2-Python-IMOD", _ALIGNMENT_ID[key], lambda: _python(key)
            )
        )
        files.append(_identity("IMOD-5.1.12-imod-and-Qt", _IMOD_ID, _imod))
    if key in relion.IMOD:
        files.append(
            _identity("Etomo-5.1.12-runtime", native_profiles.ETOMO_DIGEST, _headless)
        )
    return files
