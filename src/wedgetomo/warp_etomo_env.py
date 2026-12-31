"""Private CPU-only IMOD runtime for the two Warp Etomo alignment commands.

The GPU worker sees two aliases on PATH and keeps its own device context.
Their children receive a new headless environment. The outer actor owns the
entire process group, wall-clock and job-level disk/cancellation limits.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from pydantic import model_validator

from wedgetomo.geometry import require
from wedgetomo.measured import Name, Record, Sha, Size
from wedgetomo.storage import digest

if TYPE_CHECKING:
    from wedgetomo.warp_etomo import Plan

_PROGRAMS = ("batchruntomo", "submfg")
_BIN = (
    """
batchruntomo submfg etomo processchunks copytomocoms vmstopy makecomfile
b3dcopy b3drename b3dremove b3dtouch b3dhostname imodkillgroup
header goodframe newstack xfproduct xftoxg tiltxcorr tiltalign
imodchopconts imodinfo patch2imod autofidseed beadtrack clipmodel
sortbeadsurfs imodfindbeads imodmop pickbestseed point2model model2point
"""
).split()
_DOCS = (
    """
batchruntomo copytomocoms processchunks newstack xfproduct xftoxg
tiltxcorr imodchopconts autofidseed beadtrack makecomfile pickbestseed
sortbeadsurfs imodfindbeads tiltalign
"""
).split()
_PY = ("autodoc comchanger imodpy pip prochunks pysed").split()
_COM = (
    """
align.com batchDefaults.adoc directives.csv empty.seed eraser.com
prenewst.com track.com xcorr.com ctfplotter.com ctfcorrection.com
mtffilter.com tilt.com tomopitch.com
"""
).split()
_JAVA = (
    """
bin/java lib/server/libjvm.so lib/modules lib/libjava.so lib/libjli.so
lib/libawt_headless.so lib/libawt.so
"""
).split()
_QT = (
    """
libQt5Core.so.5 libdouble-conversion.so.3 libicuuc.so.78
libicui18n.so.78 libicudata.so.78 libpcre2-16.so.0
"""
).split()
_NATIVE = (
    """
libfftw3f_omp.so.3 libfftw3f.so.3 libtiff.so.6 libjpeg.so.8 libgfortran.so.5
libgomp.so.1 libquadmath.so.0 libstdc++.so.6 libgcc_s.so.1
"""
).split()


class Runtime(Record):
    """Declared operator roots for the qualified headless Linux build."""

    imod_dir: Name
    java_home: Name
    qt_lib: Name
    native_lib: Name

    @model_validator(mode="after")
    def absolute(self) -> Self:
        for value in (self.imod_dir, self.java_home, self.qt_lib, self.native_lib):
            require(
                Path(value).is_absolute() and os.pathsep not in value,
                "Etomo dependencies require individual absolute roots",
            )
        return self


def discover(values: Mapping[str, str]) -> Runtime:
    def get(suffix: str) -> str:
        key = f"WEDGE_ETOMO_{suffix}"
        if not values.get(key):
            raise ValueError(f"missing {key}")
        return values[key]

    return Runtime(
        imod_dir=get("IMOD"),
        java_home=get("JAVA"),
        qt_lib=get("QT"),
        native_lib=get("LIB"),
    )


def _required(runtime: Runtime) -> tuple[Path, ...]:
    imod = Path(runtime.imod_dir)
    java = Path(runtime.java_home)
    executables = tuple(imod / "bin" / x for x in _BIN) + (
        java / "bin/java",
        Path(sys.executable).parent / "python",
    )
    files = (
        imod / "VERSION",
        imod / "bin/etomo.jar",
        *(imod / "com" / x for x in _COM),
        *(imod / "autodoc" / (x + ".adoc") for x in _DOCS),
        *(imod / "pylib" / (x + ".py") for x in _PY),
        *(java / x for x in _JAVA if x != "bin/java"),
        *(Path(runtime.qt_lib) / x for x in _QT),
        *(Path(runtime.native_lib) / x for x in _NATIVE),
    )
    for path in executables + files:
        require(
            path.is_file()
            and os.access(path, os.R_OK)
            and (path not in executables or os.access(path, os.X_OK)),
            f"missing or unavailable headless Etomo dependency {path}",
        )
    require(
        (imod / "VERSION").read_text().strip() == "5.1.12",
        "Etomo alignment requires the qualified IMOD 5.1.12 build",
    )
    return executables + files


def dependencies(runtime: Runtime) -> tuple[tuple[str, str], ...]:
    """Return the operator paths and digests to pin in the execution profile."""
    return tuple((str(file), digest(file)) for file in _required(runtime))


def environment(private: Path, runtime: Runtime) -> dict[str, str]:
    """Create a fresh, private Java, Qt and IMOD state directory."""
    _required(runtime)
    root = private.resolve()
    root.mkdir(mode=0o700)
    home = root / "home"
    temp = root / "tmp"
    for sub in (
        "home",
        "tmp",
        "calib",
        "run",
        "etomo-logs",
        "home/.config",
        "home/.cache",
    ):
        (root / sub).mkdir(mode=0o700)
    imod = Path(runtime.imod_dir)
    java = Path(runtime.java_home)
    python = Path(sys.executable).parent
    return {
        "PATH": os.pathsep.join(
            (str(imod / "bin"), str(java / "bin"), str(python), "/usr/bin", "/bin")
        ),
        "LD_LIBRARY_PATH": os.pathsep.join((runtime.qt_lib, runtime.native_lib)),
        "HOME": str(home),
        "TMPDIR": str(temp),
        "TMP": str(temp),
        "TEMP": str(temp),
        "IMOD_DIR": str(imod),
        "IMOD_CALIB_DIR": str(root / "calib"),
        "IMOD_PLUGIN_DIR": str(imod / "lib/imodplug"),
        "ETOMO_LOG_DIR": str(root / "etomo-logs"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_RUNTIME_DIR": str(root / "run"),
        "IMOD_JAVADIR": str(java),
        "JAVA_HOME": str(java),
        "JAVA_TOOL_OPTIONS": (
            f'"-Duser.home={home}" "-Djava.io.tmpdir={temp}" -Djava.awt.headless=true '
            "-XX:ActiveProcessorCount=1 -XX:-UsePerfData "
            f'"-Djava.util.prefs.userRoot={home}" "-Djava.util.prefs.systemRoot={home}" '
            "-Xms16m -XX:MaxMetaspaceSize=128m -XX:CompressedClassSpaceSize=64m "
            "-XX:ReservedCodeCacheSize=64m"
        ),
        "ETOMO_MEM_LIM": "512m",
        "ETOMO_THREAD_LIM": "1",
        "IMOD_PROCESSORS": "1",
        "IMOD_OMP_THREADS": "1",
        "OMP_THREAD_LIMIT": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "IMOD_USE_GPU": "-1",
        "IMOD_USE_GPU2": "-1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
    }


class Call(Record):
    """One actual IMOD invocation and its observed subprocess exit."""

    index: Size
    name: Literal["batchruntomo", "submfg"]
    argv: tuple[str, ...]
    cwd: str
    parent_pid: Size
    pid: Size
    start_ns: Size
    end_ns: Size
    returncode: int
    program_sha256: Sha
    directive: str | None


class _Setup(Record):
    worker: Name
    stem: Name
    sta: bool = False
    env: dict[str, str]
    max_bytes: Size
    scratch_bytes: Size


def _write(path: Path, body: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(body, stream, allow_nan=False, sort_keys=True)
        stream.write("\n")


def setup(
    root: Path,
    worker: Path,
    runtime: Runtime,
    parent_path: str,
    *,
    stem: str = "S4",
    sta: bool = False,
    max_bytes: int = 64 << 20,
    scratch_bytes: int = 512 << 20,
) -> dict[str, str]:
    """Return just a PATH overlay for a single private series/worker."""
    from pydantic import TypeAdapter

    from wedgetomo.warp_etomo import Stem

    TypeAdapter(Stem).validate_python(stem)
    worker = worker.resolve(strict=True)
    root = root.resolve()
    require(
        worker.is_dir()
        and root != worker
        and not worker.is_relative_to(root)
        and not root.is_relative_to(worker / "proc")
        and not root.is_relative_to(worker / "data"),
        "keep the Etomo capture separate from inputs and outputs",
    )
    require(
        max_bytes > 0
        and scratch_bytes > 0
        and shutil.disk_usage(root.parent).free >= max_bytes + scratch_bytes,
        "insufficient space for private Etomo trace and temporary files",
    )
    root.mkdir(mode=0o700)
    aliases = root / "bin"
    aliases.mkdir(mode=0o700)
    (root / "calls").mkdir(mode=0o700)
    settings = _Setup(
        worker=str(worker),
        stem=stem,
        sta=sta,
        env=environment(root / "runtime", runtime),
        max_bytes=max_bytes,
        scratch_bytes=scratch_bytes,
    )
    _write(root / "setup.json", settings.model_dump(mode="json"))
    # Use this build's module on disk even with isolated Python and without
    # exposing a second IMOD installation through the worker's PATH.
    for name in _PROGRAMS:
        alias = aliases / name
        alias.write_text(
            f"#!{sys.executable} -IB\nimport runpy\n"
            f"entry=runpy.run_path({str(Path(__file__).resolve())!r})['_entry']\n"
            f"raise SystemExit(entry({str(root)!r}, {name!r}))\n",
            encoding="utf-8",
        )
        alias.chmod(0o700)
    return {"PATH": str(aliases) + os.pathsep + parent_path}


def _bytes(folder: Path) -> int:
    total = 0
    for path in folder.rglob("*"):
        try:
            if not path.is_symlink() and path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            # The JVM can remove its own temporary files between samples.
            continue
    return total


def _limits(root: Path, settings: _Setup) -> int:
    remaining = settings.max_bytes - _bytes(root / "calls")
    require(
        remaining >= 0 and _bytes(root / "runtime") <= settings.scratch_bytes,
        "Etomo trace or temporary file budget exceeded",
    )
    return remaining


def check_space(root: Path) -> None:
    """The job supervisor can poll this while an IMOD command is active."""
    _limits(root, _Setup.model_validate_json((root / "setup.json").read_bytes()))


def _copy(source: Path, target: Path, remaining: int) -> int:
    size = source.stat().st_size
    require(size <= remaining, "Etomo trace budget exceeded")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    return remaining - size


def _snapshot(
    cwd: Path, target: Path, stem: str, remaining: int
) -> dict[str, dict[str, str | int]]:
    """Copy only this stage's controls, diagnostics and coordinate outputs."""
    names = {
        x + ext
        for x in ("align", "xcorr", "prenewst", "xcorr_pt", "track", "autofidseed")
        for ext in (".com", ".log")
    }
    names.update(("batchDirective.adoc", "batchruntomo.log", "processchunks.out"))
    names.update(
        stem + ext
        for ext in (
            ".rawtlt",
            ".prexf",
            ".prexg",
            ".fid",
            ".seed",
            "_pt.fid",
            ".3dmod",
            ".resid",
            ".tltxf",
            ".tlt",
            ".xtilt",
            ".xf",
            "_fid.xf",
            "_fid.tlt",
            "fid.xyz",
            "local.xf",
            "_cutviews0.rawtlt",
        )
    )
    out: dict[str, dict[str, str | int]] = {}
    for name in sorted(names):
        source = cwd / name
        if not source.is_file():
            continue
        remaining = _copy(source, target / name, remaining)
        out[name] = {"bytes": source.stat().st_size, "sha256": digest(target / name)}
    return out


def _argv(name: str, args: tuple[str, ...], stage: Path, stem: str) -> Path | None:
    if name == "batchruntomo":
        require(
            len(args) == 8
            and args[0] == "-DirectiveFile"
            and args[2] == "-CurrentLocation"
            and Path(args[3]) == stage
            and args[4:7] == ("-RootName", stem, "-EndingStep")
            and args[7] in {"0", "5"},
            "unexpected batchruntomo invocation",
        )
        return Path(args[1])
    require(name == "submfg" and args == ("align.com",), "unexpected submfg invocation")
    return None


def _entry(path: str, name: str) -> int:
    """Entry point for the two generated aliases. Preserve native stdio and cwd."""
    root = Path(path)
    settings = _Setup.model_validate_json((root / "setup.json").read_bytes())
    worker = Path(settings.worker)
    stem = settings.stem
    data, processing = ("tomostar", "tilt") if settings.sta else ("data", "proc")
    stage = worker / processing / "tiltstack" / stem
    require(Path.cwd() == stage, "Etomo called outside this series")
    args = tuple(sys.argv[1:])
    directive = _argv(name, args, stage, stem)
    count = len(list((root / "calls").iterdir()))
    require(
        count < 4 and _PROGRAMS[count % 2] == name, "unexpected Etomo call sequence"
    )
    number = count + 1
    called = root / "calls" / f"{number:02}-{name}"
    called.mkdir(mode=0o700)
    program = Path(settings.env["IMOD_DIR"]) / "bin" / name
    argv = (str(program), *args)
    remaining = _limits(root, settings)
    if directive:
        remaining = _copy(directive, called / "directive.adoc", remaining)
        for file in (
            worker / "tilt.settings",
            worker / data / f"{stem}.tomostar",
            worker / processing / f"{stem}.xml",
        ):
            if file.is_file():
                remaining = _copy(file, called / file.name, remaining)
    before = {
        "index": number,
        "name": name,
        "argv": argv,
        "cwd": str(stage),
        "program_sha256": digest(program),
        "parent_pid": os.getppid(),
        "start_ns": time.time_ns(),
    }
    _write(called / "before.json", before)
    _limits(root, settings)
    with subprocess.Popen(argv, env=settings.env) as child:
        _write(called / "child.json", {"pid": child.pid})
        status = child.wait()
    # Save the actual signed exit even when outputs or trace space are missing.
    _write(called / "exit.json", {"returncode": status, "end_ns": time.time_ns()})
    files = _snapshot(stage, called / "after", stem, _limits(root, settings))
    _write(called / "after.json", {"returncode": status, "files": files})
    _limits(root, settings)
    return status if status >= 0 else 128 - status


def read_calls(root: Path, plans: tuple["Plan", ...]) -> tuple[Call, ...]:
    """Reject incomplete child calls and an apparently successful aborted batch."""
    from wedgetomo.warp_etomo import _batch, _directive, _fit, _log

    settings = _Setup.model_validate_json((root / "setup.json").read_bytes())
    _limits(root, settings)
    stage = (
        Path(settings.worker)
        / ("tilt" if settings.sta else "proc")
        / "tiltstack"
        / settings.stem
    )
    require(
        len(plans) in (1, 2)
        and len(list((root / "calls").iterdir())) == 2 * len(plans),
        "incomplete Etomo call sequence",
    )
    result: list[Call] = []
    for n, p in enumerate(plans):
        require(
            p.stem == settings.stem
            and p.pass_index == n + 1
            and p.inputs == plans[0].inputs
            and p.params == plans[0].params
            and p.params.do_axis_search == (len(plans) == 2),
            "mismatched Etomo plan sequence",
        )
        for i, name in enumerate(_PROGRAMS):
            index = n * 2 + i + 1
            folder = root / "calls" / f"{index:02}-{name}"
            before = json.loads((folder / "before.json").read_bytes())
            child = json.loads((folder / "child.json").read_bytes())
            status = json.loads((folder / "exit.json").read_bytes())
            after = json.loads((folder / "after.json").read_bytes())
            directive = (folder / "directive.adoc").read_text() if i == 0 else None
            record = Call.model_validate(
                {
                    **before,
                    **child,
                    **status,
                    "argv": tuple(before["argv"]),
                    "directive": directive,
                }
            )
            require(
                record.returncode == after["returncode"] == 0,
                f"{name} exited with status {record.returncode}",
            )
            require(
                record.name == name
                and record.index == index
                and Path(record.cwd) == stage
                and record.end_ns >= record.start_ns
                and (not result or result[-1].end_ns <= record.start_ns),
                "inconsistent Etomo process trace",
            )
            require(
                Path(record.argv[0]) == Path(settings.env["IMOD_DIR"]) / "bin" / name,
                "wrong IMOD executable",
            )
            _argv(name, record.argv[1:], stage, settings.stem)
            captured = folder / "after"
            if directive is not None:
                require(
                    record.argv[-1] == ("5" if p.track else "0"), "wrong tracking step"
                )
                _directive(directive, p)
                _batch(captured, p)
                for command in (
                    "xcorr",
                    "prenewst",
                    *(("xcorr_pt",) if p.patches else ("autofidseed", "track")),
                ):
                    _log(captured, command)
            else:
                _fit(captured, p)
            result.append(record)
    return tuple(result)
