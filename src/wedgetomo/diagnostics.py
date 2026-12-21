"""Discovery is explicit. A matching version still needs the integration run."""

import os
import platform
import re
import shutil
import sqlite3
import subprocess
from importlib.metadata import version
from pathlib import Path

from . import __version__
from .geometry import require
from .storage import Record, digest

IMOD = ("point2model", "tiltalign", "newstack", "tilt")
TRACKING = ("tiltxcorr", "xftoxg", "imodchopconts", "model2point", "xfproduct")
USAGE_ONLY = ("tilt", "newstack", "tiltxcorr", "xftoxg", "model2point", "xfproduct")
RELION = "relion_tomo_reconstruct_tomogram"


def environment() -> dict[str, str]:
    env = {
        k: os.environ[k]
        for k in ("IMOD_DIR", "IMOD_QTLIBDIR", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")
        if k in os.environ
    }
    env.update(
        PATH=os.environ.get("PATH", os.defpath),
        LC_ALL="C",
        TZ="UTC0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    return env


def executable(name: str) -> Record:
    env = environment()
    logical = None
    if name in (*IMOD, *TRACKING):
        require("IMOD_DIR" in env, "set IMOD_DIR to IMOD 5.1.12 installation")
        root = Path(env["IMOD_DIR"]).resolve(strict=True)
        path = root / "bin" / name
        require(
            (root / "VERSION").read_text().strip() == "5.1.12", "expected IMOD 5.1.12"
        )
        args = ["-help"]
        expected = "5.1.12"
    else:
        require(name == RELION, "unknown program")
        found = shutil.which(name)
        require(found, f"missing {name} on PATH")
        logical = Path(str(found)).parent.resolve(strict=True) / name
        path = logical.resolve(strict=True)
        args = ["--version"]
        expected = "5.1.1"
    result = subprocess.run(
        [str(path), *args], capture_output=True, text=True, timeout=12, env=env
    )
    result.check_returncode()
    output = "\n".join((result.stdout, result.stderr))
    version_tokens = re.findall(r"(?i)\bversion\b", output)
    if name == RELION:
        versions = re.findall(r"(?m)^RELION version: (\S+)[ \t]*$", output)
        precision = re.findall(r"(?m)^Precision: BASE=(\S+)[ \t]*$", output)
        require(
            versions == [expected]
            and len(version_tokens) == 1
            and precision == ["double"]
            and len(re.findall(r"(?i)\bBASE\b", output)) == 1,
            f"expected RELION 5.1.1 double, reported version {versions} and BASE {precision}",
        )
    else:
        versions_imod = re.findall(r"(?mi)^\s*(\w+)\s+Version\s+(\S+)", output)
        # Several programs print only Usage on the pinned distributions.
        # A supplied version must identify the expected program and release.
        require(
            re.findall(r"(?m)^\s*Usage:\s+(\S+)", output) == [name]
            and len(version_tokens) == len(versions_imod)
            and (
                versions_imod == [(name, expected)]
                or (not versions_imod and name in USAGE_ONLY)
            ),
            f"{name} version/help mismatch",
        )
    binary = path.parent / "realbin" / name if name in (*IMOD, *TRACKING) else path
    result_record = {
        "path": str(path),
        "version": expected,
        "sha256": digest(path),
        "binary_sha256": digest(binary if binary.is_file() else path),
    }
    if logical is not None and logical != path:
        result_record["discovered_as"] = str(logical)
    return result_record


def recorded_program(name: str, item: Record, expected: str) -> bool:
    """Check saved lookup and invocation as text. The tools may now be absent."""
    fields = {"path", "version", "sha256", "binary_sha256"}
    if set(item) not in (fields, fields | {"discovered_as"}) or not all(
        isinstance(v, str) and "\x00" not in v for v in item.values()
    ):
        return False
    path = Path(item["path"])
    lookup = Path(item["discovered_as"]) if "discovered_as" in item else path
    return (
        all(p.is_absolute() and ".." not in p.parts for p in (path, lookup))
        and lookup.name == name
        and ("discovered_as" not in item or (name == RELION and path != lookup))
        and item["version"] == expected
        and all(
            re.fullmatch("[0-9a-f]{64}", item[key])
            for key in ("sha256", "binary_sha256")
        )
        and (name != RELION or item["binary_sha256"] == item["sha256"])
    )


def doctor(*, measured: bool = False) -> Record:
    programs: Record = {}
    for name in (*IMOD, RELION, *(TRACKING if measured else ())):
        try:
            programs[name] = executable(name)
        except (ValueError, OSError, subprocess.SubprocessError) as e:
            programs[name] = {"error": str(e)}
    return {
        "wedgetomo": __version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "packages": {k: version(k) for k in ("numpy", "pydantic", "mrcfile", "Pillow")},
        "programs": programs,
        "versions_match": all("error" not in p for p in programs.values()),
    }
