"""Pinned native steps shared by the local STA job adapters."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import JsonValue

from . import (
    backend_settings,
    job_budget,
    relion_options,
    relion_profiles,
    sta_builds,
    sta_files,
    sta_jobs,
    sta_options,
    storage,
)
from . import science as s
from .capacity import MIB
from .execution import Execution
from .geometry import require
from .measured import Record
from .storage import Record as Document

if TYPE_CHECKING:
    from . import sta_activity

RELION = "5.1.1 e7823d2"
WARP = "2.0.0dev41 9984e1e"


def variable(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise ValueError(f"set {key} for this native step")
    return value


@lru_cache(maxsize=100)
def _digest(path: Path, stamp: storage.FileVersion) -> str:
    return storage.digest(path)


def _build_digest(path: Path, info: os.stat_result) -> str:
    # Conda can hard-link binaries into the package cache. Project files have
    # stricter ownership rules, so keep this helper specific to native tools.
    stamp = storage.FileVersion(
        info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    )
    return _digest(path.resolve(), stamp)


def dependency_digest(path: Path, info: os.stat_result | None = None) -> str:
    """Share build checks in previews. Verify worker and tracer files at launch."""
    if sta_jobs.previewing.get() and os.access(path, os.R_OK):
        return _build_digest(path, info or path.stat())
    return storage.digest(path)


def executable(name: str) -> tuple[Path, s.Build]:
    if name in relion_profiles.DATA:
        version, expected, key = relion_profiles.DATA[name]
        path = Path(variable("WEDGE_RELION_" + key))
    else:
        expected = sta_builds.PINNED[name]
        version = RELION
        if name in (
            "WarpTools",
            "WarpWorker",
            "WarpWorker2",
            "MTools",
            "MCore",
            "EstimateWeights",
        ):
            path = Path(variable("WEDGE_STA_WARP")) / "bin" / name
            version = WARP
        elif name in ("mpiexec", "hydra_pmi_proxy"):
            path = Path(variable("WEDGE_STA_MPI"))
            if name == "hydra_pmi_proxy":
                path = path.with_name(name)
            version = "MPICH 5.0.2"
        elif (
            name.startswith("relion_python_tomo_")
            or name == "relion_tomo_reconstruct_tomogram"
        ):
            path = Path(variable("WEDGE_RELION_IMPORT")).parent / name
        else:
            path = (
                Path(
                    variable(
                        "WEDGE_STA_CUDA"
                        if name == "relion_refine"
                        else "WEDGE_STA_RELION"
                    )
                )
                / name
            )
    if not path.is_file() or not path.is_absolute() or not os.access(path, os.X_OK):
        raise ValueError(f"missing native executable {name}, check {path}")
    actual = _build_digest(path, path.stat())
    require(
        actual == expected, f"unqualified {name} build {actual}, expected {expected}"
    )
    return path, s.Build(name=name, version=version, sha256=actual)


def environment() -> dict[str, str]:
    return dict(
        LC_ALL="C.UTF-8",
        LANG="C.UTF-8",
        TZ="UTC",
        CUDA_VISIBLE_DEVICES="",
        OMP_THREAD_LIMIT="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PATH="/usr/bin:/bin",
    )


@dataclass(frozen=True)
class Call:
    command: s.Command
    argv: list[str]
    env: dict[str, str]
    builds: tuple[s.Build, ...]
    acceleration: sta_activity.Route | None = None

    def run(self, work: sta_files.Work) -> str:
        require(
            work.ctx.plan["commands"][work.ctx.index] == self.argv,
            "unexpected STA command",
        )
        return work.command(self.env)


def relion(
    command: s.Command,
    *,
    delegates: tuple[str, ...] = (),
    overrides: Mapping[str, str] | None = None,
) -> Call:
    path, main = executable(command.program)
    env = environment()
    builds = [main]
    paths: list[str] = []
    libs: list[str] = []
    if command.program.startswith("relion_python_tomo_"):
        python, dep = executable("python")
        paths.append(str(python.parent))
        env["PYTHONPATH"] = variable("WEDGE_RELION_SRC")
        builds.append(dep)
    else:
        libs.append(
            variable(
                "WEDGE_STA_GPU_LIB"
                if command.program.startswith("relion_refine")
                else "WEDGE_STA_RELION_LIB"
            )
        )
    for name in delegates:
        binary, dep = executable(name)
        paths.append(str(binary.parent))
        builds.append(dep)
        if name == "gs":
            root = binary.parent.parent
            fonts = root / "share/fonts"
            resources = root / "share/ghostscript/10.06.0"
            lib = [
                resources / p
                for p in ("Resource/Init", "Resource/Font", "lib", "iccprofiles")
            ]
            lib.extend(fonts / p for p in ("type1/urw-base35", "opentype/urw-base35"))
            libs.append(str(root / "lib/x86_64-linux-gnu"))
            env.update(
                RELION_GS_EXECUTABLE="gs",
                GS_LIB=os.pathsep.join(map(str, lib)),
                GS_FONTPATH=str(fonts / "type1/urw-base35"),
                GS_OPTIONS=f"-sICCProfilesDir={resources}/iccprofiles/",
            )
    env["PATH"] = os.pathsep.join([*paths, env["PATH"]])
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    env.update(overrides or {})
    return Call(command, [str(path), *command.arguments], env, tuple(builds))


def manager(tool: str, values: dict[str, JsonValue]) -> s.Command:
    settings = backend_settings.Settings(
        format="wedge.native-settings/1",
        package="RELION",
        build=RELION,
        tool=tool,
        parameters=values,
    )
    invocation = relion_options.compile(settings)
    return s.Command(program=invocation.program, arguments=invocation.argv)


def command(tool: str, *, mpi: bool = False, **values: JsonValue) -> s.Command:
    return native_arguments(sta_options.Options(tool=tool, mpi=mpi, values=values))


def native_arguments(opts: sta_options.Options) -> s.Command:
    return s.Command(
        program=sta_options.executable(opts.tool, opts.mpi), arguments=opts.arguments()
    )


def step(
    preview: Document,
    calls: Sequence[Call],
    execute: Callable[[sta_files.Work], Record],
    *,
    retained: int = 0,
    scratch: int = 64 * MIB,
    memory: int = 256 * MIB,
    effective: tuple[s.Setting, ...] = (),
    threads: int = 1,
) -> sta_jobs.Step:
    from . import sta_activity

    accelerator = sta_activity.plan(
        {i: c.acceleration for i, c in enumerate(calls, 1) if c.acceleration}
    )
    builds = {build.name: build for call in calls for build in call.builds}
    commands = tuple(call.command for call in calls)

    def run(ctx: Execution) -> sta_jobs.Result:
        work = sta_files.Work(ctx)
        value = execute(work)
        resources = [s.Setting(name="threads", value=threads)]
        if accelerator:
            require(hasattr(value, "tree"), "missing GPU evidence bindings")
            for event in ctx.device_evidence:
                number = str(event["step"])
                folder = work.path / ".activity" / number
                summary = folder / "summary.json"
                summary.write_text(storage.encode(event) + "\n")
                for file in [summary, *sorted(folder.glob("*.cuda.gz"))]:
                    work.collect(
                        f"Activity/{work.revision}/{number}/{file.name}",
                        "diagnostic",
                        path=file,
                    )
                resources.extend(
                    [
                        s.Setting(
                            name="gpu_devices_" + number,
                            value=tuple(event["peak_board_bytes"]),
                        ),
                        s.Setting(
                            name="gpu_peak_board_" + number,
                            value=tuple(event["peak_board_bytes"].values()),
                            unit="B",
                        ),
                        s.Setting(
                            name="gpu_wall_" + number, value=event["wall_s"], unit="s"
                        ),
                    ]
                )
            value = value.model_copy(update={"tree": work.tree})
        return sta_jobs.Result(
            value,
            work.output,
            tuple(builds.values()),
            commands,
            effective,
            tuple(resources),
            commands[-1].program if commands else "wedgetomo",
        )

    return sta_jobs.Step(
        {
            **preview,
            **({"accelerator": accelerator} if accelerator else {}),
            "commands": [c.model_dump(mode="json") for c in commands],
            "builds": [b.model_dump(mode="json") for b in builds.values()],
        },
        run,
        job_budget.Cost(
            retained + (128 * MIB if accelerator else 0),
            scratch + (MIB * 1024 if accelerator else 0),
            64 * MIB,
            memory,
        ),
        commands=tuple(c.argv for c in calls),
        software={k: str(b.sha256) for k, b in builds.items()},
    )
