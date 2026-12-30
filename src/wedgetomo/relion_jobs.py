"""Run pinned RELION tomography commands in one supervised job workspace."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import Field, model_validator

from . import (
    cuda_events,
    gpu_record,
    profiles,
    relion_actor,
    relion_align,
    relion_align_at2,
    relion_ctf,
    relion_dependencies,
    relion_import,
    relion_motion,
    relion_tomogram,
    science,
    snapshot,
    storage,
    warp_etomo_env,
)
from . import relion_profiles as rp
from .geometry import require
from .measured import Asset, Name, Record, Size

if TYPE_CHECKING:
    from .execution import Execution

RUN = "relion-run.json"
DONE = "relion-complete.json"
PRIVATE = "relion-work"
MANAGER = "task/manager.log"
TRACE = "task/trace.json"
Modules = {
    rp.SERIAL: relion_import,
    rp.MOTION: relion_motion,
    **dict.fromkeys(rp.CTF_ROUTES, relion_ctf),
    rp.TOMO: relion_tomogram,
    **dict.fromkeys(rp.AT2_ROUTES, relion_align),
    **dict.fromkeys(rp.IMOD, relion_align),
}

Details = Annotated[
    relion_import.Result
    | relion_motion.Result
    | relion_ctf.Result
    | relion_align.Result
    | relion_align_at2.Result
    | relion_align_at2.WbpResult
    | relion_tomogram.Result,
    Field(discriminator="format"),
]
Job = (
    relion_import.Plan
    | relion_motion.Plan
    | relion_ctf.Plan
    | relion_align.Plan
    | relion_align_at2.Plan
    | relion_tomogram.Plan
)


class Call(Record):
    program: Name
    arguments: tuple[Name, ...]
    pid: Size
    exit: Literal[0]
    elapsed_ns: Size


class Completion(Record):
    manager: Name
    pid: Size
    exit: Literal[0]
    elapsed_ns: Size
    delegates: science.Index0
    image_links: tuple[Name, ...]


def _expected(key: str, count: int) -> tuple[str, ...]:
    if key in rp.AT2_ROUTES:
        return ("AreTomo2", "gs")
    if key == rp.MOTION:
        return ("gs",) * 4
    if key in rp.CTF_ROUTES:
        return ("ctffind",) * count + ("gs",)
    if key in rp.IMOD:
        return ("batchruntomo",) if key in rp.PYTHON else ("batchruntomo", "gs")
    return ()


class Result(Record):
    format: Literal["wedge.relion-job/1"] = "wedge.relion-job/1"
    operation: Name
    details: Details
    completion: Completion
    children: tuple[Call, ...]
    explanation: Name
    evidence: tuple[Asset, ...]
    gpu: gpu_record.Summary | None = None

    @property
    def view_ids(self) -> tuple[str, ...]:
        return self.details.view_ids

    @model_validator(mode="after")
    def _complete(self) -> Self:
        key = self.operation
        require(
            key in rp.TOOLS
            and key == self.details.operation
            and len(set(self.view_ids)) == len(self.view_ids) > 0
            and self.completion.manager == profiles.get(key).binaries[0].name
            and self.completion.delegates == len(self.children)
            and tuple(c.program for c in self.children)
            == _expected(key, len(self.view_ids))
            and tuple(a.path for a in self.evidence) == (RUN, DONE, MANAGER, TRACE),
            "incomplete RELION manager or delegated execution",
        )
        if key in rp.CTF_ROUTES:
            links = self.completion.image_links
            require(
                len(set(links)) == len(links) == len(self.view_ids),
                "missing RELION image links",
            )
        require(
            (self.gpu is not None) == (key in rp.AT2_ROUTES),
            "wrong RELION device attribution",
        )
        if self.gpu is not None:
            self.gpu.limits(key, 3600)
        return self

    def check(self, contents: dict[str, str]) -> None:
        require(
            all(contents.get(a.path) == a.sha256 for a in self.evidence)
            and all(
                contents.get("task/" + a.path) == a.sha256 for a in self.details.assets
            ),
            "RELION products do not match the native archive",
        )


@dataclass(frozen=True)
class Plan:
    key: str
    job: Job
    summary: str

    @property
    def inputs(self) -> dict[str, str]:
        return self.job.inputs

    @property
    def controls(self) -> dict[str, str]:
        return {k: v.decode("utf8") for k, v in self.job.controls.items()}

    @property
    def commands(self) -> tuple[science.Command, ...]:
        return (self.job.command,)

    def working(self) -> set[str]:
        return {RUN, DONE, MANAGER, TRACE}


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    job: Job = Modules[key].plan(root, m, key, params)
    require(
        job.command.program == profiles.get(key).binaries[0].name,
        "incorrect RELION manager",
    )
    if key in rp.CTF_ROUTES:
        # The pinned C++ manager builds absolute image links with char cwd[180].
        # Fail early if even the project root cannot fit, then check the attempt path.
        require(
            len(os.fsencode(root)) < 180, "choose a shorter RELION CTFFIND project path"
        )
    return Plan(key, job, rp.explanation(key, params))


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    retained, scratch = Modules[key].space(m, key, params)
    return int(retained), int(scratch)


def commands(cfg: Plan) -> tuple[list[list[str]], list[list[str]]]:
    return [[sys.executable, "-I", str(Path(relion_actor.__file__).resolve())]], [
        [DONE, TRACE]
    ]


def _executables(key: str) -> dict[str, Path]:
    result = {}
    for binary in profiles.get(key).binaries:
        path = profiles.resolve(binary)
        if path is None or profiles.identify(binary).state != "verified":
            raise ValueError(f"missing or changed RELION dependency {binary.name}")
        result[binary.name] = path
    return result


def _setup(directory: Path, cfg: Plan) -> storage.Record:
    key = cfg.key
    job = cfg.job
    executables = _executables(key)
    work = directory / PRIVATE
    work.mkdir(mode=0o700)
    for part in ("home", "tmp"):
        (work / part).mkdir(mode=0o700)
    base = dict(
        HOME=str(work / "home"),
        TMPDIR=str(work / "tmp"),
        XDG_CACHE_HOME=str(work / "home/.cache"),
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
    paths = [str(work / "bin")]
    env = base.copy()
    children: dict[str, dict[str, str]] = {}
    if key in rp.AT2_ROUTES:
        paths_at2 = dict.fromkeys(
            str(lib.parent) for lib in relion_dependencies.at2_libraries()
        )
        children["AreTomo2"] = {**base, "LD_LIBRARY_PATH": os.pathsep.join(paths_at2)}
    if key in rp.PYTHON:
        paths.append(str(executables["python"].parent))
        env["PYTHONPATH"] = os.environ["WEDGE_RELION_SRC"]
    else:
        env["LD_LIBRARY_PATH"] = os.environ["WEDGE_RELION_LIB"]
    if "gs" in executables:
        gs = executables["gs"].parent.parent
        fonts = gs / "share/fonts"
        resources = gs / "share/ghostscript/10.06.0"
        lib = [
            resources / p
            for p in ("Resource/Init", "Resource/Font", "lib", "iccprofiles")
        ]
        lib.extend(fonts / f for f in ("type1/urw-base35", "opentype/urw-base35"))
        children["gs"] = dict(
            base,
            LD_LIBRARY_PATH=str(gs / "lib/x86_64-linux-gnu"),
            GS_LIB=os.pathsep.join(map(str, lib)),
            GS_FONTPATH=str(fonts / "type1/urw-base35"),
            GS_OPTIONS=f"-sICCProfilesDir={resources}/iccprofiles/",
        )
        env["RELION_GS_EXECUTABLE"] = "gs"
    if key in rp.IMOD:
        imod = executables["batchruntomo"].parent.parent
        paths.append(str(imod / "bin"))
        env["IMOD_DIR"] = str(imod)
        runtime = warp_etomo_env.discover({**os.environ, "WEDGE_ETOMO_IMOD": str(imod)})
        child = warp_etomo_env.environment(work / "etomo", runtime)
        child["PATH"] += os.pathsep + str(executables["alignlog"].parent)
        child["LD_LIBRARY_PATH"] = (
            str(imod / "qtlib") + os.pathsep + child["LD_LIBRARY_PATH"]
        )
        children["batchruntomo"] = child
    links: tuple[str, ...] = ()
    if isinstance(job, relion_ctf.Plan):
        require(
            len(os.fsencode(directory / "task")) < 180,
            "RELION CTFFIND needs a shorter path (attempt directory under 180 bytes)",
        )
        links = tuple(sorted(job.sources))
        children["ctffind"] = {**base, "LC_ALL": "C"}
    env["PATH"] = os.pathsep.join((*paths, base["PATH"]))
    return dict(
        command=job.command.model_dump(mode="json"),
        image_links=links,
        ctffind5=key == rp.CTF5,
        executables={n: str(p) for n, p in executables.items()},
        children=children,
        environment=env,
        expected=_expected(key, len(links)),
    )


def _stage(ctx: Execution, cfg: Plan) -> None:
    task = ctx.directory / "task"
    task.mkdir(mode=0o700)
    for name, resource in cfg.job.sources.items():
        dest = task / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open_asset(ctx.root, resource) as src, dest.open("xb") as out:
            while chunk := src.read(4 << 20):
                ctx.check()
                out.write(chunk)
        ctx.expected["task/" + name] = resource.sha256
    for name, data in cfg.job.controls.items():
        (task / name).parent.mkdir(parents=True, exist_ok=True)
        ctx.control("task/" + name, data)
    ctx.control(RUN, (storage.encode(_setup(ctx.directory, cfg)) + "\n").encode())


def _files(ctx: Execution, cfg: Plan) -> set[str]:
    names = {RUN, DONE, MANAGER, TRACE}
    directory = ctx.directory / "task"
    for file in directory.rglob("*"):
        require(not file.is_symlink(), "unexpected RELION result link")
        if not file.is_file():
            continue
        name = file.relative_to(directory).as_posix()
        if name in cfg.job.sources:
            continue
        if cfg.key in rp.AT2_ROUTES and name == "out/external/S4/S4.mrc":
            # The reader checked the staged, tilt-ordered copy against the originals.
            continue
        if cfg.key in rp.IMOD and (
            name.endswith("~")
            or name in ("out/external/S4/S4.mrc", "out/external/S4/S4_preali.mrc")
        ):
            # The reader verified stack sections and pitch. Keep its immutable
            # sources, raw angle list and final transforms, omit working copies.
            continue
        names.add("task/" + name)
    for name in sorted(names):
        if name not in ctx.receipts and name not in ctx.expected:
            ctx.check()
            ctx.receipts[name] = ctx.seal(name)
    return names


def run(ctx: Execution, cfg: Plan) -> tuple[Result, set[str]]:
    _stage(ctx, cfg)
    log = ctx.run()
    ctx.control(MANAGER, log.encode("utf8"))
    ctx.receipts[MANAGER] = ctx.seal(MANAGER)
    ctx.check()
    details = cfg.job.read(ctx.directory / "task", log)
    names = _files(ctx, cfg)
    raw = json.loads((ctx.directory / TRACE).read_bytes())
    calls = []
    for row in raw:
        args = list(row["arguments"])
        if row["program"] == "batchruntomo":
            # Keep the original path and bytes in the archive. The manager
            # creates a random directory for this directive on the Python path.
            args[1] = "etomo.adoc"
        calls.append(Call.model_validate({**row, "arguments": tuple(args)}))
    gpu = None
    if cfg.key in rp.AT2_ROUTES:
        require(
            ctx.gpu is not None and len(ctx.device_evidence) == 1 and bool(calls),
            "missing RELION GPU activity",
        )
        report, trace = cuda_events.artifacts(cfg.key, 1)
        raw_report = ctx.device_evidence[0]
        with (ctx.directory / trace).open("rb") as events:
            gpu_record.verify(
                raw_report,
                events,
                len(details.view_ids),
                ctx.attempt,
                timeout_s=ctx.plan["resources"]["timeout_s"],
                profile=cfg.key,
                worker_pid=calls[0].pid,
            )
        ctx.control(report, (storage.encode(raw_report) + "\n").encode())
        gpu = gpu_record.Summary.model_validate(gpu_record.summary(raw_report))
    result = Result(
        operation=cfg.key,
        details=details,
        explanation=cfg.summary,
        gpu=gpu,
        children=tuple(calls),
        completion=Completion.model_validate_json((ctx.directory / DONE).read_bytes()),
        evidence=tuple(
            Asset(
                path=name,
                sha256=ctx.receipts[name][-1],
            )
            for name in (RUN, DONE, MANAGER, TRACE)
        ),
    )
    return result, names


def audit_device(root: Path, m: science.Member, result: Result) -> None:
    """Reconcile both the saved device observation and the manager's child call."""
    if result.gpu is None:
        return
    report, trace = cuda_events.artifacts(result.operation, 1)
    assets = m.resources()
    with snapshot.open_asset(root, assets[report]) as source:
        data = source.read(snapshot.MAX_DOCS + 1)
    require(
        len(data) <= snapshot.MAX_DOCS
        and hashlib.sha256(data).hexdigest() == assets[report].sha256,
        "changed RELION GPU record",
    )
    raw = json.loads(data)
    require(
        gpu_record.Summary.model_validate(gpu_record.summary(raw)) == result.gpu,
        "RELION GPU summary disagrees with its activity record",
    )
    with snapshot.open_asset(root, assets[trace]) as events:
        gpu_record.verify(
            raw,
            events,
            len(result.view_ids),
            None,
            profile=result.operation,
            worker_pid=result.children[0].pid,
        )
