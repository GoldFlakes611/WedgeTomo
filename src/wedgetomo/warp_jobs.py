"""One isolated Warp manager/worker pair per step of a native project job.

The project stores controls and native files alongside an immutable source.
Only complete queues with verified processing and physical computation enter
a report. The optional IMOD and AreTomo3 delegates have separate checks.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import Field, model_validator

from . import (
    cuda_events,
    gpu_record,
    native_profiles,
    profiles,
    science,
    snapshot,
    storage,
    warp_device,
    warp_etomo_env,
    warp_film_job,
    warp_series,
    warp_tilt_ctf,
    warp_tomogram,
)
from .geometry import require
from .measured import Asset, Name, Record, Size

if TYPE_CHECKING:
    from .execution import Execution

RUN = "warp-run.json"
FILMS = ("warp.film", "warp.export")
SPLIT = "warp.tilt-ctf"
TOMOGRAM = "warp.tomogram"


def explanation(key: str) -> str:
    if key == warp_device.DELEGATED:
        return warp_series.AT_NOTE
    if key in native_profiles.ETOMO:
        return (
            "WarpWorker2 stacks selected views on GPU. IMOD 5.1.12 uses batchruntomo and submfg on CPU. "
            "One fixed-axis fit. Check all tracking residuals and the Warp field-of-view selection."
        )
    if key == TOMOGRAM:
        return (
            "Warp uses the imported optical model and dose in reconstruction. "
            "Deconvolution, if requested, replaces the half maps and adds a separate full map. No dirt masks."
        )
    if key == SPLIT:
        return (
            "Each calibrated image is fitted once before the joint tilt CTF fit. "
            "Positive optical hand is supplied. No hand search or specimen-hand determination."
        )
    if key in FILMS:
        return (
            "One calibrated movie. Dose weighting, if selected, uses the original frame indices "
            "starting at the movie origin. Check fitted trajectories and optical quality."
        )
    return (
        "The measured Warp series remains separate from the original project geometry."
    )


class StepEvidence(Record):
    operation: warp_device.Operation
    inputs: Size
    worker: gpu_record.Summary
    delegated_kernel_count: Size | None
    completion: Asset


Details = Annotated[
    warp_film_job.FilmResult
    | warp_series.Result
    | warp_tilt_ctf.TiltResult
    | warp_tomogram.TomogramResult,
    Field(discriminator="format"),
]


class Result(Record):
    format: Literal["wedge.warp-job/1"] = "wedge.warp-job/1"
    operation: Name
    details: Details
    steps: tuple[StepEvidence, ...]
    explanation: Name
    log_names_hex: dict[Name, Name]

    @property
    def view_ids(self) -> tuple[str, ...]:
        if isinstance(self.details, warp_film_job.FilmResult):
            return (self.details.view_id,)
        return self.details.view_ids

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        require(
            self.operation == self.details.operation
            and self.operation in native_profiles.WARP
            and len(self.steps) == (2 if self.operation == SPLIT else 1)
            and len(self.view_ids) == len(set(self.view_ids)) > 0,
            "inconsistent Warp job or view identities",
        )
        for i, step in enumerate(self.steps, 1):
            step.operation.check(self.operation, i, step.inputs)
            require(
                step.inputs == len(self.view_ids)
                and (step.delegated_kernel_count is not None)
                == (self.operation == warp_device.DELEGATED)
                and step.completion.path == _done(i),
                "incomplete Warp GPU or queue evidence",
            )
        return self

    def check(self, contents: dict[str, str]) -> None:
        files = [s.completion for s in self.steps]
        more = self.details
        if isinstance(more, warp_film_job.FilmResult):
            files.extend(more.report.sources)
        elif isinstance(more, warp_tilt_ctf.TiltResult):
            files.extend(more.sources)
        elif isinstance(more, warp_series.Result):
            require(warp_series.XML in contents, "missing native tilt metadata")
            stem = warp_series.STAGE + "/S4"
            if more.stack:
                files.extend(
                    (
                        Asset(path=stem + ".st", sha256=more.stack.sha256),
                        Asset(path=stem + ".rawtlt", sha256=more.stack.rawtlt_sha256),
                    )
                )
            if more.child:
                files.extend(
                    (
                        Asset(path=stem + ".aln", sha256=more.child.model.aln_sha256),
                        Asset(
                            path=stem + "_Imod/S4_st.mrc",
                            sha256=more.child.unaligned_stack_sha256,
                        ),
                    )
                )
            if more.etomo:
                files.append(
                    Asset(path=stem + ".fid", sha256=more.etomo.tracked_model_sha256)
                )
        else:
            files.extend(
                (
                    more.metadata.xml,
                    more.metadata.settings,
                    more.worker.log,
                    more.worker.task,
                )
            )
            files.extend(v.asset for v in more.volumes)
        require(
            all(contents.get(f.path) == f.sha256 for f in files)
            and self.log_names_hex.keys() <= contents.keys(),
            "native Warp result disagrees with archive inventory",
        )


def _done(i: int) -> str:
    return f"stage-{i}-complete.json"


@dataclass(frozen=True)
class Step:
    folder: str
    setup: tuple[tuple[str, ...], ...]
    manager: tuple[str, ...]
    tasks: int
    count: int
    operation: warp_device.Operation

    def command(self) -> tuple[science.Command, ...]:
        return (
            *(
                science.Command(program="WarpTools", arguments=argv)
                for argv in (*self.setup, self.manager)
            ),
            science.Command(
                program="WarpWorker2",
                arguments=("-d", "0", "-q", "proc/tasks", "--log-dir", "proc/logs"),
            ),
        )


@dataclass(frozen=True)
class Plan:
    key: str
    job: warp_series.Plan | warp_film_job.Plan | warp_tilt_ctf.Plan | warp_tomogram.Plan
    steps: tuple[Step, ...]

    @property
    def inputs(self) -> dict[str, str]:
        return self.job.inputs

    @property
    def controls(self) -> dict[str, str]:
        out = {
            "warp-stages.json": storage.encode(
                [
                    dict(
                        folder=s.folder,
                        tasks=s.tasks,
                        settings=s.setup,
                        manager=s.manager,
                        worker=s.operation.model_dump(mode="json"),
                    )
                    for s in self.steps
                ]
            )
            + "\n",
            "warp-disclosure.txt": explanation(self.key) + "\n",
        }
        if isinstance(self.job, warp_series.Plan):
            out[warp_series.TOMOSTAR] = self.job.star
            if self.job.etomo:
                out["etomo-expected.adoc"] = self.job.etomo.directive
        return out

    @property
    def commands(self) -> tuple[science.Command, ...]:
        cmds = tuple(c for s in self.steps for c in s.command())
        if isinstance(self.job, warp_series.Plan):
            cmds += tuple(
                science.Command(program=v[0], arguments=v[1:])
                for v in self.job.delegates()
            )
        return cmds

    def working(self) -> set[str]:
        return {
            RUN,
            *self.controls,
            *(_done(i) for i in range(1, len(self.steps) + 1)),
            "frame.settings",
            "tilt.settings",
            "setup-0.log",
            "manager.log",
            "worker.log",
        }


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    require(
        key in native_profiles.WARP
        and not set(native_profiles.roles(key)).intersection(m.resources()),
        "select a parent revision without this Warp result",
    )
    if key in FILMS:
        f = warp_film_job.plan(root, m, key, params)
        p = f.request
        n = p.spec.frames
        retained = (sum(r.retained is not None for r in p.ledger),) if p.export else ()
        op = warp_device.Operation(
            verb=f.manager[0],
            frames=(n,),
            retained=retained,
            resampled=p.pitch_A != p.spec.pitch_A,
            use_sum=bool(p.fit and p.fit.settings.use_sum),
        )
        return Plan(key, f, (Step(".", f.setup, f.manager, 1, 1, op),))
    if key == SPLIT:
        t = warp_tilt_ctf.plan(root, m, key, params)
        n = len(t.views)
        return Plan(
            key,
            t,
            (
                Step(
                    "seeds",
                    t.seed_setup,
                    t.seed_manager,
                    n,
                    n,
                    warp_device.Operation(
                        verb="fs_ctf", frames=tuple(s.spec.frames for s in t.seed_plans)
                    ),
                ),
                Step(
                    "tilt",
                    t.setup,
                    t.manager,
                    1,
                    n,
                    warp_device.Operation(verb="ts_ctf"),
                ),
            ),
        )
    if key == TOMOGRAM:
        z = warp_tomogram.plan(root, m, key, params)
        return Plan(
            key, z, (Step(".", z.setup, z.manager, 1, len(m.included), z.operation),)
        )
    w = warp_series.plan(root, m, key, params)
    return Plan(
        key, w, (Step(".", w.setup, w.manager, 1, len(w.view_ids), w.operation),)
    )


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    if key in FILMS:
        return warp_film_job.space(m, key, params)
    if key == SPLIT:
        return warp_tilt_ctf.space(m, key, params)
    if key == TOMOGRAM:
        return warp_tomogram.space(m, key, params)
    return warp_series.space(m, key, params)


def commands(cfg: Plan) -> tuple[list[list[str]], list[list[str]]]:
    argv = [
        sys.executable,
        "-I",
        str(Path(__file__).resolve().with_name("warp_actor.py")),
        str(profiles.resolve(profiles.WARP[0])),
        str(profiles.resolve(profiles.WARP[2])),
        RUN,
    ]
    return [argv.copy() for s in cfg.steps], [
        [_done(i)] for i in range(1, len(cfg.steps) + 1)
    ]


def builds(key: str) -> tuple[science.Build, ...]:
    def binary(
        b: profiles.Binary, release: str, launcher: profiles.Binary | None = None
    ) -> science.Build:
        return science.Build(
            name=b.name,
            version=release,
            sha256=b.sha256,
            launcher_sha256=launcher.sha256 if launcher else None,
        )

    warp = profiles.WARP
    trace = (
        binary(warp[1], profiles.WARP_RELEASE, warp[0]),
        binary(warp[2], profiles.WARP_RELEASE),
        science.Build(name="wedge-trace", version="1", sha256=profiles.PROFILER),
        science.Build(name="cupti", version="12", sha256=profiles.CUPTI),
    )
    if key == warp_device.DELEGATED:
        return (*trace, binary(profiles.ARETOMO[1], "2.2.2", profiles.ARETOMO[0]))
    if key in native_profiles.ETOMO:
        return (
            *trace,
            science.Build(
                name="Etomo", version="5.1.12", sha256=native_profiles.ETOMO_DIGEST
            ),
            science.Build(
                name="batchruntomo",
                version="5.1.12",
                sha256="241276dabd84689f2dc692c7d9db402ec0dffa5963980e147535852549debc66",
            ),
            science.Build(
                name="submfg",
                version="5.1.12",
                sha256="98eeeb6d90711100a82b0c3f8269a6654867004b02384bc99d673a63e579202b",
            ),
        )
    return trace


def wrappers(commands: tuple[science.Command, ...]) -> tuple[str, ...]:
    return tuple(
        "WarpTools " + c.arguments[0]
        for c in commands
        if c.program == "WarpTools"
        and c.arguments
        and c.arguments[0] != "create_settings"
    )


def verify_programs(key: str, trace: science.Execution) -> None:
    programs = tuple(c.program for c in trace.commands)
    step: tuple[str, ...] = ("WarpTools", "WarpWorker2")
    if key != TOMOGRAM:
        step = ("WarpTools", *step)
    expected = step * 2 if key == SPLIT else step
    if key == warp_device.DELEGATED:
        expected += ("AreTomo3",)
    if key in native_profiles.ETOMO:
        expected += ("batchruntomo", "submfg")
    require(
        trace.builds[1:] == builds(key)
        and programs == expected
        and trace.wrappers == wrappers(trace.commands)
        and len(trace.wrappers) == (2 if key == SPLIT else 1)
        and all(
            w.removeprefix("WarpTools ") in warp_device.STEPS[key, i]
            for i, w in enumerate(trace.wrappers, 1)
        ),
        "Warp programs, worker builds or delegation differ from profile",
    )


def _environment(ctx: Execution, key: str) -> dict[str, str]:
    worker = profiles.resolve(profiles.WARP[2])
    if not worker:
        raise ValueError("missing Warp worker")
    path = f"{worker.parent}:/usr/bin:/bin"
    if key in native_profiles.ETOMO:
        return warp_etomo_env.setup(
            ctx.directory / "etomo",
            ctx.directory,
            warp_etomo_env.discover(os.environ),
            path,
        )
    if key == warp_device.DELEGATED:
        launcher = profiles.resolve(profiles.ARETOMO[0])
        require(
            launcher and storage.digest(launcher) == profiles.ARETOMO[0].sha256,
            "missing or changed AreTomo3 launcher",
        )
        # The alias records the real working directory and argument vector.
        # execv keeps the CUDA process a direct child of WarpWorker2.
        directory = ctx.directory / "aretomo"
        directory.mkdir(mode=0o700)
        log = directory / "call.json"
        alias = directory / "AreTomo3"
        alias.write_text(
            f"#!{sys.executable} -I\n"
            "import json,os,sys\n"
            f"with open({str(log)!r},'x') as f:\n"
            "    json.dump(dict(cwd=os.getcwd(),pid=os.getpid(),parent=os.getppid(),"
            "argv=['AreTomo3',*sys.argv[1:]]),f)\n"
            f"os.execv({str(launcher)!r},[{str(launcher)!r},*sys.argv[1:]])\n",
            encoding="utf8",
        )
        alias.chmod(0o700)
        return {"PATH": str(directory) + ":" + path}
    return {}


def _stage(ctx: Execution, cfg: Plan) -> None:
    staged = cfg.job.stage(ctx)
    for name, text in cfg.controls.items():
        if name in staged:
            require(
                (ctx.directory / name).read_bytes() == text.encode(),
                "staged Warp control differs from recipe",
            )
        else:
            ctx.control(name, text.encode())
    copies = {
        s: s.removeprefix("prior/") for s in sorted(staged) if s.startswith("prior/")
    }
    env = _environment(ctx, cfg.key)
    steps = [
        dict(
            folder=s.folder,
            setup=s.setup,
            manager=s.manager,
            count=s.tasks,
            environment=env,
            copies=copies,
        )
        for s in cfg.steps
    ]
    ctx.control(
        RUN, (storage.encode(dict(attempt=ctx.attempt, steps=steps)) + "\n").encode()
    )


def _device(ctx: Execution, key: str, i: int, step: Step) -> StepEvidence:
    raw = ctx.device_evidence[i - 1]
    report, trace = cuda_events.artifacts(key, i)
    origin = _done(i)
    data = json.loads((ctx.directory / origin).read_bytes())
    require(
        data["attempt"] == ctx.attempt
        and data["step"] == i
        and data["count"] == len(data["tasks"]) == step.tasks
        and data["queue_empty"] is True
        and data["plan_sha256"] == ctx.receipts[RUN][-1]
        and raw["native_worker"]["pid"] == data["worker"]["pid"]
        and raw["supervisor"]["pid"] == data["actor_pid"]
        and data["manager"]["argv"][1:] == list(step.manager),
        "completed queue does not correspond to this operation and measured worker",
    )
    delegated = None
    with ExitStack() as opened:
        child = None
        if key == warp_device.DELEGATED:
            record = json.loads((ctx.directory / "aretomo/call.json").read_bytes())
            require(
                record["pid"] == raw["delegated"]["native_worker"]["pid"]
                and record["parent"] == data["worker"]["pid"],
                "wrong AreTomo3 alignment process",
            )
            child = opened.enter_context(
                (ctx.directory / warp_device.delegated_trace_name(i)).open("rb")
            )
            delegated = raw["delegated"]["cuda"]["kernel_count"]
        activity = opened.enter_context((ctx.directory / trace).open("rb"))
        gpu_record.verify(
            raw,
            activity,
            step.count,
            ctx.attempt,
            timeout_s=ctx.plan["resources"]["timeout_s"],
            profile=key,
            step=i,
            operation=step.operation,
            delegated_trace=child,
        )
    ctx.control(report, (storage.encode(raw) + "\n").encode())
    return StepEvidence(
        operation=step.operation,
        inputs=step.count,
        completion=Asset(path=origin, sha256=ctx.receipts[origin][-1]),
        worker=gpu_record.Summary.model_validate(gpu_record.summary(raw)),
        delegated_kernel_count=delegated,
    )


def _native_files(ctx: Execution, cfg: Plan) -> set[str]:
    # Retain every manager/worker result and log. The immutable input revision
    # already stores the original images. Generated XML and TOMOSTAR controls
    # are small and stay in their native relative locations for reloading.
    names = {RUN, *cfg.controls}
    for i, step in enumerate(cfg.steps, 1):
        names.add(_done(i))
        folder = ctx.directory / step.folder
        for item in (
            "*.settings",
            "manager.log",
            "worker.log",
            "setup-*.log",
            "proc/**/*",
            "data/*.tomostar",
            "data/*.xml",
        ):
            names.update(
                p.relative_to(ctx.directory).as_posix()
                for p in folder.glob(item)
                if p.is_file()
            )
    if cfg.key in native_profiles.ETOMO:
        names.update(
            p.relative_to(ctx.directory).as_posix()
            for p in (ctx.directory / "etomo/calls").rglob("*")
            if p.is_file()
        )
    if cfg.key == warp_device.DELEGATED:
        names.add("aretomo/call.json")
    for name in sorted(names):
        if name not in ctx.receipts and name not in ctx.expected:
            ctx.receipts[name] = ctx.seal(name)
    return names


def portable(name: str) -> str:
    path = Path(name)
    if (
        path.parent.name.endswith("_Log")
        and path.parent.parent.as_posix() == warp_series.STAGE
    ):
        prefix = path.parent.name.removesuffix("_Log")
        suffix = path.name.removeprefix(prefix)
        require(
            path.name.startswith(prefix)
            and suffix in ("_AT_GL.csv", "_AT_LT.csv", "_MC_GL.csv", "_MC_LO.csv"),
            "unrecognized delegated log",
        )
        return warp_series.STAGE + "/native-logs/" + suffix[1:]
    return name


def run(ctx: Execution, cfg: Plan) -> tuple[Result, set[str]]:
    _stage(ctx, cfg)
    measurements = []
    for i, step in enumerate(cfg.steps, 1):
        if i == 2 and isinstance(cfg.job, warp_tilt_ctf.Plan):
            cfg.job.between(ctx)
        ctx.run()
        measurements.append(_device(ctx, cfg.key, i, step))
    ctx.check()
    details = cfg.job.read(ctx.directory)
    names = _native_files(ctx, cfg)
    logs = {portable(s): os.fsencode(s).hex() for s in names if portable(s) != s}
    result = Result(
        operation=cfg.key,
        details=details,
        steps=tuple(measurements),
        explanation=explanation(cfg.key),
        log_names_hex=logs,
    )
    return result, names


def audit(root: Path, m: science.Member, report: Result) -> None:
    """Verify the profiler activity on reload without requiring a live device."""
    assets = m.resources()
    key = report.operation
    for i, s in enumerate(report.steps, 1):
        name, trace = cuda_events.artifacts(key, i)
        with snapshot.open_asset(root, assets[name]) as f:
            raw = f.read(snapshot.MAX_DOCS + 1)
        require(
            len(raw) <= snapshot.MAX_DOCS
            and hashlib.sha256(raw).hexdigest() == assets[name].sha256,
            "missing or changed stored GPU report",
        )
        data = json.loads(raw)
        require(
            gpu_record.Summary.model_validate(gpu_record.summary(data)) == s.worker,
            "stored Warp activity differs from its summary",
        )
        with ExitStack() as opened:
            activity = opened.enter_context(snapshot.open_asset(root, assets[trace]))
            child = None
            if key == warp_device.DELEGATED:
                child = opened.enter_context(
                    snapshot.open_asset(
                        root, assets[warp_device.delegated_trace_name(i)]
                    )
                )
                require(
                    data["delegated"]["cuda"]["kernel_count"]
                    == s.delegated_kernel_count,
                    "stored AreTomo3 work differs from its summary",
                )
            gpu_record.verify(
                data,
                activity,
                s.inputs,
                None,
                profile=key,
                step=i,
                operation=s.operation,
                delegated_trace=child,
            )
