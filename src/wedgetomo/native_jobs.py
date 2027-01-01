"""Execute a native plan on private inputs and attach its measured result."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from . import (
    aretomo_jobs,
    aretomo_products,
    image_products,
    imod_beads,
    imod_jobs,
    native_profiles,
    native_results,
    profiles,
    relion_jobs,
    relion_profiles,
    snapshot,
    storage,
    warp_jobs,
)
from . import science as s
from .execution import Execution, Product
from .geometry import require
from .recipes import Recipe
from .requests import Process
from .storage import Record

Plan = imod_jobs.Plan | aretomo_jobs.Plan | warp_jobs.Plan | relion_jobs.Plan


def plan(root: Path, m: s.Member, key: str, params: Record) -> Plan:
    if key in native_profiles.RELION:
        return relion_jobs.plan(root, m, key, params)
    if key in native_profiles.WARP:
        return warp_jobs.plan(root, m, key, params)
    if key in native_profiles.ARETOMO:
        return aretomo_jobs.plan(root, m, key, params)
    return imod_jobs.plan(root, m, key, params)


def additional_files(cfg: Plan) -> set[str]:
    return (
        cfg.working()
        if isinstance(cfg, (aretomo_jobs.Plan, warp_jobs.Plan, relion_jobs.Plan))
        else set()
    )


def commands(
    cfg: Plan, profile: profiles.Profile
) -> tuple[list[list[str]], list[list[str]]]:
    if isinstance(cfg, warp_jobs.Plan):
        return warp_jobs.commands(cfg)
    if isinstance(cfg, relion_jobs.Plan):
        return relion_jobs.commands(cfg)
    binaries = {b.name: profiles.resolve(b) for b in reversed(profile.binaries)}
    commands_out = []
    for step in cfg.steps:
        path = binaries.get(step.argv[0])
        if path is None:
            raise ValueError(f"missing pinned program {step.argv[0]}")
        commands_out.append([str(path), *step.argv[1:]])
    return commands_out, [list(step.outputs) for step in cfg.steps]


def _builds(profile: profiles.Profile) -> tuple[s.Build, ...]:
    if profile.key in native_profiles.RELION:
        return relion_profiles.builds(profile.key)
    if profile.key in native_profiles.WARP:
        return warp_jobs.builds(profile.key)
    builds = tuple(
        s.Build(name=b.name, version=profile.build, sha256=b.sha256)
        for b in profile.binaries
    )
    if profile.key in native_profiles.ARETOMO:
        return (
            builds[-1].model_copy(update={"launcher_sha256": builds[0].sha256}),
            s.Build(name="wedge-trace", version="1", sha256=profiles.PROFILER),
            s.Build(name="cupti", version="12", sha256=profiles.CUPTI),
        )
    return builds


def execution(base: s.Execution, cfg: Plan) -> s.Execution:
    profile = profiles.get(base.operation)
    if isinstance(cfg, (warp_jobs.Plan, relion_jobs.Plan)):
        return s.Execution.model_validate(
            {
                **base.model_dump(),
                "producer": profile.producer,
                "builds": (base.builds[0], *_builds(profile)),
                "commands": cfg.commands,
                "wrappers": warp_jobs.wrappers(cfg.commands)
                if isinstance(cfg, warp_jobs.Plan)
                else profile.wrappers,
            }
        )
    return s.Execution.model_validate(
        {
            **base.model_dump(),
            "producer": profile.producer,
            "builds": (base.builds[0], *_builds(profile)),
            "commands": tuple(
                s.Command(program=t.argv[0], arguments=t.argv[1:], stdin=t.stdin)
                for t in cfg.steps
            ),
        }
    )


def verify_programs(profile: profiles.Profile, trace: s.Execution) -> None:
    if profile.key in native_profiles.RELION:
        relion_profiles.verify(profile.key, trace)
        return
    if profile.key in native_profiles.WARP:
        warp_jobs.verify_programs(profile.key, trace)
        return
    require(
        trace.builds[1:] == _builds(profile)
        and tuple(c.program for c in trace.commands)
        == native_profiles.TOOLS[profile.key],
        "native programs or pinned builds differ from profile",
    )


def _archive(ctx: Execution, path: Path, names: set[str]) -> dict[str, str]:
    """Keep controls, logs and results once. Sources keep their original identity."""
    contents = {}
    with ZipFile(path, "x", compression=ZIP_STORED) as bundle:
        for name in sorted(names):
            ctx.check()
            fingerprint = hashlib.sha256()
            key = (
                warp_jobs.portable(name)
                if warp_jobs.RUN in names
                else aretomo_products.log_key(name)
            )
            require(key not in contents, "ambiguous native archive path")
            with (ctx.directory / name).open("rb") as f, bundle.open(key, "w") as out:
                while block := f.read(4 << 20):
                    ctx.check()
                    fingerprint.update(block)
                    out.write(block)
            value = fingerprint.hexdigest()
            require(
                value
                == (
                    ctx.receipts[name][-1]
                    if name in ctx.receipts
                    else ctx.expected[name]
                ),
                f"native file changed during archival: {name}",
            )
            contents[key] = value
    return contents


def execute(
    ctx: Execution,
    c: Recipe,
    p: Process,
    m: s.Member,
    data: snapshot.Snapshot,
    base: s.Execution,
) -> Product:
    profile = profiles.get(p.profile)
    cfg = plan(ctx.root, m, p.profile, p.effective)
    trace = execution(base, cfg)
    verify_programs(profile, trace)
    if isinstance(cfg, relion_jobs.Plan):
        measured, archived = relion_jobs.run(ctx, cfg)
        return _publish(ctx, c, m, data, trace, profile, measured, archived, cfg.inputs)
    if isinstance(cfg, warp_jobs.Plan):
        result, products = warp_jobs.run(ctx, cfg)
        return _publish(ctx, c, m, data, trace, profile, result, products, cfg.inputs)
    directory = ctx.directory
    if isinstance(cfg, aretomo_jobs.Plan):
        cfg.stage(ctx, m)
    for name, asset in cfg.sources.items():
        if isinstance(cfg, aretomo_jobs.Plan) and name.endswith(".tif"):
            aretomo_jobs.private_tiff(ctx, name, asset, cfg.movies[0].frames)
            continue
        with (
            snapshot.open_asset(ctx.root, asset) as source,
            (directory / name).open("xb") as private,
        ):
            while block := source.read(4 << 20):
                ctx.check()
                private.write(block)
        ctx.expected[name] = asset.sha256
    if isinstance(cfg, imod_jobs.Plan):
        for name, text in cfg.controls.items():
            ctx.control(name, text.encode("ascii"))
        cfg.preflight(directory)
    text = ""
    names = set(cfg.controls)
    for step in cfg.steps:
        text = ctx.run(directory / step.stdin if step.stdin else None)
        ctx.control(step.log, text.encode())
        names.add(step.log)
        names.update(step.outputs)
    ctx.check()
    report: native_results.Report
    if isinstance(cfg, aretomo_jobs.Plan):
        logs = aretomo_products.extras(ctx, cfg, names)
        report = aretomo_products.read(ctx, cfg, text, logs)
        inputs = cfg.inputs
    else:
        report = cfg.read(directory)
        inputs = {v.role: v.sha256 for v in cfg.sources.values()}
        if cfg.solution is not None:
            parent = native_profiles.products("imod.beadtrack")[0]
            inputs[parent] = m.resources()[parent].sha256
    return _publish(
        ctx,
        c,
        m,
        data,
        trace,
        profile,
        report,
        names,
        inputs,
        solution=cfg.solution if isinstance(cfg, imod_jobs.Plan) else None,
    )


def _publish(
    ctx: Execution,
    c: Recipe,
    m: s.Member,
    data: snapshot.Snapshot,
    trace: s.Execution,
    profile: profiles.Profile,
    report: native_results.Report,
    names: set[str],
    inputs: dict[str, str],
    *,
    solution: imod_beads.Report | None = None,
) -> Product:
    role, archive = native_profiles.products(profile.key)
    files = {name: ctx.directory / name for name in native_profiles.roles(profile.key)}
    contents = _archive(ctx, files[archive], names)
    if isinstance(report, (warp_jobs.Result, relion_jobs.Result)):
        report.check(contents)
    archive_hash = storage.digest(files[archive])
    sections = [v.id for v in sorted(m.views, key=lambda t: t.section)]
    _, processed = native_results.participation(report, sections)
    record = native_results.NativeResult(
        operation=profile.key,
        engine=profile.producer,
        build=profile.producer_build,
        series=m.series,
        input_revision=c.pins[profile.role],
        inputs=inputs,
        sections=sections,
        processed=processed,
        included=list(m.included),
        excluded=[v.id for v in m.views if v.exclusion is not None],
        commands=list(trace.commands),
        archive_sha256=archive_hash,
        contents=contents,
        report=report,
    )
    raw = (record.model_dump_json() + "\n").encode()
    require(
        len(raw) <= snapshot.MAX_DOCS, "native report exceeds portable metadata limit"
    )
    ctx.control(role, raw)
    added: tuple[s.Resource, ...] = (
        s.Resource(
            role=role,
            kind="metadata",
            path="staged/" + role,
            sha256=hashlib.sha256(raw).hexdigest(),
            size=len(raw),
        ),
        s.Resource(
            role=archive,
            kind="native",
            path="staged/" + archive,
            sha256=archive_hash,
            size=files[archive].stat().st_size,
        ),
    )
    for extra in native_profiles.roles(profile.key)[2:]:
        added += (
            s.Resource(
                role=extra,
                kind="native",
                path="staged/" + extra,
                sha256=storage.digest(files[extra]),
                size=files[extra].stat().st_size,
            ),
        )
    from .recovery import preserve

    evidence = preserve(record, solution)
    fields = m.model_dump()
    if evidence is not None:
        fields.update(
            schema_id="wedge.series/3", reconstructions=(*m.reconstructions, evidence)
        )
    updated = s.Member.model_validate({**fields, "assets": (*m.assets, *added)})
    return image_products.finish(
        ctx,
        c,
        updated,
        data,
        trace,
        files,
        {
            "report": role,
            "processed": processed,
            "archive": archive,
            "archive_sha256": archive_hash,
            "files": len(contents),
        },
    )
