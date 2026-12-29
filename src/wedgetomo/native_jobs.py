"""Execute a native plan on private inputs and attach its measured result."""

from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from . import (
    image_products,
    native_profiles,
    native_results,
    profiles,
    snapshot,
    storage,
)
from . import science as s
from .execution import Execution, Product
from .geometry import require
from .imod_jobs import Plan
from .imod_jobs import plan as plan
from .recipes import Recipe
from .requests import Process


def commands(
    cfg: Plan, profile: profiles.Profile
) -> tuple[list[list[str]], list[list[str]]]:
    binaries = {b.name: profiles.resolve(b) for b in profile.binaries}
    commands_out = []
    for step in cfg.steps:
        path = binaries.get(step.argv[0])
        if path is None:
            raise ValueError(f"missing pinned program {step.argv[0]}")
        commands_out.append([str(path), *step.argv[1:]])
    return commands_out, [list(step.outputs) for step in cfg.steps]


def _builds(profile: profiles.Profile) -> tuple[s.Build, ...]:
    return tuple(
        s.Build(name=b.name, version=profile.build, sha256=b.sha256)
        for b in profile.binaries
    )


def execution(base: s.Execution, cfg: Plan) -> s.Execution:
    profile = profiles.get(base.operation)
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
            with (ctx.directory / name).open("rb") as f, bundle.open(name, "w") as out:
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
            contents[name] = value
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
    directory = ctx.directory
    for name, asset in cfg.sources.items():
        with (
            snapshot.open_asset(ctx.root, asset) as source,
            (directory / name).open("xb") as private,
        ):
            while block := source.read(4 << 20):
                ctx.check()
                private.write(block)
        ctx.expected[name] = asset.sha256
    for name, text in cfg.controls.items():
        ctx.control(name, text.encode("ascii"))
    cfg.preflight(directory)
    names = set(cfg.controls)
    for step in cfg.steps:
        text = ctx.run(directory / step.stdin if step.stdin else None)
        ctx.control(step.log, text.encode())
        names.add(step.log)
        names.update(step.outputs)
    ctx.check()
    report = cfg.read(directory)
    role, archive = native_profiles.products(profile.key)
    files = {name: directory / name for name in (role, archive)}
    contents = _archive(ctx, files[archive], names)
    archive_hash = storage.digest(files[archive])
    inputs = {v.role: v.sha256 for v in cfg.sources.values()}
    if cfg.solution is not None:
        parent = native_profiles.products("imod.beadtrack")[0]
        inputs[parent] = m.resources()[parent].sha256
    sections = [v.id for v in sorted(m.views, key=lambda t: t.section)]
    _, processed = native_results.participation(report, sections)
    record = native_results.NativeResult(
        operation=profile.key,
        engine=profile.producer,
        build=profile.build,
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
    added = (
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
    updated = s.Member.model_validate({**m.model_dump(), "assets": (*m.assets, *added)})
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
