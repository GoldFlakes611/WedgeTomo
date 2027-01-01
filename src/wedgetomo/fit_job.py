"""Run a fixed markerless fit on identity-bound, unresampled sections."""

import zipfile
from dataclasses import replace
from pathlib import Path

from . import (
    cuda_events,
    fit_native,
    gpu_record,
    image_products,
    image_steps,
    pixelio,
    snapshot,
)
from . import fit_plan as plan
from . import science as s
from .execution import Execution, Product
from .geometry import require
from .markerless import ARETOMO, Series
from .projections import Stack, Writer
from .recipes import Recipe
from .requests import Process
from .storage import Record, digest, encode


def _stage(ctx: Execution, m: s.Member, cfg: Series, key: str) -> dict[str, list[str]]:
    d = ctx.directory
    halves = {}
    if key == ARETOMO:
        for name in ("input", "tmp", "out", "log"):
            (d / name).mkdir()
        for tag, name in plan.HALVES.items():
            with (
                snapshot.open_asset(ctx.root, m.resources()[plan.MOTION]) as f,
                zipfile.ZipFile(f) as z,
            ):
                halves[tag] = list(
                    pixelio.write_stack(
                        d / name,
                        cfg.frame.xy,
                        len(cfg.ids),
                        cfg.frame.angpix,
                        (v[tag] for v in plan.partners(z, cfg, ctx.check)),
                        bind=ctx.bind_stack,
                    )
                )
    source = Stack.from_member(m, aligned=False)
    name = plan.STAGED if key == ARETOMO else "raw.mrc"
    staged = pixelio.write_stack(
        d / name,
        cfg.frame.xy,
        len(cfg.ids),
        cfg.frame.angpix,
        source.planes(ctx.root, ctx.check),
        bind=ctx.bind_stack,
    )
    require(
        staged == tuple(v.plane_sha256 for v in cfg.views),
        "changed original stack order",
    )
    for name, text in plan.controls(cfg, key).items():
        ctx.control(name, text.encode("ascii"))
    return halves


def _gpu(ctx: Execution, cfg: Series) -> Record:
    name, trace = cuda_events.artifacts(ARETOMO, 1)
    report = ctx.device_evidence[0]
    with (ctx.directory / trace).open("rb") as raw:
        gpu_record.verify(
            report,
            raw,
            len(cfg.ids),
            ctx.attempt,
            timeout_s=ctx.plan["resources"]["timeout_s"],
            profile=ARETOMO,
        )
    with (ctx.directory / name).open("x", encoding="utf8") as f:
        f.write(encode(report) + "\n")
    return gpu_record.summary(report)


def _resource(d: Path, name: str, kind: str) -> s.Resource:
    path = d / name
    return s.Resource.model_validate(
        dict(
            role=name,
            path="staged/" + name,
            kind=kind,
            size=path.stat().st_size,
            sha256=digest(path),
        )
    )


def execute(
    ctx: Execution,
    c: Recipe,
    p: Process,
    m: s.Member,
    data: snapshot.Snapshot,
    execution: s.Execution,
) -> Product:
    key = p.profile
    cfg = plan.plan(m, key, p.effective)
    require((ctx.gpu is not None) == (key == ARETOMO), "wrong placement for fit")
    d = ctx.directory
    halves = _stage(ctx, m, cfg, key)
    for step in plan.recipe(cfg, key):
        log = ctx.run(d / step.stdin if step.stdin else None)
        with (d / step.log).open("x", encoding="utf8") as f:
            f.write(log)
        ctx.receipts[step.log] = ctx.seal(step.log)
    details: Record = {}
    if key == ARETOMO:
        details["gpu"] = _gpu(ctx, cfg)
    with zipfile.ZipFile(d / plan.ARCHIVE, "x") as z:
        for name in fit_native.inventory(cfg, key):
            ctx.check()
            require(ctx.seal(name) == ctx.receipts[name], "changed fit evidence")
            z.write(d / name, name)
        z.writestr(fit_native.SECTIONS, fit_native.manifest(cfg, key, halves))
    ctx.check_receipts()
    out = Writer(d, ctx.check)
    files = list(m.assets)
    associated: tuple[s.Volume, ...] = ()
    with zipfile.ZipFile(d / plan.ARCHIVE) as z:
        solution, transforms = fit_native.read(z, cfg, key, ctx.check, halves)
        role = plan.ALN if key == ARETOMO else plan.XF
        for name, content in (
            (role, transforms),
            (plan.DIAGNOSTICS, fit_native.report(cfg, solution)),
        ):
            with (d / name).open("xb") as binary:
                binary.write(content)
        for name, (kind, _) in plan.roles(key, volume=False).items():
            files.append(_resource(d, name, kind))
            out.files[name] = d / name
        if key == ARETOMO:
            assert m.stack
            ids = {a.role: a.sha256 for a in files}
            vol = fit_native.volume(
                cfg, solution, (ids[m.stack], ids[role], ids[plan.ARCHIVE])
            )
            associated = (vol,)

            def store(result: Writer) -> s.Resource:
                return result.stack(
                    plan.VOLUME,
                    "volume",
                    cfg.frame,
                    plan.DEPTH,
                    fit_native.planes(z, cfg, ctx.check),
                    volume=True,
                    origin_A=vol.origin_A,
                )

            canonical = store(out)
            require(
                canonical == store(Writer(d, ctx.check, verify=True)),
                "WBP density changed during conversion",
            )
            files.append(canonical)
    tracks, blocks = fit_native.tracks(cfg, solution)
    member = image_steps._member(
        m,
        stage="fitted",
        assets=tuple(files),
        views=cfg.exposures(m.views, solution.fit),
        history=(*m.history, plan.history(key)),
        fit=fit_native.fit(cfg, key),
        metrics=solution.metrics,
        tracks=tracks,
        associated=associated,
    )
    details.update(plane_sha256=out.hashes, fit=fit_native.summary(member))
    return image_products.finish(
        ctx,
        c,
        member,
        replace(data, blocks={**data.blocks, **blocks}),
        plan.execution(execution, cfg),
        out.files,
        details,
    )
