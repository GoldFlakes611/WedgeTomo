"""Run Warp from a pinned member, publish only checked and portable results."""

import zipfile
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path

from . import (
    gpu_record,
    image_products,
    image_steps,
    intake,
    pixelio,
    snapshot,
    tilt_statistics,
    warp_plan,
    warp_products,
    warp_queue,
)
from . import science as s
from .execution import Execution, Product
from .geometry import require
from .projections import Writer
from .recipes import Recipe
from .requests import Process
from .storage import Record, digest, encode
from .warp_plan import CTF, MOTION, Run


def _staged(ctx: Execution, run: Run, i: int) -> Iterator[pixelio.Plane]:
    path = ctx.directory / run.folder / "movies" / f"v{i:04}.mrc"
    with path.open("rb") as f:
        yield from pixelio.mrc_planes(f, run.xy, run.frame_counts[i], run.pitch)


def _retire_staging(ctx: Execution, run: Run, hashes: list[list[str]]) -> None:
    """Drop only private generated inputs proven unchanged after native processing."""
    for i, planes in enumerate(hashes):
        name = f"{run.folder}/movies/v{i:04}.mrc"
        path = ctx.directory / name
        ctx.check()
        require(
            path.resolve(strict=True) == ctx.directory.resolve() / name
            and path.stat().st_nlink == 1
            and name in ctx.receipts,
            "unexpected Warp staging copy",
        )
        with path.open("rb") as source:
            tilt_statistics.verify(
                source, (*run.xy, len(planes)), pitch=run.pitch, check=ctx.check
            )
            actual = [
                pixelio.plane_sha256(p)
                for p in pixelio.mrc_planes(source, run.xy, len(planes), run.pitch)
            ]
        require(
            actual == planes and ctx.seal(name) == ctx.receipts[name],
            "staged Warp detector frames changed",
        )
        path.unlink()
        del ctx.receipts[name]


def _external(ctx: Execution, m: s.Member, run: Run) -> tuple[Record, Record]:
    hashes = warp_products.stage(
        ctx.root, m, run, ctx.directory, ctx.check, bind=ctx.bind_stack
    )
    log = ctx.run()
    archive, record, trace = run.native
    report = ctx.device_evidence[-1]
    with (ctx.directory / trace).open("rb") as raw:
        gpu_record.verify(
            report,
            raw,
            len(run.views),
            ctx.attempt,
            timeout_s=ctx.plan["resources"]["timeout_s"],
            profile=run.profile,
            step=run.step,
            frames=sum(run.frame_counts),
        )
    with (ctx.directory / record).open("x", encoding="utf8") as f:
        f.write(encode(report) + "\n")
    bound = warp_products.binding(m, run, report, hashes)
    archive_path = warp_queue.save(
        ctx.directory, run, report["native_worker"]["pid"], log, bound
    )
    require(archive_path == ctx.directory / archive, "wrong Warp archive")
    for name in run.native:
        ctx.receipts[name] = ctx.seal(name)
    return report, bound


def _resource(directory: Path, name: str) -> s.Resource:
    path = directory / name
    return s.Resource(
        role=name,
        path="staged/" + name,
        kind="native",
        size=path.stat().st_size,
        sha256=digest(path),
    )


def execute(
    ctx: Execution,
    c: Recipe,
    p: Process,
    m: s.Member,
    data: snapshot.Snapshot,
    execution: s.Execution,
) -> Product:
    if not m.frame or not ctx.gpu:
        raise ValueError("missing Warp frame or local device")
    tasks = warp_plan.runs(m, p.profile, p.effective)
    warp_plan.check_workspace(ctx.directory, tasks)
    out = Writer(ctx.directory, ctx.check)
    verify = Writer(ctx.directory, ctx.check, verify=True)
    blocks = dict(data.blocks)
    views = {v.id: v for v in m.views}
    files = list(m.assets)
    measurements: Record = {}
    for run in tasks:
        report, bound = _external(ctx, m, run)
        for role in run.native:
            files.append(_resource(ctx.directory, role))
            out.files[role] = ctx.directory / role
        observed = []
        with ExitStack() as stack, zipfile.ZipFile(out.files[run.archive]) as z:
            control = None
            if run.mode == "dose":
                control = stack.enter_context(
                    zipfile.ZipFile(out.files["warp-motion.zip"])
                )
            decoded = warp_products.read(
                z,
                run,
                report,
                bound,
                partial(_staged, ctx, run),
                ctx.check,
                control=control,
            )
            for i, record in enumerate(decoded):
                ctx.check()
                row = views[record.id]
                observed.append(warp_products.measurement(record))
                if run.profile == CTF:
                    require(record.focus is not None, "missing CTF estimate")
                    views[row.id] = row.model_copy(update={"focus": record.focus})
                    continue
                if record.pixels is None or not record.motion:
                    raise ValueError("incomplete movie result")
                role = run.images[i]
                branch = "weighted" if run.mode == "dose" else "unweighted"
                img = out.stack(
                    role, "view", m.frame, 1, (record.pixels,), branch=branch
                )
                require(
                    img
                    == verify.stack(
                        role, "view", m.frame, 1, (record.pixels,), branch=branch
                    ),
                    "Warp view changed after integration",
                )
                files.append(img)
                if run.mode == "dose":
                    require(
                        row.motion == record.motion.path
                        and row.plane_sha256 != out.hashes[role][0],
                        "dose branch has different movement or unchanged pixels",
                    )
                else:
                    path = record.motion.path
                    blocks[path.block] = record.motion.block
                    views[row.id] = row.model_copy(
                        update={
                            "image": role,
                            "plane_sha256": out.hashes[role][0],
                            "motion": path,
                            "motion_state": "known",
                        }
                    )
        require(len(observed) == len(run.views), "missing Warp tasks")
        _retire_staging(ctx, run, [row["plane_sha256"] for row in bound["views"]])
        measurements[run.mode] = {"gpu": gpu_record.summary(report), "views": observed}
        ctx.check_receipts()
    if tasks[0].profile == MOTION and isinstance(m.acquisition, s.MovieAcquisition):
        execution = image_products.replace_execution(
            execution, (*execution.builds, *intake.readers(m.acquisition.encoding))
        )
    traced = warp_plan.trace(execution, tasks)
    updated = image_steps._member(
        m,
        stage="views",
        assets=tuple(files),
        views=tuple(views.values()),
        history=(*m.history, *warp_plan.history(m, tasks)),
    )
    require(out.hashes == verify.hashes, "inconsistent output plane hashes")
    return image_products.finish(
        ctx,
        c,
        updated,
        replace(data, blocks=blocks),
        traced,
        out.files,
        {"plane_sha256": out.hashes, "warp": measurements},
    )
