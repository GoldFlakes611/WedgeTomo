"""Consume a chosen alignment in RELION and verify native and portable samples."""

import hashlib
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from . import (
    image_products,
    image_steps,
    maps,
    pixelio,
    readers,
    reconstruction,
    relion_rays,
    snapshot,
    tilt_job,
)
from . import relion_plan as plan
from . import science as s
from .execution import Execution, Product
from .geometry import require
from .projections import Stack, Writer
from .recipes import Recipe
from .requests import Process
from .storage import Record


def _stage(ctx: Execution, task: plan.Run, out: Writer) -> None:
    cfg = task.layout
    d = ctx.directory
    hashes = out.hashes[tilt_job.INPUT]
    for name, text in {**task.controls(), plan.LEDGER: task.ledger(hashes)}.items():
        with (d / name).open("x", encoding="utf8") as f:
            f.write(text)
    with (d / tilt_job.INPUT).open("rb") as source:
        planes = pixelio.mrc_planes(source, cfg.frame.xy, len(hashes), cfg.frame.angpix)
        for i, (plane, sha) in enumerate(zip(planes, hashes, strict=True)):
            ctx.check()
            path = d / plan.name(i)
            for verify in (False, True):
                sections = pixelio.write_stack(
                    path, cfg.frame.xy, 1, cfg.frame.angpix, (plane,), verify=verify
                )
                require(sections == (sha,), "changed aligned section for RELION")


def _inspect(
    inputs: BinaryIO, native: BinaryIO, task: plan.Run, check: Callable[[], None]
) -> Record:
    cfg = task.layout
    relion_rays.native(native, cfg, check)
    return relion_rays.predict(inputs, native, cfg, check)


def execute(
    ctx: Execution,
    c: Recipe,
    p: Process,
    m: s.Member,
    data: snapshot.Snapshot,
    execution: s.Execution,
) -> Product:
    task = plan.run(m, p.effective)
    cfg = task.layout
    d = ctx.directory
    out = Writer(d, ctx.check)
    prepared = tilt_job.prepare(ctx.root, m, out)
    _stage(ctx, task, out)
    start = int(time.time())
    log = ctx.run()
    end = int(time.time())
    readers.native_log("relion", log, cfg.angles, relion_name="S4")
    with (d / plan.LOG).open("x", encoding="utf8") as f:
        f.write(log)
    reconstruction.relion_title(d / plan.NATIVE, (start, end))
    with (d / plan.NATIVE).open("rb") as src, (d / plan.RAW).open("xb") as dst:
        shutil.copyfileobj(src, dst)
    require(
        ctx.seal(plan.RAW)[-1] == ctx.receipts[plan.NATIVE][-1], "changed native volume"
    )
    vol = task.volume(prepared)
    with (d / tilt_job.INPUT).open("rb") as inputs, (d / plan.RAW).open("rb") as raw:
        details = _inspect(inputs, raw, task, ctx.check)

        def save(writer: Writer) -> s.Resource:
            return writer.stack(
                tilt_job.VOLUME,
                "volume",
                cfg.frame,
                cfg.depth,
                relion_rays.planes(raw, cfg, ctx.check),
                volume=True,
                origin_A=cfg.origin,
            )

        result = save(out)
        require(
            result == save(Writer(d, ctx.check, verify=True)),
            "changed canonical RELION samples",
        )
    density = maps.Density(
        mrc_version=20141,
        grid=maps.Grid(
            shape_xyz=vol.shape_xyz, angpix=cfg.frame.angpix, origin_A=cfg.origin
        ),
        values="density",
        sampling_source="header",
        minimum=details["minimum"],
        maximum=details["maximum"],
    )
    member = image_steps._member(
        prepared,
        stage="volume",
        volume=vol,
        density=density,
        assets=(
            *prepared.assets,
            result,
            *(tilt_job._native(d, name) for name in plan.PRODUCTS),
        ),
        history=(*prepared.history, s.dc_filter()),
    )
    details.update(plane_sha256=out.hashes, resampling_count=int(not m.aligned))
    plan.measurements(member, details)
    return image_products.finish(
        ctx,
        c,
        member,
        data,
        task.execution(execution, not m.aligned),
        {**out.files, **{role: d / role for role in plan.PRODUCTS}},
        details,
    )


def check(
    root: Path, m: s.Member, available: set[str], measurements: Record | None
) -> None:
    """Recreate the selected image and validate all visible rays on transfer."""
    from . import entry_derived

    task = plan.retained(m)
    cfg = task.layout
    files = m.resources()
    if not any(f.path in available for f in m.assets):
        return
    require(
        all(files[role].path in available for role in plan.PRODUCTS),
        "partial RELION evidence cannot establish the native volume",
    )
    with snapshot.open_asset(root, files[plan.LOG]) as f:
        text = f.read(snapshot.MAX_DOCS + 1)
    require(len(text) <= snapshot.MAX_DOCS, "oversized RELION log")
    readers.native_log("relion", text.decode("utf8"), cfg.angles, relion_name="S4")
    stack = Stack.from_member(m, aligned=True)
    with (
        entry_derived._selected_input(
            root, m, available, stack, measurements
        ) as inputs,
        snapshot.open_asset(root, files[plan.RAW]) as native,
    ):
        if inputs is None:
            raise ValueError(
                "RELION requires the aligned sections or their exact source"
            )
        details = _inspect(inputs, native, task, lambda: None)
        planes = pixelio.mrc_planes(
            inputs, cfg.frame.xy, len(task.ids), cfg.frame.angpix
        )
        hashes = tuple(pixelio.plane_sha256(p) for p in planes)
        require(
            hashlib.sha256(task.ledger(hashes).encode()).hexdigest()
            == files[plan.LEDGER].sha256,
            "RELION section ledger, identity or pre-exposure mismatch",
        )
        if stack.asset.path in available:
            expected = tuple(pixelio.plane_sha256(p) for p in stack.planes(root))
            require(hashes == expected, "changed RELION input or view order")
        sha, canonical = pixelio.replay_stack(
            cfg.frame.xy,
            cfg.depth,
            cfg.frame.angpix,
            lambda: relion_rays.planes(native, cfg, lambda: None),
            origin_A=cfg.origin,
        )
        require(
            sha == files[tilt_job.VOLUME].sha256
            and m.density
            and (m.density.minimum, m.density.maximum)
            == (details["minimum"], details["maximum"]),
            "RELION native and canonical samples disagree",
        )
        if measurements is not None:
            require(
                measurements["plane_sha256"]
                == {tilt_job.INPUT: list(hashes), tilt_job.VOLUME: list(canonical)}
                and all(measurements[k] == v for k, v in details.items()),
                "inconsistent RELION readback",
            )
