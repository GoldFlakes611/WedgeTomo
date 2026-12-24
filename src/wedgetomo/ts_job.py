"""One staged Warp tilt series, from original movie aliases through a portable map."""

import shutil
import zipfile
from collections.abc import Iterator
from pathlib import Path

from . import (
    gpu_record,
    image_products,
    image_steps,
    maps,
    pixelio,
    projections,
    snapshot,
    tilt_job,
    ts_archive,
    ts_xml,
)
from . import science as s
from . import ts_plan as plan
from .bundle import parse_json
from .execution import Execution, Product
from .geometry import require
from .projections import Writer
from .recipes import Recipe
from .requests import Process
from .storage import Record, digest, encode


def _stage(
    ctx: Execution, m: s.Member, cfg: plan.Series, source: ts_archive.Imported | None
) -> list[str]:
    folder = ctx.directory / "tilts"
    (folder / "data/average").mkdir(parents=True)
    (folder / "align/S4").mkdir(parents=True)
    staged = []
    files = m.resources()
    stack = projections.Stack.from_member(m, aligned=False)
    for movie, v, plane in zip(
        cfg.movies, cfg.rows, stack.planes(ctx.root, ctx.check), strict=True
    ):
        if not v.frames or not v.image:
            raise ValueError("missing Warp exposure")
        require(
            pixelio.plane_sha256(plane)
            == pixelio.plane_sha256(projections.image(ctx.root, m, v)),
            "source stack and Warp average differ",
        )
        for role, alias in (
            (v.frames.movie, movie),
            (v.image, "average/" + plan.alias(v)),
        ):
            asset = files[role]
            path = folder / "data" / alias
            with snapshot.open_asset(ctx.root, asset) as raw, path.open("xb") as out:
                shutil.copyfileobj(raw, out)
            require(digest(path) == asset.sha256, "changed staged tilt input")
            staged.append(path.relative_to(ctx.directory).as_posix())
    for name, raw_data in cfg.controls().items():
        (folder / name).write_bytes(raw_data)
    if source:
        raw_data = ts_xml.transfer(source.xml, cfg, str((folder / "data").resolve()))
        ts_xml.geometry(raw_data, cfg, corrected=True)
        (folder / "transferred.xml").write_bytes(raw_data)
        (folder / "import.settings").write_bytes(source.settings)
    return staged


def _retire(ctx: Execution, staged: list[str]) -> None:
    """Remove only verified private copies. Keep their exact member assets."""
    for name in staged:
        ctx.check()
        path = ctx.directory / name
        require(
            path.resolve(strict=True) == ctx.directory.resolve() / name
            and path.stat().st_nlink == 1
            and name in ctx.receipts
            and ctx.receipts[name] == ctx.seal(name),
            "changed Warp tilt input after processing",
        )
        path.unlink()
        del ctx.receipts[name]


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
    correct = key == plan.RECONSTRUCT
    require(correct == (ctx.gpu is not None), "wrong placement for Warp tilt operation")
    d = ctx.directory
    source = ts_archive.read_import(ctx.root, m, strict=True) if correct else None
    staged = _stage(ctx, m, cfg, source)
    log = ctx.run()
    pid = None
    details: Record = {}
    if correct:
        report = ctx.device_evidence[0]
        with (d / plan.TRACE).open("rb") as stream:
            gpu_record.verify(
                report,
                stream,
                len(cfg.rows),
                ctx.attempt,
                timeout_s=ctx.plan["resources"]["timeout_s"],
                profile=key,
            )
        pid = report["native_worker"]["pid"]
        with (d / plan.REPORT).open("x", encoding="utf-8") as f:
            f.write(encode(report) + "\n")
        details["gpu"] = gpu_record.summary(report)
    archive = ts_archive.save(d, m, cfg, log, pid)
    ctx.check_receipts()
    out = Writer(d, ctx.check)
    additions = [tilt_job._native(d, role) for role in plan.roles(key)]
    updated: Record = {}
    with zipfile.ZipFile(archive) as z:
        if source is None:
            details["geometry"] = ts_archive.imported(z, m, strict=True).geometry
        else:
            assert pid is not None
            details["geometry"] = ts_archive.reconstructed(z, m, cfg, source, pid)

            def store(writer: Writer) -> s.Resource:
                return writer.stack(
                    plan.VOLUME,
                    "volume",
                    cfg.frame,
                    plan.DEPTH,
                    ts_archive.planes(z, cfg, ctx.check),
                    volume=True,
                    branch="weighted",
                    origin_A=cfg.origin,
                )

            volume = store(out)
            require(
                volume == store(Writer(d, ctx.check, verify=True)),
                "Warp mode 12 conversion changed",
            )
            with (d / plan.VOLUME).open("rb") as raw:
                density = maps.inspect_stream(
                    raw,
                    mask=False,
                    preserve_pitch=True,
                    angpix=cfg.pitch,
                    origin_A=cfg.origin,
                )
            additions.append(volume)
            updated.update(
                stage="volume",
                volume=cfg.volume(m, digest(archive)),
                density=density,
                history=(*m.history, *plan.history()),
            )
            details.update(
                minimum=density.minimum,
                maximum=density.maximum,
                samples=512 * 512 * plan.DEPTH,
            )
    _retire(ctx, staged)
    member = image_steps._member(m, assets=(*m.assets, *additions), **updated)
    details["plane_sha256"] = out.hashes
    metadata(member)
    measurements(member, details)
    files = {**out.files, **{name: d / name for name in plan.roles(key)}}
    return image_products.finish(
        ctx, c, member, data, plan.execution(execution, cfg), files, details
    )


def metadata(m: s.Member) -> None:
    files = m.resources()
    if plan.corrected(m):
        cfg = plan.series(m, correct=True)
        require(
            all(k in files for k in (*plan.roles(plan.RECONSTRUCT), plan.VOLUME))
            and m.volume == cfg.volume(m, files[plan.NATIVE].sha256)
            and files[plan.VOLUME].branch == "weighted"
            and m.density
            and m.density.values == "density"
            and m.density.mrc_version == 20141
            and m.density.sampling_source == "header"
            and m.history[-len(plan.history()) :] == plan.history(),
            "incomplete Warp volume evidence, correction order or physical grid",
        )
    else:
        require(
            not set(plan.roles(plan.RECONSTRUCT)).intersection(files),
            "unlinked Warp reconstruction evidence",
        )
    if plan.ALIGNMENT in files:
        require(
            files[plan.ALIGNMENT].kind == "native"
            and m.fit
            and m.stack
            and "warp-motion.zip" in files,
            "incomplete Warp tilt origin",
        )


def measurements(m: s.Member, values: Record) -> None:
    geo = values.get("geometry")
    require(
        isinstance(geo, dict)
        and geo.keys() == {"count", "max_offset_error_A"}
        and type(geo["count"]) is int
        and geo["count"] == len(m.included)
        and type(geo["max_offset_error_A"]) is float
        and 0 <= geo["max_offset_error_A"] <= 0.0005,
        "invalid Warp tilt measurements",
    )
    keys = {"geometry", "plane_sha256"}
    if plan.corrected(m):
        keys.update(("minimum", "maximum", "samples", "gpu"))
        require(
            m.density
            and values.get("minimum") == m.density.minimum
            and values.get("maximum") == m.density.maximum
            and values.get("samples") == 512 * 512 * plan.DEPTH,
            "invalid Warp volume measurements",
        )
    require(keys == values.keys(), "unexpected Warp tilt measurements")


def _verify_volume(
    root: Path,
    member: s.Member,
    source: ts_archive.Imported,
    attempt: str | None,
    timeout: int | None,
    values: Record | None,
) -> None:
    files = member.resources()
    cfg = plan.series(member, correct=True)
    with snapshot.open_asset(root, files[plan.REPORT]) as f:
        raw = f.read(snapshot.MAX_DOCS + 1)
    require(len(raw) <= snapshot.MAX_DOCS, "oversized Warp device report")
    report = parse_json(raw.decode())
    if not isinstance(report, dict) or (encode(report) + "\n").encode() != raw:
        raise ValueError("invalid device report for Warp tilt reconstruction")
    with snapshot.open_asset(root, files[plan.TRACE]) as trace:
        gpu_record.verify(
            report,
            trace,
            len(cfg.rows),
            attempt,
            timeout_s=timeout,
            profile=plan.RECONSTRUCT,
        )
    with (
        snapshot.open_asset(root, files[plan.NATIVE]) as native,
        zipfile.ZipFile(native) as z,
    ):
        geometry = ts_archive.reconstructed(
            z, member, cfg, source, report["native_worker"]["pid"]
        )

        def replay() -> Iterator[pixelio.Float]:
            yield from ts_archive.planes(z, cfg, lambda: None)

        sha, planes = pixelio.replay_stack(
            cfg.frame.xy, plan.DEPTH, cfg.pitch, replay, origin_A=cfg.origin
        )
        require(
            sha == files[plan.VOLUME].sha256,
            "canonical volume differs from the Warp map",
        )
        if values is not None:
            require(
                values["geometry"] == geometry
                and values["plane_sha256"] == {plan.VOLUME: list(planes)}
                and values["gpu"] == gpu_record.summary(report),
                "Warp record and observed reconstruction disagree",
            )


def check(
    root: Path, data: snapshot.Snapshot, present: set[str], values: Record | None
) -> None:
    provenance = data.header.provenance
    exe = (*provenance.upstream, provenance.execution)[0]
    direct = exe.operation in (plan.IMPORT, plan.RECONSTRUCT)
    for m in data.members.values():
        files = m.resources()
        if plan.ALIGNMENT not in files:
            continue
        metadata(m)
        if not any(f.path in present for f in m.assets):
            continue
        require(
            files[plan.ALIGNMENT].path in present, "missing Warp alignment evidence"
        )
        source = ts_archive.read_import(root, m, strict=direct or plan.corrected(m))
        if direct and values is not None:
            require(
                source.geometry == values["geometry"], "changed Warp offset evidence"
            )
        if not plan.corrected(m):
            continue
        require(
            all(files[name].path in present for name in plan.roles(plan.RECONSTRUCT)),
            "missing Warp native or device evidence",
        )
        attempt = (
            (*provenance.transferred_from, provenance.source)[0].attempt
            if direct
            else None
        )
        timeout = None
        if direct:
            limit = next(
                (t.value for t in exe.resources if t.name == "timeout_s"), None
            )
            if type(limit) is not int:
                raise ValueError("missing Warp timeout")
            timeout = limit
        try:
            _verify_volume(
                root, m, source, attempt, timeout, values if direct else None
            )
        except (zipfile.BadZipFile, KeyError, TypeError, IndexError, EOFError) as exc:
            raise ValueError("invalid native Warp reconstruction archive") from exc
