"""Concrete, lossless CPU operations and immutable per-series result sets."""

import platform
import sqlite3
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import (
    __version__,
    catalog,
    checks,
    job_budget,
    links,
    native_profiles,
    profiles,
    snapshot,
)
from . import science as s
from .execution import Execution, Payload, Product
from .geometry import require
from .recipes import Recipe
from .requests import POSTCHECKS, Gather, Process, receipt
from .storage import Record, encode, transaction


def plan(
    db: sqlite3.Connection, c: Recipe, inherited: Record, *, launch: bool = False
) -> Record:
    commands: list[list[str]] = []
    outputs: list[list[str]] = []
    working = {"record.json"}
    launch_info: Record = {}
    software = {"wedgetomo": __version__}
    if c.kind == "science-set":
        g = Gather.model_validate(c.parameters)
        result = {"kind": f"science-{g.purpose}", "metadata": g.model_dump(mode="json")}
        if launch:
            metadata_bytes = job_budget.metadata_cost(
                db, set(c.pins.values()), native=False
            )
            launch_info["work_budget"] = job_budget.Cost(
                0, 0, metadata_bytes, 512 << 20
            ).plan()
    else:
        p = Process.model_validate(c.parameters)
        profile = profiles.get(p.profile)
        member, _ = links.load(db, p, c)
        if launch:
            launch_info["work_budget"] = job_budget.estimate(
                db, profile, member, p.effective, c.pins[profile.role]
            ).plan()
        if p.profile in native_profiles.KEYS:
            from . import native_jobs, native_results, relion_jobs, warp_jobs

            run_plan = native_jobs.plan(
                native_results.project(db), member, p.profile, p.effective
            )
            commands, outputs = native_jobs.commands(run_plan, profile)
            working.update(profile.products)
            if isinstance(run_plan, (warp_jobs.Plan, relion_jobs.Plan)):
                software.update(
                    {b.name: b.version for b in native_jobs._builds(profile)}
                )
            else:
                working.update((*run_plan.sources, *run_plan.controls))
                working.update(step.log for step in run_plan.steps)
                software.update({b.name: profile.build for b in profile.binaries})
            working.update(native_jobs.additional_files(run_plan))
        elif p.profile in profiles.GLOBAL_KEYS:
            from . import fit_native, fit_plan

            fit = fit_plan.plan(member, p.profile, p.effective)
            commands, outputs = fit_plan.commands(fit, p.profile)
            working.update(fit_native.inventory(fit, p.profile))
            working.update(fit_plan.roles(p.profile))
            if p.profile == "aretomo3.global":
                from .job_workspace import ARETOMO_AUXILIARY

                working.update(ARETOMO_AUXILIARY)
            software[profile.producer] = profile.build
        elif p.profile == "relion.cpu":
            from . import relion_plan

            commands = [relion_plan.command(member, p.effective)]
            outputs = [[relion_plan.NATIVE]]
            working.update(profile.products)
            working.update(relion_plan.name(i) for i in range(len(member.included)))
            software[profile.producer] = profile.build
        elif p.profile in profiles.TILT_KEYS:
            from . import tilt_job

            commands = [tilt_job.command(p.profile)]
            outputs = [[tilt_job.RAW]]
            working.update((*profile.products, tilt_job.LOG))
            software[profile.producer] = profile.build
        elif p.profile in profiles.TILT_SERIES:
            from . import ts_archive, ts_plan

            cfg = ts_plan.plan(member, p.profile, p.effective)
            commands = [ts_plan.command(cfg, p.profile)]
            outputs = [ts_plan.outputs(cfg, p.profile)]
            working.update((*profile.products, *ts_plan.roles(p.profile)))
            worker = 0 if p.profile == ts_plan.RECONSTRUCT else None
            working.update(
                "tilts/" + name for name in ts_archive.inventory(cfg, worker)
            )
            working.update("tilts/data/" + name for name in cfg.movies)
            working.update("tilts/data/average/" + ts_plan.alias(v) for v in cfg.rows)
            if worker is not None:
                working.add("tilts/import.settings")
            software[profile.producer] = software["WarpTools"] = profile.build
        elif p.profile in profiles.WARP_KEYS:
            from . import warp_plan, warp_queue

            tasks = warp_plan.runs(member, p.profile, p.effective)
            commands = [run.command() for run in tasks]
            outputs = [[f"{run.folder}/complete"] for run in tasks]
            for run in tasks:
                working.update((*run.native, *run.images))
                working.update(
                    f"{run.folder}/{n}" for n in warp_queue.inventory(run, 0)
                )
                working.update(
                    f"{run.folder}/movies/v{i:04}.mrc" for i in range(len(run.views))
                )
            software[profile.producer] = software["WarpTools"] = profile.build
        elif p.profile == "wedge.integrate":
            working.update(f"sum-{i:04}.mrc" for i in range(len(member.views)))
        elif p.profile == "wedge.exclude":
            from . import entry_exclusions

            if "intake.json" in member.resources():
                working.add(
                    entry_exclusions._name(len(entry_exclusions.records(member)) + 1)
                )
        else:
            working.update(profile.products)
        result = {
            "kind": "science-result",
            "metadata": {
                "series_id": p.series,
                "profile": p.profile,
                "ordered_ids": list(member.included),
                "products": list(profile.products),
                "receipt": p.receipt,
            },
        }
    return {
        "commands": commands,
        "outputs": outputs,
        "working_files": sorted(working.union(*outputs)),
        **launch_info,
        "software": software,
        "inherited": inherited,
        "product": result,
    }


def _values(obj: Record) -> tuple[s.Setting, ...]:
    result = []
    for name, value in sorted(obj.items()):
        if isinstance(value, list):
            if value and isinstance(value[0], list):
                value = tuple(x for point in value for x in point)
            else:
                value = tuple(value)
        result.append(
            s.Setting(
                name=name, value=value, unit="px" if name.endswith("_px") else None
            )
        )
    return tuple(result)


def _group_values(group: Gather) -> Record:
    return {
        "name": group.name,
        "series": [v.series for v in group.choices],
        "revisions": [v.revision for v in group.choices],
        "reasons": [v.reason for v in group.choices],
        "previous": group.previous,
    }


def _execution(c: Recipe) -> s.Execution:
    resources = c.resources.model_dump()
    software = profiles.runtime(profiles.get("wedge.coordinates"))
    requested: Record
    effective: Record
    if c.kind == "science-set":
        group = Gather.model_validate(c.parameters)
        op = f"wedge.{group.purpose}"
        requested = effective = _group_values(group)
    else:
        p = Process.model_validate(c.parameters)
        op = p.profile
        requested = p.requested
        effective = p.effective
        resources.update(profiles.get(op).demand())
    return s.Execution(
        operation=op,
        adapter=profiles.ADAPTER,
        producer="wedgetomo",
        builds=(
            s.Build(
                name="wedgetomo",
                version=__version__,
                sha256=receipt(software.model_dump(mode="json")),
            ),
        ),
        environment_sha256=receipt(
            [
                platform.python_version(),
                np.__version__,
                software.model_dump(mode="json"),
            ]
        ),
        requested=_values(requested),
        effective=_values(effective),
        resources=_values(resources),
        commands=(),
        verdict="fully-supported",
    )


def mapping(
    profile: str, effective: Record, member: s.Member, data: snapshot.Snapshot
) -> Record:
    rows = []
    views = {v.id: v for v in member.views}
    for name in member.included:
        view = views[name]
        t = view.transform
        if t is None:
            raise ValueError("missing mapping")
        row: Record = {
            "view": name,
            "source": t.source.model_dump(mode="json"),
            "target": t.target.model_dump(mode="json"),
        }
        if profile == "wedge.rigid-table":
            require(t.local is None, "cannot dispatch a lossy table conversion")
            row.update(
                matrix=list(t.rigid.matrix),
                shift_A=[x * t.target.angpix for x in t.rigid.shift_px],
            )
        elif profile == "wedge.coordinates":
            opts = profiles.Coordinates.model_validate(effective)
            b = data.blocks[t.local.block] if t.local else None
            coords = [
                t.forward(x, y, b) if opts.direction == "forward" else t.inverse(x, y)
                for x, y in opts.points_px
            ]
            row.update(
                direction=opts.direction,
                points_px=opts.points_px,
                results_px=[list(pair) for pair in coords],
            )
        else:
            raise ValueError("unavailable conversion")
        rows.append(row)
    return {"format": f"{profile}/1", "series": member.series, "rows": rows}


def expected(
    db: sqlite3.Connection, c: Recipe, product: Record
) -> tuple[Payload, Record, dict[str, str]]:
    """Compute the exact numerical product from authoritative inputs only."""
    outputs: dict[str, str] = {}
    meta = dict(product["metadata"])
    if c.kind == "science-set":
        payload = links.gather(db, Gather.model_validate(c.parameters))
    else:
        p = Process.model_validate(c.parameters)
        meta["checks"] = dict.fromkeys(POSTCHECKS, "passed")
        member, data = links.load(db, p, c)
        if p.profile == "wedge.exclude":
            from . import entry_exclusions

            member, outputs = entry_exclusions.attach(
                member,
                checks.exclude(member, p.effective),
                c.pins["series"],
                profiles.Exclusions.model_validate(p.effective),
            )
            meta["ordered_ids"] = list(member.included)
        else:
            table = mapping(p.profile, p.effective, member, data)
            role = profiles.get(p.profile).products[0]
            outputs[role] = encode(table) + "\n"
            meta["table_sha256"] = snapshot.fingerprint(outputs[role])
        payload = Payload((member,), dict(data.blocks))
    from . import entry_derived

    execution = _execution(c)
    outputs["record.json"] = (
        encode(
            {
                "format": catalog.PROFILE,
                "kind": product["kind"],
                "metadata": meta,
                "pins": c.pins,
                **entry_derived.bind(payload.members, execution),
            }
        )
        + "\n"
    )
    return replace(payload, execution=execution), meta, outputs


def _images(process: Process) -> bool:
    from . import image_steps

    return (
        process.profile in image_steps.PROFILES
        or process.profile == "relion.cpu"
        or process.profile in profiles.TILT_KEYS
        or process.profile in profiles.TILT_SERIES
        or process.profile in profiles.WARP_KEYS
        or process.profile in native_profiles.KEYS
        or process.profile in profiles.GLOBAL_KEYS
    )


def execute(ctx: Execution, c: Recipe) -> Product:
    with transaction(ctx.root, reading=True) as db:
        require(
            links.require_current(ctx.root, db, c) == ctx.plan["inherited"],
            "stale scientific inputs",
        )
        product = ctx.plan["product"]
        process = Process.model_validate(c.parameters) if c.kind == "process" else None
        if process and _images(process):
            source, data = links.load(db, process, c)
        else:
            process = None
            payload, meta, texts = expected(db, c, product)
    if process:
        if process.profile in native_profiles.KEYS:
            from . import native_jobs

            return native_jobs.execute(ctx, c, process, source, data, _execution(c))
        if process.profile in profiles.GLOBAL_KEYS:
            from .fit_job import execute as execute_fit

            return execute_fit(ctx, c, process, source, data, _execution(c))
        if process.profile in profiles.TILT_SERIES:
            from . import ts_job

            return ts_job.execute(ctx, c, process, source, data, _execution(c))
        if process.profile in profiles.WARP_KEYS:
            from . import warp_job

            return warp_job.execute(ctx, c, process, source, data, _execution(c))
        if process.profile == "relion.cpu":
            from .relion_job import execute as execute_relion

            return execute_relion(ctx, c, process, source, data, _execution(c))
        if process.profile in profiles.TILT_KEYS:
            from . import tilt_job

            return tilt_job.execute(ctx, c, process, source, data, _execution(c))
        from .image_products import execute as calculate

        return calculate(ctx, c, process, source, data, _execution(c))
    files: dict[str, Path] = {}
    for role, content in texts.items():
        ctx.check()
        path = ctx.directory / role
        with path.open("x", encoding="utf8") as f:
            f.write(content)
        files[role] = path
    ctx.append(
        (
            encode({"operation": c.kind, "pins": c.pins, "staged": sorted(files)})
            + "\n"
        ).encode()
    )
    return Product(product["kind"], meta, files, payload)


def validate(
    ctx: Execution, db: sqlite3.Connection, c: Recipe, product: Product
) -> None:
    """Re-evaluate after copying, before sealing the job and releasing its outputs."""
    original = plan(db, c, ctx.plan["inherited"])["product"]
    if c.kind == "process" and _images(Process.model_validate(c.parameters)):
        from .image_products import validate as check_images

        check_images(ctx, c, original, product)
        return
    payload, meta, texts = expected(db, c, original)
    require(
        original == ctx.plan["product"]
        and product.kind == original["kind"]
        and product.payload == payload
        and product.metadata == meta
        and product.hashes
        == {role: snapshot.fingerprint(body) for role, body in texts.items()},
        "scientific result disagrees with pinned input or resolved parameters",
    )
