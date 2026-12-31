"""Versioned STA requests on the project job, revision and publication services."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import (
    __version__,
    catalog,
    entry_derived,
    image_products,
    job_budget,
    metadata,
    snapshot,
    storage,
)
from . import science as s
from .capacity import MIB
from .execution import Execution, Payload, Product
from .geometry import require
from .measured import Record
from .recipes import AnalysisRequest, Recipe, Resources, checked
from .storage import Record as Document

previewing = ContextVar("sta_preview", default=False)


@dataclass(frozen=True)
class Result:
    value: Record
    files: dict[str, Path] = field(default_factory=dict)
    builds: tuple[s.Build, ...] = ()
    commands: tuple[s.Command, ...] = ()
    effective: tuple[s.Setting, ...] = ()
    resources: tuple[s.Setting, ...] = ()
    producer: str = "wedgetomo"


@dataclass(frozen=True)
class Step:
    preview: Document
    run: Callable[[Execution], Result]
    cost: job_budget.Cost = job_budget.Cost(0, 0, 32 * MIB, 256 * MIB)
    files: tuple[str, ...] = ()
    commands: tuple[list[str], ...] = ()
    software: dict[str, str] = field(default_factory=dict)


def request(
    operation: str,
    series: str,
    pins: dict[str, str],
    settings: Record,
    *,
    timeout_s: int = 120,
    workspace: str = "main",
) -> Recipe:
    params = AnalysisRequest(
        operation=operation, series=series, settings=settings.model_dump(mode="json")
    )
    return Recipe(
        kind="sta",
        workspace=workspace,
        pins=pins,
        parameters=params.model_dump(mode="json"),
        resources=Resources(timeout_s=timeout_s),
    )


def preview(root: Path, recipe: Recipe) -> Document:
    token = previewing.set(True)
    try:
        return plan(root.resolve(strict=True), checked(recipe), preview_only=True)
    finally:
        previewing.reset(token)


def submit(
    root: Path, recipe: Recipe, *, save: bool = False, output: str | None = None
) -> Document:
    from . import jobs, runner

    require(recipe.kind == "sta", "expected an STA recipe")
    saved = jobs.create(root, recipe, output=output)
    return saved if save else runner.run(root, saved["job"])


def inspect(root: Path, revision: str, series: str | None = None) -> s.Analysis:
    with storage.transaction(root, reading=True) as db:
        if series is None:
            names = db.execute(
                "SELECT series FROM science_members WHERE revision=? AND stage='analysis'",
                (revision,),
            ).fetchall()
            if len(names) != 1:
                raise ValueError(f"select a specific STA result for {revision}")
            series = str(names[0][0])
        data = metadata.select(db, revision, series)
    if not data.member.analysis:
        raise ValueError(f"revision {revision} has no STA result for {series}")
    return data.member.analysis


def _prepare(root: Path, c: Recipe, req: AnalysisRequest) -> Step:
    if req.operation.startswith("m-"):
        from . import sta_m

        return sta_m.prepare(root, c, req)
    if req.operation == "relion-views":
        from . import sta_recovered

        return sta_recovered.relion(root, c, req)
    if req.operation == "pytom-pick":
        from . import sta_pytom

        return sta_pytom.prepare(root, c, req)
    if req.operation.startswith("warp-"):
        from . import sta_warp

        return sta_warp.prepare(root, c, req)
    if req.operation == "relion-extract":
        from . import sta_extraction

        return sta_extraction.prepare(root, c, req)
    if req.operation == "relion-result":
        from . import sta_import

        return sta_import.prepare(root, c, req)
    if req.operation == "relion-average":
        from . import sta_average

        return sta_average.prepare(root, c, req)
    if req.operation == "relion-postprocess":
        from . import sta_postprocess

        return sta_postprocess.prepare(root, c, req)
    if req.operation == "modelangelo-input":
        from . import sta_modelangelo

        return sta_modelangelo.prepare(root, c, req)
    if req.operation == "relion-expand":
        from . import sta_expand

        return sta_expand.prepare(root, c, req)
    if req.operation in ("relion-ctf-refine", "relion-polish"):
        from . import sta_tomofit

        return sta_tomofit.prepare(root, c, req)
    if req.operation in ("relion-refine", "relion-spa-refine", "relion-continue"):
        from . import sta_refine

        return sta_refine.prepare(root, c, req)
    if req.operation == "spheres":
        from . import sta_spheres

        return sta_spheres.prepare(root, c, req)
    if req.operation in ("denoise-train", "denoise-predict"):
        from . import sta_denoise

        return sta_denoise.prepare(root, c, req)
    if req.operation in ("map-import", "map-prepare", "map-sphere"):
        from . import sta_assets

        return sta_assets.prepare(root, c, req)
    if req.operation in (
        "relion-ctf",
        "tilt-selection",
        "relion-sample",
        "relion-align",
        "relion-reconstruct",
    ):
        from . import sta_preparation

        return sta_preparation.prepare(root, c, req)
    if req.operation in ("relion-import", "relion-motion"):
        from . import sta_movies

        return sta_movies.prepare(root, c, req)
    if req.operation in ("observations", "select"):
        from . import sta_particles

        return sta_particles.prepare(root, c, req)
    if req.operation == "correct-reconstruction":
        from . import recovery

        require(c.pins.keys() == {"previous"}, "pin one previous reconstruction")
        changes = recovery.Correction.model_validate_json(storage.encode(req.settings))
        prior = recovery.inspect(
            root,
            c.pins["previous"],
            req.series,
            operation=changes.operation,
            branch=changes.branch,
        )
        amended = recovery.correct(prior, changes)
        return Step(
            {
                "operation": prior.operation,
                "branch": prior.branch,
                "reason": changes.reason,
                "views": sorted(changes.views),
            },
            lambda _: Result(amended),
        )
    raise ValueError(f"unknown STA operation {req.operation}")


def plan(root: Path, c: Recipe, *, preview_only: bool = False) -> Document:
    require(c.kind == "sta", "expected an STA recipe")
    with storage.transaction(root, reading=True) as db:
        inherited = catalog.inherit(root, db, c)
    req = AnalysisRequest.model_validate(c.parameters)
    step = _prepare(root, c, req)
    from . import sta_io

    if not preview_only and step.preview.get("blocked"):
        raise ValueError(", ".join(step.preview["blocked"]))
    return {
        "commands": list(step.commands),
        "outputs": [[] for _ in step.commands],
        "sta_workspace": True,
        **(
            {"sta_gpu": step.preview["accelerator"]}
            if step.preview.get("accelerator")
            else {}
        ),
        "validation_mib_s": sta_io.bandwidth(),
        "software": {"wedgetomo": __version__, **step.software},
        "inherited": inherited,
        "working_files": ["record.json", *step.files],
        "product": {
            "kind": "sta-result",
            "metadata": {
                "operation": req.operation,
                "series": req.series,
                "preview": step.preview,
                "settings_sha256": snapshot.fingerprint(storage.encode(req.settings)),
            },
        },
        "work_budget": step.cost.plan(),
        "storage": {
            "retained_bytes": step.cost.retained,
            "scratch_bytes": step.cost.scratch,
            "overhead_bytes": step.cost.overhead,
            "memory_bytes": step.cost.memory,
        },
    }


def _resource_type(
    kind: str,
) -> Literal[
    "volume", "half", "reference", "mask", "native", "view", "stack", "aligned"
]:
    if kind in ("mask", "soft-mask"):
        return "mask"
    if kind in ("reference", "template"):
        return "reference"
    if kind == "volume":
        return "volume"
    if kind == "half":
        return "half"
    if kind == "view":
        return "view"
    if kind == "image":
        return "stack"
    if kind == "aligned":
        return "aligned"
    return "native"


def execute(ctx: Execution, c: Recipe) -> Product:
    req = AnalysisRequest.model_validate(c.parameters)
    step = _prepare(ctx.root, c, req)
    meta = ctx.plan["product"]["metadata"]
    require(
        step.preview == meta["preview"]
        and list(step.commands) == ctx.plan["commands"]
        and step.cost.plan() == ctx.plan["work_budget"],
        "STA inputs or plan changed",
    )
    result = step.run(ctx)
    ctx.check()
    require(set(step.files) <= result.files.keys(), "incomplete STA result")
    value = result.value.model_dump(mode="json")
    types = {
        e["role"]: e["kind"] for e in value.get("tree", {}).get("files", {}).values()
    }
    assets = []
    for role, path in result.files.items():
        expected = (
            ctx.directory / role
            if role in step.files
            else ctx.directory / "sta-work" / ".products" / role
        )
        require(
            path == expected
            and (role in step.files or role.startswith("asset-"))
            and Path(role).name == role
            and role != "record.json",
            "unexpected STA product location",
        )
        location = path.relative_to(ctx.directory).as_posix()
        receipt = ctx.seal(location)
        ctx.receipts[location] = receipt
        assets.append(
            s.Resource(
                role=role,
                kind=_resource_type(types.get(role, "native")),
                path="staged/" + role,
                sha256=receipt[-1],
                size=path.stat().st_size,
            )
        )
    item = s.Analysis(
        operation=req.operation,
        parameters=req.settings,
        result=value,
    )
    member = s.Member(
        schema_id="wedge.series/3",
        series=req.series,
        stage="analysis",
        assets=tuple(assets),
        analysis=item,
    )
    builds = (
        s.Build(name="wedgetomo", version=__version__, sha256=None),
        *result.builds,
    )
    execution = s.Execution(
        operation="sta." + req.operation,
        adapter=f"wedgetomo/{__version__}",
        producer=result.producer,
        builds=builds,
        environment_sha256=snapshot.fingerprint(storage.encode(ctx.plan["software"])),
        requested=(s.Setting(name="settings_sha256", value=meta["settings_sha256"]),),
        effective=result.effective,
        resources=result.resources,
        commands=result.commands,
        verdict="fully-supported",
    )
    record = {
        "format": catalog.PROFILE,
        "kind": "sta-result",
        "pins": c.pins,
        "metadata": meta,
        **entry_derived.bind((member,), execution),
    }
    path = ctx.directory / "record.json"
    with path.open("x", encoding="utf-8") as out:
        out.write(storage.encode(record) + "\n")
    ctx.append(
        (
            storage.encode(
                {
                    "operation": execution.operation,
                    "pins": c.pins,
                    "staged": sorted(result.files),
                }
            )
            + "\n"
        ).encode()
    )
    product = Product(
        "sta-result",
        meta,
        {**result.files, "record.json": path},
        Payload((member,), {}, execution=execution),
    )
    require(
        all(product.hashes[a.role] == a.sha256 for a in assets), "staged output changed"
    )
    ctx.validated_output = image_products._seal(c, product)
    return product


def validate(ctx: Execution, c: Recipe, product: Product) -> None:
    ctx.check_receipts()
    require(
        {"kind": product.kind, "metadata": product.metadata} == ctx.plan["product"]
        and ctx.validated_output == image_products._seal(c, product),
        "STA result changed after validation",
    )
