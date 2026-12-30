"""Resolve a project operation into a portable, reviewable execution recipe."""

from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from . import (
    backend_catalog,
    dispatch,
    metadata,
    native_profiles,
    processing,
    profiles,
    requests,
    science,
    services,
    storage,
)
from .geometry import require
from .measured import Record, Sha


class Plan(Record):
    series: str
    pins: dict[str, str]
    digests: dict[str, Sha]
    included: list[str]
    # Preserve ordered, serialized argv and stdin. These are for comparison only.
    commands: list[dict[str, JsonValue]]
    controls: dict[str, str]
    effective: list[dict[str, JsonValue]]


class Recipe(Record):
    format: Literal["wedge.backend-recipe/1"] = "wedge.backend-recipe/1"
    project: str
    request: requests.Request
    receipt: Sha
    catalog_sha256: Sha | None
    adapter: str
    build: str
    engine: str
    coupled: bool
    products: list[str]
    files: list[profiles.FileIdentity]
    resources: dict[str, int]
    defaults_applied: dict[str, JsonValue]
    members: list[Plan]


def _native(
    root: Path, base: science.Execution, member: science.Member, params: storage.Record
) -> tuple[science.Execution, dict[str, str]]:
    """Use the same builders as the workers. Never resolve or launch an executable."""
    key = base.operation
    if key in native_profiles.KEYS:
        from . import native_jobs

        cfg = native_jobs.plan(root, member, key, params)
        return native_jobs.execution(base, cfg), cfg.controls
    if key in profiles.TILT_KEYS:
        from . import tilt_job

        tilt = tilt_job.parameters(member, params)
        return tilt_job._trace(base, tilt, not member.aligned), tilt.controls(
            gpu=key == "imod.tilt-gpu"
        )
    if key in profiles.GLOBAL_KEYS:
        from . import fit_plan

        fit = fit_plan.plan(member, key, params)
        return fit_plan.execution(base, fit), fit_plan.controls(fit, key)
    if key == "relion.cpu":
        from . import relion_plan

        run = relion_plan.run(member, params)
        return run.execution(base, not member.aligned), run.controls()
    if key in profiles.WARP_KEYS:
        from . import warp_plan

        return warp_plan.trace(base, warp_plan.runs(member, key, params)), {}
    if key in profiles.TILT_SERIES:
        from . import ts_plan

        series = ts_plan.plan(member, key, params)
        return ts_plan.execution(base, series), {
            name: raw.decode("ascii") for name, raw in series.controls().items()
        }
    raise ValueError("no native recipe builder for profile")


def prepare(root: Path, request: requests.Request) -> Recipe:
    """Pin a named selection and resolve every included member without starting a job."""
    request = requests.Request.model_validate(request)
    profile = profiles.get(request.profile)
    view = services.preview(root, request)
    if request.selection and request.selection.revision is None:
        request = request.model_copy(
            update={
                "selection": requests.Preference(
                    name=request.selection.name, revision=view.selection
                )
            }
        )
        view = services.preview(root, request)
    if len(view.eligible) != len(view.members):
        raise requests.Refused(
            "INELIGIBLE_MEMBERS",
            "recipe needs all members eligible, inspect science preview and runtime",
        )
    catalog = backend_catalog.identity(profile.key)
    # Profiles share one requested/effective parameter set and resource budget.
    # Measure the implementation once. Input-dependent controls stay per member.
    base = processing._execution(
        dispatch.task_recipe(request, view, view.members[0].series)
    )
    members = []
    with storage.transaction(root, reading=True) as db:
        for item in view.members:
            trace = base
            controls: dict[str, str] = {}
            if catalog is not None:
                data = metadata.load(db, item.pins[profile.role], item.series)
                trace, controls = _native(
                    root, trace, data.members[item.series], view.effective
                )
            members.append(
                Plan(
                    series=item.series,
                    pins=item.pins,
                    digests=item.digests,
                    included=item.included,
                    commands=[c.model_dump(mode="json") for c in trace.commands],
                    effective=[s.model_dump(mode="json") for s in trace.effective],
                    controls=controls,
                )
            )
    resolved = profile.options.model_validate(request.parameters)
    result = Recipe(
        project=view.project,
        request=request,
        receipt=view.receipt,
        catalog_sha256=catalog,
        adapter=view.adapter,
        build=view.build,
        engine=profile.producer,
        coupled=profile.coupled,
        products=list(profile.products),
        files=view.runtime.files,
        resources=view.resources,
        # Explicit aliases have canonical field names after validation.
        defaults_applied=resolved.model_dump(
            mode="json", exclude=resolved.model_fields_set
        ),
        members=members,
    )
    require(
        len(result.model_dump_json(indent=2).encode()) < requests.MAX_REQUEST,
        "resolved recipe exceeds 8 MiB, request fewer series",
    )
    return result


def replay(root: Path, recipe: Recipe, *, save: bool = False) -> requests.Result:
    """Rebuild from the request, compare the complete plan, then freeze transactionally."""
    recipe = Recipe.model_validate(recipe)
    current = prepare(root, recipe.request)
    if requests.receipt(current.model_dump(mode="json")) != requests.receipt(
        recipe.model_dump(mode="json")
    ):
        raise requests.Refused(
            "STALE_RECIPE",
            "inputs, runtime, catalog or resolved settings changed, prepare a new recipe",
        )
    return services.execute(root, current.request, expected=current.receipt, save=save)
