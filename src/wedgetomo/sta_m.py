"""Reopenable M population, source, species and refinement jobs."""

from __future__ import annotations

from pathlib import Path

from . import sta_files, sta_jobs, sta_native, sta_warp, sta_warp_tilt, storage
from . import sta_m_native as native
from . import sta_m_state as model
from .capacity import MIB
from .geometry import require
from .recipes import AnalysisRequest, Recipe


def create(req: AnalysisRequest) -> sta_jobs.Step:
    spec = native.Named.model_validate_json(storage.encode(req.settings))
    call = native.call(
        "MTools", ("create_population", "--directory", "m", "--name", spec.name)
    )

    def run(work: sta_files.Work) -> model.State:
        call.run(work)
        state = model.State(
            series=req.series,
            name=spec.name,
            tree=work.tree,
            history=(req.operation,),
            next_operations=("m-source",),
        )
        model.population(work.path, state)
        work.collect(state.path, "metadata")
        return state.model_copy(update={"tree": work.tree})

    return sta_native.step(
        dict(series=req.series, population=spec.name),
        [call],
        run,
        retained=MIB,
        memory=512 * MIB,
    )


def attach(
    root: Path, c: Recipe, req: AnalysisRequest, state: model.State
) -> sta_jobs.Step:
    require(
        c.pins.keys() == {"population", "series"},
        "pin a new population and a Warp reconstruction",
    )
    spec = native.Named.model_validate_json(storage.encode(req.settings))
    revision = c.pins["series"]
    warp = sta_warp.open_series(root, revision)
    require(
        warp.frame
        and (
            warp.frame.reconstruction == revision
            or warp.history[-1:] == ("m-warp-source",)
        )
        and warp.geometry
        and warp.series == state.series
        and warp.order
        and len(warp.geometry.rows) == len(warp.order)
        and all(row.mean_um is not None for row in warp.geometry.rows),
        "attach the original Warp reconstruction with complete tilt, dose and CTF history",
    )
    names = sta_warp_tilt.source(warp, images=True)
    # MTools needs only the first raw movie for identity. Requiring the
    # calibrated averages as dependencies ensures MCore has a real source.
    mounted = sta_warp_tilt.source(warp) + [warp.order[0]]
    blocked = state.tree.preview(root) + warp.tree.preview(root, names)
    call = native.call(
        "MTools",
        (
            "create_source",
            "--population",
            state.path,
            "--name",
            spec.name,
            "--processing_settings",
            sta_warp.TILT,
            "--dont_version",
        ),
    )

    def run(work: sta_files.Work) -> model.State:
        work.bind(state.tree, copies=[state.path])
        work.bind(
            warp.tree,
            mounted,
            copies=[n for n in mounted if n != warp.acquisition.gain],
        )
        work.files.update({n: warp.tree.need(n) for n in names})
        key = model.source_key(warp.series, work.path / warp.order[0])
        call.run(work)
        guid, _ = model.population(work.path, state, spec.name)
        version = model.source_info(work.path, warp, spec.name, guid, key)
        data = model.Source(
            name=spec.name,
            guid=guid,
            version=version,
            key=key,
            warp=revision,
            revision=work.revision,
        )
        work.collect(state.path, "metadata")
        work.collect(data.path, "metadata")
        return state.advance(
            work,
            req.operation,
            ("m-species",),
            source=data,
            provenance=dict(
                pins=c.pins,
                warp_history=list(warp.history),
                enabled=list(warp.enabled),
                order=list(warp.order),
            ),
        )

    return sta_native.step(
        dict(
            blocked=blocked,
            source=spec.name,
            warp=revision,
            series=warp.series,
            tilts=len(warp.order),
            grid_xyz=list(warp.grid_xyz),
            pitch_A=warp.acquisition.calibration.pitch_A,
            history=list(warp.history),
        ),
        [call],
        run,
        retained=4 * MIB,
        scratch=sum(warp.tree.need(n).size for n in mounted) + 64 * MIB,
        memory=768 * MIB,
    )


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    if req.operation == "m-population":
        require(not c.pins, "start an empty M population")
        return create(req)
    require("population" in c.pins, "pin an M population revision")
    state = model.load(root, c.pins["population"])
    require(state.series == req.series, "unexpected M series")
    if req.operation in ("m-to-relion", "m-warp-source"):
        from . import sta_m_return

        return sta_m_return.prepare(root, c, req, state)
    require(
        req.operation in state.next_operations,
        f"unexpected M series or step, available operations {state.next_operations}",
    )
    if req.operation == "m-source":
        return attach(root, c, req, state)
    if req.operation == "m-species":
        from . import sta_m_species

        return sta_m_species.prepare(root, c, req, state)
    from . import sta_m_refine

    return sta_m_refine.prepare(root, c, req, state)
