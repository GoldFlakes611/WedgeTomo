"""Native weighting and temporal resampling on the current M population."""

from __future__ import annotations

from pathlib import Path

import mrcfile
import numpy as np
from pydantic import JsonValue

from . import (
    particles,
    selections,
    sta_assets,
    sta_average,
    sta_files,
    sta_jobs,
    sta_m_optics,
    sta_m_refine,
    sta_m_species,
    sta_native,
    sta_warp,
    storage,
)
from . import sta_m_native as native
from . import sta_m_state as model
from . import warp_native as xml
from .capacity import MIB
from .geometry import require
from .recipes import AnalysisRequest, Recipe


def linked_maps(
    work: sta_files.Work, state: model.State
) -> dict[str, sta_assets.Asset]:
    """A weight fit or trajectory edit does not create a new reconstruction."""
    return {
        k: sta_assets.describe(
            work.revision, k, a.tree, a.registration, a.header, a.producer, a.transforms
        )
        for k, a in state.maps.items()
    }


def weights(path: Path, n: int, mode: str) -> dict[str, JsonValue]:
    root = xml.xml(path.read_bytes(), "TiltSeries")
    if mode == "items":
        scale = [xml.number(root.get("Weight"))]
        b = [xml.number(root.get("Bfactor"))]
        require(
            scale == [1.0] and b == [0.0],
            "unexpected normalization for a single M item",
        )
    else:
        scale = list(xml.grid(root, "DoseWeights", n))
        b = list(xml.grid(root, "DoseBfacs", n))
        require(
            min(scale) >= 0 and max(scale) == 1.0 and max(b) == 0.0,
            "invalid normalized M tilt weights",
        )
    return dict(scope=mode, scale=[*scale], bfactor_A2=[*b])


def estimate(
    root: Path,
    c: Recipe,
    req: AnalysisRequest,
    state: model.State,
    warp: sta_warp.State,
    selected: selections.Resolved,
) -> sta_jobs.Step:
    source, species = state.source, state.species
    assert source and species
    spec = native.Weights.model_validate_json(storage.encode(req.settings))
    require(
        spec.min_resolution_A > species.grid.angpix * 2,
        "weight fitting needs frequencies below Nyquist",
    )
    prefix = f"m/refinement_temp/{source.name}/"
    corr = prefix + warp.series + "_fsc.mrc"
    require(
        state.tree.need(corr).revision == species.revision,
        "use the correlation file from the current MCore refinement",
    )
    files = [
        state.path,
        source.path,
        species.path,
        species.prefix + "_particles.star",
        warp.xml,
        warp.tomostar,
        corr,
    ]
    blocked = state.tree.preview(root, files)
    args = (
        "--population",
        state.path,
        "--source",
        source.name,
        "--resolve_" + spec.resolve,
        "--min_resolution",
        str(spec.min_resolution_A),
    )
    calls = [] if blocked else [native.call("EstimateWeights", args, spec.devices)]

    def run(work: sta_files.Work) -> model.State:
        sta_m_refine.stage(work, state, files, warp)
        calls[0].run(work)
        model.population(work.path, state, source.name, species.name)
        values = weights(work.path / warp.xml, len(warp.order), spec.resolve)
        changes, optics = sta_m_optics.inspect(work.path / warp.xml, warp)
        version = model.source_info(
            work.path, warp, source.name, source.guid, source.key
        )
        data = source.model_copy(
            update=dict(version=version, revision=work.revision, corrections=changes)
        )
        summed = prefix + source.name + "_sumcorr.mrc"
        with mrcfile.open(work.path / summed) as f:
            require(
                np.isfinite(f.data).all() and np.any(f.data),
                "invalid M summed correlation map",
            )
        work.collect(summed, "diagnostic")
        sta_m_species.preserve(work, source.path, "metadata")
        sta_m_species.preserve(work, warp.xml, "ctf")
        parent = c.pins["population"]
        population = (
            None
            if state.trajectories
            else sta_average.member(
                work,
                parent,
                selected,
                "M weighting changed the source model only",
                {
                    uid: particles.Delta(image="invalidated")
                    for uid, row in selected.rows.items()
                    if changes and row.image
                },
            )
        )
        return state.advance(
            work,
            req.operation,
            ("m-refine",),
            source=data,
            maps=linked_maps(work, state),
            particles=population,
            provenance=dict(
                pins=c.pins,
                settings=req.settings,
                effective=values,
                source_model=optics,
                input_source_revision=source.revision,
                correlation_sha256=state.tree.need(corr).sha256,
                half_counts=sta_average.halves(selected),
                density_revision=species.revision,
            ),
        )

    return sta_native.step(
        dict(
            blocked=blocked,
            pins=c.pins,
            settings=req.settings,
            source=source.name,
            species=species.name,
            correlation=corr,
            tilts=len(warp.order),
            scope=spec.resolve,
        ),
        calls,
        run,
        retained=32 * MIB,
        scratch=128 * MIB + state.tree.need(corr).size,
        memory=1024 * MIB + state.tree.need(corr).size * 8,
    )


def resample(
    root: Path,
    c: Recipe,
    req: AnalysisRequest,
    state: model.State,
    warp: sta_warp.State,
    selected: selections.Resolved,
) -> sta_jobs.Step:
    source, species = state.source, state.species
    assert source and species
    spec = native.Trajectories.model_validate_json(storage.encode(req.settings))
    require(
        species.samples == 1 and not state.trajectories,
        "only the one-to-two sample M change is supported",
    )
    files = [
        state.path,
        source.path,
        warp.xml,
        *[k for k in state.tree.files if k.startswith(species.prefix)],
    ]
    blocked = state.tree.preview(root, files)
    args = (
        "resample_trajectories",
        "--population",
        state.path,
        "--species",
        species.path,
        "--samples",
        str(spec.samples),
    )
    call = native.call("MTools", args)

    def run(work: sta_files.Work) -> model.State:
        sta_m_refine.stage(work, state, files, warp)
        times = sta_m_optics.dose_fractions(work.path / warp.xml, len(warp.order))
        call.run(work)
        updated = species.model_copy(
            update=dict(samples=spec.samples, revision=work.revision)
        )
        info = model.species_info(work.path, updated)
        updated = updated.model_copy(update=dict(version=info["Version"]))
        record, static, tracks = sta_m_refine.members(
            work, state, c.pins["population"], selected, warp, updated, True
        )
        for name in files:
            if name in (species.path, species.prefix + "_particles.star"):
                work.collect(name, work.files[name].kind)
            else:
                require(
                    storage.digest(work.path / name) == work.files[name].sha256,
                    f"unexpected change outside trajectory resampling in {name}",
                )
        return state.advance(
            work,
            req.operation,
            ("m-refine",),
            species=updated,
            maps=linked_maps(work, state),
            particles=record,
            static_parent=static,
            trajectories=tracks,
            dose_fraction_by_tilt=times,
            provenance=dict(
                pins=c.pins,
                settings=req.settings,
                native=info,
                density_revision=species.revision,
                input_species_revision=species.revision,
                half_counts=sta_average.halves(selected),
            ),
        )

    size = sum(state.tree.need(k).size for k in files)
    return sta_native.step(
        dict(blocked=blocked, pins=c.pins, species=species.name, samples=spec.samples),
        [call],
        run,
        retained=16 * MIB
        + 3 * state.tree.need(species.prefix + "_particles.star").size,
        scratch=128 * MIB + size,
        memory=1024 * MIB + size * 2,
    )
