"""Lossless return of a frozen, one-sample M population to a native consumer."""

from __future__ import annotations

from pathlib import Path

from . import (
    selections,
    sta_average,
    sta_files,
    sta_jobs,
    sta_m_optics,
    sta_native,
    sta_observations,
    sta_particles,
    sta_warp,
    sta_warp_tilt,
    storage,
    warp_geometry,
)
from . import sta_m_state as model
from . import sta_relion as r
from .capacity import MIB
from .geometry import require
from .measured import Record
from .recipes import AnalysisRequest, Recipe


def source_for(state: model.State) -> model.Source:
    """Reject fields neither the rigid exporter nor RELION can represent."""
    if not state.source or not state.species:
        raise ValueError("choose an M revision with an attached source and species")
    require(
        state.species.samples == 1 and not state.trajectories and state.particles,
        "M particle trajectories cannot be flattened to a single RELION pose",
    )
    incompatible = sorted(set(state.source.corrections) - {"defocus"})
    require(
        not incompatible,
        "cannot transfer M "
        + ", ".join(incompatible)
        + " through rigid Warp export, choose an earlier compatible revision",
    )
    return state.source


def check_extraction(
    root: Path,
    selected: selections.Resolved,
    series: str | dict[str, str],
    warp: sta_warp.State | None = None,
) -> None:
    """Check the source binding even through selections or symmetry expansion."""
    binding = warp.parameters.get("m_population") if warp else None
    if binding:
        require(
            selected.rows.keys() == selected.m_sources.keys(),
            "select the particles from this M source update",
        )
    for revision in set(selected.m_sources.values()):
        state = model.load(root, revision)
        source = source_for(state)
        current = series.get(state.series) if isinstance(series, dict) else series
        if not source.corrections and current == source.warp:
            continue
        require(
            warp
            and binding == revision
            and warp.tree.need(warp.xml).sha256 == state.tree.need(warp.xml).sha256,
            "stale particle source, pin m-warp-source from the same M revision and use warp-extract",
        )


def reuse(
    root: Path, parent: str, state: model.State, source: model.Source
) -> sta_jobs.Step:
    species = state.species
    assert species
    require(
        not source.corrections,
        "M changed the tilt fit, export new observations with m-warp-source and warp-extract",
    )
    selected = sta_particles.load(root, parent)
    require(
        all(r.image for r in selected.rows.values()),
        "M changed extraction centres, use m-warp-source and warp-extract",
    )
    batch = sta_observations.select(root, {"data": species.fit, "particles": parent})
    data = batch.data
    require(
        data.representation == "warp-stack2d"
        and data.tomograms
        and not batch.virtual
        and not data.motion
        and data.provenance.get("series") == source.warp
        and data.provenance.get("warp_registration"),
        "use the original virtual RELION geometry of the M input fit",
    )
    blocked = data.tree.preview(root, batch.names)
    detail: storage.Record = dict(
        m_population=parent,
        m_source=source.revision,
        m_species=species.revision,
        refinement=species.fit,
        half_counts=batch.halves,
    )

    def run(work: sta_files.Work) -> r.Dataset:
        particles, opt, tomos = batch.inputs(work, "Return/" + work.revision)
        work.collect(particles, "table")
        work.collect(opt, "table")
        entries = batch.entries(batch.rows)
        return r.Dataset(
            tree=work.tree,
            origin="M unchanged observations",
            frames=data.frames,
            history=(*data.history, *state.history, "m-to-relion"),
            detector=data.detector,
            tomograms=tomos,
            optimisation_set=opt,
            particle_file=particles,
            particles=sta_average.member(
                work,
                parent,
                batch.selected,
                "Return static M particles on their original fitted observations",
            ),
            optics=data.optics,
            general=data.general,
            native_ids={k: e.native_id for k, e in entries.items()},
            entries=entries,
            representation=data.representation,
            provenance={**detail, **batch.registration(tomos)},
            reuse=batch.reuse,
            next_operations=("relion-refine", "select"),
        )

    return sta_native.step(
        dict(blocked=blocked, **detail, reuse=batch.reuse),
        [],
        run,
        retained=2 * MIB + len(batch.rows) * 4096,
    )


def export_source(
    root: Path, parent: str, state: model.State, source: model.Source
) -> sta_jobs.Step:
    """Expose the updated rigid projection and CTF model with unchanged averages."""
    warp = sta_warp.open_series(root, source.warp)
    geometry = warp.geometry
    if not geometry or not warp.frame:
        raise ValueError("M return needs the original registered Warp tilt series")
    files = sta_warp_tilt.source(warp, images=True)
    blocked = state.tree.preview(root, files)
    details = dict(
        m_population=parent,
        m_source=source.revision,
        input_series=source.warp,
        source_xml_sha256=state.tree.need(warp.xml).sha256,
        corrections=list(source.corrections),
    )

    def run(work: sta_files.Work) -> sta_warp.State:
        work.bind(state.tree, files)
        xml = work.path / warp.xml
        changes, _ = sta_m_optics.inspect(xml, warp)
        require(changes == source.corrections, "inconsistent M source revision")
        current = warp_geometry.read(
            xml.read_bytes(),
            tuple(v.source for v in geometry.rows),
            warp.acquisition.calibration.pitch_A,
            optics=True,
        )
        # The coordinate frame remains the one in which the centres are
        # defined. The old density was reconstructed with a different model.
        return sta_warp.State.model_validate(
            {
                **warp.model_dump(),
                "tree": work.tree,
                "history": (*warp.history, *state.history, "m-warp-source"),
                "parameters": details,
                "geometry": current,
                "map": None,
                "pitch_A": None,
                "next_operations": ("warp-extract",),
            }
        )

    return sta_native.step(
        dict(blocked=blocked, **details, tilts=len(warp.order)),
        [],
        run,
        retained=4 * MIB,
    )


def prepare(
    root: Path, c: Recipe, req: AnalysisRequest, state: model.State
) -> sta_jobs.Step:
    require(c.pins.keys() == {"population"}, "pin one frozen M population revision")
    Record.model_validate_json(storage.encode(req.settings))
    source = source_for(state)
    if req.operation == "m-warp-source":
        return export_source(root, c.pins["population"], state, source)
    return reuse(root, c.pins["population"], state, source)
