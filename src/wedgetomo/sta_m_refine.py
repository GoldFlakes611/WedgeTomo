"""Resume an M population in a private tree, retaining completed native results."""

from __future__ import annotations

import math
from pathlib import Path

import mrcfile
import numpy as np

from . import (
    selections,
    sta_average,
    sta_files,
    sta_jobs,
    sta_m_optics,
    sta_m_species,
    sta_native,
    sta_particles,
    sta_warp,
    sta_warp_tilt,
    storage,
)
from . import sta_m_native as native
from . import sta_m_state as model
from . import sta_m_tables as tables
from .capacity import MIB
from .geometry import require
from .recipes import AnalysisRequest, Recipe


def stage(
    work: sta_files.Work, state: model.State, names: list[str], warp: sta_warp.State
) -> None:
    """Only mount the files required by this call. Copy every potentially mutable file."""
    private = [n for n in names if state.tree.need(n).kind not in ("gain", "view")]
    work.bind(state.tree, names, copies=private)
    for name, ref in state.tree.files.items():
        if not name.startswith(("Activity/", "Reports/", "m/refinement_temp/")):
            work.files.setdefault(name, ref)
    source, species = state.source, state.species
    assert source and species
    model.population(work.path, state, source.name, species.name)
    require(
        model.source_info(work.path, warp, source.name, source.guid, source.key)
        == source.version
        and model.species_info(work.path, species)["Version"] == species.version,
        "M source or species restart version mismatch",
    )
    if warp.order[0] in names:
        require(
            model.source_key(warp.series, work.path / warp.order[0]) == source.key,
            "M restart cannot identify the original movie",
        )


def members(
    work: sta_files.Work,
    state: model.State,
    parent: str,
    selected: selections.Resolved,
    warp: sta_warp.State,
    species: model.Species,
    stationary: bool,
) -> tuple[
    selections.Population | None, str | None, dict[str, tuple[tables.Sample, ...]]
]:
    source = state.source
    assert source and warp.frame
    path = work.path / (species.prefix + "_particles.star")
    tracks = tables.read_particles(
        path,
        source.key,
        warp.frame,
        selected,
        species.samples,
        stationary=stationary and not state.trajectories,
    )
    if state.trajectories and stationary:
        require(
            tracks == state.trajectories, "unexpected update to M particle trajectories"
        )
    if species.samples > 1:
        return None, state.static_parent or parent, tracks
    changes = (
        {}
        if stationary
        else {uid: tables.delta(warp.frame, track[0]) for uid, track in tracks.items()}
    )
    # Detector corrections can change even when the poses are frozen.
    if not changes and state.source and state.source.corrections:
        from . import particles

        changes = {uid: particles.Delta(image="invalidated") for uid in tracks}
    population = sta_average.member(
        work,
        parent,
        selected,
        "M assembly with frozen poses"
        if stationary
        else "M native pose fit, origin absorbed at the new extraction centre",
        changes,
    )
    sta_average.halves(
        selections.resolve(work.revision, population, {parent: selected})
    )
    return population, None, {}


def working_grid(species: model.Species) -> tuple[int, float]:
    """Species.PrepareRefinementRequisites rounds the working box to an even width."""
    extent = species.grid.shape_xyz[0] * species.grid.angpix
    side = round(float(np.float32(extent) / np.float32(species.resolution_A))) * 2
    require(side >= 2, "insufficient starting resolution for the M particle box")
    return side, 2 * extent / side


def verify_volume(path: Path, z: int, side: int | None = None) -> None:
    with mrcfile.mmap(path, mode="r") as volume:
        pixels = volume.data
        require(
            pixels.ndim == 3
            and pixels.shape[0] == z
            and (side is None or pixels.shape[1:] == (side, side))
            and all(np.isfinite(plane).all() for plane in pixels),
            f"unexpected M reference or diagnostic array {path.name}",
        )


def refine(
    root: Path,
    c: Recipe,
    req: AnalysisRequest,
    state: model.State,
    warp: sta_warp.State,
    selected: selections.Resolved,
) -> sta_jobs.Step:
    spec = native.Refine.model_validate_json(storage.encode(req.settings))
    source, species = state.source, state.species
    assert source and species
    require(
        len(selected.rows) >= spec.min_particles,
        "too few particles for this M refinement",
    )
    require(
        spec.iterations or not species.refinements,
        "run the MCore import check on a new species",
    )
    side, working_A = working_grid(species)
    require(
        not spec.fit_ctf or working_A < spec.ctf_min_resolution_A,
        "species outside requested CTF fitting resolution, MCore may skip the fit",
    )
    files = [
        state.path,
        source.path,
        *[k for k in state.tree.files if k.startswith(species.prefix)],
    ]
    inputs = sta_warp_tilt.source(warp, images=True)
    mounted = files + inputs
    blocked = state.tree.preview(root, mounted)
    calls = (
        []
        if blocked
        else [native.call("MCore", spec.arguments(state.path), spec.devices)]
    )
    volume = math.prod(species.grid.shape_xyz) * 4
    images = math.ceil(
        math.prod(warp.acquisition.grid_xy)
        * len(warp.order)
        * 4
        * (warp.acquisition.calibration.pitch_A / species.grid.angpix) ** 2
    )
    slices = len(selected.rows) * len(warp.order) * species.grid.shape_xyz[0] ** 2 * 4
    scratch = sum(
        state.tree.need(n).size
        for n in mounted
        if state.tree.need(n).kind not in ("view", "gain")
    )
    counts = sta_average.halves(selected)

    def run(work: sta_files.Work) -> model.State:
        stage(work, state, mounted, warp)
        times = (
            sta_m_optics.dose_fractions(work.path / warp.xml, len(warp.order))
            if species.samples > 1
            else ()
        )
        calls[0].run(work)
        effective = native.receipt(work, species.name, warp.series, spec)
        folder = work.path / "m/refinement_temp/staging" / species.guid[:8]
        for basename in ("half1.mrc", "half2.mrc", "mask.mrc"):
            verify_volume(folder / basename, side, side)
        effective.update(working_box=side, working_resolution_A=working_A)
        require(
            effective["source_guid"] == source.guid
            and effective["source_version"] == source.version,
            "MCore refined a different source revision",
        )
        model.population(work.path, state, source.name, species.name)
        version = model.source_info(
            work.path, warp, source.name, source.guid, source.key
        )
        changes, optics = sta_m_optics.inspect(work.path / warp.xml, warp)
        data = source.model_copy(
            update=dict(version=version, revision=work.revision, corrections=changes)
        )
        info = model.species_info(work.path, species)
        current = species.model_copy(
            update=dict(
                version=info["Version"],
                revision=work.revision,
                resolution_A=float(info["GlobalResolution"]),
                refinements=species.refinements + 1,
            )
        )
        record, static, tracks = members(
            work,
            state.model_copy(update={"source": data}),
            c.pins["population"],
            selected,
            warp,
            current,
            not spec.particles,
        )
        maps = sta_m_species.collect(work, current, "MCore", state.maps)
        fsc_name = current.prefix + "_fsc.star"
        fsc = work.files[fsc_name]
        fsc_path = (
            work.output[fsc.role]
            if fsc.revision == work.revision
            else work.path / fsc_name
        )
        curves = tables.curves(fsc_path, maps, current.resolution_A)
        sta_m_species.preserve(work, state.path, "metadata")
        sta_m_species.preserve(work, source.path, "metadata")
        sta_m_species.preserve(work, warp.xml, "ctf")
        following = ["m-refine"]
        if spec.iterations:
            corr = f"m/refinement_temp/{source.name}/{warp.series}"
            for suffix in (
                "_fsc.mrc",
                "_fscparticles.mrc",
                "_fscparticles.star",
                "_phaseresiduals.mrc",
            ):
                name = corr + suffix
                if suffix.endswith(".star"):
                    require(
                        len(tables.table(work.path / name)) == len(selected.rows),
                        "incomplete per-particle M correlations",
                    )
                elif suffix == "_fsc.mrc":
                    verify_volume(work.path / name, 3 * len(warp.order))
                elif suffix == "_phaseresiduals.mrc":
                    verify_volume(work.path / name, 2)
                work.collect(name, "diagnostic")
            following.append("m-weights")
        if not tracks:
            following.append("m-trajectories")
            if set(changes) <= {"defocus"}:
                following.append("m-warp-source")
                if (
                    not changes
                    and not spec.particles
                    and all(row.image for row in selected.rows.values())
                ):
                    following.append("m-to-relion")
        return state.advance(
            work,
            req.operation,
            tuple(following),
            source=data,
            species=current,
            particles=record,
            static_parent=static,
            trajectories=tracks,
            dose_fraction_by_tilt=times,
            maps=maps,
            curves=curves,
            provenance=dict(
                pins=c.pins,
                half_counts=counts,
                settings=req.settings,
                effective=effective,
                input_resolution_A=species.resolution_A,
                native=info,
                source_model=optics,
                input_species_revision=species.revision,
                input_source_revision=source.revision,
            ),
        )

    return sta_native.step(
        dict(
            blocked=blocked,
            pins=c.pins,
            settings=req.settings,
            source=source.model_dump(mode="json"),
            species=species.model_dump(mode="json"),
            half_counts=counts,
            tilts=len(warp.order),
            samples=species.samples,
            scaled_images_bytes=images,
            working_box=side,
            working_resolution_A=working_A,
            particle_slices_bytes=slices,
        ),
        calls,
        run,
        retained=volume * 16 + 128 * MIB,
        scratch=scratch + volume * 20 + 512 * MIB,
        memory=1024 * MIB + images * 3 + slices * 2 + volume * 48,
    )


def prepare(
    root: Path, c: Recipe, req: AnalysisRequest, state: model.State
) -> sta_jobs.Step:
    source, species = state.source, state.species
    assert source and species
    warp = sta_warp.open_series(root, source.warp)
    selected = sta_particles.load(root, state.static_parent or c.pins["population"])
    require(c.pins.keys() == {"population"}, "pin one M population to resume")
    if req.operation == "m-refine":
        return refine(root, c, req, state, warp, selected)
    if req.operation in ("m-weights", "m-trajectories"):
        from . import sta_m_adjust

        plan = (
            sta_m_adjust.estimate
            if req.operation == "m-weights"
            else sta_m_adjust.resample
        )
        return plan(root, c, req, state, warp, selected)
    raise ValueError(f"unrecognised M operation {req.operation}")
