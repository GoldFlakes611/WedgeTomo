"""Construct M species from a particular RELION fit, mask and Warp source."""

from __future__ import annotations

import math
from pathlib import Path

from . import particles as p
from . import (
    relion_star,
    selections,
    sta_assets,
    sta_average,
    sta_files,
    sta_jobs,
    sta_native,
    sta_particles,
    sta_warp,
    storage,
)
from . import sta_m_native as native
from . import sta_m_state as model
from . import sta_m_tables as tables
from . import sta_relion as r
from . import warp_native as xml
from .capacity import MIB
from .geometry import require
from .recipes import AnalysisRequest, Recipe


def references(
    revision: str, fit: r.Dataset, mask: sta_assets.Asset, symmetry: str
) -> tuple[sta_assets.Asset, sta_assets.Asset]:
    a, b = sta_average.pair(fit.maps)
    require(
        fit.provenance.get("half_maps") == "unfiltered"
        and a.registration.half_group == revision
        and a.revision == b.revision == revision
        and a.name.endswith("_half1_class001_unfil.mrc")
        and b.name.endswith("_half2_class001_unfil.mrc"),
        "select the labelled unfiltered halves of a single RELION refinement",
    )
    require(
        fit.provenance.get("pose_symmetry") == symmetry
        and a.registration.applied_symmetry
        == b.registration.applied_symmetry
        == symmetry,
        "M symmetry must match the reference and particle refinement",
    )
    require(
        mask.registration.role == "mask"
        and mask.header.values == "binary"
        and any(
            t.parent == revision and t.source_sha256 == asset.file.sha256
            for t in mask.transforms
            for asset in fit.maps.values()
            if asset.registration.role == "reference"
        ),
        "supply the binary mask prepared from the same combined map revision",
    )
    sta_assets.compatible(a, mask)
    for asset in (a, b, mask):
        grid = asset.grid(symmetry)
        require(
            asset.header.sampling_A
            and len(set(grid.shape_xyz)) == 1
            and grid.shape_xyz[0] % 2 == 0,
            "M needs registered even cubic maps with native sampling",
        )
    return a, b


def check_fit(
    fit: r.Dataset,
    warp: sta_warp.State,
    source: model.Source,
    data: selections.Resolved,
) -> list[str]:
    require(
        warp.frame
        and fit.frames == {warp.series: warp.frame}
        and source.warp == fit.provenance.get("series")
        and not source.corrections
        and fit.representation == "warp-stack2d"
        and fit.provenance.get("warp_registration"),
        "link the original Warp processing history of this RELION fit, exported observations alone cannot supply M",
    )
    require(
        not fit.motion
        and fit.particle_file
        and fit.optimisation_set
        and fit.tomograms
        and len(fit.optics) == 1,
        "M needs the RELION particle, optics, tomogram and optimisation records without an unrepresented motion model",
    )
    assert fit.particle_file and fit.tomograms and fit.optimisation_set
    cal = warp.acquisition.calibration
    optics = fit.optics[0]
    xml.expect(
        optics,
        Voltage=cal.voltage_kV,
        SphericalAberration=cal.spherical_aberration_mm,
        AmplitudeContrast=cal.amplitude_contrast,
        CtfDataAreCtfPremultiplied=1,
        ImageDimensionality=2,
    )
    # The pinned M code reopens the entire tilt series. It scales disabled
    # views by 0.0001 and has no RELION per-particle missing-image vector.
    complete = (True,) * len(warp.order)
    require(
        complete and warp.enabled == complete,
        "M cannot preserve excluded source tilts, choose a fully enabled series",
    )
    for uid, row in data.rows.items():
        entry = fit.entries.get(uid)
        require(
            entry
            and entry.visible == complete
            and r.visibility(entry.row.get("TomoVisibleFrames", "")) == complete,
            f"{uid}: M requires all source tilts in native order, use a full-dose export and fully visible particles",
        )
        require(
            entry
            and entry.particle == uid
            and entry.row["TomoName"] == warp.series + ".tomostar"
            and entry.row["ParticleName"] == uid
            and entry.row["OpticsGroup"] == optics["OpticsGroup"]
            and row.image == entry.record(fit.tree, "warp-stack2d")
            and row.half == int(entry.row["RandomSubset"])
            and row.pose == r.pose(entry.row)
            and all(
                abs(x - y) <= 0.002
                for x, y in zip(row.xyz_A, r.coordinates(entry.row)[0], strict=True)
            ),
            f"{uid}: mismatched RELION observation, source, optics, half or pose",
        )
    return [fit.particle_file, fit.optimisation_set, fit.tomograms]


def preserve(work: sta_files.Work, name: str, kind: sta_files.Kind) -> None:
    """Retain the parent binding when a native rewrite was byte-identical."""
    old = work.files.get(name)
    if old and old.kind == kind and storage.digest(work.path / name) == old.sha256:
        return
    work.collect(name, kind)


def collect(
    work: sta_files.Work,
    species: model.Species,
    producer: str,
    previous: dict[str, sta_assets.Asset],
) -> dict[str, sta_assets.Asset]:
    assets = {}
    outputs: dict[str, sta_assets.Role] = {
        "half1": "half",
        "half2": "half",
        "mask": "mask",
        "filt": "reference",
        "filtsharp": "volume",
        "filtlocal": "volume",
        "filtanisotropic": "volume",
        "denoised": "volume",
    }
    for key, role in outputs.items():
        name = species.prefix + "_" + key + ".mrc"
        old = previous.get(name)
        if (
            role == "mask"
            and old
            and storage.digest(work.path / name) == old.file.sha256
        ):
            assets[name] = sta_assets.describe(
                work.revision,
                name,
                old.tree,
                old.registration,
                old.header,
                old.producer,
            )
            continue
        half: p.Half | None = 1 if key == "half1" else 2 if key == "half2" else None
        assets[name] = sta_average.density(
            work,
            name,
            species.grid,
            species.frame,
            species.symmetry,
            producer,
            half=half,
            group=work.revision if half else None,
            role=role,
        )
    sta_average.pair(assets)
    preserve(work, species.path, "metadata")
    preserve(work, species.prefix + "_particles.star", "table")
    preserve(work, species.prefix + "_fsc.star", "fsc")
    for key in ["angdist", "anisores", "localbfac", "localres"]:
        preserve(work, species.prefix + "_" + key + ".mrc", "diagnostic")
    if producer == "MCore":
        preserve(work, species.prefix + "_localres.star", "diagnostic")
    return assets


def prepare(
    root: Path, c: Recipe, req: AnalysisRequest, state: model.State
) -> sta_jobs.Step:
    require(
        c.pins.keys()
        in (
            {"population", "refinement", "mask"},
            {"population", "refinement", "mask", "selection"},
        ),
        "pin the M population, RELION refinement, its binary mask and optionally a selected subset",
    )
    spec = native.Species.model_validate_json(storage.encode(req.settings))
    source = state.source
    assert source
    warp = sta_warp.open_series(root, source.warp)
    frame = warp.frame
    assert frame
    fit_id = c.pins["refinement"]
    fit = r.load(root, fit_id)
    parent = c.pins.get("selection", fit_id)
    selected = sta_particles.load(root, parent)
    require(
        fit_id in selected.revisions, "M selection must descend from the specified fit"
    )
    files = check_fit(fit, warp, source, selected)
    mask = sta_assets.load(root, c.pins["mask"], "mask")
    half1, half2 = references(fit_id, fit, mask, spec.symmetry)
    grid = spec.grid()
    require(
        spec.pitch_A >= warp.acquisition.calibration.pitch_A
        and spec.diameter_A < half1.grid().angpix * half1.grid().shape_xyz[0],
        "check the M pitch against detector sampling and molecule diameter against the reference field",
    )
    converted = tables.bridge(frame, selected)
    assets = {"half1": half1, "half2": half2, "mask": mask}
    staged = [state.path, source.path, warp.tomostar, warp.xml, warp.order[0]]
    blocked = state.tree.preview(root, staged) + fit.tree.preview(root, files)
    for a in assets.values():
        blocked.extend(a.tree.preview(root, [a.name]))
    args = (
        "create_species",
        "--population",
        state.path,
        "--name",
        spec.name,
        "--sym",
        spec.symmetry,
        "--diameter",
        str(spec.diameter_A),
        "--temporal_samples",
        "1",
        "--half1",
        "bridge/half1.mrc",
        "--half2",
        "bridge/half2.mrc",
        "--mask",
        "bridge/mask.mrc",
        "--angpix_resample",
        str(spec.pitch_A),
        "--lowpass",
        str(spec.lowpass_A),
        "--particles_relion",
        "bridge/relion.star",
        "--angpix_coords",
        str(frame.pitch_crs_A[0]),
        "--angpix_shifts",
        "1",
        "--dont_use_denoiser",
        "--dont_version",
    )
    call = native.call("MTools", args, spec.devices)
    counts = sta_average.halves(selected)
    bindings = {
        key: dict(revision=a.revision, sha256=a.file.sha256, name=a.name)
        for key, a in assets.items()
    }

    def run(work: sta_files.Work) -> model.State:
        work.bind(state.tree, staged, copies=staged)
        work.files.update(state.tree.files)
        work.bind(fit.tree, files)
        assert fit.optimisation_set and fit.tomograms and warp.geometry
        link = r.single(relion_star.read(work.path / fit.optimisation_set))
        require(
            link.get(r.PARTICLES) == fit.particle_file
            and link.get(r.TOMOGRAMS) == fit.tomograms
            and not link.get(r.MOTION),
            "unresolved optimisation links or additional particle motion",
        )
        tables.check_tilts(
            work.path / fit.tomograms,
            warp.series,
            warp.geometry,
            float(fit.optics[0]["TomoTiltSeriesPixelSize"]),
        )
        for name in files:
            del work.files[name]
        for key, a in assets.items():
            work.bind(a.tree, [a.name], aliases={a.name: "bridge/" + key + ".mrc"})
        # MTools preserves the non-RELION identity column in its own table.
        # Keep this dialect separate from the strict RELION 5 writer.
        with (work.path / "bridge/relion.star").open("xb") as stream:
            stream.write(converted)
        call.run(work)
        _, guid = model.population(work.path, state, source.name, spec.name)
        model.source_info(work.path, warp, source.name, source.guid, source.key)
        species = model.Species(
            name=spec.name,
            guid=guid,
            version="initial",
            revision=work.revision,
            fit=fit_id,
            mask=mask.revision,
            selection=parent,
            symmetry=spec.symmetry,
            diameter_A=spec.diameter_A,
            grid=grid,
            frame=str(half1.registration.frame),
            samples=1,
            resolution_A=spec.lowpass_A,
        )
        info = model.species_info(work.path, species)
        require(
            math.isclose(float(info["GlobalResolution"]), spec.lowpass_A, rel_tol=1e-6),
            "unexpected M starting resolution",
        )
        species = species.model_copy(update={"version": info["Version"]})
        tables.read_particles(
            work.path / (species.prefix + "_particles.star"),
            source.key,
            frame,
            selected,
            1,
            stationary=True,
        )
        maps = collect(work, species, "MTools", {})
        work.collect(state.path, "metadata")
        work.collect("bridge/relion.star", "table")
        return state.advance(
            work,
            req.operation,
            ("m-refine", "m-to-relion", "m-warp-source"),
            species=species,
            maps=maps,
            particles=sta_average.member(
                work,
                parent,
                selected,
                "MTools import verified against physical centres, rotations and source key",
            ),
            provenance=dict(
                pins=c.pins,
                assets=bindings,
                half_counts=counts,
                settings=req.settings,
                native=info,
                initial_fsc="MTools placeholder, reconstruct with MCore before interpretation",
                registration="Local axes and origin folded into legacy XYZ at original source pitch. No image corrections copied.",
            ),
        )

    volume = math.prod(grid.shape_xyz) * 4
    return sta_native.step(
        dict(
            blocked=blocked,
            pins=c.pins,
            half_counts=counts,
            assets=bindings,
            box_xyz=list(grid.shape_xyz),
            pitch_A=grid.angpix,
            initial_resolution_A=spec.lowpass_A,
            source_key=source.key,
            enabled=list(warp.enabled),
            settings=req.settings,
        ),
        [call],
        run,
        retained=14 * volume + 32 * MIB,
        scratch=volume * 20 + state.tree.need(warp.order[0]).size + 256 * MIB,
        memory=1536 * MIB + volume * 40,
    )
