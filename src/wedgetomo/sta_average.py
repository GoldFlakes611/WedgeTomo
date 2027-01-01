"""Particle reconstruction from calibrated tilt images and selected physical poses."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Self

from pydantic import JsonValue, model_validator

from . import (
    maps,
    selections,
    sta_assets,
    sta_devices,
    sta_extraction,
    sta_files,
    sta_jobs,
    sta_native,
    sta_particles,
    sta_pixels,
    storage,
)
from . import particles as p
from . import sta_relion as r
from .capacity import MIB
from .geometry import require
from .measured import Name, Positive, Record, Size
from .recipes import AnalysisRequest, Recipe


def halves(population: selections.Resolved) -> dict[str, int]:
    """Check source identity and independently labelled copies of a physical pick."""
    assigned = p.halves(population.rows.values(), required=True)
    seen: dict[tuple[object, ...], int] = {}
    for uid, row in population.rows.items():
        for coordinate in (row.xyz_A, row.position()):
            key = (row.specimen, row.series, *(round(x, 6) for x in coordinate))
            require(
                seen.setdefault(key, assigned[uid]) == assigned[uid],
                f"{uid}: duplicate particle across independent halves",
            )
        if row.image:
            physical = (row.image.identity, row.image.index)
            require(
                seen.setdefault(physical, assigned[uid]) == assigned[uid],
                f"{uid}: duplicate observation across independent halves",
            )
    counts = {str(k): list(assigned.values()).count(k) for k in (1, 2)}
    require(min(counts.values()) > 0, "select particles from both independent halves")
    return counts


def member(
    work: sta_files.Work,
    parent: str,
    selected: selections.Resolved,
    reason: str,
    changes: dict[str, p.Delta] | None = None,
) -> selections.Population:
    data = selections.Population(
        selection=p.Selection(
            population=selected.population,
            parents=(parent,),
            ids=tuple(selected.rows),
            inherited=dict.fromkeys(selected.rows, parent),
            changes=changes or {},
            reason=reason,
        )
    )
    selections.resolve(work.revision, data, {parent: selected})
    return data


def density(
    work: sta_files.Work,
    name: str,
    grid: maps.Grid,
    frame: str,
    sym: str | None,
    producer: str,
    *,
    half: p.Half | None = None,
    group: str | None = None,
    role: sta_assets.Role = "reference",
    declared: str | None = None,
) -> sta_assets.Asset:
    """A native density in the RELION reference basis. Specimen hand stays separate."""
    reg = sta_assets.Registration(
        role="half" if half else role,
        source=producer,
        frame=frame,
        hand="positive",
        origin="centered",
        sampling_A=(grid.angpix,) * 3,
        applied_symmetry=sym,
        declared_symmetry=declared,
        half_group=group,
        half=half,
        evidence="Native XYZ particle reference axes, origin at N/2. No absolute specimen hand inferred.",
    )
    header = sta_assets.inspect(work.path / name, reg)
    require(header.sampling_A, f"{name}: native map is missing sampling")
    ref = work.collect(name, reg.role)
    asset = sta_assets.describe(
        work.revision, name, sta_files.Tree(files={name: ref}), reg, header, producer
    )
    maps.compatible(asset.grid(), grid)
    return asset


def pair(
    assets: dict[str, sta_assets.Asset],
) -> tuple[sta_assets.Asset, sta_assets.Asset]:
    by_half = [a for a in assets.values() if a.registration.half]
    require(len(by_half) == 2, "select exactly one registered half-map pair")
    a, b = sorted(by_half, key=lambda x: x.registration.half or 0)
    sta_assets.compatible(a, b, halves=True)
    return a, b


def write_set(
    work: sta_files.Work,
    folder: str,
    rows: list[r.Row],
    optics: list[r.Row],
    general: r.Row,
    tomograms: str | None,
    motion: str | None,
    extra: r.Row | None = None,
) -> tuple[str, str]:
    particle_file, opt = folder + "/particles.star", folder + "/optimisation_set.star"
    fields = {r.PARTICLES: particle_file}
    if tomograms:
        fields[r.TOMOGRAMS] = tomograms
    if motion:
        fields[r.MOTION] = motion
    if extra:
        fields.update(extra)
    r.write(work.path / particle_file, r.particle_table(rows, optics, general))
    r.write(work.path / opt, r.fields("", fields))
    return particle_file, opt


def bind_detector(
    root: Path, source: r.Source, selected: selections.Resolved, series: str
) -> tuple[list[str], list[r.Row], dict[str, r.Row]]:
    names = {row.series for row in selected.rows.values()}
    require(
        series in names and names <= source.geometry.keys(),
        "select particles registered to the input tomogram set",
    )
    issue = r.detector_issue(source.detector)
    if issue:
        raise ValueError(f"RELION detector input: {issue}")
    necessary = source.required(names)
    optics, groups = sta_extraction._optics(source, names)
    native = sta_extraction._native(selected, groups)
    tracks = None
    if source.motion:
        tracks = sta_pixels.tracks(
            source.tree.need(source.motion, "trajectory").locate(
                root, source.motion, verify=True
            )
        )
    for name in names:
        g = source.geometry[name]
        sta_pixels.detector_shapes(g, source.tree.inputs(root, g.images()))
        require(
            all(
                all(
                    k in v
                    for k in (
                        "MicrographPreExposure",
                        "DefocusU",
                        "DefocusV",
                        "DefocusAngle",
                    )
                )
                for v in g.views
            ),
            f"{name}: supply a dose and CTF for every tilt",
        )
    for uid, row in selected.rows.items():
        geo = source.geometry[row.series]
        frame = selected.sources[row.centre_from].frame
        require(
            frame.specimen == geo.frame.specimen
            and (
                frame.specimen_hand == geo.frame.specimen_hand
                or "unknown" in (frame.specimen_hand, geo.frame.specimen_hand)
            ),
            f"{uid}: incompatible specimen coordinate frame",
        )
        require(
            row.pose and (row.pose.angles_deg or row.pose.subtomogram_deg),
            f"{uid}: supply a pose before reconstruction",
        )
        if tracks is not None:
            key = native[uid]["TomoParticleName"]
            require(
                key in tracks and len(tracks[key]) == len(geo.views),
                f"relink trajectories for {key}",
            )
    return necessary, optics, native


class Average(Record):
    box: Size
    crop: Size
    binning: Positive = 1.0
    symmetry: Name
    ranks: Size = 1
    threads: Size = 1
    inner: Size = 1
    outer: Size = 1
    accumulation_gib: Size = 1
    options: dict[Name, JsonValue] = {}

    @model_validator(mode="after")
    def supported(self) -> Self:
        require(
            self.box >= self.crop >= 4
            and not self.box % 2
            and not self.crop % 2
            and self.binning >= 1,
            "choose even box and crop sizes, with binning at least one",
        )
        require(
            math.isclose(
                self.box * self.binning / 2,
                round(self.box * self.binning / 2),
                abs_tol=1e-7,
            ),
            "choose an even unbinned extraction width",
        )
        require(
            self.options.keys()
            <= {
                "whiten",
                "no_ctf",
                "taper",
                "SNR",
                "nr_helical_asu",
                "helical_rise",
                "helical_twist",
                "no_backup",
                "no_circle_crop",
                "cutoff_fract",
                "theme",
            },
            "choose particle reconstruction options for a complete density",
        )
        require(
            self.threads >= self.inner * self.outer,
            "reserve threads for inner and outer reconstruction workers",
        )
        require(
            48 * (self.box // 2 + 1) * self.box**2 * self.outer
            <= self.accumulation_gib * 1024 * MIB,
            "insufficient accumulation memory for requested outer threads",
        )
        sta_assets.symmetry(None, None, self.symmetry)
        return self

    def arguments(self) -> dict[str, JsonValue]:
        return dict(
            b=self.box,
            crop=self.crop,
            bin=self.binning,
            sym=self.symmetry.upper(),
            j=self.threads,
            j_in=self.inner,
            j_out=self.outer,
            mem=self.accumulation_gib,
            **self.options,
        )


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    require(
        c.pins.keys() in ({"series"}, {"series", "particles"}),
        "pin the detector series and a posed selection",
    )
    spec = Average.model_validate_json(storage.encode(req.settings))
    source = r.series_source(root, c.pins["series"])
    parent = c.pins.get("particles", c.pins["series"])
    selected = sta_particles.load(root, parent)
    counts = halves(selected)
    names, groups, native = bind_detector(root, source, selected, req.series)
    series = {v.series for v in selected.rows.values()}
    pitches = {source.geometry[t].frame.pitch_crs_A[0] for t in series}
    require(
        len(pitches) == 1, "resample to a common detector pitch before reconstruction"
    )
    pitch = next(iter(pitches)) * spec.binning
    grid = maps.Grid(shape_xyz=(spec.crop,) * 3, angpix=pitch)
    folder = "Average/" + r.key([c.pins, req.settings])[:20]
    prepared = folder + "/Input"
    prefix = folder + "/Native/"
    arguments = spec.arguments()
    call = sta_devices.launcher(
        sta_native.command(
            "tomo_reconstruct_particle",
            mpi=spec.ranks > 1,
            i=prepared + "/optimisation_set.star",
            o=prefix,
            **arguments,
        ),
        spec.ranks,
        spec.threads,
    )

    def run(work: sta_files.Work) -> r.Dataset:
        work.bind(source.tree, names)
        particle_file, opt = write_set(
            work,
            prepared,
            list(native.values()),
            groups,
            {"TomoSubTomosAre2DStacks": "0"},
            source.tomograms,
            source.motion,
        )
        call.run(work)
        for path in (particle_file, opt):
            work.collect(path, "table")
        assets = {}
        producer = call.command.program
        for tag, half in [("merged", None), ("half1", 1), ("half2", 2)]:
            path = prefix + tag + ".mrc"
            assets[path] = density(
                work,
                path,
                grid,
                selected.population,
                spec.symmetry,
                producer,
                half=1 if half == 1 else 2 if half == 2 else None,
                group=work.revision if half else None,
            )
            for product in ("data_", "weight_"):
                work.collect(prefix + product + tag + ".mrc", "diagnostic")
            if spec.crop < spec.box:
                work.collect(prefix + tag + "_full.mrc", "volume")
        pair(assets)
        return r.Dataset(
            tree=work.tree,
            origin=producer,
            tomograms=source.tomograms,
            motion=source.motion,
            history=source.history,
            detector=source.detector,
            frames={k: g.frame for k, g in source.geometry.items()},
            particle_file=particle_file,
            optimisation_set=opt,
            particles=member(
                work,
                parent,
                selected,
                "Backproject the selected observations at their physical poses",
            ),
            optics=tuple(groups),
            native_ids={k: row["TomoParticleName"] for k, row in native.items()},
            maps=assets,
            provenance=dict(
                settings=arguments,
                source=c.pins["series"],
                particles=parent,
                half_counts=dict(counts),
                reference=prefix + "merged.mrc",
                diagnostic_weights="Native weight_merged uses half 1. The merged density uses both halves.",
            ),
            next_operations=("map-prepare", "relion-refine", "relion-postprocess"),
        )

    peak = max(
        sum(source.tree.need(n).size for n in set(source.geometry[t].images()))
        for t in series
    )
    volume = spec.box**3 * 4
    return sta_native.step(
        dict(
            series=sorted(series),
            pins=c.pins,
            settings=arguments,
            counts=counts,
            pitch_A=pitch,
            frame=selected.population,
            reference=prefix + "merged.mrc",
            blocked=source.tree.preview(root, names),
            new_observation_bytes=0,
        ),
        [call],
        run,
        retained=12 * volume + 8 * MIB,
        scratch=6 * volume + 128 * MIB,
        memory=spec.ranks
        * (
            256 * MIB
            + max(3 * peak + spec.outer * 10 * volume, (28 + spec.outer * 6) * volume)
        ),
        threads=spec.ranks * spec.threads,
    )
