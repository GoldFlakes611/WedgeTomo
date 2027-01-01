"""Bind an explicit returned RELION fit to its original exported observations."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from . import (
    relion_movie,
    sta_average,
    sta_files,
    sta_import,
    sta_jobs,
    sta_native,
    sta_observations,
    storage,
)
from . import sta_relion as r
from .capacity import MIB
from .geometry import require
from .recipes import AnalysisRequest, Recipe


def prepare(
    root: Path,
    c: Recipe,
    req: AnalysisRequest,
    selected: sta_import.Selected,
    particles: str | None,
    table: str,
    motion: str | None,
    settings: storage.Record,
) -> sta_jobs.Step:
    spec = selected.spec
    if not (
        particles
        and spec.kind in {"classification", "refinement"}
        and c.pins.keys() == {"data"}
    ):
        raise ValueError(
            "only a returned classification or refinement uses the exported data pin"
        )
    batch = sta_observations.select(root, c.pins)
    data = batch.data
    require(
        spec.native_key == "TomoParticleName"
        and spec.population == batch.selected.population
        and req.series in {row.series for row in batch.selected.rows.values()}
        and data.representation in ("relion-stack2d", "relion-pseudo3d")
        and spec.representation in (None, data.representation)
        and table == data.tomograms
        and motion == data.motion,
        "returned data do not match the selected RELION export",
    )
    require(
        not spec.extraction
        and not spec.unbinned_voxels
        and (not spec.history or spec.history == data.history)
        and (not spec.detector or spec.detector == data.detector),
        "a returned fit inherits detector, pixel and extraction history from its export",
    )
    for name in batch.names:
        original = data.tree.need(name)
        selected.add(name, original.kind, required=True)
    require(
        selected.used == spec.relink.keys(), "unused relink, check the selected branch"
    )
    native = selected.tables[particles]
    general = native.get("general", [{}])[0]
    require(
        general.get("TomoSubTomosAre2DStacks", "0")
        == data.general.get("TomoSubTomosAre2DStacks", "0"),
        "changed extraction representation on return",
    )
    optics = r.optics_by_number(native["optics"])
    known = r.optics_by_number(data.optics)
    for n in {row.get("OpticsGroup", "1") for row in batch.rows.values()}:
        require(n in optics, "missing original optics group")
        for label in (
            "ImagePixelSize",
            "ImageSize",
            "ImageDimensionality",
            "TomoSubtomogramBinning",
            "TomoTiltSeriesPixelSize",
            "CtfDataAreCtfPremultiplied",
            "Voltage",
            "AmplitudeContrast",
            "SphericalAberration",
        ):
            if label in known[n]:
                relion_movie.check(optics[n], **{label: float(known[n][label])})
    classes = max(int(v["ClassNumber"]) for v in native["particles"])
    rows, changes = sta_observations.result_rows(batch, native["particles"], classes)
    size = sum(
        path.stat().st_size
        for name, path in selected.paths.items()
        if name not in batch.names
    )

    def run(work: sta_files.Work) -> r.Dataset:
        work.bind(data.tree, batch.names)
        batch.carry(work)
        selected.record(work)
        population = sta_average.member(
            work,
            batch.parent,
            batch.selected,
            f"Return selected {spec.kind} from {spec.source}",
            changes,
        )
        return r.Dataset(
            origin=spec.source,
            tree=work.tree,
            tomograms=table,
            motion=motion,
            frames=data.frames,
            history=data.history,
            detector=data.detector,
            optimisation_set=spec.entry if spec.entry != particles else None,
            particle_file=particles,
            particles=population,
            optics=tuple(native["optics"]),
            general=general,
            native_ids={k: v["TomoParticleName"] for k, v in rows.items()},
            entries=batch.entries(rows),
            representation=data.representation,
            provenance=dict(
                entry=spec.entry,
                kind=spec.kind,
                source=batch.revision,
                half_counts=dict(batch.halves),
                class_counts=dict(Counter(row["ClassNumber"] for row in rows.values())),
                settings=list(spec.settings),
                producer_sha256=spec.producer_sha256,
                effective=settings,
                restartable=False,
            ),
            missing=selected.missing,
            reuse=batch.reuse,
            next_operations=("select", "relion-refine", "relion-average"),
        )

    return sta_native.step(
        dict(
            entry=spec.entry,
            count=len(rows),
            halves=batch.halves,
            settings=settings,
            optional=selected.missing,
            reuse=batch.reuse,
        ),
        [],
        run,
        retained=size + 8 * MIB + len(rows) * 4096,
        memory=384 * MIB + len(rows) * 24576,
    )
