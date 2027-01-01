"""Read a terminal RELION iteration and distinguish usable maps from restarts."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import JsonValue

from . import (
    benchmark,
    relion_movie,
    relion_star,
    sta_assets,
    sta_average,
    sta_files,
    sta_observations,
    storage,
)
from . import particles as p
from . import sta_relion as r
from .geometry import require
from .measured import Name, Positive, Record, Size


class Settings(Record):
    mode: Literal["auto", "initial", "classification"]
    symmetry: Name
    diameter_A: Positive
    classes: Size
    skip_align: bool
    skip_rotate: bool
    spa: bool
    masks: dict[Name, Name] = {}


class Checkpoint(Record):
    path: Name
    iteration: int
    settings: Settings
    dependencies: tuple[Name, ...]
    assets: dict[Name, JsonValue]

    def validate_source(
        self,
        root: Path,
        data: r.Dataset,
        requested: str | None,
        *,
        manual_sampling: bool,
    ) -> None:
        require(
            self.iteration > 0,
            "joined optimiser is final, start a new job from the particles and maps",
        )
        require(
            not requested or requested == self.path,
            "mismatched checkpoint, use the optimiser from the pinned revision",
        )
        links = data.tree.inputs(root, self.dependencies)
        row = r.single(relion_star.read(links[self.path]))
        require(
            row["ExperimentalDataStarFile"] == data.particle_file
            and int(row["CurrentIteration"]) == self.iteration
            and (row.get(r.TOMOGRAMS) or None) == data.tomograms
            and (row.get(r.MOTION) or None) == data.motion,
            "mismatched checkpoint data, iteration or tomography links",
        )
        if manual_sampling:
            # readContinue() changes the sampling grid only for a manual
            # search. Other modes can accept the flags but retain the grid.
            require(
                not self.settings.skip_align
                and row["DoAutoRefine"] == "0"
                and row["DoAutoSampling"] == "0",
                "manual sampling changes require a checkpoint with manual alignment",
            )


def restart(
    root: Path, revision: str, requested: str | None, *, manual_sampling: bool = False
) -> Checkpoint:
    data = r.load(root, revision)
    raw = data.provenance.get("checkpoint")
    if not raw:
        raise ValueError(
            "no complete refinement checkpoint, start a new job from the chosen data"
        )
    item = Checkpoint.model_validate_json(storage.encode(raw))
    item.validate_source(root, data, requested, manual_sampling=manual_sampling)
    return item


@dataclass(frozen=True)
class Iteration:
    prefix: str
    optimiser: r.Row
    sampling: r.Row
    models: list[relion_star.Tables]
    particles: relion_star.Tables
    opt: str | None
    joined: bool

    def summaries(self) -> storage.Record:
        return dict(
            optimiser=self.optimiser,
            sampling=self.sampling,
            models=[
                dict(general=m["model_general"][0], classes=m["model_classes"])
                for m in self.models
            ],
        )


def read(
    path: Path,
    base: str,
    last: int,
    batch: sta_observations.Batch,
    settings: Settings,
    table: str | None,
) -> Iteration:
    auto = settings.mode == "auto"
    joined = auto and (path / (base + "_optimiser.star")).is_file()
    stem = base if joined else f"{base}_it{last:03}"
    opt = r.single(relion_star.read(path / (stem + "_optimiser.star")))
    split = auto and not joined
    relion_movie.check(
        opt,
        OutputRootName=base,
        ExperimentalDataStarFile=stem + "_data.star",
        OrientSamplingStarFile=stem + "_sampling.star",
        CurrentIteration=-1 if joined else last,
        DoGradientRefine=int(settings.mode == "initial"),
        DoSplitRandomHalves=int(split),
        DoAutoRefine=int(auto),
        DoCorrectCtf=1,
        DoSkipAlign=int(settings.skip_align),
        DoSkipRotate=int(settings.skip_rotate),
        ParticleDiameter=settings.diameter_A,
        SolventMaskName=settings.masks.get("mask", "None"),
        SolventMask2Name=settings.masks.get("mask2", "None"),
    )
    sampling = relion_star.read(path / opt["OrientSamplingStarFile"])[
        "sampling_general"
    ][0]
    require(
        sampling["SymmetryGroup"].upper() == settings.symmetry.upper(),
        "native symmetry differs from the requested point group",
    )
    models = []
    for i in range(1, 3 if split else 2):
        name = opt["ModelStarFile" if i == 1 else "ModelStarFile2"]
        expected = stem + (f"_half{i}" if split else "") + "_model.star"
        require(name == expected, "mismatched model file or half")
        model = relion_star.read(path / name)
        relion_movie.check(
            model["model_general"][0],
            PixelSize=batch.grid.angpix,
            ReferenceDimensionality=3,
            OriginalImageSize=batch.grid.shape_xyz[0],
            NrClasses=settings.classes,
        )
        require(
            len(model["model_classes"]) == settings.classes, "incomplete class results"
        )
        models.append(model)
    particles = relion_star.read(path / opt["ExperimentalDataStarFile"])
    file = None
    if not batch.spa:
        file = stem + "_optimisation_set.star"
        links = r.single(relion_star.read(path / file))
        require(
            links[r.PARTICLES] == opt["ExperimentalDataStarFile"]
            and links[r.TOMOGRAMS] == opt[r.TOMOGRAMS] == table
            and (links.get(r.MOTION) or None)
            == (opt.get(r.MOTION) or None)
            == batch.data.motion,
            "inconsistent native optimisation set",
        )
    old = r.optics_by_number(batch.data.optics)
    for group, item in r.optics_by_number(particles["optics"]).items():
        for key in (
            "Voltage",
            "SphericalAberration",
            "AmplitudeContrast",
            "ImageSize",
            "ImageDimensionality",
            "ImagePixelSize",
            "TomoTiltSeriesPixelSize",
            "TomoSubtomogramBinning",
            "CtfDataAreCtfPremultiplied",
        ):
            if key in old[group]:
                relion_movie.check(item, **{key: float(old[group][key])})
    return Iteration(stem, opt, sampling, models, particles, file, joined)


def _curves(
    state: Iteration,
    maps: dict[str, sta_assets.Asset],
    mask: str | None,
) -> tuple[benchmark.HalfMaps, ...]:
    if len(state.models) == 1 and not state.joined:
        return ()
    a, b = sta_average.pair(maps)
    model = state.models[0]
    rows = model["model_class_1"]
    resolution = float(model["model_general"][0]["CurrentResolution"])
    return (
        benchmark.HalfMaps(
            group=a.registration.half_group or a.revision,
            half1=a.file.sha256,
            half2=b.file.sha256,
            frequency_per_A=tuple(float(row["Resolution"]) for row in rows),
            fsc=tuple(float(row["GoldStandardFsc"]) for row in rows),
            criterion="RELION optimiser GoldStandardFsc and model CurrentResolution. Not a postprocessing crossing.",
            resolution_A=resolution if resolution > 0 else None,
            mask=mask,
        ),
    )


def publish(
    work: sta_files.Work,
    batch: sta_observations.Batch,
    state: Iteration,
    settings: Settings,
    table: str | None,
    producer: str,
    bindings: dict[str, JsonValue],
    aligned: tuple[str, str] | None,
    continued: str | None,
) -> r.Dataset:
    """Keep the complete selected iteration. Original observations remain shared."""
    opt = state.optimiser
    path = state.prefix + "_optimiser.star"
    data = batch.data
    rows, changes = sta_observations.result_rows(
        batch,
        state.particles["particles"],
        settings.classes,
        gradient=settings.mode == "initial",
    )
    counts = Counter(int(row["ClassNumber"]) for row in rows.values())
    require(counts[0] < len(rows), "no particles assigned in the selected model")
    frame = batch.selected.population
    split = len(state.models) == 2
    assets: dict[str, sta_assets.Asset] = {}
    required = {
        path,
        opt["OrientSamplingStarFile"],
        opt["ExperimentalDataStarFile"],
        *settings.masks.values(),
    }
    for i, model in enumerate(state.models, 1):
        required.add(opt["ModelStarFile" if i == 1 else "ModelStarFile2"])
        half: p.Half | None = (1 if i == 1 else 2) if split else None
        for n, row in enumerate(model["model_classes"], 1):
            name = row["ReferenceImage"]
            prefix = state.prefix + (f"_half{i}" if split else "")
            require(
                name == f"{prefix}_class{n:03}.mrc", "mismatched class or half in model"
            )
            required.add(name)
            for k in ("GradMoment1", "GradMoment2"):
                if row.get(k):
                    required.add(row[k])
            if not counts[n] and float(row["ClassDistribution"]) == 0:
                # Native empty classes can have zero variance. Preserve them
                # for continuation, but never offer them as a reference.
                work.collect(name, "diagnostic")
                continue
            assets[name] = sta_average.density(
                work,
                name,
                batch.grid,
                frame,
                settings.symmetry,
                producer,
                half=half,
                group=work.revision if half else None,
            )
    if state.joined:
        for h in (1, 2):
            name = f"{state.prefix}_half{h}_class001_unfil.mrc"
            assets[name] = sta_average.density(
                work,
                name,
                batch.grid,
                frame,
                settings.symmetry,
                producer,
                half=1 if h == 1 else 2,
                group=work.revision,
            )
    if aligned:
        output, sym = aligned
        assets[output] = sta_average.density(
            work, output, batch.grid, frame, sym, "relion_align_symmetry"
        )
    mask = settings.masks.get("mask")
    curves = _curves(
        state,
        assets,
        work.files[mask].sha256
        if mask and opt["DoSolventFscCorrection"] == "1"
        else None,
    )
    if state.opt:
        work.collect(state.opt, "table")
    # Native gradient files can have an additional first moment unlisted
    # in the STAR. Keep all of them for the next optimiser.
    for file in sorted(
        (work.path / state.prefix).parent.glob(Path(state.prefix).name + "_*")
    ):
        key = file.relative_to(work.path).as_posix()
        suffix = key.removeprefix(state.prefix)
        if suffix.startswith("_it") or not file.is_file():
            continue
        if "moment" in suffix:
            required.add(key)
        kind: sta_files.Kind = "diagnostic"
        if key == path:
            kind = "checkpoint"
        elif key == opt["ExperimentalDataStarFile"]:
            kind = "table"
        elif key in required:
            kind = "model"
        work.collect(key, kind)
    require(
        required <= work.files.keys(), "native refinement left an incomplete checkpoint"
    )
    checkpoint = Checkpoint(
        path=path,
        iteration=int(opt["CurrentIteration"]),
        settings=settings,
        dependencies=tuple(sorted(required)),
        assets=bindings,
    )
    provenance: storage.Record = dict(
        source=batch.revision,
        selection=batch.parent,
        half_counts=batch.halves,
        class_counts={str(k): counts[k] for k in range(1, settings.classes + 1)},
        unassigned=[k for k, row in rows.items() if row["ClassNumber"] == "0"],
        checkpoint=checkpoint.model_dump(mode="json"),
        continued=continued,
        restartable=not state.joined,
        half_maps="unfiltered"
        if state.joined
        else "iteration models"
        if split
        else "unsplit",
        effective=state.summaries(),
        aligned_initial=aligned[0] if aligned else None,
        pose_symmetry=settings.symmetry,
        assets=bindings,
    )
    provenance.update(batch.registration(table))
    next_ops = ["relion-spa-refine" if batch.spa else "relion-refine"]
    if not state.joined:
        next_ops.append("relion-continue")
    if state.joined:
        next_ops.append("relion-postprocess")
    return r.Dataset(
        tree=work.tree,
        origin=producer,
        tomograms=table,
        motion=data.motion,
        frames=data.frames,
        detector=data.detector,
        history=data.history,
        optimisation_set=state.opt,
        particle_file=opt["ExperimentalDataStarFile"],
        particles=sta_average.member(
            work,
            batch.parent,
            batch.selected,
            "Fit particle classes, orientations and residual translations",
            changes,
        ),
        optics=tuple(state.particles["optics"]),
        general=state.particles.get("general", [{}])[0],
        native_ids={k: v[batch.identifier] for k, v in rows.items()},
        entries=batch.entries(rows),
        maps=assets,
        curves=curves,
        representation=data.representation,
        provenance=provenance,
        reuse=batch.reuse,
        next_operations=tuple(next_ops),
    )
