"""Process and retain a specific pair of unfiltered half-maps and their native FSC."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Self

from pydantic import JsonValue, model_validator

from . import (
    benchmark,
    relion_movie,
    relion_star,
    sta_assets,
    sta_average,
    sta_files,
    sta_jobs,
    sta_native,
    sta_options,
    storage,
)
from . import sta_relion as r
from .capacity import MIB
from .geometry import require
from .measured import Name, Record, Sha
from .recipes import AnalysisRequest, Recipe

RAW = "FourierShellCorrelationUnmaskedMaps"
MASKED = "FourierShellCorrelationMaskedMaps"
RANDOM = "CorrectedFourierShellCorrelationPhaseRandomizedMaskedMaps"
FINAL = "FourierShellCorrelationCorrected"


class Transfer(Record):
    path: Name
    sha256: Sha


class Postprocess(Record):
    names: dict[Name, Name] = {}
    mtf: Transfer | None = None
    options: dict[Name, JsonValue] = {}

    @model_validator(mode="after")
    def supported(self) -> Self:
        opts = self.options
        require(
            opts.keys()
            <= {
                "adhoc_bfac",
                "auto_bfac",
                "autob_highres",
                "autob_lowres",
                "low_pass",
                "filter_edge_width",
                "interpolate",
                "force_mask",
                "random_seed",
                "randomize_at_A",
                "randomize_at_fsc",
                "skip_fsc_weighting",
                "ampl_corr",
                "half_maps",
                "molweight",
                "mtf_angpix",
                "verb",
            },
            "choose global post-processing options and supply any mask with its own revision",
        )
        require(
            not (opts.get("auto_bfac") and opts.get("adhoc_bfac")),
            "choose fitted or explicit B-factor",
        )
        require(
            ("mtf_angpix" in opts) == bool(self.mtf)
            and float(str(opts.get("mtf_angpix", 1))) > 0,
            "supply both detector MTF and its original pixel size",
        )
        require(
            not ("randomize_at_A" in opts and "randomize_at_fsc" in opts),
            "choose one phase randomisation threshold",
        )
        require(
            -1 < float(str(opts.get("randomize_at_fsc", 0.8))) < 1,
            "choose a phase randomisation threshold within (-1,1)",
        )
        return self


def inputs(
    root: Path, pins: dict[str, str], spec: Postprocess
) -> dict[str, sta_assets.Asset]:
    names = spec.names
    if "halves" in pins:
        require(pins.keys() <= {"halves", "mask"}, "choose a single pair revision")
        half_pair = pins["halves"]
        if not (names.keys() & {"half1", "half2"}):
            left, right = sta_average.pair(r.load(root, half_pair).maps)
            names = dict(names, half1=left.name, half2=right.name)
        pins = {key: value for key, value in pins.items() if key != "halves"}
        pins.update(half1=half_pair, half2=half_pair)
    require(
        pins.keys() in ({"half1", "half2"}, {"half1", "half2", "mask"})
        and names.keys() <= pins.keys(),
        "select two half-map revisions and an optional registered mask",
    )
    bound = {}
    for label, revision in sorted(pins.items()):
        asset = sta_assets.load(root, revision, name=names.get(label))
        reg = asset.registration
        if label == "mask":
            require(reg.role in ("mask", "soft-mask"), "select a registered mask")
        else:
            require(
                reg.role == "half" and label == f"half{reg.half}",
                "missing or swapped half-map",
            )
            require(
                not asset.producer.startswith("relion_refine")
                or asset.name.endswith("_unfil.mrc"),
                "finish the split refinement before post-processing its unfiltered halves",
            )
        asset.tree.inputs(root, [asset.name])
        bound[label] = asset
    a, b = bound["half1"], bound["half2"]
    sta_assets.compatible(a, b, halves=True)
    require(
        (a.registration.applied_symmetry or "").upper()
        == (b.registration.applied_symmetry or "").upper(),
        "half-maps have different applied symmetry",
    )
    require(
        [(step.tool, step.settings) for step in a.transforms]
        == [(step.tool, step.settings) for step in b.transforms],
        "the two half-maps have different processing histories",
    )
    if "mask" in bound:
        sta_assets.compatible(a, bound["mask"])
    else:
        require(
            not (
                {"randomize_at_A", "randomize_at_fsc", "force_mask"}
                & spec.options.keys()
            ),
            "select a mask for phase randomisation",
        )
    grid = a.grid()
    n = grid.shape_xyz[0]
    require(
        len(set(grid.shape_xyz)) == 1 and not n % 2,
        "choose an even cubic reference grid",
    )
    if "randomize_at_A" in spec.options:
        start = float(str(spec.options["randomize_at_A"]))
        require(
            2 * grid.angpix <= start <= n * grid.angpix,
            "choose a phase randomisation shell inside the sampled frequencies",
        )
    return bound


def report(
    table: relion_star.Tables,
    bound: dict[str, sta_assets.Asset],
    names: dict[str, str],
    base: str,
    options: dict[str, JsonValue],
) -> tuple[storage.Record, tuple[benchmark.HalfMaps, ...]]:
    a, b = bound["half1"], bound["half2"]
    grid = a.grid()
    nx = grid.shape_xyz[0]
    general = table["general"][0]
    relion_movie.check(
        general,
        UnfilteredMapHalf1=names["half1"],
        UnfilteredMapHalf2=names["half2"],
        PostprocessedMap=base + ".mrc",
    )
    mask = bound.get("mask")
    if mask:
        relion_movie.check(
            general, MaskName=names["mask"], PostprocessedMapMasked=base + "_masked.mrc"
        )
    if not options.get("auto_bfac"):
        relion_movie.check(
            general, BfactorUsedForSharpening=float(str(options.get("adhoc_bfac", 0.0)))
        )
    require(
        math.isfinite(float(general["BfactorUsedForSharpening"])), "nonfinite B-factor"
    )
    rows = table["fsc"]
    require(len(rows) == nx // 2 + 1, "incomplete native FSC")
    frequency = tuple(i / (nx * grid.angpix) for i in range(len(rows)))
    for i, row in enumerate(rows):
        # The native writer substitutes 999 Å for infinite wavelength.
        relion_movie.check(
            row, SpectralIndex=i, Resolution=frequency[i] if i else 1.0 / 999.0
        )
    cols = [RAW, MASKED, RANDOM, FINAL] if mask else [RAW]
    scores = {k: tuple(float(row[k]) for row in rows) for k in cols}
    require(
        all(math.isfinite(v) for seq in scores.values() for v in seq),
        "nonfinite native FSC",
    )
    final = scores[FINAL if mask else RAW]
    last = next((i - 1 for i, v in enumerate(final) if v < 0.143), len(final) - 1)
    supported = 0 < last < len(final) - 1
    estimate = float(general["FinalResolution"])
    if last > 0:
        relion_movie.check(general, FinalResolution=nx * grid.angpix / last)
    applied = bool(mask) and (bool(options.get("force_mask")) or final != scores[RAW])
    curves = []
    for col in cols:
        primary = col == (FINAL if mask else RAW)
        criterion = "RELION " + col
        if primary:
            criterion += ". Discrete last contiguous shell at FSC >= 0.143"
            if not supported:
                criterion += ". No bracketed crossing"
        # The correction is a ratio, not a correlation coefficient.
        # Retain the complete native values, even beyond the coefficient range.
        if col == FINAL and any(abs(v) > 1.000001 for v in final):
            continue
        curves.append(
            benchmark.HalfMaps(
                group=a.registration.half_group or a.revision,
                half1=a.file.sha256,
                half2=b.file.sha256,
                frequency_per_A=frequency,
                fsc=scores[col],
                criterion=criterion,
                resolution_A=estimate if primary and supported else None,
                mask=mask.file.sha256 if mask and col != RAW else None,
            )
        )
    return dict(
        general=general,
        frequencies_per_A=list(frequency),
        columns={key: list(seq) for key, seq in scores.items()},
        threshold=0.143,
        last_contiguous_shell=last,
        bracketed=supported,
        resolution_A=estimate if supported else None,
        mask_correction_distinct=applied,
        raw_dc="Native STAR stores DC as 1/999. Plotted at zero inverse Angstrom.",
    ), tuple(curves)


def check_transfer(source: Path) -> None:
    tables = relion_star.read(source)
    require(len(tables) == 1, "select a single MTF curve")
    rows = next(iter(tables.values()))
    require(len(rows) >= 2, "supply at least two MTF samples")
    previous = -1.0
    for row in rows:
        freq = float(row.get("ResolutionInversePixel", "nan"))
        amplitude = float(row.get("MtfValue", "nan"))
        require(
            math.isfinite(freq)
            and freq >= 0
            and freq > previous
            and math.isfinite(amplitude)
            and amplitude >= 1e-10,
            "expected positive MTF amplitudes at increasing frequencies in inverse pixels",
        )
        previous = freq


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    spec = Postprocess.model_validate_json(storage.encode(req.settings))
    bound = inputs(root, c.pins, spec)
    a = bound["half1"]
    grid = a.grid()
    folder = "PostProcess/" + r.key([c.pins, req.settings])[:20]
    names = {key: f"{folder}/Input/{key}.mrc" for key in bound}
    base = folder + "/Native/postprocess"
    values: dict[str, JsonValue] = dict(
        i=names["half1"], i2=names["half2"], angpix=grid.angpix, o=base, **spec.options
    )
    if "mask" in bound:
        values["mask"] = names["mask"]
    mtf = folder + "/Input/mtf.star"
    if spec.mtf:
        source = Path(spec.mtf.path)
        require(
            source.is_absolute()
            and storage.regular(source)
            and storage.digest(source) == spec.mtf.sha256,
            "missing or changed detector MTF",
        )
        check_transfer(source)
        values["mtf"] = mtf
    command = sta_native.native_arguments(
        sta_options.Options(tool="postprocess", values=values)
    )
    launch = sta_native.relion(command, delegates=("gs",))
    bindings: dict[str, JsonValue] = {
        key: dict(
            revision=value.revision,
            asset=value.id,
            role=value.registration.role,
            sha256=value.file.sha256,
            half=value.registration.half,
            group=value.registration.half_group,
            name=value.name,
            path=names[key],
        )
        for key, value in bound.items()
    }

    def run(work: sta_files.Work) -> r.Dataset:
        for label, item in bound.items():
            work.bind(item.tree, [item.name], aliases={item.name: names[label]})
        if spec.mtf:
            work.external(mtf, Path(spec.mtf.path), "metadata", spec.mtf.sha256)
        path = work.path / base
        path.parent.mkdir(parents=True)
        launch.run(work)
        star = base + ".star"
        measured, curves = report(
            relion_star.read(work.path / star), bound, names, base, spec.options
        )
        work.collect(star, "fsc")
        reg = a.registration
        frame = reg.frame
        if not frame:
            raise ValueError("missing half-map registration")
        assets = {}
        for tag in ("", "_half1", "_half2") if spec.options.get("half_maps") else ("",):
            for ending in ("", "_masked") if "mask" in bound else ("",):
                name = base + tag + ending + ".mrc"
                assets[name] = sta_average.density(
                    work,
                    name,
                    grid,
                    frame,
                    reg.applied_symmetry,
                    command.program,
                    role="volume" if tag else "reference",
                    declared=reg.declared_symmetry,
                )
        for aux in sorted(path.parent.iterdir()):
            if aux.is_file():
                work.collect(aux.relative_to(work.path).as_posix(), "diagnostic")
        return r.Dataset(
            tree=work.tree,
            origin=command.program,
            maps=assets,
            curves=curves,
            provenance=dict(
                settings=values,
                assets=bindings,
                fsc=star,
                report=measured,
                resolution_A=measured["resolution_A"],
                frame=frame,
                reference=base + ".mrc",
                masked=base + "_masked.mrc" if "mask" in bound else None,
            ),
            next_operations=("map-prepare", "relion-refine", "modelangelo-input"),
        )

    volume = 4 * grid.shape_xyz[0] ** 3
    return sta_native.step(
        dict(
            pins=c.pins,
            assets=bindings,
            settings=values,
            grid=grid.model_dump(mode="json"),
        ),
        [launch],
        run,
        retained=32 * MIB + 6 * volume,
        scratch=64 * MIB + 4 * volume,
        memory=256 * MIB + 22 * volume,
    )
