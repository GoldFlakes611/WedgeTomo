"""Initial modelling, classification and split-half refinement on linked observations."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import JsonValue, model_validator

from . import (
    maps,
    sta_assets,
    sta_checkpoint,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_native,
    sta_observations,
    sta_options,
    storage,
)
from . import sta_relion as r
from .capacity import MIB
from .geometry import require
from .measured import Name, Positive, Record, Size
from .recipes import AnalysisRequest, Recipe

# Fields which leave the supported observation and checkpoint protocols intact.
_SEARCH = frozenset(
    """
NN adaptive_fraction allow_coarser_sampling always_cc auto_ignore_angles
auto_local_healpix_order auto_resol_angles auto_sampling bimodal_psi center_classes
class_inactivity_threshold coarse_size ctf_intact_first_peak ctf_uncorrected_ref
dont_check_norm dont_combine_weights_via_disc dont_skip_gridding
failsafe_threshold fast_subsets firstiter_cc fix_sigma_noise fix_sigma_offset
flatten_solvent free_gpu_memory grad_em_iters grad_fin_frac grad_fin_resol
grad_fin_subset grad_ini_frac grad_ini_resol grad_ini_subset grad_min_resol
grad_stepsize grad_stepsize_scheme grad_write_iter healpix_order incr_size
ini_high keep_priors_fixed limit_tilt low_resol_join_halves lowpass
lowpass_mask maskedge maxsig mu no_init_blobs no_norm no_parallel_disc_io
no_scale norm nr_parts_sigma2noise offset offset_range offset_range_x
offset_range_y offset_range_z offset_step onthefly_shifts oversampling pad
perturb pool preread_images psi_step r_min_nn random_seed relax_sym scale
sigma_ang sigma_psi sigma_rot sigma_tilt skip_align skip_rotate solvent_correct_fsc
strict_highres_exp strict_lowres_exp subtomo_multi_thr tau2_fudge tau2_fudge_scheme
verb zero_mask
""".split()
)


class Schedule(Record):
    iterations: Size
    ranks: Size = 1
    threads: Size = 1
    devices: sta_devices.Request | None = None
    options: dict[Name, JsonValue] = {}

    @model_validator(mode="after")
    def valid(self) -> Self:
        unknown = sorted(self.options.keys() - _SEARCH)
        require(not unknown, f"reserved or unsupported refinement settings {unknown}")
        for key in (
            "pool",
            "pad",
            "offset_step",
            "tau2_fudge",
            "grad_write_iter",
            "grad_ini_subset",
            "grad_fin_subset",
        ):
            val = self.options.get(key, 1)
            require(
                type(val) in (float, int) and float(str(val)) > 0,
                f"choose a positive --{key}",
            )
        for key in (
            "oversampling",
            "healpix_order",
            "auto_local_healpix_order",
            "offset_range",
        ):
            val = self.options.get(key, 0)
            require(
                type(val) in (float, int) and float(str(val)) >= 0,
                f"choose a nonnegative --{key}",
            )
        return self


class Refine(Schedule):
    mode: Literal["initial", "classification", "auto"]
    diameter_A: Positive
    symmetry: Name
    classes: Size = 1
    names: dict[Name, Name] = {}
    align: dict[Name, JsonValue] | None = None

    @model_validator(mode="after")
    def algorithm(self) -> Self:
        sta_assets.symmetry(None, None, self.symmetry)
        if self.align is not None:
            require(
                self.mode == "initial"
                and self.align.keys()
                <= {
                    "box_size",
                    "keep_centre",
                    "only_rot",
                    "nr_uniform",
                    "maxres",
                    "local_search_range",
                    "local_search_step",
                    "pad",
                    "NN",
                    "select_largest_class",
                    "select_highest_resol",
                },
                "choose initial-model alignment parameters",
            )
            require(
                not (
                    self.align.get("select_highest_resol")
                    and self.align.get("select_largest_class")
                ),
                "choose one class selection method",
            )
        if self.mode != "classification":
            require(
                not self.options.get("skip_align")
                and not self.options.get("skip_rotate"),
                "use fixed orientations for classification only",
            )
        if self.mode == "auto":
            cutoff = self.options.get("ini_high")
            require(
                isinstance(cutoff, int | float) and cutoff > 0,
                "low-pass the starting reference with a positive ini_high in Angstrom",
            )
        else:
            require(
                not self.options.get("solvent_correct_fsc"),
                "solvent FSC correction requires a split refinement",
            )
        return self


class Restart(Schedule):
    checkpoint: Name | None = None
    force_converge: bool = False


def inputs(
    root: Path, pins: dict[str, str], spec: Refine, batch: sta_observations.Batch
) -> dict[str, sta_assets.Asset]:
    # A refinement revision may itself supply the selected reference map.
    # The job graph pins a revision only once.
    if "reference" in spec.names and "reference" not in pins:
        pins = dict(pins, reference=batch.revision)
    # An M species can supply both named members in a single revision.
    # A separate mask pin always takes precedence.
    if "reference" in spec.names and "mask" in spec.names and "mask" not in pins:
        pins = dict(pins, mask=pins["reference"])
    labels = pins.keys() - {"particles", "data"}
    require(
        labels <= {"reference", "mask", "mask2"} and spec.names.keys() <= labels,
        "pin data, optional particles and named reference or masks",
    )
    require(
        ("reference" in labels) == (spec.mode != "initial"),
        "supply a reference for classification and auto-refinement only",
    )
    require(
        "mask" in labels
        or not ("mask2" in labels or spec.options.get("solvent_correct_fsc")),
        "pin a primary mask before adding a second mask or solvent FSC correction",
    )
    bound = {}
    for key in sorted(labels):
        asset = sta_assets.load(root, pins[key], name=spec.names.get(key))
        reg = asset.registration
        if key == "reference":
            require(
                reg.role in ("reference", "template", "volume", "half"),
                "reference must be a density",
            )
        else:
            require(
                reg.role in ("mask", "soft-mask"), "supply a mask with values in [0,1]"
            )
        require(
            reg.frame == batch.selected.population,
            "select a map registered to this particle population",
        )
        maps.compatible(batch.grid, asset.grid(spec.symmetry))
        asset.tree.inputs(root, [asset.name])
        bound[key] = asset
    return bound


def _launch(
    spec: Schedule,
    settings: sta_checkpoint.Settings,
    values: dict[str, JsonValue],
    *,
    resume: bool,
) -> sta_native.Call:
    mode = sta_options.RefinementMode(
        ranks=spec.ranks,
        threads=spec.threads,
        classes=settings.classes,
        gradient=settings.mode == "initial",
        split_halves=settings.mode == "auto",
        skip_align=settings.skip_align,
        skip_rotate=settings.skip_rotate,
        gpu=spec.devices is not None,
    )
    binding = None
    if spec.devices:
        binding = sta_devices.resolve(
            spec.devices, sta_devices.inventory(), refinement=mode
        )
        values["gpu"] = binding.relion
        # RELION reserves decimal MB per GPU share then allocates the
        # balance. The default zero reserve can consume the whole board.
        shares = min(
            sum(i in group for group in binding.indices)
            for i in range(len(binding.boards))
        )
        reserve = max(
            2400,
            (max(board.total_mib for board in binding.boards) - binding.vram_mib)
            * MIB
            // 1_000_000,
        )
        values.setdefault("free_gpu_memory", (reserve + shares - 1) // shares)
    options = sta_options.Options(
        tool="refine",
        mode="resume" if resume else "new",
        mpi=spec.ranks > 1,
        values=values,
    )
    return sta_devices.launcher(
        sta_native.native_arguments(options), spec.ranks, spec.threads, binding
    )


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    folder = "Refine/" + r.key([c.pins, req.settings])[:20]
    base = folder + "/Native/run"
    start = folder + "/Input"
    resume: sta_checkpoint.Checkpoint | None = None
    align: sta_native.Call | None = None
    aligned: tuple[str, str] | None = None
    values: dict[str, JsonValue] = {
        "o": base,
        "pool": 1,
        "dont_combine_weights_via_disc": True,
    }
    bound: dict[str, sta_assets.Asset] = {}
    spec: Refine | Restart
    if req.operation == "relion-continue":
        require(
            c.pins.keys() == {"checkpoint"},
            "pin the complete checkpoint revision without other inputs",
        )
        spec = Restart.model_validate_json(storage.encode(req.settings))
        rev = c.pins["checkpoint"]
        resume = sta_checkpoint.restart(
            root,
            rev,
            spec.checkpoint,
            manual_sampling=bool(
                {
                    "healpix_order",
                    "psi_step",
                    "offset_range",
                    "offset_step",
                }.intersection(spec.options)
            ),
        )
        settings = resume.settings
        bindings = resume.assets
        batch = sta_observations.select(root, {"data": rev}, spa=settings.spa)
        require(
            spec.iterations > resume.iteration,
            "choose a terminal iteration after the checkpoint",
        )
        require(
            not spec.force_converge or settings.mode == "auto",
            "only a split refinement can request a final joined pass",
        )
        require(
            not ({"skip_align", "skip_rotate"} & spec.options.keys()),
            "restart retains the alignment mode of the checkpoint",
        )
        values.update(
            {
                "continue": resume.path,
                "skip_align": settings.skip_align,
                "skip_rotate": settings.skip_rotate,
                "force_converge": spec.force_converge,
            }
        )
    else:
        spec = Refine.model_validate_json(storage.encode(req.settings))
        batch = sta_observations.select(
            root, c.pins, spa=req.operation == "relion-spa-refine"
        )
        bound = inputs(root, c.pins, spec, batch)
        bindings = {
            k: dict(
                revision=a.revision,
                name=a.name,
                sha256=a.file.sha256,
                registration=a.registration.model_dump(mode="json"),
            )
            for k, a in bound.items()
        }
        names = {k: f"{start}/{k}.mrc" for k in bound}
        settings = sta_checkpoint.Settings(
            mode=spec.mode,
            diameter_A=spec.diameter_A,
            classes=spec.classes,
            spa=batch.spa,
            symmetry="C1" if spec.align is not None else spec.symmetry.upper(),
            skip_align=bool(spec.options.get("skip_align")),
            skip_rotate=bool(spec.options.get("skip_rotate")),
            masks={k: v for k, v in names.items() if k.startswith("mask")},
        )
        values.update(
            sym=settings.symmetry,
            ctf=True,
            K=spec.classes,
            particle_diameter=spec.diameter_A,
        )
        if batch.spa:
            values["i"] = start + "/particles.star"
        else:
            values["ios"] = start + "/optimisation_set.star"
        if spec.mode == "initial":
            for row in batch.rows.values():
                # A previous model's assignments cannot describe an
                # observation this gradient optimiser has yet to visit.
                for label in (
                    "ClassNumber",
                    "LogLikeliContribution",
                    "MaxValueProbDistribution",
                    "NrOfSignificantSamples",
                ):
                    row.pop(label, None)
            values.update(grad=True, denovo_3dref=True)
            if spec.align is not None:
                aligned = (folder + "/initial_model.mrc", spec.symmetry.upper())
                align = sta_native.relion(
                    sta_native.command(
                        "align_symmetry",
                        mpi=False,
                        i=f"{base}_it{spec.iterations:03}_model.star",
                        o=aligned[0],
                        sym=aligned[1],
                        apply_sym=True,
                        **spec.align,
                    )
                )
        else:
            values["ref"] = names["reference"]
        if spec.mode == "auto":
            values.update(auto_refine=True, split_random_halves=True)
        for key, name in settings.masks.items():
            values["solvent_" + key] = name
    require(
        req.series in {row.series for row in batch.selected.rows.values()},
        "choose a series in this selection",
    )
    if settings.masks:
        values["flatten_solvent"] = True
        require(
            spec.options.get("flatten_solvent", True),
            "a selected mask requires solvent flattening",
        )
    values["auto_iter_max" if settings.mode == "auto" else "iter"] = spec.iterations
    values.update(j=spec.threads, **spec.options)
    call = _launch(spec, settings, values, resume=bool(resume))

    def run(work: sta_files.Work) -> r.Dataset:
        new: list[str] = []
        if resume:
            work.bind(
                batch.data.tree, sorted(set(batch.names) | set(resume.dependencies))
            )
            batch.carry(work)
            table = batch.tomograms
        else:
            table_inputs = batch.inputs(work, start)
            table = table_inputs[2]
            new.extend(table_inputs[:2])
            if batch.virtual and table:
                new.append(table)
            for key, a in bound.items():
                work.bind(a.tree, [a.name], aliases={a.name: f"{start}/{key}.mrc"})
        (work.path / base).parent.mkdir(parents=True)
        call.run(work)
        state = sta_checkpoint.read(
            work.path, base, spec.iterations, batch, settings, table
        )
        if align:
            align.run(work)
        for path in new:
            work.collect(path, "table")
        return sta_checkpoint.publish(
            work,
            batch,
            state,
            settings,
            table,
            call.command.program,
            bindings,
            aligned,
            resume.path if resume else None,
        )

    side = batch.grid.shape_xyz[0]
    raw = side**3 * 4
    volume = (
        raw
        * settings.classes
        * (2 if settings.mode == "auto" else 4 if settings.mode == "initial" else 1)
    )
    pad = float(str(values.get("pad", 2)))
    read = int(batch.reuse["shared_bytes"]) if values.get("preread_images") else 0
    overrides = {}
    if values.get("norm"):
        overrides["norm"] = (
            "RELION disables norm correction for tomography and 3D volumes."
        )
    if values.get("scale"):
        overrides["scale"] = (
            "RELION disables scale correction if it constructs only one group."
        )
    return sta_native.step(
        dict(
            pins=c.pins,
            mode=settings.mode,
            settings=values,
            native_overrides=overrides,
            assets=bindings,
            grid=batch.grid.model_dump(mode="json"),
            frame=batch.selected.population,
            halves=batch.halves,
            reuse=batch.reuse,
            warp_registration="centred coordinates and corrected defocus hand"
            if batch.virtual
            else None,
            continuation=resume.path if resume else None,
        ),
        [call, align] if align else [call],
        run,
        retained=64 * MIB + 4 * volume,
        scratch=128 * MIB
        + (spec.iterations + 2) * (volume + max(4 * MIB, len(batch.rows) * 1024)),
        memory=spec.ranks
        * (384 * MIB + read + int((16 + 6 * pad**3) * raw * settings.classes)),
        threads=spec.ranks * spec.threads,
    )
