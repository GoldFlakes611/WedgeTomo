"""Match the particle reconstruction, post-process FSC and alignment mask for RELION."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Self

from pydantic import JsonValue, model_validator

from . import (
    sta_assets,
    sta_average,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_native,
    sta_particles,
    sta_postprocess,
    sta_update,
    storage,
)
from . import sta_relion as r
from .capacity import MIB
from .geometry import require
from .measured import Name, Record, Size
from .recipes import AnalysisRequest, Recipe


class Fit(Record):
    box: Size
    ranks: Size = 1
    threads: Size = 1
    mask_name: Name | None = None
    options: dict[Name, JsonValue] = {}

    @model_validator(mode="after")
    def supported(self) -> Self:
        require(self.box >= 4 and self.box % 2 == 0, "use an even estimation box")
        reserved = {
            "b",
            "i",
            "o",
            "j",
            "p",
            "t",
            "mot",
            "ref1",
            "ref2",
            "fsc",
            "mask",
            "only_do_unfinished",
        }
        require(
            not reserved.intersection(self.options),
            "bind tomographic inputs, paths and workers outside native options",
        )
        return self

    def arguments(self, polish: bool) -> dict[str, JsonValue]:
        v = self.options

        def number(k: str, default: float) -> float:
            return float(str(v.get(k, default)))

        for k in (
            "it",
            "r",
            "s_div",
            "s_vel",
            "pad",
            "kmin",
            "fsc_thresh_width",
            "lambda",
            "max_ed",
            "def_w",
            "def_h",
        ):
            if k in v:
                require(
                    number(k, 1) > 0 or (k == "max_ed" and v[k] == -1),
                    f"expected positive --{k}",
                )
        require(number("cutoff_fract", 0.02) >= 0, "negative weight cutoff")
        if polish:
            require(
                not v.get("shift_only")
                or not any(v.get(k) for k in ("motion", "deformation")),
                "rigid shifts cannot be combined with motion or deformation estimation",
            )
            require(
                not v.get("shift_only_by_particles") or v.get("shift_only"),
                "select rigid shifts to align by particles",
            )
            require(
                not {
                    "s_vel",
                    "s_div",
                    "max_ed",
                    "abs_params",
                    "sq_exp_ker",
                }.intersection(v)
                or v.get("motion"),
                "enable motion estimation to adjust the prior",
            )
            require(
                not {
                    "def_h",
                    "def_w",
                    "def_model",
                    "def_reg",
                    "per_frame_deformation",
                }.intersection(v)
                or v.get("deformation"),
                "enable the deformation model",
            )
            require(
                v.get("def_model", "spline") in ("linear", "spline", "Fourier"),
                "unknown deformation model",
            )
        else:
            require(
                any(
                    v.get(k)
                    for k in (
                        "do_defocus",
                        "do_scale",
                        "do_even_aberrations",
                        "do_odd_aberrations",
                    )
                ),
                "select at least one CTF refinement",
            )
            require(
                not {
                    "do_reg_defocus",
                    "d0",
                    "d1",
                    "ds",
                    "lambda",
                    "reset_to_common",
                }.intersection(v)
                or v.get("do_defocus"),
                "enable defocus refinement before setting its search",
            )
            require(
                not {"reset_to_common", "lambda"}.intersection(v)
                or v.get("do_reg_defocus"),
                "enable defocus regularisation",
            )
            require(
                number("d0", -3000) < number("d1", 3000) and number("ds", 100) >= 2,
                "use an increasing defocus interval in Angstroms with at least two samples",
            )
            require(
                not (v.get("per_frame_scale") and v.get("per_tomogram_scale")),
                "choose one contrast scale model",
            )
            require(
                not {"per_frame_scale", "per_tomogram_scale"}.intersection(v)
                or v.get("do_scale"),
                "enable contrast scale refinement",
            )
        return dict(b=self.box, j=self.threads, **v)


def motion_prior(g: r.Geometry, args: storage.Record) -> storage.Record:
    # TomogramSet::loadTomogram + GPMotionModel convert BOTH sigmas
    # to detector pixels. Dose is inferred in exposure order when absent.
    pitch = float(g.global_row["TomoTiltSeriesPixelSize"])
    label = "TomoImportFractionalDose"
    if label in g.global_row:
        dose = float(g.global_row[label])
    else:
        doses = sorted(float(v["MicrographPreExposure"]) for v in g.views)
        require(len(doses) >= 2, "motion prior requires a frame dose")
        dose = doses[1] - doses[0]
    scale = 1.0 if args.get("abs_params") else dose
    require(math.isfinite(scale) and scale > 0, "invalid dose for motion prior")
    return dict(
        frame_dose_e_per_A2=dose,
        dose_source=label if label in g.global_row else "two lowest pre-exposures",
        multiplier=scale,
        velocity_px_per_frame=float(args.get("s_vel", 0.5)) * scale / pitch,
        divergence_px=float(args.get("s_div", 5000)) * scale / pitch,
        kernel="square-exponential" if args.get("sq_exp_ker") else "exponential",
    )


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    spec = Fit.model_validate_json(storage.encode(req.settings))
    require(
        c.pins.keys() == {"average", "post", "mask"},
        "select a particle reconstruction, matched masked post-process and registered alignment mask",
    )
    polish = req.operation == "relion-polish"
    tool = "tomo_align" if polish else "tomo_refine_ctf"
    args = spec.arguments(polish)
    revision = c.pins["average"]
    data = r.load(root, revision)
    if (
        data.origin
        not in (
            "relion_tomo_reconstruct_particle",
            "relion_tomo_reconstruct_particle_mpi",
        )
        or not data.particle_file
        or not data.tomograms
    ):
        raise ValueError(
            "reconstruct the selected particles at detector sampling before tomographic refinement"
        )
    source = r.series_source(root, revision)
    selected = sta_particles.load(root, revision)
    counts = sta_average.halves(selected)
    names, _, _ = sta_average.bind_detector(root, source, selected, req.series)
    names.append(data.particle_file)
    first, second = sta_average.pair(data.maps)
    mask = sta_assets.load(root, c.pins["mask"], name=spec.mask_name)
    require(mask.registration.role in ("mask", "soft-mask"), "select an alignment mask")
    sta_assets.compatible(first, mask)
    grid = first.grid()
    size = grid.shape_xyz[0]
    require(spec.box >= size, "estimation box cannot be smaller than the reference")
    require(
        all(
            math.isclose(g.frame.pitch_crs_A[0], grid.angpix, rel_tol=1e-6)
            for g in source.geometry.values()
        ),
        "bin one and the original detector sampling are required",
    )
    require(
        not polish or not args.get("shift_only") or not source.motion,
        "rigid shifts do not update existing trajectories",
    )
    frames = [len(g.views) for g in source.geometry.values()]
    start = int(str(args.get("min_frame", 0)))
    stop = int(str(args.get("max_frame", -1)))
    require(
        0 <= start < min(frames) and (stop == -1 or start <= stop < min(frames)),
        "invalid tilt frame range",
    )
    post = r.load(root, c.pins["post"])
    fsc = post.provenance.get("fsc")
    if not isinstance(fsc, str) or post.origin != "relion_postprocess":
        raise ValueError("select the matched native postprocess STAR")
    assets = post.provenance.get("assets")
    if not isinstance(assets, dict) or not assets.get("mask"):
        raise ValueError("RELION requires the corrected column from a masked FSC")
    for name, item in (("half1", first), ("half2", second)):
        link = assets.get(name)
        require(
            isinstance(link, dict)
            and link.get("revision") == revision
            and link.get("asset") == item.id
            and link.get("sha256") == item.file.sha256,
            "FSC and reference half-maps do not belong to the same reconstruction",
        )
    report = post.provenance.get("report")
    if (
        not isinstance(report, dict)
        or not isinstance(columns := report.get("columns"), dict)
        or not isinstance(curve := columns.get(sta_postprocess.FINAL), list)
    ):
        raise ValueError("missing corrected FSC")
    # TomoReferenceMap pads to the requested box and maps the first
    # contiguous crossing to its (larger) discrete Fourier lattice.
    require(len(curve) == size // 2 + 1, "mismatched FSC grid")
    last = next(
        (i - 1 for i, v in enumerate(curve) if float(str(v)) < 0.143), len(curve) - 1
    )
    cutoff = int(last * spec.box / size)
    manual = float(str(args.get("freq_cutoff", -1)))
    if manual > 0:
        manual_px = int(spec.box * grid.angpix / manual)
        require(manual_px > 0, "frequency cutoff below the sampled range")
        cutoff = min(cutoff, manual_px)
    require(
        cutoff > 0,
        "the corrected FSC has no usable non-DC band for tomographic refinement",
    )
    if (
        args.get("do_defocus")
        or args.get("do_odd_aberrations")
        or args.get("do_even_aberrations")
    ):
        minimum = spec.box * grid.angpix / float(str(args.get("kmin", 30)))
        require(
            minimum
            < min(spec.box / 2, cutoff + float(str(args.get("fsc_thresh_width", 5)))),
            "no frequency overlap, increase kmin in Angstroms",
        )
    names.extend([first.name, second.name])
    data.tree.inputs(root, names)
    post.tree.inputs(root, [fsc])
    mask.tree.inputs(root, [mask.name])
    base = "TomoFit/" + r.key([c.pins, req.settings, tool])[:20]
    out = base + "/Native/"
    reference = base + "/Input/"
    links = {
        r.PARTICLES: data.particle_file,
        r.TOMOGRAMS: data.tomograms,
        "TomoReferenceMap1File": first.name,
        "TomoReferenceMap2File": second.name,
        "TomoReferenceMaskFile": reference + "mask.mrc",
        "TomoReferenceFscFile": reference + "fsc.star",
    }
    if data.motion:
        links[r.MOTION] = data.motion
    opt = reference + "optimisation_set.star"
    args.update(i=opt, o=out)
    launch = sta_devices.launcher(
        sta_native.command(tool, mpi=spec.ranks > 1, **args),
        spec.ranks,
        spec.threads,
        delegates=("gs",),
    )
    binding: storage.Record = dict(
        pins=c.pins,
        settings=args,
        links=links,
        half_counts=counts,
        half_group=first.registration.half_group,
        half1=first.file.sha256,
        half2=second.file.sha256,
        mask=mask.file.sha256,
        fsc=post.tree.need(fsc, "fsc").sha256,
        shell_limit=cutoff,
        sampling_A=grid.angpix,
        reference_size=size,
    )
    if polish and args.get("motion"):
        binding["motion_prior"] = {
            k: motion_prior(g, args) for k, g in source.geometry.items()
        }

    def run(work: sta_files.Work) -> r.Dataset:
        work.bind(data.tree, names)
        work.bind(
            mask.tree, [mask.name], aliases={mask.name: links["TomoReferenceMaskFile"]}
        )
        work.bind(post.tree, [fsc], aliases={fsc: links["TomoReferenceFscFile"]})
        r.write(work.path / opt, r.fields("", links))
        launch.run(work)
        work.collect(opt, "table")
        return sta_update.publish(
            work,
            launch.command.program,
            out,
            source,
            revision,
            data,
            selected,
            binding,
            polish,
        )

    stack = max(
        sum(source.tree.need(k).size for k in set(g.images()))
        for g in source.geometry.values()
    )
    observations = len(selected.rows) * max(frames)
    volume = spec.box**3 * 4
    memory = (
        512 * MIB
        + max(3 * stack, stack + 24 * volume)
        + spec.threads * spec.box**2 * 160 * max(frames)
    )
    if polish:
        memory += observations * (
            4096
            + 32
            * math.ceil(
                float(str(args.get("pad", 1))) * (int(str(args.get("r", 20))) + 3)
            )
            ** 2
        )
        if args.get("motion"):
            memory += 64 * len(selected.rows) ** 2
    return sta_native.step(
        binding,
        [launch],
        run,
        retained=48 * MIB + observations * 1024,
        scratch=128 * MIB + observations * 2048,
        memory=memory * spec.ranks,
        threads=spec.ranks * spec.threads,
    )
