"""RELION STA inventory and argument rendering. Execution still requires an eligible job."""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, JsonValue, TypeAdapter, model_validator

from . import backend_catalog as catalog
from .geometry import require
from .measured import Name, Record
from .storage import Record as Document

Mode = Literal["new", "resume"]
Row = tuple[catalog.Kind, JsonValue, catalog.Coverage, str]
PYTHON = {
    "denoise_train": ("denoise", "cryoCARE:train"),
    "denoise_predict": ("denoise", "cryoCARE:predict"),
    "spheres": ("get_particle_poses", "spheres"),
}
TASKS = {
    "align_symmetry": ("symmetry alignment", "selected and aligned initial model"),
    "tomo_subtomo": (
        "extraction",
        "tilt stacks or pseudo-subtomograms, weights and optimisation set",
    ),
    "tomo_reconstruct_particle": ("backprojection", "particle average and half-maps"),
    "tomo_align": ("Bayesian polishing", "geometry, poses and motion"),
    "tomo_refine_ctf": ("optical refinement", "per-view and per-group CTF"),
    "tomo_refine_mag": ("magnification", "magnification estimates"),
    "tomo_make_optimisation_set": ("assembly", "linked optimisation set"),
    "tomo_import_coordinates": ("import", "particles"),
    "tomo_split_optics": ("optics grouping", "particle optics and optimisation set"),
    "tomo_compute_FCC": ("correlation", "Fourier cylinder correlations"),
    "image_handler": ("image operations", "derived density"),
    "mask_create": ("mask preparation", "binary or soft mask"),
    "particle_symmetry_expand": ("expansion", "operator copies"),
    "particle_subtract": ("signal subtraction", "subtracted particle images and STAR"),
    "star_handler": ("selection", "edited STAR"),
    "postprocess": ("post-processing", "map, mask diagnostics and FSC"),
    "refine": (
        "initial model, classification and refinement",
        "poses, maps, models and checkpoint",
    ),
    "spheres": ("sphere sampling", "particles and optimisation set"),
    "denoise_train": ("denoising", "trained model"),
    "denoise_predict": ("prediction", "denoised tomograms"),
}
NOTES = {
    "gpu": "Assign visible GPU indices to threads with commas and followers with colons. Rank zero coordinates MPI work.",
    "ios": "Input optimisation set. Explicit component paths can override individual links.",
    "ctf": "Use the recorded optical model. Its presence alone cannot establish prior correction.",
    "min_frames": "Minimum number of usable lowest-dose tilts required by extraction.",
    "stack2d": "Write per-particle tilt stacks for a refinement that reads linked geometry.",
    "apply_offsets": "Apply shifts at extraction and update centres. Preserve the previous coordinates.",
    "apply_orientations": "Apply the local refined pose and translations at extraction.",
    "force_header_angpix": "Change the stated sampling without resampling the array.",
    "rescale_angpix": "Resample the density to a new voxel size.",
    "solvent_mask": "Register an explicit reference mask on the refinement grid.",
    "split_random_halves": "Use an odd MPI rank count of at least three and one reference. Preserve particle half IDs separately for classification.",
    "grad": "Gradient optimisation. Standard unsplit initial modelling requires the serial worker.",
    "K": "Number of classes. More than one class precludes split random halves.",
    "skip_align": "Classify at fixed poses. Disables accelerator work in the expectation step.",
    "skip_rotate": "Fix rotations and search translations. Disables accelerator work in the expectation step.",
    "d0": "Lowest tested defocus offset in Å relative to the current fit.",
    "d1": "Highest tested defocus offset in Å relative to the current fit.",
    "kmin": "Low-frequency limit as a real-space resolution in Å.",
    "s_vel": "Standard deviation of motion in Å per unit dose (electrons per square ångström).",
    "s_div": "Spatial correlation length of motion in Å. Native code also multiplies by frame dose unless --abs_params is selected.",
    "abs_params": "Use both motion sigmas in Å without native frame-dose scaling.",
    "aniso": "Parsed but unused by the pinned tomography alignment program.",
    "pad_ctf": "Disabled by both native refinement parsers in this RELION build.",
    "per_tilt_aniso": "Parsed but unused by the pinned tomography alignment program.",
    "freq_cutoff": "Explicit resolution cutoff in Å. A negative value disables it.",
    "multiply_constant": "Multiply sample intensities by this dimensionless factor.",
    "divide_constant": "Divide sample intensities by this dimensionless factor.",
    "bfactor": "Apply a B factor in square ångströms.",
    "adhoc_bfac": "Sharpen using the selected B factor in square ångströms.",
    "molweight": "Molecular mass of the ordered component in kDa.",
    "angpix": "Pixel size in Å for the image supplied to this program.",
    "low_resol_join_halves": "Share low frequencies across halves up to this resolution in Å. Interpret the FSC accordingly.",
    "free_gpu_memory": "Device memory to leave free per worker share in decimal MB. Scheduler admission uses MiB.",
    "force_converge": "Join split halves in one terminal pass. This does not establish numerical convergence.",
    "ini_high": "Limit the initial reference to this resolution in Å.",
    "auto_refine": "Refine one class and update the search grid automatically.",
    "auto_local_healpix_order": "HEALPix order at which automatic refinement switches to local searches.",
    "healpix_order": "HEALPix order before oversampling. Orders 2 and 3 correspond to approximately 15° and 7.5°.",
    "oversampling": "Refine the coarse search by a factor of two per order. Zero keeps the coarse step.",
    "psi_step": "In-plane angular increment in degrees before oversampling.",
    "sigma_ang": "Standard deviation in degrees for each of the three angular priors.",
    "offset_range": "Translation search radius in samples. Native sampling files report Å.",
    "offset_step": "Coarse translation step in samples. Native sampling files report Å.",
    "offset": "Standard deviation of the translation prior in Å.",
    "particle_diameter": "Diameter of the particle mask in Å.",
    "tau2_fudge": "Regularisation factor. Increasing it gives the data greater weight.",
    "zero_mask": "Set the background outside the particle mask to zero.",
    "solvent_correct_fsc": "Estimate the effect of masking on the half-map FSC using the registered solvent mask.",
    "auto_bfac": "Fit a sharpening B factor from the selected resolution interval. Omit a fixed B factor.",
    "mtf_angpix": "Sampling of the original detector images in Å per pixel for the supplied MTF.",
    "randomize_at_A": "Start phase randomisation at a chosen resolution in Å. Use one threshold.",
    "randomize_at_fsc": "Start phase randomisation where the FSC drops below this value. Use one threshold.",
    "force_mask": "Keep the chosen mask even if the unmasked estimate gives a finer resolution.",
    "filter_edge_width": "Width of the low-pass cosine taper in Fourier shells.",
    "half_maps": "Save the two postprocessed halves as additional derivatives.",
    "random_seed": "Set a reproducible initial state for the native random number generator.",
    "continue": "Read the chosen optimiser and its dependencies before resolving inherited settings.",
    "only_do_unfinished": "A native file-presence check cannot establish reusable extraction provenance.",
    "no_writing": "Diagnostic only. Suppresses products required for publication.",
    "pipeline_control": "The project owns status, cancellation and publication.",
}

_REMOVED_MASK = {"auto_mask", "inimask_threshold", "extend_inimask", "width_mask_edge"}
_TOOL_NOTES = {
    "postprocess": {
        "i": "First unfiltered half-map of the selected pair.",
        "i2": "Second unfiltered half-map on the same physical grid.",
        "mask": "Registered binary or soft solvent mask with values between 0 and 1.",
        "low_pass": "Final low-pass resolution in Å. Zero disables filtering. Negative uses the 0.143 FSC threshold.",
        **dict.fromkeys(
            _REMOVED_MASK,
            "Native automatic masking was removed. Prepare a registered mask with mask_create first.",
        ),
    },
    "refine": {
        "iter": "Limit the run to this absolute iteration, including previous iterations on restart.",
        "pad": "Fourier padding factor for reference volumes. Continuation requires an integer.",
        "scale": "Correct relative intensity between groups. Disabled for a single group.",
        "norm": "Request normalisation correction. Disabled for tomography and 3D observations.",
        "grad_write_iter": "Interval between saved gradient iterations.",
        "ref": "Reference density in the selected particle frame and at the image sampling.",
    },
    "tomo_reconstruct_particle": {
        "SNR": "Use reciprocal signal-to-noise weighting when positive. Otherwise use the native heuristic.",
        "taper": "Width in pixels of the spherical taper applied during cropping.",
        "j_in": "Threads within each accumulation task.",
        "j_out": "Concurrent accumulation tasks. The memory limit may reduce the effective count.",
    },
}


class RefinementMode(Record):
    """Validate effective modes, including any settings read from a checkpoint."""

    ranks: int = Field(ge=1)
    threads: int = Field(ge=1)
    classes: int = Field(default=1, ge=1)
    gradient: bool = False
    split_halves: bool = False
    skip_align: bool = False
    skip_rotate: bool = False
    gpu: bool = False

    @model_validator(mode="after")
    def native_constraints(self) -> Self:
        if self.split_halves:
            require(
                self.ranks >= 3 and self.ranks % 2 == 1,
                "split halves require an odd MPI rank count of at least three",
            )
            require(self.classes == 1, "split halves require a single class")
        elif self.gradient:
            require(
                self.ranks == 1, "unsplit gradient modelling requires serial refinement"
            )
        require(
            not self.gpu or not (self.skip_align or self.skip_rotate),
            "RELION disables GPU expectation with --skip_align or --skip_rotate",
        )
        return self


_REFINEMENT_LIMITS = (
    "Unsplit gradient modelling is serial. Split halves require one class and "
    "odd MPI ranks >= 3. Both --skip_align and --skip_rotate disable GPU expectation. "
    "Recheck effective settings on continuation."
)
_REFINEMENT_EXCLUSIONS = {
    "gpu": ["skip_align", "skip_rotate"],
    "skip_align": ["gpu"],
    "skip_rotate": ["gpu"],
    "K": ["split_random_halves when K > 1"],
    "split_random_halves": ["K > 1", "serial", "even total rank count"],
    "grad": ["MPI without split_random_halves"],
}


def _hardware(tool: str, mpi: bool) -> tuple[list[str], str, list[str]]:
    if tool == "refine":
        workers = (
            "MPI ranks >= 2, rank 0 leads, followers compute"
            if mpi
            else "serial, one process"
        )
        return (
            [workers, "positive threads per process", "CPU or CUDA in eligible modes"],
            _REFINEMENT_LIMITS,
            [
                "src/ml_optimiser.cpp:2070-2078,2125,3280",
                "src/ml_optimiser_mpi.cpp:107-112,793-801",
            ],
        )
    if mpi:
        program = (
            "ctf_refinement"
            if tool == "tomo_refine_ctf"
            else tool.removeprefix("tomo_")
        )
        return (
            [
                "CPU",
                "MPI ranks >= 2",
                "all ranks including rank 0 process assigned tomograms",
            ],
            "Use positive thread counts per rank. No GPU option. Rank zero also coordinates output.",
            [f"src/jaz/tomography/programs/{program}_mpi.cpp"],
        )
    if tool.startswith("denoise_"):
        return (
            ["external cryoCARE", "TensorFlow"],
            "Use repeated --gpu indices for the delegated runtime and verify actual device use.",
            [],
        )
    return (["local CPU worker"], "No native GPU option for this mode.", [])


class Tool(Record):
    source: str
    new: dict[str, Row]
    resume: dict[str, Row] | None = None
    mpi_only: dict[str, Row] | None = None
    serial_only: tuple[str, ...] = ()


@lru_cache(maxsize=1)
def _all() -> tuple[str, dict[str, Tool]]:
    raw = Path(__file__).with_name("catalogs").joinpath("sta.json").read_bytes()
    data = TypeAdapter(dict[str, Tool]).validate_json(raw)
    require(data.keys() == TASKS.keys(), "inconsistent STA tool catalog")
    return hashlib.sha256(raw).hexdigest(), data


def _rows(tool: str, mode: Mode, mpi: bool) -> dict[str, Row]:
    tools = _all()[1]
    require(tool in tools, f"unknown RELION STA tool {tool}")
    t = tools[tool]
    require(mode in ("new", "resume"), "invalid RELION mode")
    rows = t.new if mode == "new" else t.resume
    if not rows:
        raise ValueError(f"{tool} does not resume from an optimiser")
    if not mpi:
        return dict(rows)
    if t.mpi_only is None:
        raise ValueError(f"{tool} has no supported MPI variant")
    return {k: v for k, v in {**rows, **t.mpi_only}.items() if k not in t.serial_only}


def executable(tool: str, mpi: bool) -> str:
    if tool in PYTHON:
        return "relion_python_tomo_" + PYTHON[tool][0]
    return "relion_" + tool + ("_mpi" if mpi else "")


def discover(
    tool: str | None = None,
    *,
    name: str | None = None,
    mode: Mode = "new",
    mpi: bool = False,
) -> Document:
    """Extend the existing backend option contract without changing old profile receipts."""
    digest, tools = _all()
    if tool is None:
        require(name is None, "choose a tool for option lookup")
        counts = {
            k: {
                mode: len(getattr(t, mode))
                for mode in ("new", "resume", "mpi_only")
                if getattr(t, mode) is not None
            }
            for k, t in tools.items()
        }
        return {
            "format": "wedge.sta-catalog/1",
            "sha256": digest,
            "tools": counts,
            "count": sum(sum(row.values()) for row in counts.values()),
        }
    task, product = TASKS[tool] if tool in TASKS else ("", "")
    program = executable(tool, mpi)
    resources, limits, references = _hardware(tool, mpi)
    fields = []
    for key, (kind, default, coverage, unit) in _rows(tool, mode, mpi).items():
        if name is not None and name != key:
            continue
        summary = _TOOL_NOTES.get(tool, {}).get(
            key, NOTES.get(key, key.replace("_", " ").replace("-", " "))
        )
        if tool == "refine" and key == "gpu" and not mpi:
            summary = "Assign visible GPU indices to threads with commas inside the serial worker."
        if tool in PYTHON and key == "gpu":
            summary = "Repeat this option for each visible GPU."
        if tool == "tomo_subtomo" and key == "ctf":
            summary = "Also write the separate three-dimensional CTF volume."
        fields.append(
            catalog.Option(
                package="RELION",
                build=catalog.PACKAGES["RELION"][1],
                tool=tool,
                option=key,
                kind=kind,
                default=default,
                aliases=[],
                roles=[task],
                summary=summary,
                coverage=coverage,
                evidence=[
                    "src/" + tools[tool].source,
                    program + " --help",
                    *references,
                ],
                engine=program,
                units=unit,
                dependencies=["chosen optimiser"] if mode == "resume" else [],
                exclusions=_REFINEMENT_EXCLUSIONS.get(key, [])
                if tool == "refine"
                else [],
                overrides=["inherited checkpoint"] if default == "OLD" else [],
                products=[product],
                resources=resources,
                limits=limits,
                checks="Type and spelling. Check native effective values at the job boundary.",
                support="Inventory only"
                if coverage in ("excluded", "experimental", "undocumented")
                else "Argument mapping. Check job eligibility separately.",
                repeatable=kind == "int_list",
                arity=3 if key == "n-tiles" else None,
            ).model_dump(mode="json")
        )
    require(fields, "no matching STA parameter")
    return {
        "format": "wedge.backend-catalog/1",
        "sha256": {"RELION": digest},
        "mode": mode,
        "count": len(fields),
        "options": fields,
    }


class Options(Record):
    format: Literal["wedge.relion-sta-options/1"] = "wedge.relion-sta-options/1"
    tool: Name
    mode: Mode = "new"
    mpi: bool = False
    values: dict[Name, JsonValue]

    @model_validator(mode="after")
    def valid(self) -> Self:
        self.arguments()
        return self

    def arguments(self) -> tuple[str, ...]:
        fields = _rows(self.tool, self.mode, self.mpi)
        args = [PYTHON[self.tool][1]] if self.tool in PYTHON else []
        require(
            ("continue" in self.values) == (self.mode == "resume"),
            "choose the matching continuation mode and checkpoint",
        )
        for k, v in sorted(self.values.items()):
            require(k in fields, f"{self.tool}: unknown option --{k}")
            kind, _, coverage, _ = fields[k]
            require(
                coverage in ("common", "advanced"),
                f"--{k} is outside the executable profile",
            )
            flag = "--" + k
            if kind == "flag":
                require(type(v) is bool, f"{flag} requires a flag")
                if v:
                    args.append(flag)
            elif kind in ("int_list", "tuple"):
                if (
                    not isinstance(v, list)
                    or not v
                    or not all(type(n) is int for n in v)
                ):
                    raise ValueError(f"{flag} requires an integer list")
                if kind == "tuple":
                    require(len(v) == 3, f"{flag} requires three tile counts")
                    args.extend((flag, *map(str, v)))
                else:
                    for n in v:
                        args.extend((flag, str(n)))
            elif kind in ("int", "float"):
                require(
                    type(v) is int
                    or (kind == "float" and type(v) is float and math.isfinite(v)),
                    f"{flag} requires {kind}",
                )
                args.extend((flag, str(v)))
            else:
                if (
                    not isinstance(v, str)
                    or not v
                    or v.startswith("--")
                    or any(c in v for c in "\x00\r\n")
                ):
                    raise ValueError(f"{flag} requires a {kind}")
                args.extend((flag, v))
        return tuple(args)
