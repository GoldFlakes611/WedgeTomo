"""Typed RELION 5.1.1 e7823d2 manager arguments. Rendering never runs a job.

Preserve requested values independently of omitted defaults, native numeric
precision and mode-dependent effects. An invocation cannot establish which
optics, images, projections or external workers are present.
"""

import math
import re
import struct
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import JsonValue

from . import backend_settings
from .backend_catalog import Option
from .backend_settings import Settings
from .geometry import require
from .measured import Record, Sha

MOTION = "motioncorr_runner"
CTF = "ctffind_runner"
ALIGN = "align_tiltseries_runner"
RECON = "reconstruct_tomogram"
IMPORT = "relion_python_tomo_import SerialEM"
IMOD_FID = "relion_python_tomo_align_tilt_series IMOD:fiducials"
IMOD_PATCH = "relion_python_tomo_align_tilt_series IMOD:patch-tracking"
ARETOMO = "relion_python_tomo_align_tilt_series AreTomo"
_CPP = {
    MOTION: "relion_run_motioncorr",
    CTF: "relion_run_ctffind",
    ALIGN: "relion_align_tiltseries",
    RECON: "relion_tomo_reconstruct_tomogram",
}
_PYTHON = (IMPORT, IMOD_FID, IMOD_PATCH, ARETOMO)
_INT_MAX = 2**31 - 1


class Invocation(Record):
    format: Literal["wedge.relion-invocation/1"] = "wedge.relion-invocation/1"
    program: str
    tool: str
    build: str
    catalog_sha256: Sha
    canonical: dict[str, JsonValue]
    defaults: dict[str, JsonValue]
    argv: tuple[str, ...]
    stdin: Literal[""] = ""
    transport: dict[str, str]
    notes: dict[str, list[str]]
    derived: dict[str, JsonValue]
    executable: Literal[False] = False


def _parsed(
    tool: str, values: dict[str, Any], options: dict[str, Option]
) -> dict[str, float]:
    # Three C++ managers use textToFloat even in a double build (strings.cpp:220–236).
    numbers = {}
    for key, value in values.items():
        if isinstance(value, str):
            require(
                not value.startswith("-"),
                f"{key} would be read as an option. Prefix a relative path with ./",
            )
        if options[key].kind != "float":
            continue
        number = float(value)
        require(number == value, f"{key} loses precision on conversion to double")
        if tool in (MOTION, CTF, ALIGN):
            try:
                number = struct.unpack("f", struct.pack("f", number))[0]
            except OverflowError as error:
                raise ValueError(f"{key} exceeds native single precision") from error
            require(
                math.isfinite(number) and (value == 0 or number != 0),
                f"{key} outside native single precision",
            )
            numbers[key] = number
    return numbers


def _positive(values: dict[str, Any], *keys: str) -> None:
    for key in keys:
        if key in values:
            require(values[key] > 0, f"{key} must be positive")


def _ordered(values: dict[str, Any], low: str, high: str) -> None:
    if low in values and high in values:
        require(values[low] < values[high], f"{low} must be below {high}")


def _needs(values: dict[str, Any], enabled: bool, condition: str, *keys: str) -> None:
    if not enabled:
        for key in keys:
            require(
                key not in values or values[key] is False, f"{key} requires {condition}"
            )


def _fields(values: dict[str, Any], *keys: str) -> None:
    for key in keys:
        require(key in values, f"missing RELION option {key}")


def _optics(values: dict[str, Any], voltage: str) -> None:
    for key in ("angpix", voltage):
        if key in values:
            require(
                values[key] == -1 or values[key] > 0,
                f"{key} must be positive or −1 for STAR",
            )
    if "CS" in values:
        require(
            values["CS"] == -1 or values["CS"] >= 0,
            "CS must be nonnegative or −1 for STAR",
        )
    if "AmpCnst" in values:
        contrast = values["AmpCnst"]
        require(
            contrast == -1 or 0 <= contrast <= 1,
            "AmpCnst must be a fraction or −1 for STAR",
        )


def _ctf_ranges(v: dict[str, Any]) -> None:
    _positive(v, "ResMin", "ResMax", "FStep", "phase_step", "ice_min", "ice_max")
    _ordered(v, "ResMax", "ResMin")
    _ordered(v, "dFMin", "dFMax")
    _ordered(v, "phase_min", "phase_max")
    _ordered(v, "ice_min", "ice_max")


def check(
    tool: str, values: dict[str, Any], options: dict[str, Option]
) -> dict[str, JsonValue]:
    """Check a partial draft. Only compile requires complete input and mode choices."""
    require(tool in _CPP or tool in _PYTHON, "no stable RELION command for this tool")
    parsed = _parsed(tool, values, options)
    v = {**values, **parsed}
    derived: dict[str, JsonValue] = {}
    if parsed:
        derived["native_float32"] = dict(parsed)
    if tool in (MOTION, CTF) and (
        v.get("only_do_unfinished") or v.get("do_at_most", -1) > 0
    ):
        derived["resume_warning"] = (
            "Partial tilt-series runs can misassign prior dose or search bounds on resume. "
            "Use the full original series in a fresh directory."
        )
    if tool in (MOTION, ALIGN) and "gpu" in v:
        require(
            bool(re.fullmatch(r"[0-9]+(?::[0-9]+)*", v["gpu"])),
            "gpu requires colon-separated rank IDs",
        )
    if tool == RECON:
        _positive(v, "SNR", "bin")
        pitch = v.get("binned_angpix", -1)
        require(pitch == -1 or pitch > 0, "binned_angpix must be positive or −1")
        if pitch > 0:
            derived["spacing_source"] = "binned_angpix"
        if v.get("fourier"):
            derived.update(ctf=True, wiener_division=not v.get("skip_fourier_wiener"))
            derived["first_peak_intact"] = bool(v.get("ctf_intact_first_peak"))
            if derived["wiener_division"]:
                derived["solver_warning"] = (
                    "The native SNR objective and gradient disagree. Verify the resulting weights before interpretation."
                )
        else:
            # reconstruct_tomogram.cpp:116–122, 153–156 and 783–813.
            ctf = bool(v.get("ctf") or v.get("skip_wiener"))
            weight = not (v.get("no_weight") or v.get("pre_weight"))
            if ctf:
                derived["first_peak_intact"] = True
                derived["ctf_scale"] = "per-view STAR or cosine of adjusted Y tilt"
            derived.update(
                ctf=ctf,
                applyWeight=weight,
                wiener_division=(weight or ctf) and not v.get("skip_wiener"),
            )
    elif tool == MOTION:
        _positive(v, "bin_factor", "dose_per_frame")
        _optics(v, "voltage")
        require(v.get("ps_size", 512) % 2 == 0, "ps_size must be even")
        grouping = v.get("grouping_for_ps", -1)
        require(
            grouping == -1 or grouping > 0, "grouping_for_ps must be positive or −1"
        )
        require(
            not (grouping > 0 and v.get("use_motioncor2")),
            "MotionCor2 cannot generate power spectra",
        )
        last = v.get("last_frame_sum", -1)
        require(
            last <= 0 or last >= v.get("first_frame_sum", 1),
            "last_frame_sum precedes first_frame_sum",
        )
        if v.get("use_own"):
            derived["early_binning"] = (
                not v.get("no_early_binning")
                and abs(v.get("bin_factor", 1) - 1) >= 0.01
            )
    elif tool == CTF:
        _ctf_ranges(v)
        if v.get("is_ctffind4") and v.get("ResMin", 100) > 50:
            derived["resolution_warning"] = (
                "CTFFIND 4.1.14 rejects ResMin above 50 Å, including the RELION default "
                "of 100 Å. The relion.ctffind project profile sets 30 Å."
            )
        _optics(v, "HT")
        if "Box" in v:
            require(
                values["Box"] == int(v["Box"]) <= _INT_MAX,
                "Box must be a representable whole pixel count",
            )
        window = v.get("ctfWin", -1)
        require(window == -1 or window > 0, "ctfWin must be positive or −1")
        if window > 0:
            require(
                not (v.get("use_given_ps") or v.get("do_movie_thon_rings")),
                "ctfWin excludes spectra and movie Thon rings",
            )
    elif tool == ALIGN:
        _positive(v, "tomogram_thickness", "patch_size", "fiducial_diameter")
        require(v.get("patch_overlap", 0) < 100, "patch_overlap must be below 100%")
    elif tool == IMPORT:
        _positive(v, "nominal-pixel-size", "voltage")
        for key in ("tilt-image-movie-pattern", "mdoc-file-pattern"):
            if key in v:
                require(
                    not PurePosixPath(v[key]).is_absolute(),
                    f"{key} must be a relative glob",
                )
    elif tool == ARETOMO:
        _positive(v, "sample-thickness-nanometers")
        if "gpu" in v:
            require(len(set(v["gpu"])) == len(v["gpu"]), "repeated GPU ID")
    elif tool == IMOD_FID:
        _positive(v, "nominal-fiducial-diameter-nanometers")
    elif tool == IMOD_PATCH:
        _positive(v, "patch-size-nanometers")
        require(
            v.get("patch-overlap-percentage", 0) < 100,
            "patch overlap must be below 100%",
        )
    return derived


def _motion(
    p: dict[str, Any], v: dict[str, Any], d: dict[str, Any], inactive: set[str]
) -> None:
    own = v["use_own"]
    require(
        own != v["use_motioncor2"], "choose exactly one of use_own or use_motioncor2"
    )
    _needs(p, not own, "use_motioncor2", "motioncor2_exe", "archive", "gpu")
    _needs(
        p,
        own,
        "use_own",
        "max_io_threads",
        "eer_grouping",
        "eer_upsampling",
        "skip_defect",
        "max_iter",
        "ccf_downsample",
        "early_binning",
        "no_early_binning",
    )
    _needs(
        p, v["grouping_for_ps"] > 0, "positive grouping_for_ps", "ps_size", "float16"
    )
    _needs(p, v["dose_weighting"], "dose_weighting", "save_noDW")
    require(
        v["gainref"] or not (v["gain_rot"] or v["gain_flip"]),
        "gain_rot and gain_flip require gainref",
    )
    if not v["i"].endswith(".star"):
        require(
            v["angpix"] > 0 and v["voltage"] > 0,
            "non-STAR movies require angpix and voltage",
        )
    require(
        v["patch_x"] * v["patch_y"] <= _INT_MAX,
        "patch grid exceeds native integer range",
    )
    d.update(
        engine="RELION CPU/OpenMP" if own else "external MotionCor2",
        dose_origin="STAR pre-exposure plus preexposure",
        frame_dose_e_A2=v["dose_per_frame"],
        additional_prior_e_A2=v["preexposure"],
        save_noDW=v["dose_weighting"] and v["save_noDW"],
        spectra=v["grouping_for_ps"] > 0,
    )
    if not own:
        d["execution_limit"] = (
            "Requires licensed MotionCor2 and a device-enabled RELION manager."
        )
        if v["bin_factor"] <= 1:
            inactive.add("bin_factor")
        return

    if v["dose_weighting"]:
        require(
            not v["even_odd_split"] or v["save_noDW"],
            "weighted CPU even_odd_split requires save_noDW",
        )
        kv = v["voltage"]
        require(
            kv == -1 or any(abs(kv - nominal) <= 2 for nominal in (100, 200, 300)),
            "CPU dose weighting requires 100, 200 or 300 kV within 2 kV",
        )
    cap = v["max_io_threads"]
    local = v["patch_x"] > 2 and v["patch_y"] > 2
    d.update(
        io_threads=min(v["j"], cap) if cap > 0 else v["j"],
        local_fit_requested=local,
        required_check="Check STAR optics, gain, retained frames and exact EER group divisibility.",
    )
    # The positive flag only prints a diagnostic. The negative flag controls
    # the native member unless the near-unity threshold has already disabled it.
    inactive.add("early_binning")
    if not local:
        inactive.update(("patch_x", "patch_y"))
    if v["float16"]:
        d["execution_limit"] = "Half precision is lossy and cannot be published."


def _ctf(
    p: dict[str, Any], v: dict[str, Any], d: dict[str, Any], inactive: set[str]
) -> None:
    _ctf_ranges(v)
    ps = v["use_given_ps"]
    movie = v["do_movie_thon_rings"]
    join = v["only_make_star"]
    _needs(
        p,
        v["is_ctffind4"],
        "is_ctffind4",
        "do_phaseshift",
        "use_given_ps",
        "fast_search",
        "tilt_search",
        "do_movie_thon_rings",
        "j",
    )
    _needs(p, movie, "do_movie_thon_rings", "movie_rootname", "avg_movie_frames")
    _needs(p, ps, "use_given_ps", "extra_ice_stats")
    # CTFFIND4 _avrot.txt supplies ice density irrespective of the separate
    # hard-coded diagnostic-image bands (ctffind_runner.cpp:992–1084).
    _needs(p, v["is_ctffind4"], "is_ctffind4", "ice_min", "ice_max")
    _needs(
        p, v["do_phaseshift"], "do_phaseshift", "phase_min", "phase_max", "phase_step"
    )
    if not v["i"].endswith(".star"):
        require(
            not (ps or v["use_noDW"]),
            "supplied spectra and unweighted columns require STAR",
        )
        require(
            all(v[key] != -1 for key in ("angpix", "CS", "AmpCnst", "HT")),
            "non-STAR input requires angpix, CS, AmpCnst and HT",
        )
    d.update(
        engine="RELION log consolidation" if join else "external CTFFIND",
        dialect="4.1+" if v["is_ctffind4"] else "legacy",
        use_noDW=v["use_noDW"] and not ps,
        sampling_source="spectrum header" if ps else "STAR optics or angpix",
        thread_limit_forwarded=False,
    )
    # ctffind_runner.cpp:722–738 reads spectrum headers and omits the thread argument.
    inactive.add("j")
    if ps:
        inactive.update(("use_noDW", "Box", "angpix"))
    if join:
        inactive.update(
            (
                "ctffind_exe",
                "Box",
                "ResMin",
                "ResMax",
                "dFMin",
                "dFMax",
                "FStep",
                "dAst",
                "phase_min",
                "phase_max",
                "phase_step",
                "fast_search",
                "tilt_search",
                "localsearch_nominal_defocus",
                "exp_factor_dose",
                "ctfWin",
                "avg_movie_frames",
            )
        )
    elif v["do_phaseshift"]:
        d["phase_range_rad"] = [
            math.radians(v[k]) for k in ("phase_min", "phase_max", "phase_step")
        ]


def _align(
    p: dict[str, Any], v: dict[str, Any], d: dict[str, Any], inactive: set[str]
) -> None:
    modes = ("imod_fiducials", "imod_patchtrack", "aretomo2")
    require(
        sum(v[k] for k in modes) == 1,
        "choose one of imod_fiducials, imod_patchtrack or aretomo2",
    )
    at = v["aretomo2"]
    _needs(p, at, "aretomo2", "gpu", *(k for k in p if k.startswith("aretomo_")))
    _needs(p, not at, "an IMOD mode", "batchtomo_exe", "adoc_template")
    _needs(p, v["imod_fiducials"], "imod_fiducials", "fiducial_diameter")
    _needs(p, v["imod_patchtrack"], "imod_patchtrack", "patch_size", "patch_overlap")
    d.update(
        order="nominal tilt", engine="external AreTomo2" if at else "IMOD batchruntomo"
    )
    if not at:
        if v["imod_patchtrack"]:
            d["patch_overlap_fraction"] = v["patch_overlap"] / 100
        return
    reuse = v["aretomo_only_reconstruct"]
    volume = reuse or v["aretomo_reconstruct"]
    _needs(p, v["aretomo_ctf"], "aretomo_ctf", "aretomo_phaseshift")
    _needs(
        p, v["aretomo_tiltcorrect"], "aretomo_tiltcorrect", "aretomo_tiltcorrect_angle"
    )
    _needs(
        p,
        volume,
        "AreTomo reconstruction",
        "aretomo_OutBin",
        "aretomo_VolZ",
        "aretomo_sart",
    )
    _needs(
        p, v["aretomo_sart"], "aretomo_sart", "aretomo_sart_iter", "aretomo_sart_proj"
    )
    require(
        not volume or v["aretomo_VolZ"] > 0,
        "AreTomo reconstruction requires positive aretomo_VolZ",
    )
    d.update(
        aretomo_reconstruct=volume,
        align=not reuse,
        ctf=v["aretomo_ctf"],
        flip_volume=volume,
    )
    if volume:
        d["reconstruction"] = "SART" if v["aretomo_sart"] else "WBP"
    if reuse:
        d["required_check"] = (
            "Verify matching rigid ALN geometry and unchanged views before reuse."
        )
        inactive.add("tomogram_thickness")
    elif v["aretomo_tiltcorrect"]:
        angle = v["aretomo_tiltcorrect_angle"]
        d["tilt_offset_deg"] = angle if angle < 180 else "estimate"
    if v["aretomo_phaseshift"]:
        d["phase_search_deg"] = [90, 180]
    if v["aretomo_ctf"]:
        d["ctf_warning"] = (
            "With AreTomo2 1.1.2 this manager stores radians in a degree field. "
            "The 10 Å fit limit is a placeholder."
        )


def _reconstruct(
    p: dict[str, Any], v: dict[str, Any], d: dict[str, Any], inactive: set[str]
) -> None:
    _fields(p, "w", "h", "d", "o")
    require("t" in p or "i" in p, "supply t or an optimisation set i")
    multi = v["tn"] == "*"
    require(
        v["o"].endswith("/") or (multi and not v["only_do_unfinished"]),
        "supply an output directory ending in / for a named tomogram or resume",
    )
    _needs(p, multi, "all-series mode", "only_do_unfinished")
    _needs(p, v["do_proj"], "do_proj", "centre_proj", "thickness_proj")
    _needs(
        p,
        v["fourier"],
        "fourier",
        "skip_fourier_wiener",
        "ctf_intact_first_peak",
        "lambda",
    )
    d.update(
        engine="RELION CPU/OpenMP",
        tomograms_source="t" if v["t"] else "i",
        algorithm="Fourier inversion" if v["fourier"] else "real-space backprojection",
    )
    # The serial CPU finalizer never applies this metadata-only option.
    inactive.add("bfactor_per_edose")
    if v["do_proj"]:
        d["unclipped_slab_planes"] = 2 * (v["thickness_proj"] // 2) + 1
    if v["binned_angpix"] > 0:
        inactive.add("bin")
    else:
        require(not v["fourier"], "fourier requires positive binned_angpix")
        scale = v["bin"]
        dimensions = [v["w"] / scale + 0.5, v["h"] / scale + 0.5, v["d"] / scale]
        require(
            all(1 <= n < 2**31 for n in dimensions),
            "bin gives invalid native dimensions",
        )
        d["volume_xyz"] = [int(n) for n in dimensions]
        d["resample"] = abs(scale - 1) >= 0.01
        if not d["resample"]:
            inactive.add("Fc")
    if v["fourier"]:
        _needs(
            p,
            False,
            "real-space backprojection",
            "no_weight",
            "pre_weight",
            "Fc",
            "SNR",
            "skip_wiener",
            "keep_mean",
            "td",
            "tf",
            "x0",
            "y0",
            "z0",
        )
        d["image_source"] = (
            "full images" if v["skip_fourier_wiener"] else "per-view halves"
        )
        d["required_check"] = (
            "Verify per-view defocus U and V of at least 100 Å and the effective pitch."
        )
    else:
        d["zeroDC"] = not v["keep_mean"]
        d["image_source"] = (
            "per-view halves" if v["generate_split_tomograms"] else "full images"
        )
        _needs(p, d["wiener_division"], "active Wiener division", "SNR")


def _python(tool: str, p: dict[str, Any], v: dict[str, Any], d: dict[str, Any]) -> None:
    _fields(p, "output-directory")
    if tool == IMPORT:
        _fields(
            p,
            "tilt-image-movie-pattern",
            "mdoc-file-pattern",
            "nominal-tilt-axis-angle",
            "nominal-pixel-size",
            "voltage",
            "spherical-aberration",
            "amplitude-contrast",
            "optics-group-name",
        )
        source = next(
            (k for k in ("dose-per-tilt-image", "dose-per-movie-frame") if k in p), None
        )
        d.update(
            engine="RELION Python SerialEM",
            rlnTomoHand=-1 if v["invert-defocus-handedness"] else 1,
            image_column="rlnMicrographName"
            if v["images-are-motion-corrected"]
            else "rlnMicrographMovieName",
            dose_source=source or "MDOC ExposureDose inclusive cumulative sum or zero",
            order="DateTime",
        )
        if source is None:
            d["required_check"] = (
                "The importer includes the current exposure. Validate the physical prior before use."
            )
        return
    _fields(p, "tilt-series-star-file")
    d.update(order="nominal tilt", aggregate_star=v["tomogram-name"] is None)
    if tool == ARETOMO:
        d.update(
            engine="lil_aretomo to external AreTomo",
            local_alignments=False,
            output_pixel_size_A=20,
        )
    else:
        d["engine"] = "yet_another_imod_wrapper to IMOD"
        if tool == IMOD_FID:
            _fields(p, "nominal-fiducial-diameter-nanometers")
        else:
            _fields(p, "patch-size-nanometers", "patch-overlap-percentage")
            size = v["patch-size-nanometers"] * 10
            require(1 <= size < 2**31, "patch size outside whole Å range")
            d["patch_size_A"] = int(size)


def compile(settings: Settings) -> Invocation:
    """Render a complete typed manager command. No file or device discovery."""
    require(settings.package == "RELION", "expected RELION settings")
    draft = backend_settings.validate(settings)
    tool = draft.settings.tool
    p = draft.canonical
    d: dict[str, Any] = dict(draft.derived)
    v: dict[str, Any] = {**draft.defaults, **p, **d.get("native_float32", {})}
    inactive: set[str] = set()
    if tool in _CPP:
        program = _CPP[tool]
        argv: list[str] = []
        if tool != RECON:
            _fields(p, "i")
        if tool == MOTION:
            _motion(p, v, d, inactive)
        elif tool == CTF:
            _ctf(p, v, d, inactive)
        elif tool == ALIGN:
            _align(p, v, d, inactive)
        else:
            _reconstruct(p, v, d, inactive)
    else:
        _python(tool, p, v, d)
        program, command = tool.split()
        argv = [command]

    d["inactive"] = sorted(k for k in inactive.intersection(p) if p[k] is not False)
    transport = {}
    for key, value in sorted(p.items()):
        if value is False and tool in _CPP:
            transport[key] = "omitted_false"
            continue
        # The Typer flags have distinct negative spellings. Explicit false on
        # Optional[bool] must not silently revert to an unspecified value.
        switch = ("--no-" if value is False else "--") + key
        transport[key] = "argv"
        for item in value if isinstance(value, list) else [value]:
            argv.append(switch)
            if type(item) is not bool:
                argv.append(str(item))
    return Invocation(
        program=program,
        tool=tool,
        build=draft.settings.build,
        catalog_sha256=draft.catalog_sha256,
        canonical=p,
        defaults=draft.defaults,
        argv=tuple(argv),
        transport=transport,
        notes=draft.notes,
        derived=d,
    )
