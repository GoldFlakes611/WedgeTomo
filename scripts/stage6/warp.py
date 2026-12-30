"""Freeze the WarpTools and WarpWorker2 option inventory from local references.

Pass the unpacked source root for 9984e1ec as the sole positional argument.
Use the upstream tarball pinned in evidence/stage-4/G5/source.log. Only the
WarpTools, WarpWorker2 and WarpLib C# files are needed. No downloads or native
calls. Source and qualification inputs remain outside the release.
"""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
H0 = ROOT / "evidence/stage-5/H0"
WORKER_HELP = ROOT / "evidence/stage-6/6A/worker-help.txt"
CATALOG = ROOT / "src/wedgetomo/catalogs/warp.json"
REVISION = "9984e1ec1b825d5c9f87c6a104239ad63f0cae4e"
SOURCE_DIGEST = "c888ee6393f9e3f0af7356994f2b268b2a01aeead0bc1679b10b037d812c05b9"
WORKER = "WarpWorker2"
MANAGER = "WarpTools"
ENGINE = "WarpWorker2 with libNativeAcceleration"
ETOMO = "WarpWorker2 stack, IMOD batchruntomo and submfg align.com, WarpTools import"
TILT_IMPORT = "WarpLib/TiltSeries/TiltSeries.ImportAlignments.cs"
STACK = "WarpLib/TiltSeries/TiltSeries.StackTilts.cs"
EXTERNAL = "WarpWorker2/Commands/TomoExternal.cs"
FULL = "WarpLib/TiltSeries/TiltSeries.ReconstructFull.cs"
DATA = "WarpWorker2/DataLoading.cs"
OPTIONS = "WarpLib/OptionsWarp.cs"
EXPORT = "WarpLib/Movie/Movie.ExportMovie.cs"
PITCH = "Å/pixel"
DOSE = "e⁻/Å²"
TILT = "TOMOSTAR, ordered movie XML, averages and tilt metadata"
MOVIE = "Ordered movies and explicit gain, dose and sampling history"
DISTRIBUTION = "WarpTools/Commands/DistributedOptions.cs"
DELEGATED = ("ts_aretomo", "ts_aretomo3", "ts_etomo_fiducials", "ts_etomo_patches")
OUTSIDE = {
    "fs_boxnet_infer",
    "fs_boxnet_train",
    "fs_export_particles",
    "helpgpt",
    "threshold_picks",
    "ts_apply_denoiser",
    "ts_export_particles",
    "ts_peak_align",
    "ts_reconstruct_average",
    "ts_template_match",
}


@dataclass(frozen=True)
class Operation:
    inputs: str
    products: tuple[str, ...]
    compare: str
    engine: str = MANAGER
    overrides: tuple[str, ...] = ()
    references: tuple[str, ...] = ()


def delegate(name: str) -> Operation:
    if name.startswith("ts_aretomo"):
        at3 = name == "ts_aretomo3"
        package = "AreTomo3" if at3 else "AreTomo2"
        return Operation(
            TILT + " and " + package + " on PATH",
            ("selected .st and .rawtlt", "native alignment", "imported series XML"),
            "stack order, axis search, fitted shifts, exclusion mask and reloaded rays",
            f"WarpWorker2 stack, {package} alignment, WarpTools import",
            (
                "Forces VolZ 0, TiltCor 1 and DarkTol 0",
                "Cmd 1, Serial 1, ExtZ 0, CorrCTF 0 0, OutImod 2. The second correction operand and zero dark threshold are undocumented on AreTomo3 2.2.2. Omitted kV defaults to zero"
                if at3
                else "OutBin 0 and OutImod 1",
            ),
            (f"{EXTERNAL}:{'78-120' if at3 else '40-75'}",),
        )
    patch = name == "ts_etomo_patches"
    return Operation(
        TILT + " and IMOD batchruntomo and submfg on PATH",
        ("selected .st and .rawtlt", "IMOD tracks, XF and TLT", "imported series XML"),
        "directives, signed tracks, residuals, axis changes and imported transforms",
        ETOMO,
        (
            "Requests FilterRadius2 0.5, ExcludeCentralPeak 1, fixed magnification and tilt, robust whole-track fitting and no cross-validation. Verify the effective align.com",
            "Four correlation iterations, 0.8 overlap, LengthOfPieces −1"
            if patch
            else "Fiducial tracking method 0 and seeding method 1",
        ),
        (f"{EXTERNAL}:{'206-289' if patch else '123-203'}",),
    )


OPERATIONS = {
    "create_settings": Operation(
        "Raw data folder, unbinned calibration and output settings path",
        ("Warp .settings XML",),
        "saved dose sign, gain frame, pitch, dimensions and grouping",
    ),
    "change_selection": Operation(
        "Selected item metadata on a private copy",
        ("manual selection in XML",),
        "three-state decisions after reload",
    ),
    "move_data": Operation(
        "Previous metadata and relocated raw data",
        ("new settings", "rewritten XML"),
        "file associations and model identity after relocation",
    ),
    "filter_quality": Operation(
        "Series metadata with suitable QC estimates",
        ("filtered item list or QC histograms",),
        "filter population, ranges and counts against original XML",
    ),
    "fs_motion": Operation(
        MOVIE,
        (
            "XML trajectories",
            "motion_frameseries.settings",
            "optional aligned full and half averages",
        ),
        "frame shifts, dose attenuation, parity, pixel scale and amplitude",
        ENGINE,
    ),
    "fs_ctf": Operation(
        MOVIE,
        (
            "XML defocus, astigmatism, phase and fit resolution",
            "ctf_movies.settings",
            "spectra",
        ),
        "signed defocus, phase and spectral fits with independent frequencies",
        ENGINE,
    ),
    "fs_motion_and_ctf": Operation(
        MOVIE,
        (
            "coupled motion and CTF XML",
            "align_and_ctf_frameseries.settings",
            "spectra",
            "optional aligned averages",
        ),
        "motion, average identity, applied gain and CTF versus separate passes",
        ENGINE,
        ("Motion precedes optional export and CTF estimation in a single task",),
        ("WarpTools/Commands/Frameseries/MotionCTFFrameseries.cs:210-245",),
    ),
    "fs_export_micrographs": Operation(
        MOVIE + " and matching prior motion XML",
        ("re-exported aligned averages or halves", "export_movies.settings"),
        "unchanged trajectories, filtered pixels and parity sums",
        ENGINE,
    ),
    "ts_import": Operation(
        "MDOCs, matched XML and aligned averages",
        ("TOMOSTAR and item status",),
        "time order, tilt signs, prior doses and dropped views",
        overrides=(
            "Assigns prior exposure before culling, removes manually disabled views and writes angle-ordered rows to two decimals",
        ),
        references=(
            "WarpTools/Commands/Tiltseries/ImportTiltseries.cs:295-323,450-496",
        ),
    ),
    "ts_stack": Operation(
        TILT,
        ("selected .st", ".rawtlt", "thumbnails"),
        "selected sections, pitch and rounded angle order",
        ENGINE,
    ),
    "ts_import_alignments": Operation(
        TILT + " and existing IMOD or AreTomo alignment partners",
        ("reloaded tilt geometry and selection in XML",),
        "exact movie order, physical offsets, exclusions and signed coordinates after reload",
        "WarpTools and WarpLib, no external fit",
        (
            "Cut angles match within 0.2°. XF row count mismatch can reset enabled tilts before import",
        ),
        (f"{TILT_IMPORT}:33-43,89-120,176-198,248-249",),
    ),
    "ts_eval_model": Operation(
        TILT + " and 3D sample points",
        ("STAR with centered projections, orientation, defocus and enabled tilt IDs",),
        "off-center rays, compacted view IDs, Å and angle conversions",
        references=(
            "WarpTools/Commands/Tiltseries/EvaluateModelTiltseries.cs:120-225",
        ),
    ),
    "ts_autolevel": Operation(
        TILT + " and fitted alignment",
        ("updated tilt-series XML", "leveling diagnostics"),
        "inclination, signed coordinates and shifts before and after leveling",
        ENGINE,
        ("Loads available tilt masks during preparation",),
        (
            "WarpLib/TiltSeries/TiltSeries.AutoLevel.cs:19-36,514",
            "WarpWorker2/Commands/Tomo.cs:84-92",
        ),
    ),
    "ts_ctf": Operation(
        TILT + " and tilt geometry",
        (
            "series CTF and gradient hand in XML",
            "ctf_tiltseries.settings",
            "fit diagnostics",
        ),
        "principal underfocus, gradient direction, phase and fit residuals",
        ENGINE,
        references=("WarpTools/Commands/Tiltseries/CTFTiltseries.cs:65-112",),
    ),
    "ts_defocus_hand": Operation(
        TILT + " and optics",
        ("checked or modified defocus hand",),
        "signed defocus gradients and XML hand before and after reload",
    ),
    "ts_reconstruct": Operation(
        TILT + " and geometry, optics, dose and volume dimensions",
        (
            "CTF and dose corrected MRC16 volume",
            "optional halves, 3D CTF and deconvolution",
        ),
        "normalization, sign, mask handling, hand, lattice and held-out landmarks",
        ENGINE,
        (
            "Default normalization includes edge taper and bandpass. Existing masks are loaded independently of dont_mask",
        ),
        (f"{FULL}:40-90,164-182,313-379,539-553",),
    ),
    **{name: delegate(name) for name in DELEGATED},
    WORKER: Operation(
        "Manager queue and device allocation",
        ("per-item results", "worker logs"),
        "GPU identity, bounded lifetime, task completion and device trace",
        ENGINE,
    ),
    MANAGER: Operation(
        "Installed manager", ("command help or version",), "build identity"
    ),
}


@dataclass(frozen=True)
class Meaning:
    summary: str
    units: str = "dimensionless"
    kind: str = ""
    limits: str = ""
    requires: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()
    override: str = ""
    reference: str = ""
    minimum: int | None = None
    maximum: int | None = None
    arity: int | None = None
    coverage: str = "common"
    gap: str = ""


def path(summary: str, **kwargs: Any) -> Meaning:
    return Meaning(summary, "filesystem path", "path", **kwargs)


def advanced(summary: str, **kwargs: Any) -> Meaning:
    return Meaning(summary, coverage="advanced", **kwargs)


def one_of(actions: dict[str, str], reference: str) -> dict[str, Meaning]:
    return {
        name: Meaning(
            summary,
            requires=("Exactly one action",),
            excludes=tuple(k for k in actions if k != name),
            reference=reference,
        )
        for name, summary in actions.items()
    }


COMMON = {
    "settings": path(
        "Load the import and calibration settings. Supply the path even for previous.settings"
    ),
    "strict": advanced("Keep progress formatting consistent between commands"),
    "input_data": advanced(
        "Replace the settings file search with paths, wildcard patterns or text lists",
        units="paths",
        limits="Unique basenames. Relative overrides use the working directory",
        override="Warp sorts the resulting file list",
        reference="WarpTools/Commands/BaseOptions.cs:89-145",
    ),
    "input_data_recursive": advanced(
        "Search subdirectories when expanding an input pattern",
        requires=("input_data pattern and separate processing folder",),
        override="Disabled when output uses the raw data directory",
        reference="WarpTools/Commands/BaseOptions.cs:76-87,121-134",
    ),
    "input_processing": path(
        "Read existing results from a different processing directory",
        coverage="advanced",
        override="Also sets the output folder unless output_processing is explicit",
        reference="WarpTools/Commands/BaseOptions.cs:60-78",
    ),
    "output_processing": path(
        "Write results under a different processing directory",
        coverage="advanced",
        override="Takes precedence over input_processing and settings for output",
    ),
    "input_norawdata": advanced(
        "Discover XML metadata without locating the original files",
        limits="Raw data remain necessary for operations that read pixels. XML names do not identify tilt series",
        override="Explicit input_data takes precedence over XML discovery",
        reference="WarpTools/Commands/BaseOptions.cs:89-100",
    ),
    "device_list": Meaning(
        "Select zero-based local GPU indices",
        "device IDs",
        limits="Defaults to all visible GPUs. Require available distinct IDs",
        minimum=0,
        override="External workers choose their own device. Cluster allocation ignores the list",
        reference=f"{DISTRIBUTION}:82-121",
    ),
    "perdevice": Meaning(
        "Set local worker processes per GPU",
        "workers/GPU",
        minimum=1,
        override="External provisioning bypasses local process creation",
        reference=f"{DISTRIBUTION}:82-121",
    ),
    "task_dir": path(
        "Choose a private filesystem queue for this run",
        coverage="advanced",
        limits="Defaults to tasks under output processing. Never share an active queue",
        override="Clears the selected queue on setup",
        reference=f"{DISTRIBUTION}:130-140",
    ),
    "external_provisioner": Meaning(
        "Use an independently launched WarpWorker2 for queued work",
        requires=("Provisioned workers on the same queue",),
        excludes=("cluster_script",),
        override="Disables local spawning. Worker arguments determine device and concurrency",
        reference=f"{DISTRIBUTION}:107-121",
    ),
    "cluster_script": path(
        "Specify a scheduler job template",
        coverage="excluded",
        requires=("cluster_config", "pool_size"),
        excludes=("external_provisioner",),
        override="Switches to cluster provisioning and ignores device_list",
    ),
    "cluster_config": path(
        "Select the scheduler queue definition",
        coverage="excluded",
        requires=("cluster_script",),
    ),
    "pool_size": Meaning(
        "Set the number of scheduled worker jobs",
        "jobs",
        minimum=0,
        coverage="excluded",
        requires=("cluster_script",),
        limits="Default zero is inactive for local jobs. Positive in cluster mode",
        reference="WarpLib/Workers/Scheduling/ClusterProvisioner.cs:158-173",
    ),
    "cluster_var": Meaning(
        "Supply substitutions to a scheduler template",
        "key=value pairs",
        coverage="excluded",
        requires=("cluster_script",),
    ),
}


SETTINGS = {
    "output": path("Write a new Warp settings file"),
    "folder_processing": path(
        "Keep processed results separate from the raw data",
        limits="Defaults to the data folder when omitted",
        reference=f"{OPTIONS}:753-773",
    ),
    "folder_data": path(
        "Locate native data relative to the settings file or by absolute path",
        reference="WarpTools/Commands/CreateSettings.cs:240-260",
    ),
    "recursive": advanced(
        "Search below the raw data folder",
        requires=("folder_processing distinct from folder_data",),
        reference="WarpTools/Commands/CreateSettings.cs:90-99",
    ),
    "extension": Meaning(
        "Choose the input filename pattern", "glob", reference=f"{OPTIONS}:773"
    ),
    "angpix": Meaning(
        "Set the positive unbinned pitch. Native alternatives read an image or MDOC path or first wildcard match",
        PITCH,
        "float",
        limits="Greater than zero. Resolve and verify file-derived values before replay",
        reference="WarpTools/Commands/CreateSettings.cs:103-148",
    ),
    "bin": Meaning(
        "Set the base-two exponent for Fourier binning",
        "log₂ factor",
        limits="Finite including fractional exponents. Zero retains sampling",
        excludes=("bin_angpix",),
        reference=f"{OPTIONS}:963-989",
    ),
    "bin_angpix": Meaning(
        "Derive the binning exponent from target sampling",
        PITCH,
        limits="Greater than zero",
        requires=("angpix",),
        excludes=("bin",),
        override="Stores log₂(target pitch / unbinned pitch)",
        reference="WarpTools/Commands/CreateSettings.cs:149-156",
    ),
    "gain_path": path(
        "Load a gain image for raw frames",
        limits="Resolve relative to settings and verify availability, orientation and dimensions",
        override="Normalizes by mean, substitutes one at zero values and uses a multiplier",
        reference=f"{DATA}:10-28,70-106,159-168",
        gap="EER supersampling depends on gain width. Check rendered grid and gain orientation together",
    ),
    "defects_path": path(
        "Load a detector defect map for the same grid",
        coverage="advanced",
        override="Applies the gain orientation to the defect map",
        reference=f"{DATA}:31-49",
    ),
    "gain_flip_x": Meaning(
        "Reverse gain columns before transpose",
        requires=("Matching gain or defect map",),
        reference=f"{DATA}:10-46",
    ),
    "gain_flip_y": Meaning(
        "Reverse gain rows before transpose",
        requires=("Matching gain or defect map",),
        reference=f"{DATA}:10-46",
    ),
    "gain_transpose": Meaning(
        "Exchange gain axes after any flips",
        requires=("Matching gain or defect map",),
        reference=f"{DATA}:10-46",
    ),
    "exposure": Meaning(
        "Positive movie total, negative per-frame dose, zero for unweighted export",
        DOSE,
        override="Warp negates the CLI value in XML. A movie total is divided by the full frame count",
        reference=f"WarpTools/Commands/CreateSettings.cs:221 | {EXPORT}:204-216",
    ),
    "eer_ngroups": Meaning(
        "Positive counts groups. Negative counts raw frames per group",
        "groups or frames/group",
        limits="Nonzero. Require exact coverage of every raw frame",
        requires=("EER input",),
        override="eer_groupexposure takes priority. XML stores the negated count",
        reference=f"WarpTools/Commands/CreateSettings.cs:223-232,259-267 | {DATA}:85-97",
        gap="Integer division can drop terminal frames or change group count. Confirm exact divisibility and refuse any loss",
    ),
    "eer_groupexposure": Meaning(
        "Choose a positive dose per EER group",
        DOSE,
        limits="Greater than zero",
        requires=("EER input and positive total exposure",),
        override="Replaces eer_ngroups with ceil(exposure / eer_groupexposure)",
        reference="WarpTools/Commands/CreateSettings.cs:223-232",
        gap="Verify effective grouping and complete frame coverage before use",
    ),
    "tomo_dimensions": Meaning(
        "Specify full tomogram X, Y and Z, encoded XxYxZ",
        "unbinned pixels",
        "int_list",
        minimum=1,
        arity=3,
        reference=f"{OPTIONS}:1544-1568",
    ),
}

SELECTION = one_of(
    {
        "select": "Mark each item selected",
        "deselect": "Mark each item deselected",
        "null": "Clear the manual selection state",
        "invert": "Reverse manual selection while preserving unset states",
    },
    "WarpTools/Commands/General/ChangeSelection.cs:43-85",
)

HAND = one_of(
    {
        "check": "Evaluate defocus hand from local defocus gradients without changing it",
        "set_auto": "Estimate hand from local defocus and apply the mean correlation sign to all series",
        "set_flip": "Set inverted defocus hand on all series",
        "set_noflip": "Set noninverted defocus hand on all series",
        "set_switch": "Reverse each existing defocus hand independently",
    },
    "WarpTools/Commands/Tiltseries/DefocusHandTiltseries.cs:47-74,129-180",
)


def threshold(summary: str, units: str, **kwargs: Any) -> Meaning:
    return advanced(
        summary,
        units=units,
        limits="Inclusive lower bound or ordered lower and upper bounds. Omit to disable",
        **kwargs,
    )


QUALITY = {
    "histograms": Meaning(
        "Print distributions for the items passing any active ranges",
        requires=("Select histograms or output",),
        excludes=("output",),
        reference="WarpTools/Commands/General/FilterQuality.cs:75-79,325-329",
    ),
    "output": path(
        "Save a text list of matching series",
        requires=("Select histograms or output",),
        excludes=("histograms",),
        reference="WarpTools/Commands/General/FilterQuality.cs:75-79,485-491",
    ),
    "defocus": threshold("Filter by mean defocus", "µm"),
    "astigmatism": threshold(
        "Filter distance from the mean doubled-angle astigmatism vector",
        "standard deviations",
        minimum=0,
        override="Uses the population after defocus filtering",
        reference="WarpTools/Commands/General/FilterQuality.cs:347-390",
    ),
    "phase": threshold("Filter the fitted phase shift", "π radians"),
    "resolution": threshold(
        "Filter by positive CTF fit resolution",
        "Å",
        reference="WarpTools/Commands/General/FilterQuality.cs:126-140,405-416",
    ),
    "motion": threshold(
        "Filter mean motion in the initial third of each movie",
        "Å",
        requires=("Frame series",),
        minimum=0,
    ),
    "crap": threshold(
        "Filter the masked fraction in percent",
        "%",
        requires=("Frame series",),
        minimum=0,
        maximum=100,
    ),
    "particles": threshold(
        "Filter by count from existing particle records",
        "particles",
        requires=("particles_star",),
        minimum=0,
    ),
    "particles_star": advanced(
        "Specify the existing particle STAR tables for counts",
        units="paths or patterns",
    ),
    "ntilts": threshold(
        "Filter by enabled tilt count",
        "views",
        requires=("Tilt series",),
        minimum=0,
        gap="Defer. The pinned code compares both bounds as minima and prints the particles bound for a finite maximum",
        reference="WarpTools/Commands/General/FilterQuality.cs:467-480",
    ),
}

MOTION = {
    "range_min": Meaning(
        "Low-frequency end of the motion fit band",
        "Å",
        requires=("range_min > range_max > 0",),
        reference=f"{OPTIONS}:347-354",
    ),
    "range_max": Meaning(
        "High-frequency end of the motion fit band",
        "Å",
        requires=("Positive and below range_min in Å, at or above twice binned pitch",),
        reference=f"{OPTIONS}:347-354",
    ),
    "bfac": Meaning(
        "Frequency weighting for motion estimation",
        "Å²",
        limits="Finite. Negative values attenuate high frequencies",
    ),
    "grid": Meaning(
        "Request X, Y and temporal motion knots as XxYxZ",
        "knots",
        "int_list",
        limits="Omit for dose and field-of-view dependent sizing",
        minimum=1,
        arity=3,
        override="Global Z capped at frame count. Local XY capped by patch grid. Local Z is 1 for a single spatial cell, otherwise 4",
        reference="WarpLib/Movie/Movie.ProcessShift.cs:38-76",
    ),
}


def optics(tilt: bool = False) -> dict[str, Meaning]:
    low, high = ("range_low", "range_high") if tilt else ("range_min", "range_max")
    band = (
        f"{low} > {high} > 2 × binned pixel size"
        if tilt
        else f"{low} > {high} ≥ 2 × binned pixel size"
    )
    return {
        "window": Meaning(
            "Patch width for CTF estimation",
            "binned pixels",
            minimum=128 if tilt else 1,
            limits="Verify patch support at the requested sampling"
            if tilt
            else "Frame fitting extracts regions twice this width",
        ),
        low: Meaning(
            "Coarsest resolution for the CTF fit",
            "Å",
            requires=(band,),
            maximum=999 if tilt else None,
        ),
        high: Meaning(
            "Finest resolution for the CTF fit",
            "Å",
            requires=(band,),
            minimum=1 if tilt else None,
        ),
        "defocus_min": Meaning(
            "Lower signed defocus bound, positive for underfocus",
            "µm",
            requires=("defocus_min ≤ defocus_max",),
        ),
        "defocus_max": Meaning(
            "Upper signed defocus bound, positive for underfocus",
            "µm",
            requires=("defocus_min ≤ defocus_max",),
        ),
        "voltage": Meaning("Accelerating voltage", "kV", minimum=1),
        "cs": Meaning(
            "Spherical aberration coefficient",
            "mm",
            limits="Positive" if tilt else "Use the measured microscope value",
        ),
        "amplitude": Meaning(
            "Amplitude contrast fraction", "fraction", minimum=0, maximum=1
        ),
        "fit_phase": Meaning(
            "Allow phase-plate shift estimation",
            override="Fitted Warp phase uses fractions of π",
        ),
    }


def frame_ctf(coupled: bool) -> dict[str, Meaning]:
    command = "WarpTools/Commands/Frameseries/"
    return {
        **optics(),
        "grid": Meaning(
            "Set defocus grid XxYxZ with time last",
            "knots",
            "int_list",
            limits="Omit for automatic dose and field-of-view sizing, which can select experimental temporal fitting",
            minimum=1,
            arity=3,
            excludes=("use_sum with Z > 1",),
            override="XY capped by available spectra and Z by frame count. Phase grid is 1x1xZ",
            reference="WarpLib/Movie/Movie.ProcessCTF.cs:38-71",
            gap="Z > 1 is experimental and deferred. Pin Z = 1",
        ),
        "use_sum": Meaning(
            "Fit the spectrum of the aligned average",
            requires=("Verified single corrected average",),
            excludes=("grid with Z > 1",),
            override="Checks the average at queue construction before export. Only a pre-existing average schedules a reload with gain disabled"
            if coupled
            else "A missing average falls back to raw frames. Gain correction remains active when loading the average",
            reference=command
            + (
                "MotionCTFFrameseries.cs:175-176,231-245"
                if coupled
                else "CTFFrameseries.cs:103-104,131-149"
            ),
            gap="Require direct verification of the actual fitted image and correction count",
        ),
    }


def exports(*, standalone: bool = False) -> dict[str, Meaning]:
    condition = ("At least one of averages or average_halves",) if standalone else ()
    return {
        "averages": Meaning(
            "Write one aligned image per movie",
            requires=condition,
            reference=f"{EXPORT}:204-226",
        ),
        "average_halves": Meaning(
            "Write separate aligned even and odd frame sums",
            requires=condition + ("Both frame parities present",),
            override="Parity starts at zero after skips. Dose weighting retains the original frame index",
            reference=f"{EXPORT}:43-46,192-216,256",
        ),
        "skip_first": Meaning(
            "Omit leading frames at export only",
            "frames",
            minimum=0,
            requires=("Export enabled and skip_first + skip_last < frame count",),
            reference=f"{EXPORT}:43-44",
        ),
        "skip_last": Meaning(
            "Omit trailing frames at export only",
            "frames",
            minimum=0,
            requires=("Export enabled and skip_first + skip_last < frame count",),
            reference=f"{EXPORT}:43-44",
        ),
    }


THUMBNAIL = advanced(
    "Set the thumbnail long edge",
    units="pixels",
    minimum=2,
    limits="Even size",
    requires=("averages",),
)
IMPORT_TILTS = {
    "mdocs": path("Read MDOC files with unique view indices and timestamps"),
    "pattern": advanced("Select MDOC files by name", units="glob"),
    "exclude_pattern": advanced(
        "Reject paths containing this string, ignoring case",
        units="substring",
        override="Applied after pattern matching",
        reference="WarpTools/Commands/Tiltseries/ImportTiltseries.cs:106-111",
    ),
    "frameseries": path("Match processed movie XML and aligned averages by name"),
    "tilt_exposure": Meaning(
        "Uniform exposure for each acquisition",
        DOSE,
        limits="Greater than zero",
        override="Replaces dose with time rank × exposure before exclusions",
    ),
    "dont_invert": Meaning(
        "Keep the input tilt sign",
        override="Otherwise reverses the corrected tilt sign at output",
    ),
    "override_axis": Meaning(
        "Replace the per-view tilt axis",
        "degrees",
        override="Takes precedence over MDOC axes",
    ),
    "auto_zero": Meaning(
        "Subtract the tilt with the largest sampled median intensity among the ten closest to zero",
        excludes=("tilt_offset",),
        reference="WarpTools/Commands/Tiltseries/ImportTiltseries.cs:335-361",
    ),
    "tilt_offset": Meaning(
        "Subtract a fixed pre-tilt before output sign conversion",
        "degrees",
        excludes=("auto_zero",),
    ),
    "max_tilt": Meaning(
        "Limit absolute tilt before recentering",
        "degrees",
        minimum=1,
        override="Threshold includes 0.05° slack",
    ),
    "min_intensity": Meaning(
        "Threshold the sampled median relative to the reference intensity and tilt cosine",
        "fraction",
        minimum=0,
        override="Uses a 0.999 factor and retains a contiguous range around the reference tilt",
        reference="WarpTools/Commands/Tiltseries/ImportTiltseries.cs:335-384",
    ),
    "max_mask": Meaning(
        "Exclude images above the masked fraction limit",
        "fraction",
        minimum=0,
        maximum=1,
        requires=("Mask estimates for active filtering",),
    ),
    "min_ntilts": Meaning(
        "Reject a series with too few views after filtering", "views", minimum=1
    ),
    "output": path("Write per-series TOMOSTAR data and an item inventory"),
}


FOV = Meaning(
    "Disable views below the required field-of-view fraction",
    "fraction",
    minimum=0,
    maximum=1,
    override="Zero disables this filter. Other exclusions can still apply",
    reference=f"{TILT_IMPORT}:206-249",
)
TILT_PITCH = Meaning(
    "Set target sampling for tilt images",
    PITCH,
    limits="Defaults to the settings pitch after binning. Cannot be finer",
)
STACK_SETTINGS = {
    "angpix": TILT_PITCH,
    "mask": Meaning(
        "Replace masked pixels before stacking",
        requires=("Available matching masks",),
        reference=f"{STACK}:19-28",
    ),
    "thumbnails": advanced(
        "Request per-view thumbnail images",
        reference=f"{STACK}:44-57",
        gap="Pinned stack writer emits PNGs even when the switch is absent. Verify actual files",
    ),
}
AXIS = Meaning(
    "Override the initial tilt axis",
    "degrees",
    limits="Default uses mean direction for up to three series and geometric median direction above three",
)
ALIGN = {
    **STACK_SETTINGS,
    "min_fov": FOV,
    "delete_intermediate": advanced(
        "Request cleanup of intermediate alignment files",
        limits="Native removal can delete the alignment evidence. Use private scratch only",
        gap="Do not discard native files required for provenance",
    ),
}
IMOD = {
    **ALIGN,
    "initial_axis": AXIS,
    "do_axis_search": Meaning(
        "Estimate the axis across this dataset",
        override="Runs a second fit with the aggregate axis held fixed. The patch wrapper requests tracking again. The fiducial wrapper reuses tracks",
        reference="WarpTools/Commands/Tiltseries/EtomoPatchTrackTiltseries.cs:155-176 | WarpTools/Commands/Tiltseries/EtomoFiducialsTiltseries.cs:154-175",
    ),
}


def at(new: bool) -> dict[str, Meaning]:
    return {
        **ALIGN,
        "exe": path("Select the executable on PATH for this AreTomo generation"),
        "alignz": Meaning(
            "Specify sample thickness for the alignment volume",
            "Å",
            minimum=0 if new else 1,
            limits="Zero requests automatic estimation"
            if new
            else "Positive integer required for AreTomo2",
            override="Rounds thickness divided by stack pitch to binned pixels, with midpoint ties going to the even integer",
        ),
        "patches": Meaning(
            "Local alignment patches in X,Y"
            if new
            else "Local alignment patches in XxY",
            "patches",
            "int_list",
            minimum=0,
            arity=2,
            limits="Use a comma separator for AreTomo3"
            if new
            else "Use x as separator for AreTomo2. The default 0x0 requests no patches",
        ),
        "axis": AXIS,
        "axis_iter": Meaning(
            "Number of axis refinement passes before a fixed-axis run",
            "passes",
            minimum=0,
            override="Updates the axis between fits and always runs the final pass on every series",
        ),
        "axis_batch": advanced(
            "Number of initial series for each refinement",
            units="series",
            minimum=0,
            limits="Zero uses all series",
            requires=("axis_iter > 0 for a reduced subset",),
        ),
    }


RECONSTRUCT = {
    "angpix": Meaning(
        "Select isotropic output voxel spacing",
        "Å/voxel",
        limits="Greater than zero",
        override="Each dimension is rounded to an even voxel count",
        reference=f"{FULL}:38-40",
    ),
    "halfmap_frames": Meaning(
        "Reconstruct two volumes from frame halves",
        requires=("average_halves outputs for all views",),
        excludes=("halfmap_tilts",),
        reference=f"{FULL}:250-254",
    ),
    "halfmap_tilts": Meaning(
        "Reconstruct two volumes split by view-index parity",
        excludes=("halfmap_frames",),
        reference=f"{FULL}:244-246",
    ),
    "deconv": Meaning(
        "Also deconvolve full and any half volumes", reference=f"{FULL}:420-470"
    ),
    "deconv_strength": advanced("Set deconvolution strength", requires=("deconv",)),
    "deconv_falloff": advanced("Set deconvolution falloff", requires=("deconv",)),
    "deconv_highpass": advanced(
        "Set the deconvolution high-pass length",
        units="Å",
        minimum=10,
        requires=("deconv",),
    ),
    "keep_full_voxels": advanced(
        "Zero voxels with incomplete projected coverage", reference=f"{FULL}:483-538"
    ),
    "dont_invert": Meaning(
        "Preserve input contrast sign", override="Default inverts tilt contrast"
    ),
    "dont_normalize": Meaning(
        "Disable the tilt normalization branch",
        override="Also bypasses the edge taper and bandpass in that branch",
    ),
    "dont_mask": Meaning(
        "Request no per-tilt mask replacement",
        gap="NoMask is declared but not forwarded. No support for suppressing an available mask. Stage 4 uses mask-free inputs",
        reference="WarpTools/Commands/Tiltseries/ReconstructTiltseries.cs:50-51,102-123",
    ),
    "dont_overwrite": advanced(
        "Skip a reconstruction with an existing primary output",
        limits="Use fresh outputs to avoid accepting stale data",
        reference=f"{FULL}:31-33",
    ),
    "subvolume_size": Meaning(
        "Set the local reconstruction box edge", "pixels", minimum=16
    ),
    "subvolume_padding": Meaning(
        "Set subvolume padding",
        "factor",
        minimum=1,
        override="Padded edge is twice the subvolume size times this factor",
    ),
}


def prefix(name: str, options: dict[str, Meaning]) -> dict[str, Meaning]:
    return {name + key: value for key, value in options.items()}


DIAGNOSTICS = {
    "help": advanced("Display the available commands or options"),
    "version": advanced("Display build information"),
}
SPECIFIC: dict[str, dict[str, Meaning]] = {
    "create_settings": SETTINGS,
    "change_selection": SELECTION,
    "move_data": {
        "to": path("Select the new root of the raw data"),
        "new_settings": path(
            "Write a separate settings file with the revised data location"
        ),
    },
    "filter_quality": QUALITY,
    "fs_motion": {**MOTION, **exports()},
    "fs_ctf": frame_ctf(False),
    "fs_motion_and_ctf": {
        **prefix("m_", MOTION),
        **prefix("c_", frame_ctf(True)),
        **prefix("out_", {**exports(), "thumbnails": THUMBNAIL}),
    },
    "fs_export_micrographs": {
        **exports(standalone=True),
        "thumbnails": THUMBNAIL,
        "bin_angpix": Meaning(
            "Resample exported images to this pitch",
            PITCH,
            limits="Positive. Omit to retain settings pitch",
            override="Sets the export binning exponent from the original pitch",
        ),
        "highpass": advanced(
            "Apply a high-pass filter during export",
            units="Å",
            limits="Only positive values activate this filter",
        ),
    },
    "ts_import": IMPORT_TILTS,
    "ts_stack": STACK_SETTINGS,
    "ts_import_alignments": {
        "alignments": path("Find an existing alignment directory for each series"),
        "alignment_angpix": Meaning(
            "Set the pitch of the images used in the fit",
            PITCH,
            limits="Greater than zero",
            override="Scales fitted pixel displacements to Å exactly once",
        ),
        "min_fov": FOV,
    },
    "ts_aretomo": at(False),
    "ts_aretomo3": at(True),
    "ts_etomo_fiducials": {
        **IMOD,
        "fiducial_size": Meaning(
            "Set the gold bead diameter", "nm", limits="Positive diameter"
        ),
        "n_beads_target": Meaning(
            "Target count passed to IMOD autofidseed",
            "beads",
            minimum=1,
            limits="Warp accepts a real value. Require whole beads for IMOD",
        ),
    },
    "ts_etomo_patches": {
        **IMOD,
        "patch_size": Meaning(
            "Set the square tracking patch width",
            "Å",
            limits="Positive. Must produce a usable patch after truncation",
            override="Truncates patch width divided by stack pitch to whole pixels",
        ),
    },
    "ts_autolevel": {
        "angpix": TILT_PITCH,
        "patch_size": Meaning(
            "Choose a sample leveling region width",
            "Å",
            minimum=80,
            override="Uses an even region of at least 16 binned pixels",
        ),
    },
    "ts_ctf": {
        **optics(tilt=True),
        "auto_hand": Meaning(
            "Number of series to estimate gradient hand before fitting the dataset",
            "series",
            minimum=0,
            limits="Zero keeps the current hand",
            requires=(
                "For nonzero count, common initial hand and spatially resolved movie defocus",
            ),
            override="Fits the initial subset, checks correlation, then fits all series",
            reference="WarpTools/Commands/Tiltseries/CTFTiltseries.cs:147-184,232-271",
        ),
    },
    "ts_defocus_hand": HAND,
    "ts_eval_model": {
        "input_star": path(
            "Read centered XYZ coordinates in Å from STAR",
            excludes=("grid_extent", "grid_dims"),
        ),
        "grid_extent": Meaning(
            "Sample a regular volume with extent XxYxZ",
            "Å",
            "int_list",
            minimum=0,
            arity=3,
            requires=("grid_dims",),
            excludes=("input_star",),
        ),
        "grid_dims": Meaning(
            "Specify XxYxZ sample counts",
            "points",
            "int_list",
            minimum=1,
            arity=3,
            requires=("grid_extent",),
            excludes=("input_star",),
            override="Spacing uses integer extent / max(1, count − 1). A singleton samples the low edge",
            reference="WarpTools/Commands/Tiltseries/EvaluateModelTiltseries.cs:121-134",
            gap="Use input_star for spans not divisible by the interval count or nonzero spans on singleton axes",
        ),
        "output": path(
            "Write one STAR per series",
            requires=("Writable output directory",),
        ),
    },
    "ts_reconstruct": RECONSTRUCT,
    MANAGER: DIAGNOSTICS,
    WORKER: {
        **DIAGNOSTICS,
        "device": Meaning(
            "Pin a visible GPU for the worker",
            "device ID",
            minimum=0,
            limits="Must identify a visible GPU",
            override="Native worker takes the index modulo visible device count. Verify physical device independently",
            reference="WarpWorker2/WorkerProcess.cs:119-127",
        ),
        "queue-dir": path("Use the manager's private task queue"),
        "log-dir": path(
            "Write one log per task", limits="Defaults to logs under queue-dir"
        ),
        "stages": advanced(
            "Restrict task claims by queue stage",
            units="stage names",
            limits="Defaults to all stages",
        ),
        "worker-id": advanced(
            "Set a unique worker name",
            units="identifier",
            limits="Defaults to a name derived from PID and GPU",
        ),
        "silent": advanced(
            "Suppress console output",
            override="The virtual console is silenced unconditionally during task logging",
            gap="The worker assigns the field without a separate consumer",
            reference="WarpWorker2/WorkerProcess.cs:117-148",
        ),
        "mock": Meaning("Use simulated handlers without GPU work", coverage="excluded"),
        "debug": Meaning(
            "Keep the worker running after heartbeat stalls", coverage="excluded"
        ),
        "debug_attach": Meaning("Attach an interactive debugger", coverage="excluded"),
        "persistent": Meaning(
            "Poll an empty queue for future tasks", coverage="excluded"
        ),
    },
}


@dataclass(frozen=True)
class Declaration:
    kind: str
    default: Any
    required: bool
    aliases: list[str]
    citation: str


_DECL = re.compile(
    r"""\[Option\((?:'(?P<alias>.)',\s*)?"(?P<name>[^"]+)"(?P<args>.*?)\)\]\s*public\s+(?P<type>[\w?<>]+)\s+\w+\s*\{""",
    re.DOTALL,
)
NATIVE_KIND = {
    "IEnumerable<int>": "int_list",
    "IEnumerable<double>": "float_list",
    "IEnumerable<string>": "str_list",
    "bool": "flag",
    "string": "str",
    "int": "int",
    "double": "float",
}


def checked(path: Path, expected: str) -> str:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(
            f"Changed input {path}. Review this reference before regenerating"
        )
    return data.decode("utf-8-sig")


def declarations(file: Path, source: Path) -> dict[str, Declaration]:
    text = file.read_text(encoding="utf-8-sig")
    fields: dict[str, Declaration] = {}
    for match in _DECL.finditer(text):
        args = match["args"].split("HelpText")[0]
        value = re.search(r'Default\s*=\s*("[^"]*"|[\w.-]+)', args)
        default = json.loads(value[1]) if value else None
        native = match["type"]
        required = "Required = true" in args
        if native == "bool":
            default = False
        elif default is None and not required and native == "int":
            default = 0
        name = match["name"]
        if name in fields:
            raise ValueError(f"Duplicated declaration {file} {name}")
        line = text.count("\n", 0, match.start()) + 1
        fields[name] = Declaration(
            NATIVE_KIND[native.removesuffix("?")],
            default,
            required,
            [match["alias"]] if match["alias"] else [],
            f"{file.relative_to(source)}:{line}",
        )
    return fields


def command_sources(source: Path) -> dict[str, dict[str, Declaration]]:
    """Verify the pinned subset, including inherited import and worker options."""
    digest = hashlib.sha256()
    paths = sorted(
        p
        for folder in (MANAGER, WORKER, "WarpLib")
        for p in (source / folder).rglob("*.cs")
    )
    for p in paths:
        digest.update(
            str(p.relative_to(source)).encode()
            + b"\0"
            + hashlib.sha256(p.read_bytes()).digest()
        )
    if digest.hexdigest() != SOURCE_DIGEST:
        raise ValueError(f"Expected the three C# source trees from {REVISION}")
    directory = source / MANAGER / "Commands"
    base = declarations(directory / "BaseOptions.cs", source)
    distributed = declarations(directory / "DistributedOptions.cs", source)
    available = {}
    for file in sorted(directory.rglob("*.cs")):
        text = file.read_text(encoding="utf-8-sig")
        verb = re.search(r'\[Verb\("(\w+)"', text)
        if not verb or verb[1] in OUTSIDE:
            continue
        fields = declarations(file, source)
        parent = re.search(r"\bclass \w+Options\s*:\s*(\w+)", text)
        if parent:
            fields.update(base)
            if parent[1] == "DistributedOptions":
                fields.update(distributed)
            elif parent[1] != "BaseOptions":
                raise ValueError(f"Unknown inheritance {file}")
        if set(fields) != set(SPECIFIC[verb[1]]) | (set(COMMON) & set(fields)):
            raise ValueError(f"Unreconciled option in {file}")
        available[verb[1]] = fields
    informational = {
        name: Declaration(
            "flag",
            False,
            False,
            [],
            "WarpLib/Tools/CommandLineParserHelper.cs:24-37,53-75",
        )
        for name in DIAGNOSTICS
    }
    available[MANAGER] = informational
    available[WORKER] = {
        **declarations(source / WORKER / "OptionsCLI.cs", source),
        **informational,
    }
    return available


def evidence(
    index: dict[str, Any], fields: dict[str, dict[str, Declaration]]
) -> dict[tuple[str, str], tuple[list[str], str]]:
    names: dict[tuple[str, str], tuple[list[str], str]] = {}
    menu = checked(
        H0 / "help/warp.txt",
        "14dcbd7f3b7078a47eeed00296b9569b1d1f4832bf8e99ff0f96adeea78625d5",
    )
    tools = set(re.findall(r"^([a-z_]\w*) +", menu, re.MULTILINE))
    if tools != (set(fields) - {MANAGER, WORKER}) | OUTSIDE:
        raise ValueError(f"Tool list changed: {tools}")
    for name in DIAGNOSTICS:
        names[MANAGER, name] = (["diagnostics"], "WarpTools/warp.txt:1-4")
    for tool in sorted(tools - OUTSIDE):
        ref = f"WarpTools/{tool}.txt"
        help_text = checked(H0 / f"help/{tool}.txt", index["sources"][ref])
        switches = set(re.findall(r"^(?:-\w, +)?--(\w[\w-]*)", help_text, re.MULTILINE))
        if switches != set(fields[tool]):
            raise ValueError(f"Help and source disagree on {tool}")
    for item in index["options"]:
        if item["package"] != MANAGER:
            continue
        key = item["tool"], item["option"]
        if fields[key[0]][key[1]].aliases != item["aliases"]:
            raise ValueError(f"Alias changed for {key}")
        first = item["evidence"][0]
        names[key] = item["roles"], f"{first['source']}:{first['line']}"
    worker = checked(
        WORKER_HELP, "a18ddf4a6fb9b27040b90464ff9ae52744797b0c5429c727a1f89f3662e99995"
    )
    for n, line in enumerate(worker.splitlines(), 1):
        option = re.match(r"^  (?:-(\w), +)?--(\w[\w-]*) ", line)
        if option:
            alias, name = option.groups()
            if fields[WORKER][name].aliases != ([alias] if alias else []):
                raise ValueError(f"Worker alias changed for {name}")
            names[WORKER, name] = (
                ["diagnostics" if name in DIAGNOSTICS else "execution"],
                f"evidence/stage-6/6A/worker-help.txt:{n}",
            )
    if set(names) != {(tool, k) for tool, records in fields.items() for k in records}:
        raise ValueError("Unmatched H0, source or help entry")
    return names


def observations(
    fields: dict[str, dict[str, Declaration]], documents: dict[str, dict[str, Any]]
) -> dict[tuple[str, str], dict[str, str]]:
    """Record each distinct native argument with its original H0 command pointer."""
    result: dict[tuple[str, str], dict[str, str]] = {}
    for study, doc in documents.items():
        for i, entry in enumerate(doc["executions"]):
            for j, command in enumerate(entry["execution"]["commands"]):
                if command["program"] not in (MANAGER, WORKER):
                    continue
                arguments = command["arguments"]
                tool = WORKER if command["program"] == WORKER else arguments[0]
                args = iter(arguments if tool == WORKER else arguments[1:])
                for spelling in args:
                    key = spelling.lstrip("-")
                    name = next(
                        k
                        for k, d in fields[tool].items()
                        if k == key or key in d.aliases
                    )
                    value = "on" if fields[tool][name].kind == "flag" else next(args)
                    path = f"evidence/stage-5/H0/{study}-index.json#/executions/{i}/execution/commands/{j}"
                    result.setdefault((tool, name), {}).setdefault(value, path)
    return result


def resources(tool: str) -> list[str]:
    if tool == MANAGER:
        return ["CPU"]
    memory = {
        "fs_motion": "H0 motion profile 3072 MiB RAM and 4096 MiB VRAM",
        "fs_ctf": "H0 CTF profile 2048 MiB RAM and 2048 MiB VRAM",
        "ts_reconstruct": "H0 reconstruction 3072 MiB RAM and 3072 MiB VRAM",
        "ts_import_alignments": "H0 import profile 1024 MiB RAM",
    }
    values = ["CPU and private scratch"]
    if tool == WORKER or tool in DELEGATED or OPERATIONS[tool].engine == ENGINE:
        values.extend(["WarpWorker2 queue", "CUDA device for worker tasks"])
        if tool in DELEGATED:
            values.append("Separate native alignment process")
    if tool in memory:
        values.append(memory[tool])
    return values


def describe(
    tool: str,
    name: str,
    definition: Declaration,
    roles: list[str],
    location: str,
    recorded: dict[str, str],
) -> dict[str, Any]:
    op = OPERATIONS[tool]
    spec = SPECIFIC[tool].get(name) or COMMON[name]
    kind = spec.kind or definition.kind
    default = definition.default
    if tool == "create_settings":
        default = {
            "extension": "*.mrc",
            "bin": 0,
            "tomo_dimensions": [3712, 3712, 1400],
        }.get(name, default)
    if name == "patches":
        default = [4, 4] if tool == "ts_aretomo3" else [0, 0]
    required = list(spec.requires)
    required_by_writer = tool == "ts_eval_model" and name == "output"
    if definition.required or required_by_writer:
        required.insert(0, "Required")
    if name in {"check", "set_auto"}:
        required.append(
            "Local per-movie defocus estimates and nonzero mean gradient correlation"
        )
    if tool == "fs_motion_and_ctf":
        # Reused scientific constraints must name the actual coupled switches.
        lookup = {
            **{key: "m_" + key for key in MOTION},
            **{key: "c_" + key for key in frame_ctf(True)},
            **{
                key: "out_" + key
                for key in ("skip_first", "skip_last", "averages", "average_halves")
            },
        }
        if name.startswith("m_"):
            lookup.update({key: "m_" + key for key in MOTION})

        def mapped(text: str) -> str:
            return re.sub(
                r"\b\w+\b", lambda match: lookup.get(match[0], match[0]), text
            )

        required = [mapped(x) for x in required]
        conflicts = [mapped(x) for x in spec.excludes]
    else:
        conflicts = list(spec.excludes)
    limits = []
    if required_by_writer:
        limits.append(
            "The parser accepts omission, but the writer needs an explicit path"
        )
    elif definition.required:
        limits.append("Required with no default")
    elif default is None:
        limits.append("Optional with no fixed value")
    if spec.limits:
        limits.append(spec.limits)
    if not limits:
        limits.append(
            {
                "flag": "Omit or enable",
                "float": "Finite value",
                "int": "Integer",
                "int_list": "Integer list",
                "str": "Text",
            }.get(kind, "Use the documented type")
        )
    references = [location, definition.citation, *op.references]
    if spec.reference:
        references.extend(spec.reference.split(" | "))
    if tool in (*DELEGATED, "ts_stack"):
        references.append(f"{STACK}:12-57")
    if tool in DELEGATED:
        references.append(f"{TILT_IMPORT}:33-43,89-120,176-198,248-249")
    if required_by_writer:
        references.append("WarpTools/Commands/Tiltseries/EvaluateModelTiltseries.cs:98")
    support = "Pinned parser binding verified. Scientific results require operation-specific evidence"
    if spec.coverage != "excluded":
        references.append(
            f"evidence/stage-6/6D/warp-delivery/parse2.json#/register/{tool}.{name}"
        )
    checks = f"Compare direct and adapted {op.compare}. Exercise defaults, a changed value, interactions, bounds and reload"
    if recorded:
        support += ". Observed in H0 at " + ", ".join(recorded) + " only"
        references.extend(recorded.values())
    if spec.coverage == "advanced":
        checks = f"Verify typed CLI and configuration mapping and native delivery. Check {op.compare} on a representative profile"
    elif spec.coverage == "excluded":
        support = (
            "Cluster execution is outside this release"
            if tool != WORKER
            else "Online, debug and mock worker modes cannot establish this local execution profile"
        )
        checks = "Keep out of local execution and support claims"
    if name == "strict" and tool in ("ts_import", "filter_quality"):
        support += ". No active formatting branch for this verb in this build"
    if name == "input_norawdata" and tool.startswith(("fs_", "ts_")):
        support += ". Parser delivery with explicit inputs only. XML-only discovery is unavailable for this operation"
    if spec.gap:
        support += ". " + spec.gap
    item: dict[str, Any] = dict(
        package=MANAGER,
        build="2.0.0dev41",
        tool=tool,
        engine=op.engine,
        option=name,
        aliases=definition.aliases,
        roles=roles,
        kind=kind,
        default=default,
        summary=spec.summary,
        units=spec.units,
        coverage=spec.coverage,
        limits=". ".join(limits),
        checks=checks,
        evidence=references,
        dependencies=[op.inputs, *required],
        exclusions=conflicts,
        overrides=[*op.overrides, *([spec.override] if spec.override else [])],
        products=list(op.products),
        resources=resources(tool),
        support=support,
    )
    for attr in ("minimum", "maximum", "arity"):
        if (value := getattr(spec, attr)) is not None:
            item[attr] = value
    if tool == WORKER and name in DIAGNOSTICS:
        item.update(
            engine=WORKER,
            dependencies=["Installed worker"],
            products=["Worker help or version"],
            resources=["CPU"],
            checks="Compare worker help and version with the pinned executable",
        )
    if tool == WORKER and name == "mock":
        item.update(
            engine="WarpWorker2 mock",
            dependencies=["Disposable queue"],
            products=["Simulated task status"],
            resources=["CPU"],
        )
    if name == "cluster_var":
        item["repeatable"] = True
    return item


def catalogue(source: Path) -> list[dict[str, Any]]:
    fields = command_sources(source)
    docs = {
        name: json.loads(checked(H0 / f"{name}-index.json", digest))
        for name, digest in {
            "geometry": "3bfb3c8b0f4d8a6852bcb7e06375bd6404734780e88bb9b635e73bad04090fae",
            "mixed": "59e330ceae99a6079ca0b20a203fefe13524b1e59223484a8639ee0fd727f59f",
        }.items()
    }
    locations = evidence(docs["geometry"], fields)
    commands = observations(fields, docs)
    return [
        describe(
            tool,
            name,
            fields[tool][name],
            *locations[(tool, name)],
            commands.get((tool, name), {}),
        )
        for tool, name in sorted(locations)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--write", action="store_true", help="Replace the generated catalog"
    )
    args = parser.parse_args()
    rows = catalogue(args.source)
    encoded = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    if args.write:
        CATALOG.write_text(encoded, encoding="utf-8")
    elif encoded != CATALOG.read_text(encoding="utf-8"):
        raise SystemExit("Warp catalog differs from current sources")
    print(len(rows), "Warp options", hashlib.sha256(encoded.encode()).hexdigest())
