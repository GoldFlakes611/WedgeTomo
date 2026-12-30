"""WarpTools 2.0.0dev41 and WarpWorker2 argument boundaries, without execution.

The parser accepts scientific settings that the consumer can override or ignore.
Keep the user's values, omitted defaults and predictions separate. Verification of
the settings file, actual frames, installed engines and worker belongs to a job.
"""

import math
import os
from decimal import Decimal
from typing import Any, Literal

from pydantic import JsonValue

from . import backend_settings
from .backend_settings import Settings
from .geometry import require
from .measured import Record, Sha


class Invocation(Record):
    format: Literal["wedge.warp-invocation/1"] = "wedge.warp-invocation/1"
    program: Literal["WarpTools", "WarpWorker2"]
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


_ROOTS = ("WarpTools", "WarpWorker2")
_AT = ("ts_aretomo", "ts_aretomo3")
_ETOMO = ("ts_etomo_fiducials", "ts_etomo_patches")
_STACK = (*_AT, *_ETOMO, "ts_stack")
_GRID = ("grid", "m_grid", "c_grid", "grid_dims", "grid_extent", "tomo_dimensions")
_QUALITY = (
    "astigmatism",
    "crap",
    "defocus",
    "motion",
    "ntilts",
    "particles",
    "phase",
    "resolution",
)
_ACTIONS = {
    "change_selection": ("select", "deselect", "null", "invert"),
    "ts_defocus_hand": ("check", "set_auto", "set_flip", "set_noflip", "set_switch"),
    "filter_quality": ("output", "histograms"),
}
_INT_MAX = 2**31 - 1
_DECIMAL_MAX = 2**96 - 1


def _arguments(values: dict[str, Any]) -> None:
    for key, value in values.items():
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, str):
                require(
                    not item.startswith("-"),
                    f"{key} would be read as a switch. Prefix a relative path with ./",
                )
            if isinstance(item, float) or type(item) is int and abs(item) > _INT_MAX:
                # Warp copies doubles to Decimal throughout OptionsWarp. Refuse
                # underflow to zero, overflow, or integer loss on entry to Double.
                require(
                    (item == 0 or 5e-29 < abs(item) <= _DECIMAL_MAX)
                    and float(item) == item,
                    f"{key} outside native numeric range",
                )
    for key in ("device_list", "stages"):
        if key in values:
            require(len(set(values[key])) == len(values[key]), f"duplicate {key} entry")
    for key in (
        "angpix",
        "bin_angpix",
        "alignment_angpix",
        "tilt_exposure",
        "fiducial_size",
        "patch_size",
    ):
        if key in values:
            require(values[key] > 0, f"{key} must be positive")
    if "n_beads_target" in values:
        n = values["n_beads_target"]
        require(int(n) == n <= _INT_MAX, "IMOD requires a whole number of beads")


def _sampling(values: dict[str, Any]) -> dict[str, JsonValue]:
    derived: dict[str, JsonValue] = {}
    if "bin_angpix" in values:
        require(
            "angpix" in values and "bin" not in values,
            "bin_angpix requires angpix and excludes bin",
        )
        ratio = float(values["bin_angpix"]) / float(values["angpix"])
        require(0 < ratio < math.inf, "unsupported target sampling ratio")
        derived["bin"] = math.log2(ratio)
    if "eer_ngroups" in values:
        require(
            0 < abs(values["eer_ngroups"]) <= _INT_MAX,
            "EER group count must be nonzero and allow sign reversal",
        )
    if "eer_groupexposure" in values:
        require(values["eer_groupexposure"] > 0, "eer_groupexposure must be positive")
        require(
            values.get("exposure", 0) > 0,
            "supply positive movie exposure for dose grouping",
        )
        # CreateSettings.cs:228 uses double division *before* Math.Ceiling.
        # Thus 2.1 / 0.3 selects eight groups on the pinned build.
        groups = float(values["exposure"]) / float(values["eer_groupexposure"])
        require(0 < groups <= _INT_MAX, "EER group count outside native range")
        derived["eer_ngroups"] = math.ceil(groups)
    return derived


def _model_grid(values: dict[str, Any]) -> dict[str, JsonValue]:
    if "grid_dims" not in values or "grid_extent" not in values:
        return {}
    dims: list[int] = values["grid_dims"]
    extent: list[int] = values["grid_extent"]
    require(math.prod(dims) <= _INT_MAX, "grid point count exceeds a native array")
    # EvaluateModelTiltseries.cs:121-134 uses integer division, then subtracts
    # half the *requested* span, even on an axis with only a single sample.
    step = [
        width // max(1, count - 1) for width, count in zip(extent, dims, strict=True)
    ]
    span = [(n - 1) * s for n, s in zip(dims, step, strict=True)]
    first = [-w / 2 for w in extent]
    return {
        "spacing_A": [*step],
        "first_A": [*first],
        "last_A": [x + w for x, w in zip(first, span, strict=True)],
        "effective_span_A": [*span],
        "points": math.prod(dims),
    }


def _bands(tool: str, values: dict[str, Any]) -> None:
    if tool == "ts_ctf":
        bands = [("range_low", "range_high")]
    elif tool == "fs_motion_and_ctf":
        bands = [("m_range_min", "m_range_max"), ("c_range_min", "c_range_max")]
    else:
        bands = [("range_min", "range_max")]
    for low, high in bands:
        if low in values and high in values:
            require(values[low] > values[high] > 0, f"require {low} > {high} > 0 in Å")
        elif low in values or high in values:
            require(
                values[low if low in values else high] > 0,
                "resolution must be positive",
            )
    prefix = "c_" if tool == "fs_motion_and_ctf" else ""
    first, last = prefix + "defocus_min", prefix + "defocus_max"
    if first in values and last in values:
        require(values[first] <= values[last], f"{first} exceeds {last}")
    if tool == "ts_ctf" and "cs" in values:
        require(values["cs"] > 0, "cs must be positive")
    if tool in ("fs_ctf", "fs_motion_and_ctf"):
        grid = values.get(prefix + "grid")
        if grid is not None:
            require(grid[-1] == 1, "experimental temporal defocus is deferred")


def check(tool: str, canonical: dict[str, Any]) -> dict[str, JsonValue]:
    """Validate a canonical partial draft after catalog types and exclusions."""
    _arguments(canonical)
    if tool == "create_settings":
        return _sampling(canonical)
    if tool == "ts_eval_model":
        return _model_grid(canonical)
    if tool.startswith("fs_") or tool == "ts_ctf":
        _bands(tool, canonical)
        if tool != "fs_ctf":
            key = "out_thumbnails" if tool == "fs_motion_and_ctf" else "thumbnails"
            if key in canonical:
                require(canonical[key] % 2 == 0, "thumbnail width must be even")
    if tool == "filter_quality":
        for key in _QUALITY:
            if key in canonical:
                limits = canonical[key]
                require(
                    len(limits) in (1, 2) and limits[0] <= limits[-1],
                    f"{key} expects one minimum or two ordered bounds",
                )
        if "resolution" in canonical:
            require(canonical["resolution"][0] > 0, "resolution must be positive")
        if "ntilts" in canonical:
            require(
                "motion" not in canonical and "crap" not in canonical,
                "tilt counts and frame-only limits require different input types",
            )
    if tool in _AT and "patches" in canonical:
        x, y = canonical["patches"]
        require(
            (x == y == 0) or (x > 0 and y > 0), "use 0,0 or two positive patch counts"
        )
    return {}


def _inputs(tool: str, values: dict[str, Any], derived: dict[str, JsonValue]) -> None:
    patterns: list[str] = values.get("input_data", [])
    if patterns:
        names = [
            os.path.basename(p)
            for p in patterns
            if "*" not in p and "?" not in p and not p.lower().endswith(".txt")
        ]
        require(
            len(names) == len(set(names)) and len(patterns) == len(set(patterns)),
            "duplicate input basenames or patterns would collide",
        )
    elif values.get("input_norawdata"):
        require(
            tool in ("filter_quality", "change_selection", "move_data"),
            "XML-only discovery cannot provide raw pixels or identify tilt series",
        )
        derived["search"] = os.path.join(
            values.get("input_processing", "<settings processing folder>"), "*.xml"
        )
    if values.get("input_data_recursive"):
        require(
            any("*" in p or "?" in p for p in patterns),
            "recursive search requires an input_data wildcard",
        )
    if "input_processing" in values:
        derived["output_processing"] = values.get(
            "output_processing", values["input_processing"]
        )
    if tool == "move_data":
        require(
            os.path.normpath(values["new_settings"])
            != os.path.normpath(values["settings"]),
            "move_data needs a separate new_settings path",
        )


def _create(
    values: dict[str, Any], merged: dict[str, Any], derived: dict[str, JsonValue]
) -> None:
    if values.get("recursive"):
        require(
            "folder_processing" in values
            and os.path.normpath(values["folder_processing"])
            != os.path.normpath(values["folder_data"]),
            "recursive requires a distinct folder_processing",
        )
    flips = [
        name
        for name in ("gain_flip_x", "gain_flip_y", "gain_transpose")
        if values.get(name)
    ]
    if flips:
        require(
            "gain_path" in values or "defects_path" in values,
            "orientation needs a matching gain or defect map",
        )
    exponent = float(merged["bin"])
    require(-96 < exponent < 97, "binning factor outside native decimal range")
    pitch = values["angpix"] * math.exp2(exponent)
    require(5e-29 < pitch <= _DECIMAL_MAX, "binned pitch outside native decimal range")
    derived.update(
        BinTimes=exponent,
        pitch_A=pitch,
        DosePerAngstromFrame=-merged["exposure"],
        EERGroupFrames=-merged["eer_ngroups"],
        gain_orientation=[*flips],
    )
    if merged["extension"].lower().endswith(".eer"):
        derived["required_check"] = (
            "Verify every readout belongs to a complete group. The worker can drop any remainder."
        )


def _frames(
    tool: str,
    values: dict[str, Any],
    merged: dict[str, Any],
    derived: dict[str, JsonValue],
) -> None:
    _bands(tool, merged)
    coupled = tool == "fs_motion_and_ctf"
    if tool in ("fs_motion", "fs_motion_and_ctf"):
        derived["motion_grid"] = merged["m_grid" if coupled else "grid"]
        derived["motion_limits"] = (
            "Global Z is capped by the frame count. Local XY is capped by patch coverage. Local Z is 1 for one cell and 4 otherwise."
        )
    if tool in ("fs_ctf", "fs_motion_and_ctf"):
        prefix = "c_" if coupled else ""
        derived["ctf_grid"] = merged[prefix + "grid"]
        if merged[prefix + "grid"] is None:
            derived["required_check"] = (
                "Automatic CTF grids may select experimental temporal fitting. Require effective Z = 1."
            )
        if merged[prefix + "use_sum"]:
            derived["sum_source"] = (
                "Only an average present at queue construction schedules a reload without gain."
                if coupled
                else "A missing average falls back to raw frames. Loading an average retains the gain setting."
            )
        if coupled:
            derived["coupling"] = (
                "Motion and optional export precede CTF on one queue. Verify which data and gain the fit used."
            )
    prefix = "out_" if coupled else ""
    full = values.get(prefix + "averages")
    halves = values.get(prefix + "average_halves")
    if tool == "fs_export_micrographs":
        require(full or halves, "enable averages or average_halves for export")
        if "highpass" in values:
            require(
                full and values["highpass"] > 0,
                "positive highpass requires full averages",
            )
    if prefix + "thumbnails" in values:
        require(full, "thumbnails require full averages")
    for key in (prefix + "skip_first", prefix + "skip_last"):
        if values.get(key):
            require(full or halves, f"{key} requires export")
    if full or halves:
        derived["skip_total"] = (
            merged[prefix + "skip_first"] + merged[prefix + "skip_last"]
        )
        derived["frame_selection"] = (
            "Check remaining frames and both parities for halves. Parity restarts after skips. "
            "Dose weighting uses original frame indices."
        )


def _delegate(
    tool: str,
    values: dict[str, Any],
    merged: dict[str, Any],
    derived: dict[str, JsonValue],
) -> None:
    pitch = values.get("angpix")
    if tool in _AT:
        count = merged["axis_iter"]
        require(
            not merged["axis_batch"] or count, "positive axis_batch requires axis_iter"
        )
        derived.update(
            alignment_engine="AreTomo3" if tool == "ts_aretomo3" else "AreTomo2",
            axis=merged["axis"],
            search_passes=count,
            final_mode=-1,
            final_series="all",
            patches=merged["patches"],
        )
        if count:
            derived.update(search_mode=0, search_series=merged["axis_batch"] or "all")
        if pitch:
            depth = round(merged["alignz"] / pitch)
            require(
                depth <= _INT_MAX and (depth or not merged["alignz"]),
                "alignz rounds outside the supported pixel depths",
            )
            derived["AlignZ_px"] = depth
        if tool == "ts_aretomo3":
            derived["delegation_limit"] = (
                "Warp forces Cmd 1, Serial 1, VolZ 0, TiltCor 1, OutImod 2, CorrCTF 0 0 and DarkTol 0. "
                "The extra correction operand and zero threshold are undocumented. Parser delivery alone cannot qualify this wrapper."
            )
    else:
        derived.update(
            alignment_engine="IMOD batchruntomo and submfg",
            axis=merged["initial_axis"],
            RotOption=[-1, 0] if merged["do_axis_search"] else [0],
        )
        if pitch:
            derived["pixel_nm"] = pitch / 10
            if tool == "ts_etomo_patches":
                size = int(Decimal(str(merged["patch_size"])) / Decimal(str(pitch)))
                require(
                    0 < size <= _INT_MAX, "patch_size truncates to an unusable width"
                )
                derived["patch_px"] = size
    if derived["axis"] is None:
        derived["axis_estimator"] = (
            "Mean direction for up to three series, geometric median above three"
        )
    if values.get("delete_intermediate"):
        derived["cleanup_limit"] = (
            "Deletion may erase the native alignment evidence. Require private scratch and retained provenance."
        )


def _complete(
    tool: str,
    values: dict[str, Any],
    defaults: dict[str, Any],
    derived: dict[str, JsonValue],
) -> None:
    if tool in _ROOTS and (
        tool == "WarpTools" or values.get("help") or values.get("version")
    ):
        require(
            len(values) == 1 and (values.get("help") or values.get("version")),
            "supply only --help or --version",
        )
        return
    required = {
        "WarpWorker2": ("device", "queue-dir"),
        "create_settings": ("output", "folder_data", "angpix"),
        "move_data": ("settings", "new_settings", "to"),
        "ts_import": ("frameseries", "mdocs", "output", "tilt_exposure"),
        "ts_import_alignments": ("settings", "alignments", "alignment_angpix"),
        "ts_eval_model": ("settings", "output"),
        "ts_aretomo": ("settings", "alignz"),
        "ts_etomo_fiducials": ("settings", "fiducial_size"),
        "ts_reconstruct": ("settings", "angpix"),
    }.get(tool, ("settings",))
    for key in required:
        require(key in values, f"{tool} requires {key}")
    if tool in _ACTIONS:
        actions = _ACTIONS[tool]
        require(
            sum(bool(values.get(k)) for k in actions) == 1,
            f"choose exactly one of {', '.join(actions)}",
        )
        derived["action"] = next(k for k in actions if values.get(k))
    if "settings" in values:
        _inputs(tool, values, derived)
    merged: dict[str, Any] = defaults | values | derived
    if tool in (*_STACK, "ts_autolevel"):
        derived["required_check"] = (
            "Stack pitch cannot be finer than the settings pitch after binning."
        )
    if tool in _STACK:
        derived["thumbnail_policy"] = (
            "The stack writer emits thumbnails regardless of the switch."
        )
    if "external_provisioner" in merged:
        derived["worker_provision"] = (
            "external" if merged["external_provisioner"] else "local"
        )
    if tool == "WarpWorker2":
        derived["log-dir"] = values.get(
            "log-dir", os.path.join(values["queue-dir"], "logs")
        )
        derived["worker-id"] = values.get(
            "worker-id", f"local-<PID>-gpu{values['device']}"
        )
        derived["required_check"] = (
            "Verify the selected device is visible. The worker takes the index modulo the visible count."
        )
    elif tool == "create_settings":
        _create(values, merged, derived)
    elif tool == "filter_quality":
        require(
            "particles" not in values or "particles_star" in values,
            "particle count filtering requires particles_star",
        )
        if "ntilts" in values:
            derived["filter_limit"] = (
                "Parser only. The runner treats both bounds as minima and can read a missing particle bound."
            )
    elif tool.startswith("fs_"):
        _frames(tool, values, merged, derived)
    elif tool == "ts_ctf":
        _bands(tool, merged)
        derived["required_check"] = (
            "range_high in Å must exceed twice the binned pixel size."
        )
    elif tool == "ts_eval_model":
        if "input_star" not in values:
            require(
                "grid_dims" in values and "grid_extent" in values,
                "supply input_star or both grid_dims and grid_extent",
            )
            require(
                derived["effective_span_A"] == values["grid_extent"],
                "integer grid spacing truncates the span or places a singleton on the low edge. Supply exact positions via input_star",
            )
    elif tool == "ts_import":
        derived.update(
            tilt_sign=1 if values.get("dont_invert") else -1,
            dose_order="Acquisition order before view rejection",
        )
    elif tool in (*_AT, *_ETOMO):
        _delegate(tool, values, merged, derived)
    elif tool == "ts_autolevel" and "angpix" in values:
        derived["region_px"] = max(
            16, int(merged["patch_size"] / values["angpix"] + 1) // 2 * 2
        )
    elif tool == "ts_reconstruct":
        padded = 2 * merged["subvolume_size"] * merged["subvolume_padding"]
        require(padded <= _INT_MAX, "padded edge exceeds the native integer range")
        derived.update(
            padded_edge_px=padded,
            Invert=not merged["dont_invert"],
            Normalize=not merged["dont_normalize"],
            OverwriteFiles=not merged["dont_overwrite"],
            mask_suppression=False,
        )
        if not merged["deconv"]:
            for key in ("deconv_strength", "deconv_falloff", "deconv_highpass"):
                require(
                    key not in values
                    or values[key]
                    == {
                        "deconv_strength": 1,
                        "deconv_falloff": 1,
                        "deconv_highpass": 300,
                    }[key],
                    f"{key} cannot change without deconv",
                )


def _inactive(tool: str, values: dict[str, Any]) -> list[JsonValue]:
    keys: set[str] = set()
    if values.get("input_data"):
        keys.add("input_norawdata")
    if values.get("external_provisioner"):
        keys.update(("perdevice", "device_list"))
    if tool in ("ts_import", "filter_quality"):
        keys.add("strict")
    if tool == "WarpWorker2":
        keys.add("silent")
    if tool == "create_settings" and "eer_groupexposure" in values:
        keys.add("eer_ngroups")
    if tool in _AT and not values.get("axis_iter"):
        keys.add("axis_batch")
    if tool in _STACK:
        keys.add("thumbnails")
    if tool in ("fs_motion", "fs_motion_and_ctf"):
        prefix = "out_" if tool == "fs_motion_and_ctf" else ""
        if not values.get(prefix + "averages") and not values.get(
            prefix + "average_halves"
        ):
            keys.update((prefix + "skip_first", prefix + "skip_last"))
    if tool == "ts_reconstruct":
        keys.add("dont_mask")
        if not values.get("deconv"):
            keys.update(("deconv_strength", "deconv_falloff", "deconv_highpass"))
    return [k for k in sorted(keys.intersection(values)) if values[k] is not False]


def _tokens(tool: str, key: str, value: Any) -> list[str]:
    if value is True:
        return []
    if key in _GRID or key == "patches":
        delimiter = "," if key == "patches" and tool == "ts_aretomo3" else "x"
        return [delimiter.join(str(x) for x in value)]
    if key == "angpix" and tool == "create_settings":
        # decimal.Parse with NumberStyles.Number does not accept exponents.
        return [format(Decimal(str(value)).normalize(), "f")]
    return [str(x) for x in (value if isinstance(value, list) else [value])]


def compile(settings: Settings) -> Invocation:
    """Render one complete typed command, without expansion or execution."""
    require(settings.package == "WarpTools", "expected WarpTools settings")
    draft = backend_settings.validate(settings)
    tool = draft.settings.tool
    derived = draft.derived.copy()
    _complete(tool, draft.canonical, draft.defaults, derived)
    derived["inactive"] = _inactive(tool, draft.canonical)
    argv = [] if tool in _ROOTS else [tool]
    transport = {}
    for key, value in sorted(draft.canonical.items()):
        if value is False:
            transport[key] = "omitted_false"
        else:
            argv.append("--" + key)
            argv.extend(_tokens(tool, key, value))
            transport[key] = "argv"
    return Invocation(
        program="WarpWorker2" if tool == "WarpWorker2" else "WarpTools",
        tool=tool,
        build=draft.settings.build,
        catalog_sha256=draft.catalog_sha256,
        canonical=draft.canonical,
        defaults=draft.defaults,
        argv=tuple(argv),
        transport=transport,
        notes=draft.notes,
        derived=derived,
    )
