"""Typed AreTomo3 2.2.2 arguments and predictions for partial native drafts.

Predictions describe the requested branch and known parser overrides. Actual
input eligibility, selected sections and completed operations need job evidence.
"""

import struct
from typing import Any, Literal

from pydantic import JsonValue

from . import backend_settings
from .backend_settings import Settings
from .geometry import require
from .measured import Record, Sha


class Invocation(Record):
    format: Literal["wedge.aretomo-invocation/1"] = "wedge.aretomo-invocation/1"
    program: Literal["AreTomo3"] = "AreTomo3"
    build: str
    catalog_sha256: Sha
    canonical: dict[str, JsonValue]
    argv: list[str]
    stdin: Literal[""] = ""
    transport: dict[str, str]
    notes: dict[str, list[str]]
    derived: dict[str, JsonValue]
    executable: Literal[False] = False


def _float32(value: float) -> float:
    return float(struct.unpack("f", struct.pack("f", value))[0])


def _arguments(values: dict[str, Any]) -> None:
    # MaUtil/CParseArgs.cpp:25-103 counts comma/space-delimited fields before
    # reading floats from individual argv entries. GetVal reads text verbatim.
    for key, value in values.items():
        if isinstance(value, str):
            text = value
            if key in ("OutDir", "TmpDir") and not text.endswith("/"):
                text += "/"  # CInput.cpp:230-233
            require(
                len(text.encode()) < 256
                and not (len(text) > 1 and text[0] == "-" and text[1].isalpha()),
                f"{key} cannot be represented as a single native text argument",
            )
            continue
        for number in value if isinstance(value, list) else [value]:
            require(
                number == 0
                or 2.0**-150 < abs(number) <= float.fromhex("0x1.fffffep127"),
                f"{key} outside native numeric range",
            )
    for name in ("TiltAxis", "TiltCor"):
        if name in values:
            require(len(values[name]) <= 2, f"{name} expects one or two values")
    if "TiltCor" in values:
        require(values["TiltCor"][0] in (-1, 0, 1), "TiltCor mode must be -1, 0 or 1")
    if "ReconRange" in values:
        low, high = values["ReconRange"]
        # mSartRecon returns before producing a volume if the endpoints
        # select the same projection. Nearest-view checks still need a stack.
        require(
            _float32(low) < _float32(high),
            "reversed or empty reconstruction range at native precision",
        )
    if "InSkips" in values:
        require(values["InSkips"].strip(", "), "InSkips requires a marker")
    if "Mag" in values:
        require(min(values["Mag"][:2]) > 0, "Mag needs two positive magnifications")
    if "ExtPhase" in values:
        require(values["ExtPhase"][1] >= 0, "negative ExtPhase search range")
    if "Gpu" in values:
        require(len(set(values["Gpu"])) == len(values["Gpu"]), "duplicate GPU ordinal")
    if "FmRef" in values:
        ref = values["FmRef"]
        require(ref == -1 or ref >= 1, "FmRef must be one-based or -1 for the center")
    for name in ("PixSize", "McBin", "McTol", "Cs"):
        if name in values:
            require(values[name] > 0, f"{name} must be positive")
    for name in ("kV", "DarkTol"):
        if name in values:
            require(
                values[name] > 0,
                f"{name} zero reserved for the pinned stack comparison",
            )
    for name in ("AmpContrast", "DarkTol"):
        if name in values:
            require(
                _float32(values[name]) < 1,
                f"{name} must be below one at native precision",
            )
    for name in ("AtPatch", "McPatch"):
        if name in values:
            nx, ny = values[name]
            require(nx * ny < 2**31, f"{name} exceeds the native patch count")
            if name == "AtPatch":
                require((nx == 0) == (ny == 0), "AtPatch needs two counts or two zeros")
            else:
                require(
                    (nx == 1) == (ny == 1),
                    "McPatch needs a grid or 1 1 for global motion",
                )
    if "AtBin" in values:
        bins = values["AtBin"]
        require(
            len(bins) <= 3 and bins[0] >= 1 and all(b == 0 or b >= 1 for b in bins[1:]),
            "AtBin needs one to three factors >= 1 or zero for disabled extras",
        )
    if values.get("Resume") == 1:
        require(values.get("Cmd", 0) == 0, "Resume requires Cmd 0")


def _correction(values: dict[str, Any]) -> tuple[int | None, dict[str, JsonValue]]:
    # CAtInput.cpp:77-78 defaults to 1,15. CAreTomoMain.cpp:584-601
    # checks the switch and CTF results. CCorrCtfMain.cpp:29-58 also
    # checks the microscope settings and the sampling of each series.
    cmd = values.get("Cmd", 0)
    switch = values.get("CorrCTF", 1)
    lowpass = None
    if cmd == 3:
        status = "inactive"
        detail = "Cmd 3 requests CTF estimation only. It cannot correct projections."
    elif not switch:
        status = "off"
        detail = "CorrCTF 0 disables correction and its low-pass filter. CTF estimation is separate."
    elif "kV" not in values:
        status = "inactive"
        detail = "Omitted kV defaults to zero. Correction and its low-pass filter are skipped even with prior CTF results."
    else:
        status = "conditional"
        lowpass = 15
        source = "loaded" if cmd in (2, 4) else "fitted"
        detail = (
            f"Correction requires valid {source} CTF results and calibrated sampling. "
            "The implicit low-pass setting 15 attenuates fine detail. "
            "It affects the primary full volume and any saved EVN and ODD volumes. "
            "Additional bins use the full series before correction."
        )
    return lowpass, {
        "switch": switch,
        "source": "explicit" if "CorrCTF" in values else "native default",
        "status": status,
        "detail": detail,
    }


def _volumes(values: dict[str, Any], lowpass: int | None) -> list[JsonValue]:
    # AreTomo/CAreTomoMain.cpp:735-812. The primary minimum is applied after
    # binning. Extra volumes use the uncorrected full stack and a separate cutoff.
    if values.get("Cmd") == 3:
        return []
    volumes: list[JsonValue] = []
    depth = values.get("VolZ", -1)
    for index, factor in enumerate(values.get("AtBin", [1])):
        if not factor:
            continue
        nominal = depth if not index else max(100, depth)
        nz = None
        if depth >= 0 and not (index and depth == 0):
            nz = int(_float32(_float32(nominal) / _float32(factor))) // 2 * 2
            if not index:
                nz = max(100, nz)
        algorithm = ("WBP" if values.get("Wbp", 0) else "SART", "WBP", "SART")[index]
        # CTomoSart.cpp:60-88 first backprojects all retained projections.
        # The interval limits iterative updates and cannot prove exclusion.
        volumes.append(
            {
                "output": index + 1,
                "bin": factor,
                "algorithm": algorithm,
                "recon_range_consumer": "iterative updates only"
                if algorithm == "SART"
                else None,
                "correction_requested": index == 0 and bool(values.get("CorrCTF", 1)),
                "correction_lowpass": lowpass if index == 0 else None,
                # The primary bin processes each loaded series. SplitSum
                # controls saving the halves, whose presence is input-dependent.
                "possible_saved_sums": ["full", "EVN", "ODD"]
                if index == 0 and values.get("SplitSum", 1)
                else ["full"],
                "depth_px": nz,
                "below_depth_cutoff": None if nz is None else nz <= 16,
            }
        )
    return volumes


def check(tool: str, canonical: dict[str, Any]) -> dict[str, JsonValue]:
    """Check interactions after catalog validation, without resolving any paths."""
    require(tool == "AreTomo3", "expected AreTomo3 settings")
    _arguments(canonical)
    # CInput.cpp:198-220 reads SplitSum into Serial as well, then parses
    # Serial. Only an explicit SplitSum (not its default) can change Serial.
    source = next((k for k in ("Serial", "SplitSum") if k in canonical), "default")
    serial = canonical.get(source, 0)
    cmd = canonical.get("Cmd", 0)
    name = canonical.get("InSuffix" if serial else "InPrefix", "").lower()
    movies = cmd == 0 and not name.endswith((".mrc", ".mrcs", ".st"))
    nx, ny = canonical.get("AtPatch", [0, 0])
    motion = canonical.get("McPatch", [1, 1])
    lowpass, correction = _correction(canonical)
    # CAreTomoMain.cpp:59-129 and 138-262 dispatch on Cmd. Align 0 is
    # parsed, but does not bypass fitting in mDoFull. Cmd 2 needs a real ALN.
    derived: dict[str, JsonValue] = {
        "Serial": serial,
        "serial_source": source,
        "input": "movies" if movies else "tilt series",
        "alignment": ("local fit" if nx * ny >= 4 else "global fit")
        if cmd in (0, 1)
        else "prior ALN with 180 degree axis change"
        if cmd == 4
        else "prior ALN",
        "ctf_estimation_disabled_by_CorrCTF": False,
        "ctf_estimation_requested": cmd in (0, 1, 3) and "kV" in canonical,
        "ctf_source": "prior results" if cmd in (2, 4) else "native optics",
        "ctf_correction": correction,
        "correction_lowpass": lowpass,
        "volumes": _volumes(canonical, lowpass),
    }
    if "McPatch" in canonical:
        derived["McPatch"] = [0 if count == 1 else count for count in motion]
    if serial and "InSkips" in canonical:
        # DataUtil/CStackFolder.cpp:228-240 treats spaces as separators too.
        markers = canonical["InSkips"].replace(",", " ").split(" ")
        derived["skip_markers"] = [m for m in markers if m]
    if cmd in (3, 4):
        derived["OutImod_source"] = "prior IMOD products"
    # Keep delivered values distinct from settings with no active consumer.
    inactive = {"OutXF", "Align", "IntpCor", "FlipInt"}
    if not serial:
        inactive.update(("InSuffix", "InSkips", "Resume"))
    # CFullAlign.cpp:87-88 computes an index. Only CPatchAlign.cpp:51-65
    # applies it to the full-frame shifts, before estimating local residuals.
    if min(motion) <= 1:
        inactive.add("FmRef")
    if not movies:
        inactive.update(
            "Gain Dark DefectFile McPatch McIter McTol McBin Group FmRef RotGain "
            "FlipGain InvGain Mag InFmMotion EerSampling FmInt FmDose".split()
        )
    if cmd in (2, 3, 4):
        inactive.update(
            ("AtPatch", "AlignZ", "DarkTol", "TiltAxis", "TiltCor", "OutImod")
        )
    if cmd == 3:
        inactive.update(
            "VolZ ExtZ AtBin Sart Wbp CorrCTF ReconRange FlipInt FlipVol".split()
        )
    depth = canonical.get("VolZ", -1)
    bins = canonical.get("AtBin", [])
    if depth > 0 or (depth == 0 and not any(bins[1:])):
        inactive.add("ExtZ")
    # Only mSartRecon consults ReconRange. The third output uses SART
    # even when the primary volume uses WBP (CAreTomoMain.cpp:786-877).
    if canonical.get("Wbp") == 1 and not any(bins[2:]):
        inactive.update(("Sart", "ReconRange"))
    derived["inactive"] = [key for key in sorted(canonical) if key in inactive]
    return derived


def compile(settings: Settings) -> Invocation:
    """Compile only supplied, validated settings. Never execute a draft."""
    require(settings.package == "AreTomo3", "expected AreTomo3 settings")
    draft = backend_settings.validate(settings)
    args: list[str] = []
    for key, value in sorted(draft.canonical.items()):
        args.append("-" + key)
        args.extend(str(v) for v in (value if isinstance(value, list) else [value]))
    return Invocation(
        build=draft.settings.build,
        catalog_sha256=draft.catalog_sha256,
        canonical=draft.canonical,
        argv=args,
        transport={key: "argv" for key in draft.canonical},
        notes=draft.notes,
        derived=draft.derived,
    )
