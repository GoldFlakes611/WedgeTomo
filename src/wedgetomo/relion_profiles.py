"""Installed 5.1.1 tomography managers and the workers they actually call."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import relion_device, science
from .geometry import require
from .storage import Record

if TYPE_CHECKING:
    from .profiles import Profile

SERIAL = "relion.serialem"
MOTION = "relion.motion"
CTF = "relion.ctffind"
CTF5 = "relion.ctffind5"
CTF_ROUTES = (CTF, CTF5)
TOMO = "relion.tomogram"
PATCH = "relion.imod-patches"
FID = "relion.imod-fiducials"
PYPATCH = "relion.python-imod-patches"
PYFID = "relion.python-imod-fiducials"
AT2 = relion_device.PROFILE
AT2_WBP = relion_device.WBP
AT2_ROUTES = relion_device.PROFILES
IMOD = (PATCH, FID, PYPATCH, PYFID)
PYTHON = (SERIAL, PYPATCH, PYFID)
_MANAGER = "relion_python_tomo_align_tilt_series"
TOOLS = {
    SERIAL: ("relion_python_tomo_import SerialEM",),
    MOTION: ("motioncorr_runner",),
    CTF: ("ctffind_runner",),
    CTF5: ("ctffind_runner",),
    TOMO: ("reconstruct_tomogram",),
    PATCH: ("align_tiltseries_runner",),
    FID: ("align_tiltseries_runner",),
    PYPATCH: (_MANAGER + " IMOD:patch-tracking",),
    PYFID: (_MANAGER + " IMOD:fiducials",),
    AT2: ("align_tiltseries_runner",),
    AT2_WBP: ("align_tiltseries_runner",),
}
# Executable, version, digest, operator variable. Never search PATH for delegates.
_VERSION = "5.1.1 e7823d2"
_CTFFIND5 = (
    "5.0.2",
    "c7c89ee51a5a6b94ffd2a72caa9a91c506257cd27a2e50e95d370437b4104bb8",
    "CTFFIND5",
)
DATA = {
    "relion_python_tomo_import": (
        _VERSION,
        "8d6ba65a6d2c526c6061bf39ad11305842fd95a6bb5587573e42a70c49944304",
        "IMPORT",
    ),
    _MANAGER: (
        _VERSION,
        "1eba3255d4a8f8b3fdf04d3885eab0b8ae1a74cae230ff6c100f087251883fa1",
        "PYALIGN",
    ),
    "relion_align_tiltseries": (
        _VERSION,
        "29cc0f88adbc692fde6580bdf93abcbc4c5a275a994e8fb2f710f065550edfc0",
        "ALIGN",
    ),
    "relion_run_motioncorr": (
        _VERSION,
        "b522e78ef13b6c7a544d2c2a022a69da619570ddaacacd790e4542ef0ae48eb7",
        "MOTION",
    ),
    "relion_run_ctffind": (
        _VERSION,
        "fffade50c6a72ef809ea14001f2e83141de56569c6231d8d412f6a68e3c60e21",
        "CTF",
    ),
    "python": (
        "3.12",
        "e79aab950bb39bbaf542a945a0d866ea3989ba36ecfff18466b20dbe4e4067eb",
        "PYTHON",
    ),
    "gs": (
        "10.06.0",
        "545916359446aa13f797a00e184f1c4ed50d1cf11f6728b8d8efc5518e841419",
        "GS",
    ),
    "ctffind": (
        "4.1.14",
        "5ec186af688917537cbacc155b78147d62cbfe042a9cde61b9dd51329cd7b0ab",
        "CTFFIND4",
    ),
    "AreTomo2": (
        "1.1.2",
        "cfd370f3409e6ed92ed093c458d3825ffc8302927ea373e23065048260c5c5f7",
        "AT2",
    ),
    "batchruntomo": (
        "5.1.12",
        "241276dabd84689f2dc692c7d9db402ec0dffa5963980e147535852549debc66",
        "BATCH",
    ),
    "alignlog": (
        "5.1.12",
        "e3827c42a7051730ae897580ecb44854122d54b1f817232a5d67fd051c70d138",
        "ALIGNLOG",
    ),
}


def _pin(key: str, name: str) -> tuple[str, str, str]:
    # Both workers run as "ctffind". Resolve the exact delegate for this job.
    if key == CTF5 and name == "ctffind":
        return _CTFFIND5
    return DATA[name]


def profiles() -> tuple[Profile, ...]:
    from . import native_profiles
    from .profiles import CPU, GPU, READY, RELION, Binary, Profile

    def binary(key: str, name: str) -> Binary:
        _, sha, suffix = _pin(key, name)
        return Binary(name=name, sha256=sha, variable="WEDGE_RELION_" + suffix)

    configs = {
        SERIAL: (
            "relion_import.Options",
            ("relion_python_tomo_import", "python"),
            "Import a complete SerialEM series. Preserve original ZValue, chronological exposure, exclusions, hand and dose. Optionally record detector MTF without applying it.",
        ),
        MOTION: (
            "relion_motion.Options",
            ("relion_run_motioncorr", "gs"),
            "Native CPU movie alignment, gain, grouping, optional dose filtering, half sums and spectra. Unweighted MRC input with gain.",
        ),
        CTF: (
            "relion_ctf.Options",
            ("relion_run_ctffind", "ctffind", "gs"),
            "Fit unweighted images using CTFFIND 4.1.14. Preserve fit diagnostics, spectra, input dialogue and STAR. No tilt search.",
        ),
        CTF5: (
            "relion_ctf.Options",
            ("relion_run_ctffind", "ctffind", "gs"),
            "Fit unweighted images using CTFFIND 5.0.2. Record both streams and check the adapted prompts. No tilt, thickness or expert options.",
        ),
        TOMO: (
            "relion_tomogram.Options",
            (),
            "CPU reconstruction from pinned projection and optics tables without a refit. Check native volumes, half sums and inclusive Z slabs.",
        ),
        AT2_WBP: (
            "relion_align.Options",
            ("relion_align_tiltseries", "AreTomo2", "gs"),
            "Single-axis alignment and weighted backprojection through the C++ manager and AreTomo2 on one GPU. Fixed 31 views and 2× binning. No CTF or dose weighting.",
        ),
        AT2: (
            "relion_align.Options",
            ("relion_align_tiltseries", "AreTomo2", "gs"),
            "Single-axis alignment through the C++ manager and AreTomo2 on one GPU. Preserve complete dose ranks, native ALN and diagnostic STAR. No reconstruction or CTF.",
        ),
    }
    result = []
    names: tuple[str, ...]
    for key in TOOLS:
        if key in IMOD:
            method = "patch" if key in (PATCH, PYPATCH) else "fiducial"
            model = "relion_align.Options"
            names = (
                (_MANAGER, "python", "batchruntomo", "alignlog")
                if key in PYTHON
                else ("relion_align_tiltseries", "batchruntomo", "alignlog", "gs")
            )
            scope = f"IMOD {method} fit through the RELION {'Python' if key in PYTHON else 'C++'} manager. Use the original XF and TLT. Report the measured STAR projection error."
        else:
            model, names, scope = configs[key]
        binaries = tuple(binary(key, n) for n in names) if names else RELION
        manager = binaries[0].name
        device = key in AT2_ROUTES
        producer = manager
        if key in IMOD:
            producer = "batchruntomo"
        elif device:
            producer = "AreTomo2"
        elif key in CTF_ROUTES:
            producer = "ctffind"
        delegated = producer != manager
        result.append(
            Profile(
                key,
                "native-result",
                producer,
                _VERSION,
                GPU if device else CPU,
                "movies" if key == MOTION else "series",
                model,
                native_profiles.roles(key),
                scope,
                "docs/stages/stage-6/relion.md",
                READY,
                binaries=binaries,
                wrappers=(f"{manager} {_VERSION}",) if delegated else (),
                worker_version=_pin(key, producer)[0] if delegated else None,
                memory_mib=3072
                if device
                else 2048
                if key in IMOD
                else 1536
                if key in (MOTION, TOMO)
                else 1024,
                vram_mib=3072 if device else 0,
                coupled=delegated or key == MOTION,
            )
        )
    return tuple(result)


def builds(key: str) -> tuple[science.Build, ...]:
    from .profiles import CUPTI, PROFILER, get

    entries = tuple(
        science.Build(
            name=b.name,
            version=_pin(key, b.name)[0] if b.name in DATA else _VERSION,
            sha256=b.sha256,
        )
        for b in get(key).binaries
    )
    if key in AT2_ROUTES:
        return (
            *entries,
            science.Build(name="wedge-trace", version="1", sha256=PROFILER),
            science.Build(name="cupti", version="12", sha256=CUPTI),
        )
    return entries


def verify(key: str, execution: science.Execution) -> None:
    from .profiles import get

    p = get(key)
    require(
        len(execution.commands) == 1
        and execution.commands[0].program == p.binaries[0].name
        and execution.builds[1:] == builds(key)
        and execution.wrappers == p.wrappers
        and execution.producer == p.producer,
        "wrong RELION manager, worker or build",
    )
    if key in PYTHON:
        require(
            execution.commands[0].arguments[:1] == (TOOLS[key][0].split()[1],),
            "unexpected Python tomography subcommand",
        )


def explanation(key: str, params: Record) -> str:
    if key == AT2_WBP:
        return (
            "RELION delegates alignment and WBP to AreTomo2 1.1.2 on GPU 0. No CTF or dose filtering. "
            "The worker prints zero pitch before loading the calibrated stack and labels WBP completion as SART. "
            "Use tomograms.star and the 8 Å volume. Auxiliary projections have placeholder 1 Å headers."
        )
    if key == AT2:
        return (
            "RELION delegates to AreTomo2 1.1.2 on GPU 0. Alignment only, axis refinement, no tilt-offset search, dose filtering or CTF. "
            "Check ALN and fit quality. The worker prints zero pixel size before loading the calibrated MRC. Any missing view stops publication."
        )
    if key == SERIAL:
        mtf = (
            " Record the supplied MTF without applying it."
            if params.get("use_mtf")
            else ""
        )
        return (
            "RELION SerialEM orders all acquisition metadata by time. Original exclusions stay in the project ledger. No image processing."
            + mtf
        )
    if key == MOTION:
        return (
            "RELION CPU motion. The manager labels accumulated motion in Å but prints pixels. "
            "The result records both scales. Fresh inputs on retry."
        )
    if key == CTF5:
        return (
            "RELION delegates to CTFFIND 5.0.2. Record and check both streams. "
            "Without phase search append one no. With phase search the tilt prompt is absent. "
            "Tilt, thickness and expert options off. Fresh inputs on retry."
        )
    if key == CTF:
        return (
            "RELION delegates to CTFFIND 4.1.14. No tilt search. It consumes the first no as expert=no and ignores the final no. "
            "Raw fit limits can exceed axial Nyquist. Fresh inputs on retry."
        )
    if key in IMOD:
        return (
            "RELION delegates to IMOD 5.1.12. Use XF and offset-corrected TLT. "
            "STAR is diagnostic only if the full-field discrepancy exceeds 0.001 px. Preserve physical pitch from calibration."
        )
    require(key == TOMO, "unknown RELION operation")
    if params.get("fourier"):
        if params.get("skip_fourier_wiener"):
            method = "Fourier CTF premultiplication with unit scale. Edge frequencies depend on native rotation rounding."
        else:
            method = (
                "Fourier Wiener from paired halves, unit CTF scale. The native SNR solver's objective "
                "and gradient disagree. A control differed from the mathematical solution by 2.95% of peak."
            )
        if params.get("ctf_intact_first_peak"):
            method += " Keep the first CTF peak intact."
    elif params.get("skip_wiener"):
        method = "CTF premultiplication without Wiener division."
    elif params.get("ctf"):
        method = "CTF and Wiener division, including with no_weight."
    elif params.get("pre_weight"):
        method = "Preweight 2D slices."
    elif params.get("no_weight"):
        method = "Unweighted backprojection."
    else:
        method = "3D Wiener weighting."
    if params.get("pre_weight") and (params.get("ctf") or params.get("skip_wiener")):
        method += " Preweight the CTF-modulated slices."
    if params.get("ctf") or params.get("skip_wiener"):
        method += " The factor is fixed at one below the first peak before scaling by STAR or cosine of adjusted Y tilt."
    slab = ""
    if params.get("do_proj"):
        n = int(params.get("thickness_proj", 10))
        slab = f" Sum {2 * (n // 2) + 1} Z planes, including both endpoints."
    return "RELION CPU. " + method + " No dose filtering or refit." + slab
