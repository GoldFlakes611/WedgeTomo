"""Build the RELION option catalogue from the pinned tree and H0 controls.

Run with --src pointing to src/ in RELION e7823d2. Default is a comparison,
--write regenerates the JSON. Neither mode executes RELION or imports its code.
"""

import argparse
import ast
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "src/wedgetomo/catalogs/relion.json"
H0 = ROOT / "evidence/stage-5/H0"
BUILD = "5.1.1 e7823d2"
RECON = "reconstruct_tomogram"
ALIGN = "align_tiltseries_runner"
CTF = "ctffind_runner"
MOTION = "motioncorr_runner"
REFINE = "ctf_refinement"
TOMO_CTF = "tomo_ctf"
IMPORT = "relion_python_tomo_import SerialEM"
IMOD_FID = "relion_python_tomo_align_tilt_series IMOD:fiducials"
IMOD_PATCH = "relion_python_tomo_align_tilt_series IMOD:patch-tracking"
ARETOMO = "relion_python_tomo_align_tilt_series AreTomo"
EXCLUDE = "relion_python_tomo_exclude_tilt_images"
PY = "tomography_python_programs/"
JAZ = "jaz/tomography/"
R = JAZ + "programs/reconstruct_tomogram.cpp"
T = JAZ + "tomogram_set.cpp"
BP = JAZ + "projection/real_backprojection.h"
OPT = JAZ + "optimisation_set.cpp"
ASSIGNED = {
    RECON: R,
    ALIGN: ALIGN + ".cpp",
    CTF: CTF + ".cpp",
    MOTION: MOTION + ".cpp",
    REFINE: JAZ + "programs/ctf_refinement.cpp",
    TOMO_CTF: JAZ + "apps/tomo_ctf.cpp",
}
PYTHON_ROUTES = {
    IMPORT: PY + "import_tilt_series/serialem.py",
    IMOD_FID: PY + "align_tilt_series/imod/cli_fiducials.py",
    IMOD_PATCH: PY + "align_tilt_series/imod/cli_patch_tracking.py",
    ARETOMO: PY + "align_tilt_series/aretomo/cli.py",
    EXCLUDE: PY + "exclude_tilt_images/_cli.py",
}

# Sources beyond the six files indexed at H0.
EXTRA_HASHES = {
    "strings.cpp": "f5ef91ed44aaa3af18c4cfbdc0a33a520497f5f5338d711fc7dca795341d404c",
    "args.cpp": "fd697d4dac187c385bde2c903d16ae32923fed0a28182686fff5be473112f792",
    T: "960f5e86a457f8f7e020391710ef762986ba6a211c6c5fe41030fc03ff1d0673",
    OPT: "39f23a217b4f4fd45ecc8e8a482ea43c57fe599d3e7bef936909ecbe863b6b0c",
    BP: "a1247ef64792483f47dd12f90745682404f1945963d3f1aa43274d0feab033e9",
    JAZ
    + "programs/refinement.cpp": "b8ed98dfc3a55b011aa6cf90e45f131b0a96a933246db3c45eb8a23008f2abb6",
    JAZ
    + "programs/reconstruct_tomogram.h": "80537464461e73c706714420debeb1ab48757c2f5ef96596dfca5592266fab06",
    JAZ
    + "apps/tomo_ctf.cpp": "559c399f26de7847cceb54732846c111e2d2acb3e3a64de4f8b88f9206a3f142",
    JAZ
    + "apps/reconstruct_tomogram.cpp": "8f9851823fbe867b3accdbdb676a9262498589133ddd146add50417e5b83fb29",
    JAZ
    + "apps/reconstruct_tomogram_mpi.cpp": "511b9bcea1089857b89deeb44b77207791e25d26376be9990a3748c1fe78857c",
    "jaz/util/log.cpp": "4a63b99e33fc7ea9cc3723b23a6252028ba88d0f8ba3275796778c3ea3f57cfa",
    PY
    + "_utils/mdoc.py": "8d7fba322c8f898a9c05c1e1b3e6f2502b7522b9274b7e3232d140a82723428f",
    PY
    + "_utils/relion.py": "48472786e48353b4acfa438fbcbe2440654f1e458011fc11b38d5a1296b772b7",
    PY
    + "align_tilt_series/aretomo/align_tilt_series.py": "f9783037820649dfbd55c273405cd21e99db5633e5628d8b62ee9379218f4660",
    PYTHON_ROUTES[
        ARETOMO
    ]: "67afa178adf1d395169294ae5680b2ce38dc5b3203d8a137e6a97ed495a56cac",
    PY
    + "align_tilt_series/imod/align_tilt_series.py": "d76226e24131390858ae02df3ab769e0576c534f8e2316c4c591402fc472a696",
    PYTHON_ROUTES[
        IMOD_FID
    ]: "dab9249356159e56c8640d55247ed15be16b9a6632b7aa333c59bcce0232cf91",
    PYTHON_ROUTES[
        IMOD_PATCH
    ]: "97613634e7c2ccfd25d2228bdfc808b7527fc85c9d9b6c2e6c9b572c0beb3ffe",
    PYTHON_ROUTES[
        IMPORT
    ]: "e2ae7c87d7e7d2c0c4cb2b83e5ce15f7488e0f1ec0e2fe6e113e1a5087cdb228",
    PYTHON_ROUTES[
        EXCLUDE
    ]: "7c99b98c03a860951b42709efdf2cd9a33ff84166ae637bc3325e614d1df9f5d",
}


@dataclass(frozen=True)
class Parsed:
    kind: str
    default: object
    reference: str


@dataclass(frozen=True)
class Program:
    roles: str
    engine: str
    needs: tuple[str, ...]
    resources: tuple[str, ...]
    products: tuple[str, ...]
    support: str


CPU = ("CPU threads", "Private scratch and output space")
CUDA = (*CPU, "External CUDA device")
PY_DEPS = ("RELION tomography Python environment",)
PY_LIMIT = (
    "Requires the matching RELION Python environment. Command rendering checks "
    "the launcher arguments only. Verify the output STAR and every selected view."
)
CPP_LIMIT = (
    "Requires a separate manager front end linked to the pinned RELION library. "
    "Check worker availability and supported execution profiles separately."
)
PARTICLES = "Requires particles and half maps beyond the tomogram release."
PROGRAMS = {
    RECON: Program(
        "reconstruction",
        "relion_tomo_reconstruct_tomogram (CPU/OpenMP)",
        ("Tomogram STAR with per-view images, optics, alignment and sampling",),
        CPU,
        ("MRC volume", "Console diagnostics"),
        "H0 tested relion.cpu unweighted linear backprojection only. No MPI executable or native GPU reconstruction.",
    ),
    MOTION: Program(
        "motion dose",
        "relion_run_motioncorr (RELION CPU or external MotionCor2)",
        ("Exactly one of use_own and use_motioncor2",),
        ("CPU threads", "Movie buffers", "External GPU for MotionCor2"),
        ("Motion tracks", "Corrected images", "STAR metadata"),
        CPP_LIMIT,
    ),
    CTF: Program(
        "estimation",
        "relion_run_ctffind (external CTFFIND)",
        ("Compatible CTFFIND for fitting",),
        CPU,
        ("Defocus and phase estimates", "STAR metadata", "Fit logs"),
        CPP_LIMIT,
    ),
    ALIGN: Program(
        "assembly alignment",
        "relion_align_tiltseries (external IMOD or AreTomo2)",
        ("Exactly one of imod_fiducials, imod_patchtrack and aretomo2",),
        (*CPU, "External GPU for AreTomo2"),
        ("Ordered stack", "Native fit", "Aligned STAR metadata"),
        CPP_LIMIT,
    ),
    REFINE: Program(
        "refinement",
        "relion_tomo_refine_ctf (CPU)",
        ("Particle set", "Tomogram set", "Two reference half maps"),
        CPU,
        ("Refined particle-dependent optics",),
        PARTICLES,
    ),
    TOMO_CTF: Program(
        "estimation",
        "relion_tomo_tomo_ctf (CPU)",
        ("Projection table and matching stack",),
        CPU,
        ("Diagnostic calculations only",),
        "Unbuilt source prototype. No write to the requested output path in TomoCtfProgram::run.",
    ),
    IMPORT: Program(
        "input assembly",
        "RELION Python SerialEM importer",
        PY_DEPS,
        CPU,
        ("Global and per-series STAR tables",),
        PY_LIMIT,
    ),
    IMOD_FID: Program(
        "alignment",
        "RELION Python via yet_another_imod_wrapper to IMOD",
        (*PY_DEPS, "IMOD fiducial workflow"),
        CPU,
        ("IMOD fit files", "Aligned STAR tables"),
        PY_LIMIT,
    ),
    IMOD_PATCH: Program(
        "alignment",
        "RELION Python via yet_another_imod_wrapper to IMOD",
        (*PY_DEPS, "IMOD patch workflow"),
        CPU,
        ("IMOD fit files", "Aligned STAR tables"),
        PY_LIMIT,
    ),
    ARETOMO: Program(
        "alignment",
        "RELION Python via lil_aretomo to AreTomo",
        (*PY_DEPS, "Compatible external AreTomo executable"),
        CUDA,
        ("External ALN", "Aligned STAR tables"),
        PY_LIMIT,
    ),
    EXCLUDE: Program(
        "selection",
        "RELION Python (Napari GUI)",
        (*PY_DEPS, "Napari"),
        ("Graphical session",),
        ("Selected STAR tables",),
        "Requires a GUI, outside the Stage 6 CLI scope.",
    ),
}


def verified(path: Path, sha: str) -> str:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Reconcile changed source {path}")
    return raw.decode()


def cpp_fields(file: str, source: str) -> dict[str, Parsed]:
    """Read exact active IOParser declarations in these pinned source files."""
    result = {}
    for n, line in enumerate(source.splitlines(), 1):
        expression = line.strip()
        if expression.startswith("//"):
            continue
        match = re.search(
            r'parser\.(getOption|checkOption)\(\s*"--([\w-]+)"', expression
        )
        if not match:
            continue
        method, name = match.groups()
        ref = f"RELION/src/{file}:{n}"
        if method == "checkOption":
            result[name] = Parsed("flag", False, ref)
            continue
        kind = "str"
        if "textToInteger" in expression:
            kind = "int"
        elif "textToDouble" in expression or "textToFloat" in expression:
            kind = "float"
        default: object = None
        if name == "theme":
            default = "molten"
        else:
            tokens = re.findall(r'"((?:[^"\\]|\\.)*)"', expression[match.end() :])
            if len(tokens) > 1 and tokens[1]:
                default = {"int": int, "float": float, "str": str}[kind](tokens[1])
        result[name] = Parsed(kind, default, ref)
    return result


def python_fields(file: str, source: str) -> dict[str, Parsed]:
    # Read annotations without importing the optional backend or provisioning it.
    function = next(
        f
        for f in ast.parse(source).body
        if isinstance(f, ast.FunctionDef) and f.decorator_list
    )
    result = {}
    for param, default in zip(function.args.args, function.args.defaults, strict=True):
        annotation = ast.unparse(param.annotation) if param.annotation else ""
        annotation = (
            annotation.removeprefix("Optional[").removesuffix("]")
            if annotation.startswith("Optional[")
            else annotation
        )
        kind = {
            "int": "int",
            "str": "str",
            "float": "float",
            "Path": "path",
            "bool": "flag",
            "List[int]": "int_list",
        }[annotation]
        if isinstance(default, ast.Call):
            default = default.args[0]
        value = ast.literal_eval(default)
        if value is Ellipsis:
            value = None
        elif value is not None and kind == "float":
            value = float(value)
        result[param.arg.replace("_", "-")] = Parsed(
            kind, value, f"RELION/src/{file}:{param.lineno}"
        )
    result["pipeline_control"] = Parsed(
        "path", None, f"RELION/src/{PY}_utils/relion.py:46-50"
    )
    return result


class Catalogue:
    def __init__(self, src: Path):
        inventory = json.loads(
            verified(
                H0 / "geometry-index.json",
                "3bfb3c8b0f4d8a6852bcb7e06375bd6404734780e88bb9b635e73bad04090fae",
            )
        )
        if inventory["builds"]["RELION"] != BUILD:
            raise ValueError("RELION build drift")
        sources = {
            file: verified(src / file, sha) for file, sha in EXTRA_HASHES.items()
        }
        for file in (*ASSIGNED.values(), JAZ + "programs/tomo_ctf.cpp"):
            if file not in sources:
                sources[file] = verified(
                    src / file, inventory["sources"][f"RELION/{Path(file).name}"]
                )
        help_text = verified(
            H0 / "help/relion.txt", inventory["sources"]["RELION/relion.txt"]
        )
        self.help = {
            m[1]: i
            for i, line in enumerate(help_text.splitlines(), 1)
            if (m := re.match(r"^\s+--([\w-]+)", line))
        }
        self.h0 = {
            (o["tool"], o["option"])
            for o in inventory["options"]
            if o["package"] == "RELION"
        }
        self.fields = {
            tool: cpp_fields(file, sources[file]) for tool, file in ASSIGNED.items()
        }
        optimisation = cpp_fields(OPT, sources[OPT])
        display = cpp_fields("jaz/util/log.cpp", sources["jaz/util/log.cpp"])
        self.fields[RECON].update({n: optimisation[n] for n in ("i", "t")}, **display)
        self.fields[REFINE].update(
            {n: v for n, v in optimisation.items() if n != "man"}, **display
        )
        base = JAZ + "programs/refinement.cpp"
        self.fields[REFINE].update(cpp_fields(base, sources[base]))
        for tool in ASSIGNED:
            self.fields[tool].update(
                {
                    "help": Parsed("flag", False, "RELION/src/args.cpp:297-300"),
                    "version": Parsed("flag", False, "RELION/src/args.cpp:163-166"),
                    "pipeline_control": Parsed(
                        "path", None, "RELION/src/args.cpp:169-172"
                    ),
                    "continue": Parsed("flag", False, "RELION/src/args.cpp:297-300"),
                }
            )
        for tool, file in PYTHON_ROUTES.items():
            self.fields[tool] = python_fields(file, sources[file])
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}

    def add(
        self,
        tool: str,
        name: str,
        summary: str,
        limits: str,
        *,
        units: str = "dimensionless",
        coverage: str = "common",
        kind: str | None = None,
        role: str | None = None,
        needs: tuple[str, ...] = (),
        conflicts: tuple[str, ...] = (),
        overrides: tuple[str, ...] = (),
        products: tuple[str, ...] = (),
        resources: tuple[str, ...] = (),
        engine: str | None = None,
        refs: tuple[str, ...] = (),
        test: str = "",
        **bounds: Any,
    ) -> None:
        key = (tool, name)
        if key in self.rows:
            raise ValueError(f"Duplicate {key}")
        p = PROGRAMS[tool]
        field = self.fields[tool][name]
        evidence = [field.reference]
        if field.kind == "float" and tool in (CTF, ALIGN, MOTION):
            evidence.append("RELION/src/strings.cpp:220-236")
        if tool == RECON:
            if name in self.help:
                evidence.append(f"RELION/relion.txt:{self.help[name]}")
            if name in {
                "t",
                "tn",
                "o",
                "w",
                "h",
                "d",
                "x0",
                "y0",
                "z0",
                "j",
                "no_weight",
            }:
                evidence.append("evidence/stage-5/H0/geometry/volumes.log:12-13")
        elif tool == REFINE:
            coverage = "excluded"
            evidence.append(f"RELION/src/{JAZ}programs/refinement.cpp:28-65")
        elif tool == TOMO_CTF:
            if coverage != "excluded":
                coverage = "experimental"
            evidence.append(f"RELION/src/{JAZ}programs/tomo_ctf.cpp:16-51")
        elif tool == EXCLUDE:
            coverage = "excluded"
            evidence.append(f"RELION/src/{PYTHON_ROUTES[tool]}:22-41")
        for ref in refs:
            if ref.startswith(":"):
                ref = ASSIGNED.get(tool, PYTHON_ROUTES.get(tool, "")) + ref
            evidence.append(
                "RELION/src/" + ref if not ref.startswith("reverse_engineer/") else ref
            )
        check = {
            "common": "Compare native and adapted settings and products, test boundaries and interactions, then replay after reload.",
            "advanced": "Check typed delivery and include in a representative interaction, boundary and replay profile.",
            "experimental": "Deferred. Require focused controls before exposing this behavior.",
            "excluded": "Exclude from scientific execution.",
            "undocumented": "Investigate separately. No support without approval.",
        }[coverage]
        support = p.support
        if coverage == "excluded" and tool not in (REFINE, EXCLUDE):
            support = "Outside scientific execution. " + limits
        if coverage == "experimental":
            support = "Deferred. " + support
        self.rows[key] = {
            "package": "RELION",
            "build": BUILD,
            "tool": tool,
            "option": name,
            "kind": kind or field.kind,
            "default": field.default,
            "summary": summary,
            "limits": limits,
            "units": units,
            "aliases": [],
            "coverage": coverage,
            "engine": engine or p.engine,
            "roles": (role or p.roles).split(),
            "dependencies": [*p.needs, *needs],
            "exclusions": list(conflicts),
            "overrides": list(overrides),
            "resources": list(resources or p.resources),
            "products": list(products or p.products),
            "support": support,
            "checks": " ".join(filter(None, [check, test])),
            "evidence": list(dict.fromkeys(evidence)),
            **bounds,
        }

    def finish(self) -> list[dict[str, Any]]:
        expected = {
            (tool, name) for tool, fields in self.fields.items() for name in fields
        }
        missing = (expected | self.h0) - self.rows.keys()
        if missing or len(self.h0) != 160 or len(self.help) != 36:
            raise ValueError(f"Reconcile source and H0 coverage {sorted(missing)}")
        return [self.rows[k] for k in sorted(self.rows)]


def shared(c: Catalogue) -> None:
    for tool in ASSIGNED:
        for name, action, limits in (
            ("version", "Report the worker version.", "Exits without processing."),
            (
                "help",
                "Print the worker option table.",
                "Single-dash -h requests usage. Double-dash --h means height in reconstruction.",
            ),
            (
                "continue",
                "Show usage when issued alone.",
                "The generic argument parser treats this as a usage request only when given alone. It cannot resume this workflow.",
            ),
        ):
            c.add(
                tool,
                name,
                action,
                limits,
                coverage="excluded",
                role="diagnostic",
                products=("Console text",),
                resources=("CPU",),
            )
        c.add(
            tool,
            "pipeline_control",
            "Set the RELION pipeline output prefix.",
            "Optional pipeline integration. WedgeTomo retains control over attempt status.",
            coverage="excluded",
            role="operation",
            units="path",
        )
    for tool in (RECON, REFINE):
        c.add(
            tool,
            "theme",
            "Choose console colours.",
            "The default can be read from the user’s theme file. Selecting a theme can persist it.",
            coverage="excluded",
            role="diagnostic",
            choices=[
                "molten",
                "metal",
                "starlight",
                "inferno",
                "gfp",
                "mcherry",
                "hal",
                "sal",
                "summer",
                "winter",
                "monochrome",
                "classic",
            ],
            refs=("jaz/util/log.cpp:90-115", "jaz/util/log.cpp:149-185"),
        )
        c.add(
            tool,
            "list_themes",
            "List display styles and exit.",
            "Does not run a scientific operation.",
            coverage="excluded",
            role="diagnostic",
            products=("Theme list",),
        )
    for tool, source, unit, resume in (
        (
            MOTION,
            "Input tilt series, movie STAR or file pattern.",
            "movies",
            "Checks output images and requested spectra.",
        ),
        (
            CTF,
            "Input tilt series, micrograph STAR or file pattern.",
            "micrographs",
            "Checks previously calculated fit records.",
        ),
        (
            ALIGN,
            "Input tomography STAR.",
            "tomograms",
            "Checks expected files for the selected alignment engine.",
        ),
    ):
        c.add(
            tool,
            "i",
            source,
            "Required. Verify the exact series and all referenced image identities.",
            kind="path",
            units="path",
            role="input",
        )
        c.add(
            tool,
            "o",
            "Choose a separate result directory.",
            "Use a fresh attempt directory to avoid stale results.",
            kind="path",
            units="directory",
            role="output",
        )
        c.add(
            tool,
            "only_do_unfinished",
            "Skip existing work.",
            resume
            + " Native presence checks cannot verify the selected inputs."
            + (
                " Resuming a partial tilt series can misassign dose or search bounds. Restart from all original inputs."
                if tool in (MOTION, CTF)
                else ""
            ),
            coverage="advanced",
            role="operation",
            refs=({MOTION: ":343-355", CTF: ":277-281", ALIGN: ":266-276"}[tool],),
        )
        c.add(
            tool,
            "do_at_most",
            "Limit the number of pending items processed.",
            "A negative value is the unrestricted default. Account for unprocessed inputs.",
            coverage="advanced",
            role="resource",
            units=unit,
        )


def reconstruction(c: Catalogue) -> None:
    from functools import partial

    add = partial(c.add, RECON)
    add(
        "i",
        "Read the optimisation-set STAR.",
        "Optional when t supplies the tomogram set directly.",
        kind="path",
        units="path",
        role="input",
        overrides=("Explicit t takes precedence over its entry in i",),
        refs=(OPT + ":58-74", ":88-95"),
    )
    add(
        "t",
        "Read the tomogram-set STAR.",
        "Required unless i supplies a tomogram set. Check global and per-view identity, pixel spacing, optics and projection columns.",
        kind="path",
        units="path",
        role="input",
        overrides=(
            "Overrides the tomogram set in i",
            "Legacy projection rows take precedence over angle and shift columns",
        ),
        refs=(OPT + ":58-74", OPT + ":128-131", T + ":352-405"),
        test="Compare signed rays on asymmetric off-axis points and reject conflicting geometry.",
    )
    add(
        "tn",
        "Choose a single series by name.",
        "The default * iterates over the entire set. Require an exact, unique identity for single-series execution.",
        units="series name",
        role="selection",
        refs=(":176-198",),
    )
    add(
        "o",
        "Set the native output prefix.",
        "Required. Even for one tomogram the worker appends tomograms/rec_NAME.mrc. Supply a private directory with trailing slash.",
        kind="path",
        units="directory",
        role="output",
        products=(
            "MRC map or half pair",
            "Optional projection",
            "Updated STAR for multiple tomograms or tilt offset",
        ),
        refs=(":279-302", ":926-946"),
    )
    add(
        "only_do_unfinished",
        "Skip existing volumes in the all-series loop.",
        "Existing file presence does not verify completeness. No skip in the named single-series path.",
        needs=("tn *",),
        role="operation",
        coverage="advanced",
        refs=(":176-198",),
    )
    add(
        "generate_split_tomograms",
        "Reconstruct separate even and odd sums.",
        "Use matched per-view halves. The legacy single-stack reader lacks separate half selection. Verify parity and avoid duplicate halves.",
        needs=("Real-space reconstruction", "Matching even and odd image columns"),
        conflicts=("fourier",),
        overrides=("The Fourier branch takes precedence over split reconstruction",),
        products=("Even _half1 map", "Odd _half2 map"),
        refs=(":256-267", ":649-662", T + ":191-255"),
        test="Cross-check both native half maps against distinct frame sums.",
    )
    for name, axis, rounding in (
        ("w", "X", "rounds to nearest"),
        ("h", "Y", "rounds to nearest"),
        ("d", "Z", "truncates"),
    ):
        add(
            name,
            f"Select the unbinned {axis} dimension.",
            f"Required positive count. Real-space reconstruction divides by spacing and {rounding}. Keep at least one output voxel.",
            units="input px",
            minimum=1,
            refs=(":683-685", T + ":164-175"),
            test="Check signed bounds, lattice centre and output dimensions.",
        )
    add(
        "bin",
        "Set isotropic voxel spacing in input-pixel units.",
        "Positive factor. The real-space resampling threshold is 0.01 from unity. Verify pitch even near that threshold.",
        units="factor",
        minimum=0,
        overrides=("Positive binned_angpix replaces bin",),
        refs=(":675-723",),
        test="Check actual sample spacing, filtered stack and output shape.",
    )
    add(
        "binned_angpix",
        "Request an absolute output pitch.",
        "Positive values override bin. −1 keeps the relative setting on the real-space path. Supply positive spacing for Fourier shifts, CTF and headers. The warning mentions force_header_angpix but the pinned parser has no such option.",
        units="Å/px",
        overrides=(
            "Replaces bin when positive",
            "Fourier rounds the working box to even size and updates the pitch",
        ),
        refs=(":423-437", ":557-562", ":611-613", ":676-679"),
        test="Compare the achieved pitch with the requested one after rounding.",
    )
    add(
        "tiltangle_offset",
        "Add a signed offset to each Y tilt.",
        "Applied before name selection. Complete legacy projection rows can still override the adjusted angles.",
        units="degrees",
        needs=("Per-view Y tilt columns",),
        overrides=("Changes the tilt table for all tomograms",),
        refs=(":167-174", T + ":554-564", T + ":352-405"),
        test="Check reloaded STAR rows and projections at known offsets.",
    )
    add(
        "bfactor_per_edose",
        "Set the B factor per unit exposure.",
        "The only use after parsing is positive metadata output in the MPI finalizer. No pixel weighting by this switch in the pinned CPU algorithm.",
        units="Å² per (e⁻/Å²)",
        role="dose",
        coverage="advanced",
        overrides=("Serial writeOutput defaults to false for the all-metadata pass",),
        refs=(
            ":281-286",
            ":893-895",
            JAZ + "apps/reconstruct_tomogram.cpp:11-14",
            JAZ + "programs/reconstruct_tomogram.h:90",
            JAZ + "apps/reconstruct_tomogram_mpi.cpp:39-43",
        ),
        test="Distinguish argument delivery from an actual dose operation by comparing spectra.",
    )
    add(
        "j",
        "Set OpenMP workers per process.",
        "Positive count within the CPU budget. An MPI build partitions tomograms across ranks independently.",
        units="threads",
        minimum=1,
        role="resource",
        refs=(":238-242", ":445", ":743"),
    )
    real = ("Real-space backprojection",)
    fourier = ("fourier",)
    add(
        "no_weight",
        "Disable the default post-backprojection weight.",
        "Leaves per-view DC removal active unless keep_mean is set. CTF can still trigger PSF division.",
        needs=real,
        overrides=(
            "With ctf, Wiener correction remains active unless skip_wiener is set",
        ),
        refs=(":664-667", ":795-813"),
        test="Compare every voxel against the signed mean-subtracted ray prediction.",
    )
    add(
        "pre_weight",
        "Apply a two-dimensional preweight before backprojection.",
        "Disables ordinary post-weighting but CTF can still trigger Wiener correction.",
        needs=real,
        overrides=("Sets applyWeight false",),
        refs=(":153-156", ":783-795"),
        test="Check weighting order and the measured frequency response.",
    )
    add(
        "Fc",
        "Downsample projections by Fourier cropping.",
        "Only used on the real-space path when resampling is active. Omission uses filtered downsampling.",
        needs=(*real, "Nonunit effective spacing"),
        refs=(":700-715",),
    )
    add(
        "SNR",
        "Set the real-space Wiener signal-to-noise ratio.",
        "Strictly positive. The reciprocal enters PSF correction. Inactive when Wiener division is bypassed.",
        needs=(*real, "Post-weight or CTF enabled"),
        conflicts=("skip_wiener",),
        minimum=0,
        refs=(":795-813",),
    )
    add(
        "ctf",
        "Apply projection CTFs before real-space backprojection.",
        "Central CTF at each view. Below the first peak the factor is always one before scaling. A missing scale defaults to the cosine of adjusted Y tilt.",
        needs=(*real, "Matched per-view defocus, optics and hand"),
        overrides=(
            "Enables PSF correction despite no_weight unless skip_wiener is present",
        ),
        refs=(":305-319", ":736-781", ":795-813"),
        test="Check sign, phase convention, amplitude and scale factors against independent CTF values.",
    )
    add(
        "skip_wiener",
        "Keep CTF premultiplication without Wiener division.",
        "Forces real-space CTF, including the fixed first-peak behavior. Preserves per-view scale without dose filtering.",
        needs=(*real, "Valid per-view optics"),
        overrides=("Forces ctf on", "Bypasses Wiener division"),
        refs=(":121-122", ":736-781", ":795-813"),
    )
    add(
        "keep_mean",
        "Retain the DC component in each projection.",
        "Real-space processing subtracts each view mean by default.",
        needs=real,
        refs=(":664-667",),
        test="Use different offsets per view to distinguish per-image and stack-wide subtraction.",
    )
    for name, label in (("td", "distance"), ("tf", "falloff")):
        add(
            name,
            f"Set edge taper {label}.",
            "Nonnegative in the resampled image grid. Both values zero disable taper. The maximum contributing taper scales each voxel.",
            units="resampled px",
            needs=real,
            minimum=0,
            coverage="advanced",
            refs=(":790-792", BP + ":149-195"),
        )
    for name in ("x0", "y0", "z0"):
        add(
            name,
            f"Set the {name[0].upper()} coordinate at output index zero.",
            "Signed input-pixel offset before multiplying by projection matrices. H0 used 0.5, distinct from the native default.",
            units="input px",
            needs=real,
            refs=(":730", ":790-792", BP + ":160-168"),
            test="Predict signed displacement and distinguish an origin error from scaling.",
        )
    add(
        "fourier",
        "Use CPU Fourier inversion with CTF premultiplication.",
        "Requires calibrated positive binned_angpix. Wiener mode reads both halves. Either defocus below 100 Å silently drops the view. Refuse affected series.",
        needs=(
            "Positive binned_angpix",
            "Per-view defocus U and V ≥100 Å",
            "Matched halves unless skip_fourier_wiener",
        ),
        conflicts=("generate_split_tomograms", "Real-space-only options"),
        overrides=(
            "Bypasses the real-space and split branches",
            "Uses CTF even without ctf",
            "Resets CTF scale to 1",
        ),
        refs=(":256-267", ":399-410", ":448-453", ":557-589"),
        test="Verify all views contribute. Compare independently calibrated spectral coverage, scale, phase and hand.",
    )
    add(
        "skip_fourier_wiener",
        "Use the full image stack and skip Fourier Wiener division.",
        "Premultiplication by CTF remains active. The ordinary skip_wiener option controls a different path.",
        needs=fourier,
        overrides=("Loads full images instead of the parity pair",),
        refs=(":399-407", ":581-589"),
    )
    add(
        "lambda",
        "Regularise the CTF-corrected Fourier SNR estimate.",
        "Nonnegative smoothness penalty active during Wiener filtering.",
        needs=(*fourier, "Fourier Wiener filter"),
        minimum=0,
        conflicts=("skip_fourier_wiener",),
        coverage="advanced",
        refs=(":321-356", ":569-579"),
    )
    add(
        "ctf_intact_first_peak",
        "Preserve frequencies up to the first CTF peak.",
        "Fourier mode only. The real-space CTF branch always preserves the first peak before scaling.",
        needs=fourier,
        coverage="advanced",
        refs=(":559-562",),
    )
    add(
        "do_proj",
        "Also save a Z-slab sum.",
        "The sum uses an inclusive slab and clips at the available depth.",
        products=("Tomogram", "2D MRC projection"),
        coverage="advanced",
        refs=(":621-640", ":838-865"),
        test="Independently sum the recorded slices.",
    )
    add(
        "centre_proj",
        "Offset the slab centre along Z.",
        "Signed displacement relative to floor(depth/2).",
        needs=("do_proj",),
        units="output px",
        coverage="advanced",
        refs=(":627-635", ":842-850"),
    )
    add(
        "thickness_proj",
        "Set the nominal slab width.",
        "Inclusive endpoints give 2×floor(width/2)+1 slices before clipping. The default 10 covers 11 where available.",
        needs=("do_proj",),
        minimum=0,
        units="output px",
        coverage="advanced",
        refs=(":627-635", ":842-850"),
    )


def motion(c: Catalogue) -> None:
    from functools import partial

    add = partial(c.add, MOTION)
    own = ("use_own",)
    external = ("use_motioncor2",)
    add(
        "use_own",
        "Fit movie motion with RELION’s own CPU worker.",
        "Choose exactly one engine. The native implementation uses OpenMP.",
        conflicts=external,
        engine="relion_run_motioncorr (CPU/OpenMP)",
        resources=CPU,
        refs=(":140-141", ":1107-1135"),
    )
    add(
        "use_motioncor2",
        "Delegate motion correction to MotionCor2.",
        "Requires a licensed external engine and a device-enabled manager. The CPU-only "
        "manager reads the arguments but cannot initialize MotionCor2 GPU selection.",
        needs=("MotionCor2 executable",),
        conflicts=(*own, "float16", "grouping_for_ps > 0"),
        engine="relion_run_motioncorr to external MotionCor2",
        resources=CUDA,
        refs=(":140-145", ":173-194", ":228-237", ":552-644"),
    )
    add(
        "motioncor2_exe",
        "Select the external executable.",
        "The environment variable RELION_MOTIONCOR2_EXECUTABLE supplies a fallback. Missing paths block delegation.",
        needs=external,
        kind="path",
        units="path",
        coverage="advanced",
        refs=(":173-184",),
    )
    add(
        "other_motioncor2_args",
        "Native free-form external options.",
        "Unvalidated pass-through text is excluded. Use typed parameters for documented behavior.",
        coverage="excluded",
        needs=external,
        refs=(":186-189", ":629-630"),
    )
    add(
        "gpu",
        "Assign MotionCor2 devices by rank.",
        "Optional colon-separated IDs by rank. A CPU-only manager parses the string but cannot assign MotionCor2 devices.",
        needs=external,
        units="GPU ID groups",
        role="resource",
        refs=(":228-237", ":632-644"),
    )
    add(
        "skip_logfile",
        "Suppress plots of fitted tracks.",
        "This changes the PDF report. Verify the saved motion records separately.",
        coverage="advanced",
        role="quality",
    )
    add(
        "j",
        "Choose CPU threads per movie.",
        "Positive count for one movie worker.",
        units="threads",
        minimum=1,
        role="resource",
    )
    add(
        "max_io_threads",
        "Cap per-movie readers.",
        "A positive value limits j. Otherwise j is used.",
        units="threads",
        needs=own,
        coverage="advanced",
        role="resource",
        refs=(":1123-1129",),
    )
    add(
        "grouping_for_ps",
        "Sum power spectra across frame groups.",
        "Positive group size enables spectra. −1 disables them. Needed for float16.",
        needs=own,
        conflicts=("use_motioncor2 with positive grouping_for_ps",),
        units="frames",
        products=("Summed power spectra",),
        refs=(":144-145", ":191-194", ":1410-1425"),
    )
    add(
        "ps_size",
        "Set the spectrum width.",
        "Use an even positive pixel count with spectral grouping enabled.",
        units="px",
        minimum=1,
        needs=(*own, "grouping_for_ps > 0"),
        coverage="advanced",
    )
    add(
        "first_frame_sum",
        "Set the first included frame.",
        "One-based, inclusive. Never exceed the last selected frame. Keep earlier dose in the exposure ledger.",
        minimum=1,
        units="frame index",
        refs=(":582-588", ":1163-1173"),
    )
    add(
        "last_frame_sum",
        "Set the last included frame.",
        "One-based, inclusive. Zero or less keeps the remaining frames. Check the actual movie length.",
        units="frame index",
        refs=(":589-601", ":1163-1173"),
    )
    add(
        "eer_grouping",
        "Group EER pages into rendered frames.",
        "Positive integer divisor of the page count. RELION uses integer division and silently drops the remainder. Refuse nondivisible inputs.",
        units="raw pages per rendered frame",
        minimum=1,
        needs=(*own, "EER movie"),
        refs=(":1145-1149", ":1239"),
        test="At 1148 pages, grouping 40 omits 28. Verify event counts and the final page.",
    )
    add(
        "eer_upsampling",
        "Set the EER sampling grid.",
        "1 gives physical sampling, 2 doubles each detector dimension. Preserve pitch and match the gain field.",
        choices=[1, 2],
        needs=(*own, "EER movie"),
        units="factor",
        refs=(":1145-1149",),
    )
    add(
        "bin_factor",
        "Set the movie downsampling ratio.",
        "Positive. The CPU output dimensions must be even. MotionCor2 gets FtBin only above 1.",
        units="factor",
        minimum=0,
        overrides=("Within 0.01 of unity the native runner disables early binning",),
        refs=(":136-138", ":603-604", ":1382-1388", ":2596-2601"),
    )
    add(
        "bfactor",
        "Set correlation filtering for motion estimation.",
        "Use a physically appropriate nonnegative filter. Automatic correlation downsampling also uses this value.",
        units="px²",
        minimum=0,
        refs=(":571", ":2296-2305"),
    )
    add(
        "gainref",
        "Reference a detector gain map.",
        "Optional, detector dimensions must match. DigitalMicrograph gain references are rejected.",
        kind="path",
        units="path",
        needs=("Verified gain orientation",),
        conflicts=("Prior gain correction",),
        refs=(":424-462", ":1229"),
    )
    add(
        "gain_rot",
        "Rotate gain by clockwise quarter turns in the RELION display frame.",
        "0 through 3. Verify orientation in stored detector coordinates.",
        choices=[0, 1, 2, 3],
        units="quarter turns",
        needs=("gainref",),
        overrides=("Rotate before gain_flip",),
        refs=(":436-455",),
    )
    add(
        "gain_flip",
        "Reflect the gain after rotation.",
        "0 leaves the gain unchanged, 1 flips Y and 2 flips X.",
        choices=[0, 1, 2],
        needs=("gainref",),
        refs=(":447-455",),
    )
    for name in ("patch_x", "patch_y"):
        add(
            name,
            f"Set the movie patch count along {name[-1].upper()}.",
            "Positive count. The CPU path needs more than two patches on each axis to perform local alignment.",
            units="patches",
            minimum=1,
            overrides=("Both patch counts must exceed 2 or the native fit is global",),
            refs=(":206-212", ":1532-1538"),
        )
    add(
        "group_frames",
        "Combine movie frames for estimating shifts.",
        "Positive group size. Distinguish these groups from raw EER integration.",
        units="frames",
        minimum=1,
        refs=(":576-577", ":1900"),
    )
    add(
        "defect_file",
        "Specify bad detector regions or a binary defect map.",
        "Optional rectangle text in x, y, width, height format or a map marking bad pixels with 1. SerialEM text is incompatible.",
        kind="path",
        units="path",
        coverage="advanced",
        refs=(":165-170", ":613-619"),
    )
    add(
        "archive",
        "Archive movies through MotionCor2.",
        "Optional private output directory for converted MRC data. Include storage in the estimate.",
        kind="path",
        units="directory",
        coverage="advanced",
        needs=external,
        products=("Converted movie archive",),
        refs=(":626-627",),
    )
    add(
        "even_odd_split",
        "Generate separate odd and even image sums.",
        "On the CPU path, dose-weighted jobs need save_noDW to enter the unweighted split branch.",
        products=("Even and odd MRC sums",),
        refs=(":621-624", ":1770", ":1801-1831"),
        test="Verify both outputs and disjoint parity membership.",
    )
    add(
        "dose_weighting",
        "Weight frames according to accumulated dose.",
        "The CPU path checks 100, 200 and 300 kV within 2 kV. It uses the dose after each included frame.",
        needs=(
            "Calibrated voltage and pixel size",
            "dose_per_frame and known prior exposure",
        ),
        conflicts=("Already dose-weighted input",),
        refs=(":606-611", ":1837-1853"),
    )
    for name, label, units in (
        ("angpix", "physical movie pixel size", "Å/px"),
        ("voltage", "accelerating voltage", "kV"),
    ):
        add(
            name,
            f"Set the {label}.",
            "−1 requires the value from STAR optics. Otherwise supply a positive value consistent with the acquisition.",
            units=units,
            overrides=("Existing STAR optics take precedence",),
            refs=(":219-226", ":296-316"),
        )
    add(
        "dose_per_frame",
        "Set exposure per processed movie frame.",
        "Positive for dose weighting and the early/late motion statistic. "
        "For EER convert raw-page doses to doses per rendered group.",
        units="e⁻/Å² per frame",
        minimum=0,
        refs=(":955-957", ":1147-1149", ":1239", ":1845-1848"),
    )
    add(
        "preexposure",
        "Add exposure accumulated before movie processing.",
        "Nonnegative additional exposure. Avoid counting the stored prior twice.",
        units="e⁻/Å²",
        minimum=0,
        overrides=("Added to per-image STAR pre-exposure",),
        refs=(":276-283", ":517-518"),
    )
    add(
        "float16",
        "Write half-precision MRC mode 12.",
        "Only the CPU path with saved power spectra accepts this request. Lossy publication is prohibited at Stage 6.",
        needs=(*own, "grouping_for_ps > 0"),
        conflicts=external,
        coverage="advanced",
        refs=(":142-145", ":1821"),
    )
    add(
        "skip_defect",
        "Disable hot-pixel detection.",
        "Applies to RELION’s own motion engine.",
        needs=own,
        coverage="advanced",
        refs=(":149", ":1272-1370"),
    )
    add(
        "save_noDW",
        "Keep an unweighted corrected sum as well.",
        "Effective alongside dose weighting. Preserve both inputs to downstream optics and their distinct histories.",
        needs=("dose_weighting",),
        products=("Unweighted _noDW.mrc", "Dose-weighted sum"),
        refs=(":662-665", ":1770-1822"),
    )
    add(
        "max_iter",
        "Limit iterative motion fitting.",
        "Positive count for the native route. Nondefault values are rejected on the external path.",
        minimum=1,
        units="iterations",
        coverage="advanced",
        needs=own,
        refs=(":128-130",),
    )
    add(
        "interpolate_shifts",
        "Interpolate motion shifts.",
        "The pinned declaration explicitly labels this option experimental.",
        needs=own,
        coverage="experimental",
        refs=(":1599",),
    )
    add(
        "ccf_downsample",
        "Rescale the correlation map.",
        "0 requests automatic selection based on B factor. Positive values may not exceed 1.",
        minimum=0,
        maximum=1,
        units="factor",
        coverage="advanced",
        needs=own,
        refs=(":148", ":2296-2305"),
    )
    add(
        "early_binning",
        "Request resampling before alignment.",
        "The flag is absent by default, but early binning is already enabled unless disabled or within 0.01 of unit binning.",
        needs=own,
        overrides=("no_early_binning takes precedence",),
        refs=(":133-138",),
    )
    add(
        "no_early_binning",
        "Move binning after motion fitting.",
        "Can increase working memory. Verify pitch and retained frequencies.",
        needs=own,
        overrides=("Disables early binning",),
        refs=(":133-138", ":1787-1788"),
    )
    add(
        "dose_motionstats_cutoff",
        "Separate early and late motion in the report.",
        "Compare to cumulative exposure using pre-exposure and frame dose.",
        units="e⁻/Å²",
        minimum=0,
        role="quality",
        needs=("Positive frame dose",),
        coverage="advanced",
        refs=(":956",),
    )


def ctffind(c: Catalogue) -> None:
    from functools import partial

    add = partial(c.add, CTF)
    v4 = ("is_ctffind4",)
    add(
        "use_noDW",
        "Estimate from unweighted averages.",
        "Requires rlnMicrographNameNoDW. Input spectra override this choice.",
        needs=("Unweighted images in STAR",),
        overrides=("Disabled by use_given_ps",),
        refs=(":119-120", ":151-157"),
    )
    add(
        "only_make_star",
        "Merge existing fit logs without running an estimator.",
        "Require complete matching logs. Distinguish consolidation from fresh fitting.",
        needs=("Verified prior logs",),
        engine="relion_run_ctffind (log consolidation)",
        coverage="advanced",
        products=("CTF STAR",),
    )
    add(
        "ctfWin",
        "Crop to a centred square for CTF fitting.",
        "−1 disables cropping. Otherwise use a positive side length fitting the image.",
        units="px",
        conflicts=("Positive ctfWin with use_given_ps or CTFFIND4 movie Thon rings",),
        refs=(":116-117", ":348-349", ":700-720"),
    )
    add(
        "localsearch_nominal_defocus",
        "Use a local defocus search radius.",
        "Positive range centres on negative nominal µm converted by −10000. Missing nominal defocus reverts to global bounds.",
        units="Å",
        overrides=(
            "Lower limit is max(dFMin, nominal − range)",
            "Upper limit becomes nominal + range",
        ),
        refs=(":159-162", ":190-194", ":590-595"),
    )
    add(
        "exp_factor_dose",
        "Limit the finest fit resolution by exposure.",
        "Positive scale activates tomography adjustment. Nonpositive disables it.",
        units="e⁻/Å²",
        needs=("Per-view prior exposures",),
        overrides=("ResMax becomes min(ResMax × exp(prior/scale), 0.9 × ResMin)",),
        refs=(":579-588",),
    )
    for name, label, units in (
        ("CS", "spherical aberration", "mm"),
        ("HT", "accelerating voltage", "kV"),
        ("AmpCnst", "amplitude contrast", "fraction"),
        ("angpix", "image sampling", "Å/px"),
    ):
        add(
            name,
            f"Supply missing {label}.",
            "−1 requires a valid value from STAR. Verify physical units against the acquisition.",
            units=units,
            overrides=(
                "Existing optics take precedence",
                "Input spectra provide their own pitch"
                if name == "angpix"
                else "Per-optics-group parameters must agree",
            ),
            refs=(":207-249", ":722-730"),
        )
    add(
        "ctffind_exe",
        "Select the external CTFFIND worker.",
        "Falls back to RELION_CTFFIND_EXECUTABLE. Require the matching input dialect.",
        units="path",
        kind="path",
        coverage="advanced",
        refs=(":98-105",),
    )
    add(
        "Box",
        "Set FFT window size.",
        "Use a positive whole pixel count. The v4 path stores this as an integer.",
        units="px",
        minimum=1,
        overrides=("use_given_ps takes the input spectrum width",),
        refs=(":722-730",),
    )
    for name, label in (("ResMin", "coarsest"), ("ResMax", "finest")):
        add(
            name,
            f"Set the {label} fit resolution.",
            "Positive. ResMin must exceed ResMax as a distance. Check the sampling limit."
            + (
                " CTFFIND 4.1.14 rejects values above 50 Å. The project profile explicitly sets 30 Å."
                if name == "ResMin"
                else ""
            ),
            units="Å",
            minimum=0,
            overrides=("exp_factor_dose adjusts ResMax in tomography",),
            refs=(":575-588",),
        )
    for name, label in (
        ("dFMin", "minimum defocus"),
        ("dFMax", "maximum defocus"),
        ("FStep", "defocus increment"),
        ("dAst", "tolerated astigmatism"),
    ):
        add(
            name,
            f"Set the {label}.",
            "Require ordered bounds, positive step and nonnegative astigmatism tolerance.",
            units="Å",
            minimum=0,
            overrides=("Local nominal search changes defocus bounds",)
            if name.startswith("dF")
            else (),
            refs=(":590-595", ":760-777"),
        )
    add(
        "is_ctffind4",
        "Choose the CTFFIND 4.1+ input dialect.",
        "Requires a compatible estimator and matching result parser.",
        needs=("CTFFIND 4.1 or newer",),
        refs=(":683-801",),
    )
    add(
        "use_given_ps",
        "Read supplied amplitude spectra.",
        "Requires the matching STAR power spectrum column. Header width and pitch replace Box and angpix.",
        needs=(*v4, "rlnCtfPowerSpectrum"),
        conflicts=("do_movie_thon_rings", "ctfWin other than −1"),
        overrides=("Suppresses use_noDW",),
        refs=(":113-123", ":156-157", ":722-734"),
    )
    for name, label in (("ice_min", "lower"), ("ice_max", "upper")):
        add(
            name,
            f"Set the {label} ice-ring frequency.",
            "Use positive ordered bounds covered by _avrot.txt. These limit the "
            "ice-ring density sum independently of extra_ice_stats.",
            units="Å⁻¹",
            minimum=0,
            needs=v4,
            refs=(":816-824", ":992-1024"),
            role="quality",
            coverage="advanced",
        )
    add(
        "extra_ice_stats",
        "Measure additional ice statistics.",
        "The extra power fraction and kurtosis use fixed diagnostic-image bands. "
        "Changing ice_min or ice_max affects the separate ice-ring density only.",
        needs=("use_given_ps",),
        role="quality",
        coverage="advanced",
        refs=(":122-123", ":1027-1084"),
    )
    add(
        "do_movie_thon_rings",
        "Estimate using movie-frame spectra.",
        "Use a compatible CTFFIND version and matching movie files.",
        needs=v4,
        conflicts=("use_given_ps", "ctfWin > 0"),
        refs=(":113-114", ":348-349"),
    )
    add(
        "avg_movie_frames",
        "Group movie frames for Thon rings.",
        "Positive count within each movie.",
        units="frames",
        minimum=1,
        needs=("do_movie_thon_rings",),
        coverage="advanced",
    )
    add(
        "movie_rootname",
        "Append the movie suffix to the image stem.",
        "Include the extension. Verify correspondence with the intended movie.",
        units="suffix",
        needs=("do_movie_thon_rings",),
        coverage="advanced",
        refs=(":740-751",),
    )
    add(
        "do_phaseshift",
        "Estimate phase-plate shift.",
        "Use calibrated phase bounds in degrees. The external input is in radians.",
        needs=v4,
        refs=(":778-786", ":966-967"),
    )
    for name, label in (
        ("phase_min", "lower phase bound"),
        ("phase_max", "upper phase bound"),
        ("phase_step", "phase increment"),
    ):
        add(
            name,
            f"Set the {label}.",
            "Use ordered bounds and a positive step. Converted to radians at delegation.",
            units="degrees",
            needs=("do_phaseshift",),
            refs=(":778-786",),
        )
    add(
        "j",
        "Request CTFFIND thread count.",
        "Positive. The active v4 command omits the --omp-num-threads argument. Do not infer enforcement.",
        minimum=1,
        units="threads",
        role="resource",
        needs=v4,
        refs=(":731-738",),
    )
    add(
        "fast_search",
        "Disable the slower exhaustive search.",
        "May change fit accuracy. Verify the external prompt response.",
        needs=v4,
        coverage="advanced",
        refs=(":765-773",),
    )
    add(
        "tilt_search",
        "Request sample tilt estimation.",
        "Requires CTFFIND 4.1.15 or newer.",
        needs=(*v4, "CTFFIND ≥4.1.15"),
        coverage="advanced",
        refs=(":787-791",),
    )


def alignment(c: Catalogue) -> None:
    from functools import partial

    add = partial(c.add, ALIGN)
    imod = ("imod_fiducials or imod_patchtrack",)
    at = ("aretomo2",)
    rec = (*at, "aretomo_reconstruct or aretomo_only_reconstruct")
    add(
        "tomogram_thickness",
        "Estimate the specimen depth.",
        "Positive. AreTomo2 converts nm to unbinned pixels using the input pitch. The IMOD patch directive separately writes ten times the requested value.",
        units="nm",
        minimum=0,
        overrides=("Stored tomogram thickness overrides the AreTomo2 estimate",),
        refs=(":376-378", ":423", ":485-489"),
    )
    add(
        "batchtomo_exe",
        "Locate IMOD batchruntomo.",
        "Uses RELION_BATCHTOMO_EXECUTABLE, then batchruntomo on the path.",
        kind="path",
        units="path",
        needs=imod,
        coverage="advanced",
        refs=(":77-91",),
    )
    add(
        "adoc_template",
        "Select an IMOD directive template.",
        "By default uses the built-in template for the chosen method. Verify every effective directive.",
        kind="path",
        units="path",
        needs=imod,
        coverage="advanced",
        refs=(":108-129",),
    )
    methods = {
        "imod_fiducials": "IMOD bead tracking",
        "imod_patchtrack": "IMOD patch tracking",
        "aretomo2": "AreTomo2 alignment",
    }
    for name, label in methods.items():
        external = name == "aretomo2"
        add(
            name,
            f"Delegate to {label}.",
            "Select precisely one alignment engine. The wrapper sorts views by nominal tilt before stack generation.",
            engine="relion_align_tiltseries to "
            + ("AreTomo2" if external else "IMOD batchruntomo"),
            resources=CUDA if external else CPU,
            needs=("AreTomo2" if external else "IMOD batchruntomo",),
            conflicts=tuple(k for k in methods if k != name),
            overrides=("Sort by nominal tilt",),
            refs=(":132-136", ":432-442", ":478-481"),
            test="Check section IDs after sorting, shifts, axes and per-view residuals.",
        )
    add(
        "fiducial_diameter",
        "Set the fiducial diameter.",
        "Positive physical bead diameter sent to the IMOD setup directive.",
        units="nm",
        minimum=0,
        needs=("imod_fiducials",),
        refs=(":393-398",),
    )
    add(
        "patch_overlap",
        "Set overlap between neighbouring patches.",
        "Use a percentage from 0 to below 100. The wrapper divides by 100 for IMOD.",
        units="%",
        minimum=0,
        maximum=100,
        needs=("imod_patchtrack",),
        refs=(":422",),
    )
    add(
        "patch_size",
        "Set the width of a square patch.",
        "Positive. The wrapper converts nm to Å, divides by binned pitch and rounds to a pixel count.",
        units="nm",
        minimum=0,
        needs=("imod_patchtrack",),
        overrides=("Chooses power-of-two binning nearest 10 Å/px",),
        refs=(":402-423",),
    )
    add(
        "aretomo_exe",
        "Locate the external AreTomo2 executable.",
        "Uses RELION_ARETOMO_EXECUTABLE, then AreTomo2. AreTomo3 is incompatible with this argument contract.",
        kind="path",
        units="path",
        needs=at,
        coverage="advanced",
        refs=(":93-105", ":491-506"),
    )
    add(
        "aretomo_tiltcorrect",
        "Apply an AreTomo2 tilt offset.",
        "The wrapper sends TiltCor 1 when enabled and −1 otherwise.",
        needs=at,
        conflicts=("aretomo_only_reconstruct",),
        refs=(":527-545",),
    )
    add(
        "aretomo_tiltcorrect_angle",
        "Specify an explicit tilt offset.",
        "Only values below 180 are forwarded. Otherwise AreTomo2 estimates the offset.",
        units="degrees",
        needs=(*at, "aretomo_tiltcorrect"),
        refs=(":535-539",),
    )
    add(
        "aretomo_ctf",
        "Delegate per-view CTF estimation to AreTomo2.",
        "Requires complete voltage, Cs, contrast and sampling. With AreTomo2 1.1.2 the manager copies radians into a degree field and the 10 Å limit is a placeholder. Diagnostic only.",
        needs=(*at, "STAR optics"),
        conflicts=("aretomo_only_reconstruct",),
        products=("Fit and CTF results",),
        refs=(":547-561", ":896-905", ":960-968"),
    )
    add(
        "aretomo_phaseshift",
        "Enable a phase-plate search in AreTomo2.",
        "Forwards a fixed phase estimate of 90° and range of 180°.",
        needs=(*at, "aretomo_ctf"),
        overrides=("ExtPhase 90 180",),
        refs=(":559-560",),
    )
    add(
        "aretomo_reconstruct",
        "Produce an AreTomo2 volume alongside the fit.",
        "Enables a coupled volume at the selected binning and depth. The default algorithm is WBP.",
        needs=at,
        overrides=("Forces FlipVol 1",),
        products=("Tomograms STAR", "AreTomo2 volume"),
        refs=(":508-524", ":1051"),
    )
    add(
        "aretomo_only_reconstruct",
        "Reconstruct without a new alignment.",
        "Requires verified prior alignment for the exact input stack. Confirm pixel reuse.",
        needs=(*at, "Prior geometry"),
        overrides=(
            "Enables aretomo_reconstruct",
            "Forwards Align 0 and an ALN file",
            "Suppresses CTF fitting",
        ),
        conflicts=("aretomo_ctf", "aretomo_tiltcorrect"),
        refs=(":51-52", ":496-500", ":527-561"),
    )
    add(
        "aretomo_OutBin",
        "Select the external reconstruction bin factor.",
        "Positive whole number forwarded as OutBin.",
        units="factor",
        minimum=1,
        needs=rec,
        refs=(":508-512",),
    )
    add(
        "aretomo_VolZ",
        "Choose external volume depth.",
        "0 is the parser default. A requested volume needs a validated positive depth.",
        units="unbinned px",
        minimum=0,
        needs=rec,
        refs=(":508-524",),
    )
    add(
        "gpu",
        "Assign external devices by rank.",
        "Optional colon-separated IDs by rank. Omit to leave device choice to the external worker.",
        units="GPU ID groups",
        needs=at,
        role="resource",
        refs=(":564-574",),
    )
    add(
        "other_wrapper_args",
        "Native text appended to the external command.",
        "Unchecked arguments are excluded. Use explicitly typed settings.",
        coverage="excluded",
        refs=(":444-445", ":576-577"),
    )
    add(
        "aretomo_sart",
        "Select SART instead of WBP.",
        "Applies only when reconstructing a volume.",
        needs=rec,
        overrides=("Replaces Wbp 1 with Sart iteration and projection counts",),
        refs=(":512-519",),
    )
    for name, label in (
        ("aretomo_sart_iter", "iterations"),
        ("aretomo_sart_proj", "projections per update"),
    ):
        add(
            name,
            f"Set the number of SART {label}.",
            "Positive integer supplied with the external Sart argument.",
            units=label,
            minimum=1,
            needs=(*rec, "aretomo_sart"),
            coverage="advanced",
            refs=(":512-515",),
        )


def other_ctf(c: Catalogue) -> None:
    # Retain even the particle-dependent rows from H0, along with inherited
    # options. They explain the boundary and cannot become standalone fits.
    for name, description, units in (
        ("i", "Optimisation set", "path"),
        ("p", "Particle set", "path"),
        ("t", "Tomogram set", "path"),
        ("mot", "Particle trajectories", "path"),
        ("ref1", "First reference half map", "path"),
        ("ref2", "Second reference half map", "path"),
        ("mask", "Reference mask", "path"),
        ("fsc", "Reference FSC", "path"),
        ("freq_cutoff", "Resolution cutoff, negative to disable", "Å"),
        ("fsc_thresh_width", "FSC transition width", "shells"),
        ("use_SNR_weight", "Use frequency-shell confidence", "switch"),
        ("b", "Particle box width", "px"),
        ("only_do_unfinished", "Skip tomograms with temporary results", "switch"),
        ("per_frame_noise", "Estimate separate frame noise distributions", "switch"),
        ("diag", "Write diagnostic files", "switch"),
        ("j", "Set OpenMP concurrency", "threads"),
        ("o", "Output directory", "path"),
        ("do_defocus", "Refine astigmatic defocus", "switch"),
        ("do_reg_defocus", "Regularise defocus across tilts", "switch"),
        ("lambda", "Set defocus regularisation strength", "scale"),
        ("d0", "Minimum defocus change", "Å"),
        ("d1", "Maximum defocus change", "Å"),
        ("ds", "Set trial count", "steps"),
        ("kmin", "Coarse resolution cutoff", "Å"),
        ("reset_to_common", "Start from a shared CTF", "switch"),
        ("do_scale", "Fit contrast scale", "switch"),
        ("per_frame_scale", "Fit per frame without Lambert model", "switch"),
        ("per_tomogram_scale", "Fit separate scales for tomograms", "switch"),
        ("do_even_aberrations", "Refine even aberrations", "switch"),
        ("do_odd_aberrations", "Refine odd aberrations", "switch"),
        ("ne", "Maximum even order", "order"),
        ("no", "Maximum odd order", "order"),
        ("min_frame", "First frame to consider", "index"),
        ("max_frame", "Last frame, −1 for no explicit limit", "index"),
        ("cutoff_fract", "Relative dose or frequency cutoff", "fraction"),
    ):
        conflict = {
            "per_frame_scale": "per_tomogram_scale",
            "per_tomogram_scale": "per_frame_scale",
        }.get(name)
        c.add(
            REFINE,
            name,
            description + ".",
            PARTICLES,
            kind="path" if units == "path" else None,
            units=units,
            conflicts=(conflict,) if conflict else (),
            refs=(":88-94",) if conflict else (),
        )
    for name, desc, units in (
        ("ts", "Input tilt stack", "path"),
        ("p", "Projection table", "path"),
        ("angpix", "Set pixel pitch", "Å/px"),
        ("kV", "Supply accelerating voltage", "kV"),
        ("Cs", "Set spherical aberration", "mm"),
        ("j", "Set thread count", "threads"),
        ("o", "Nominal output filename", "path"),
    ):
        c.add(
            TOMO_CTF,
            name,
            desc + ".",
            "Prototype. Hard-coded fitting parameters and unused output filename prevent qualification. The 1 kV parser default is not a measured voltage.",
            kind="path" if units == "path" else None,
            units=units,
        )


def python_commands(c: Catalogue) -> None:
    for tool in PYTHON_ROUTES:
        c.add(
            tool,
            "pipeline_control",
            "Request job markers from the decorator.",
            "Optional. Markers are written in output-directory. Verify all requested products separately.",
            units="path",
            role="operation",
            coverage="excluded",
            refs=(PY + "_utils/relion.py:68-81",),
        )
        c.add(
            tool,
            "output-directory",
            "Choose a private result directory.",
            "Required. Never reuse stale results from a previous job.",
            units="directory",
            role="output",
        )
        if tool != IMPORT:
            c.add(
                tool,
                "tilt-series-star-file",
                "Read the global tilt-series STAR.",
                "Required. Verify each image key and its matching per-view table.",
                units="path",
                role="input",
            )
        if tool not in (IMPORT, EXCLUDE):
            route = "aretomo" if tool == ARETOMO else "imod"
            c.add(
                tool,
                "tomogram-name",
                "Limit alignment to one tomogram.",
                "Optional. Omit to process the supplied set. Prior reader trials found single-name validation failures. Check every result even after a success marker.",
                units="series name",
                role="selection",
                overrides=(
                    "Views sorted by nominal tilt",
                    "Existing native results may be skipped",
                ),
                refs=(
                    "reverse_engineer/RELION_ALIGNMENT.md:4-11",
                    PY + f"align_tilt_series/{route}/align_tilt_series.py:39-65",
                ),
            )
    c.add(
        EXCLUDE,
        "cache-size",
        "Choose how many tilt series the viewer caches.",
        "Requires the interactive Napari viewer.",
        units="series",
    )
    c.add(
        IMOD_FID,
        "nominal-fiducial-diameter-nanometers",
        "Specify nominal bead diameter.",
        "Required positive value. The Python route forwards the value to the IMOD wrapper.",
        units="nm",
        minimum=0,
        refs=(":45-46",),
    )
    c.add(
        IMOD_PATCH,
        "patch-size-nanometers",
        "Specify patch size.",
        "Required positive value. The wrapper converts nm to Å and truncates to a whole number.",
        units="nm",
        minimum=0,
        refs=(":49-51",),
    )
    c.add(
        IMOD_PATCH,
        "patch-overlap-percentage",
        "Specify patch overlap.",
        "Required percentage below 100.",
        units="%",
        minimum=0,
        maximum=100,
        refs=(":49-51",),
    )
    target = PY + "align_tilt_series/aretomo/align_tilt_series.py:47-61"
    c.add(
        ARETOMO,
        "sample-thickness-nanometers",
        "Estimate specimen depth for delegated fitting.",
        "Positive thickness in nm. Verify the version and units of the external worker.",
        units="nm",
        minimum=0,
        overrides=("Local alignments disabled", "Output pixel size fixed at 20"),
        refs=(target,),
    )
    c.add(
        ARETOMO,
        "do-tilt-angle-offset-correction",
        "Request delegated tilt-offset correction.",
        "The negative form --no-do-tilt-angle-offset-correction explicitly disables correction. Confirm measured versus applied tilt separately.",
        refs=(target, "reverse_engineer/RELION_ALIGNMENT.md:32"),
    )
    c.add(
        ARETOMO,
        "gpu",
        "Choose delegated GPU indices.",
        "Repeat --gpu once per zero-based ordinal. Omission yields an empty sequence "
        "at the pinned Click boundary. Require device evidence.",
        units="GPU index",
        minimum=0,
        repeatable=True,
        kind="int",
        role="resource",
        refs=(target, "reverse_engineer/RELION_ALIGNMENT.md:32-37"),
    )
    for name, label in (
        ("tilt-image-movie-pattern", "movie or image"),
        ("mdoc-file-pattern", "MDOC"),
    ):
        c.add(
            IMPORT,
            name,
            f"Specify the relative {label} glob.",
            "Required. Filename matching can omit files. Verify every image and the expected per-series identifiers.",
            units="file pattern",
            refs=(":83-116", ":185-195"),
        )
    import_bounds: dict[str, dict[str, Any]] = {
        "nominal-pixel-size": {"minimum": 0},
        "voltage": {"minimum": 0},
        "spherical-aberration": {"minimum": 0},
        "amplitude-contrast": {"minimum": 0, "maximum": 1},
    }
    for name, label, units in (
        ("nominal-tilt-axis-angle", "nominal tilt axis", "degrees"),
        ("nominal-pixel-size", "initial pixel size", "Å/px"),
        ("voltage", "accelerating voltage", "kV"),
        ("spherical-aberration", "spherical aberration", "mm"),
        ("amplitude-contrast", "amplitude contrast", "fraction"),
        ("optics-group-name", "optics group label", "name"),
    ):
        c.add(
            IMPORT,
            name,
            f"Declare the {label}.",
            "Required. Check the physical value against acquisition metadata and preserve per-series identity.",
            refs=(":130-140", ":193-201"),
            units=units,
            **import_bounds.get(name, {}),
        )
    c.add(
        IMPORT,
        "invert-defocus-handedness",
        "Reverse the assigned defocus hand.",
        "Omission or --no-invert-defocus-handedness yields rlnTomoHand +1. "
        "Enabling selects −1. Require a physical hand calibration.",
        refs=(":136",),
    )
    c.add(
        IMPORT,
        "images-are-motion-corrected",
        "Identify already corrected images.",
        "Selects the micrograph column and tilt-series pixel size. "
        "--no-images-are-motion-corrected selects the movie column and frame count.",
        refs=(":134-135", ":203-212"),
    )
    for name, other, units in (
        ("dose-per-tilt-image", "dose-per-movie-frame", "e⁻/Å² per tilt"),
        ("dose-per-movie-frame", "dose-per-tilt-image", "e⁻/Å² per frame"),
    ):
        c.add(
            IMPORT,
            name,
            "Override exposure used to calculate pre-exposure.",
            "Nonnegative. Without an override, the MDOC cumulative sum includes the current exposure. Reject incorrect prior-dose history.",
            units=units,
            minimum=0,
            conflicts=(other,),
            overrides=("Takes precedence over MDOC ExposureDose",),
            refs=(PY + "_utils/mdoc.py:13-40", ":185-190"),
            test="Require zero prior dose for the first exposure when acquisition begins at zero.",
        )
    c.add(
        IMPORT,
        "prefix",
        "Prefix imported series names.",
        "The empty default leaves names unchanged. Verify the resulting names still match input files.",
        units="text",
        coverage="advanced",
        refs=(":94-116",),
    )
    c.add(
        IMPORT,
        "mtf-file",
        "Provide the detector modulation transfer function.",
        "Optional path recorded in the global STAR. Recording alone does not establish an applied correction.",
        units="path",
        coverage="advanced",
        refs=(":137-138",),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    c = Catalogue(args.src)
    shared(c)
    reconstruction(c)
    motion(c)
    ctffind(c)
    alignment(c)
    other_ctf(c)
    python_commands(c)
    rows = c.finish()
    body = json.dumps(rows, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.write:
        OUTPUT.write_text(body, encoding="utf-8")
    elif OUTPUT.read_text(encoding="utf-8") != body:
        raise SystemExit("RELION catalogue differs from frozen sources")
    print(f"RELION {BUILD}: {len(rows)} entries")


if __name__ == "__main__":
    main()
