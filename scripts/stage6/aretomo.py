"""Rebuild the AreTomo3 option catalogue from the read-only H0 and H5 controls.

Run from the checkout with Python 3.11 or later. The default checks the installed
data source. Use --write after reviewing new evidence. The worker is never run.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "src/wedgetomo/catalogs/aretomo.json"
H0 = ROOT / "evidence/stage-5/H0"
ECHO = "evidence/stage-5/H5/atRead1-aretomo.log"
EXAMPLE = "evidence/stage-5/H0/geometry-index.json"
GEOMETRY = "docs/stages/stage-4/geometry.md:59"
BASELINE = "docs/stages/stage-4/baseline.md:15-16"
PACKAGE = "AreTomo3"
VERSION = "2.2.2"

SWITCH = [0, 1]
STACK_EXCEPTIONS = {"kV", "McPatch", "DarkTol", "LogDir"}


def checked(path: Path, digest: str) -> str:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Review changed source {path} before regenerating")
    return raw.decode(errors="replace")


def catalogue() -> list[dict[str, Any]]:
    inventory = json.loads(
        checked(
            ROOT / EXAMPLE,
            "3bfb3c8b0f4d8a6852bcb7e06375bd6404734780e88bb9b635e73bad04090fae",
        )
    )
    if inventory["builds"][PACKAGE] != VERSION:
        raise ValueError("Different AreTomo3 build")
    for name in ("AreTomo3.txt", "at-manual.txt"):
        checked(H0 / "help" / name, inventory["sources"][f"{PACKAGE}/{name}"])

    # Preserve both the advertised switches and the cases only described by
    # the bundled 2.2.0 manual. Match exact case, never turn prose into an alias.
    citations = {}
    for item in inventory["options"]:
        if item["package"] == PACKAGE:
            citations[item["option"]] = list(
                dict.fromkeys(
                    f"{ref['source']}:{ref['line']}" for ref in item["evidence"]
                )
            )
    control = checked(
        ROOT / ECHO,
        "8e129853d927a80b078996fe52ceabb7ae84a7809d5fbd71c12bd389c0958b14",
    ).splitlines()
    for line in range(50, 113):
        match = re.match(r"^-(\w+)\s", control[line - 1])
        if match:
            citations.setdefault(match[1], []).append(f"{ECHO}:{line}")

    # H0 Cmd 1 records the supplied values. Cmd 2 echo additionally identifies
    # omitted defaults, which need not take effect in the movie path.
    observed = {}
    for n, text in enumerate((ROOT / EXAMPLE).read_text().splitlines(), 1):
        if 1115 <= n <= 1178 and (match := re.match(r'^\s+"-([a-zA-Z]\w*)"', text)):
            observed[match[1]] = n

    rows = {}

    def add(
        name: str,
        kind: str,
        default: object,
        summary: str,
        limits: str,
        *,
        role: str = "reconstruction",
        units: str = "dimensionless",
        coverage: str = "common",
        needs: tuple[str, ...] = (),
        conflicts: tuple[str, ...] = (),
        overrides: tuple[str, ...] = (),
        products: tuple[str, ...] = (),
        refs: tuple[str, ...] = (),
        test: str = "",
        **bounds: Any,
    ) -> None:
        if name in rows:
            raise ValueError(f"Duplicate option {name}")
        evidence = [*citations.get(name, []), *refs]
        support = (
            "Inventory entry. Verify the effective setting against 2.2.2 before use."
        )
        if name in observed:
            evidence.extend([f"{EXAMPLE}:{observed[name]}", GEOMETRY])
            support = "Observed in the H0 Cmd 1 global fit and coupled WBP recipe only."
        elif name in citations and not any(
            ref.startswith("AreTomo3/AreTomo3.txt:") for ref in evidence
        ):
            support = "Absent from the 2.2.2 help table. Requires a native control."
        strategy = {
            "common": "Compare native and adapted values, coupled outputs and device trace, test bounds and interactions, then reload.",
            "advanced": "Check typed delivery to the worker. Include in a representative boundary, interaction and replay profile.",
            "undocumented": "Investigate in isolation. Require Justin’s approval before support.",
            "excluded": "Keep out of scientific recipes.",
        }[coverage]
        if coverage == "undocumented":
            support = "Unapproved. Behavioral effect and stability are uncertain."
        if name in STACK_EXCEPTIONS:
            limits += (
                " Justin approved this undocumented exception only for the existing "
                "2.2.2 aretomo3.global stack-only comparison, subject to direct verification at 6C."
            )
            support = "No extension to another mode, build or wrapper."
            strategy = "Verify actual worker behavior, exclusions, optical bypass, logs and coupled output on the pinned stack at 6C."
            evidence.append(
                "docs/design/ARCHITECTURE_DISCUSSIONS.md#6a--retain-the-aretomo3-stack-control-as-a-separate-comparison"
            )
        if coverage == "excluded":
            support = "Excluded from executable scientific parameters. " + limits
        if "motion" in role.split() and name != "Cmd":
            support += (
                " No native TIFF qualification due to the libtiff version warning."
            )
            evidence.append(BASELINE)
        rows[name] = {
            "package": PACKAGE,
            "build": VERSION,
            "tool": PACKAGE,
            "engine": "AreTomo3 CUDA",
            "option": name,
            "aliases": [],
            "roles": role.split(),
            "kind": kind,
            "default": default,
            "summary": summary,
            "units": units,
            "coverage": coverage,
            "limits": limits,
            "checks": " ".join(filter(None, [strategy, test])),
            "evidence": list(dict.fromkeys(evidence)),
            "dependencies": list(needs),
            "exclusions": list(conflicts),
            "overrides": list(overrides),
            "resources": ["NVIDIA CUDA device", "Private staging and output space"]
            if coverage != "excluded"
            else ["CPU" if role == "diagnostic" else "No execution"],
            "products": list(products)
            or {
                "motion": ["Corrected full and optional parity sums", "Tilt stack"],
                "alignment": ["Global ALN", "Fit diagnostics", "Coupled tomogram"],
                "estimation": ["Per-view CTF table", "IMOD defocus table"],
                "input": ["Selected series and ordered angle records"],
                "reconstruction": ["MRC tomogram"],
                "diagnostic": ["Console text"],
                "legacy": ["No applicable output"],
                "correction": ["Corrected projections and reconstructed volume"],
                "assembly": ["Calibrated tilt stack"],
                "resource": ["Session settings and native worker diagnostics"],
                "dose": ["Exposure record and dose-dependent images"],
            }[role.split()[0]],
            "support": support,
            **bounds,
        }

    add(
        "Cmd",
        "int",
        0,
        "Select the entry point in the coupled pipeline.",
        "0 starts from movies. 1 fits a stack and reconstructs. 2 uses prior alignment for correction and reconstruction. "
        "Only the 2.2.0 manual lists 3 for CTF re-estimation and 4 for a 180° axis change and reconstruction. Both require separate 2.2.2 controls.",
        choices=[0, 1, 2, 3, 4],
        role="motion assembly estimation alignment reconstruction",
        needs=(
            "0 needs series MDOC and movies",
            "1 needs full, ODD, EVN and TLT partners",
            "2 also needs matching ALN and any applied CTF inputs",
            "3 and 4 require previous processing",
        ),
        overrides=(
            "Cmd 1 refits even with earlier alignment available",
            "Resume applies to Cmd 0 only in help",
        ),
        products=(
            "Cmd 0 corrected stacks and angles",
            "Cmd 0/1 alignment and fit diagnostics",
            "CTF products when estimated",
            "Reconstructed MRC volumes in 0/1/2 and manual mode 4",
        ),
        test="Check order, dark exclusions and native model reload. H5 Cmd 2 had 0.0149974 relative peak change from rounded alignment. Keep this distinct from an in-memory result.",
        refs=(f"{ECHO}:180-185", "AreTomo3/at-manual.txt:273-305", BASELINE),
    )
    add(
        "InPrefix",
        "path",
        None,
        "Select one file, or the prefix for a batch.",
        "Required. In single mode give the entire pathname including extension. MDOC and movie files share one directory.",
        role="input assembly",
        units="path",
        needs=("Serial determines file or prefix semantics",),
        overrides=("MDOC movie directory is discarded", "Serial 0 ignores InSuffix"),
        test="Check exact ordered identities of every stack, angle and exposure.",
        refs=("AreTomo3/at-manual.txt:137-143", "AreTomo3/at-manual.txt:332-336"),
    )
    add(
        "InSuffix",
        "str",
        None,
        "Limit file discovery by extension.",
        "Empty in the Cmd 2 control. The manual lists .mdoc for movies and .mrc, .mrcs or .st for stacks. The installed help omits the switch label.",
        role="input",
        units="extension",
        needs=("Batch or live mode",),
        overrides=("Ignored with Serial 0",),
        refs=("AreTomo3/AreTomo3.txt:18-21", "AreTomo3/at-manual.txt:323-324"),
    )
    add(
        "InSkips",
        "str",
        None,
        "Exclude filenames containing any comma-separated marker.",
        "Empty in the Cmd 2 control. Never count generated halves, CTF products or outputs as original full stacks.",
        role="input",
        units="substring list",
        needs=("Batch or live mode",),
        coverage="advanced",
        refs=("AreTomo3/AreTomo3.txt:23-24",),
    )
    add(
        "OutDir",
        "path",
        None,
        "Place scientific outputs in a separate directory.",
        "Require a new destination. Sharing the input directory risks overwriting the original volumes.",
        role="output",
        units="directory",
        conflicts=("Existing input or published output",),
        products=("Session settings", "Volumes", "Model and QC sidecars as applicable"),
        refs=("AreTomo3/at-manual.txt:282-284",),
    )
    add(
        "TmpDir",
        "path",
        None,
        "Choose scratch storage for this attempt.",
        "No documented default. The 2.2.0 examples supply it explicitly. Absent from 2.2.2 help.",
        role="resource",
        units="directory",
        needs=("Writable private working space",),
        coverage="advanced",
        test="Check space reservation and cleanup after termination.",
    )
    add(
        "LogDir",
        "path",
        None,
        "Observed diagnostic directory argument.",
        "Neither manual nor help names this argument. Cmd 2 echoed log/ but auxiliary CSV files appeared under OutDir. No reliable redirect or default established.",
        role="quality",
        units="directory",
        products=("Native auxiliary CSV logs",),
        coverage="undocumented",
        refs=(f"{ECHO}:183",),
        test="Check actual paths on a disposable run with and without the switch.",
    )
    add(
        "Serial",
        "int",
        0,
        "Choose a single file, batch discovery or live polling.",
        "0 selects a literal file, 1 scans a batch, greater values set the manual’s wait interval. Absent from 2.2.2 help.",
        role="input resource",
        units="mode or s",
        minimum=0,
        needs=("InPrefix",),
        overrides=("0 ignores InSuffix",),
        test="Count files and verify termination. Keep live acquisition outside the fixed-input workflow.",
    )
    add(
        "Resume",
        "int",
        0,
        "Skip MDOC names recorded in MdocDone.txt.",
        "0 starts fresh. 1 depends on native state. A name cannot establish completed scientific work.",
        role="input",
        choices=SWITCH,
        needs=(
            "Cmd 0",
            "Existing MdocDone.txt when 1",
        ),
        coverage="advanced",
        conflicts=("Cmd 1 and 2 per help",),
        test="Check for falsely skipped products after interruption.",
    )
    add(
        "Gpu",
        "int_list",
        [0],
        "Choose CUDA device IDs in visible-device order.",
        "One or more distinct, available zero-based ordinals. Historical evidence covers one RTX 2080 only.",
        role="resource",
        units="GPU index",
        minimum=0,
        needs=("CUDA runtime and device lease",),
        refs=(
            "AreTomo3/at-manual.txt:71-81",
            "evidence/stage-4/G6/resumed/at5.log:6-10",
        ),
        test="Verify allocation, owned PID and reconstruction kernels. Reject a missing device.",
    )
    add(
        "PixSize",
        "float",
        None,
        "Specify detector or stack pitch for physical sampling.",
        "Positive. Supply the movie pitch before McBin for Cmd 0. For stacks require agreement with the MRC sampling.",
        units="Å/px",
        minimum=0,
        role="assembly estimation reconstruction",
        needs=("Calibrated input",),
        overrides=("McBin and AtBin alter output pitch",),
        test="Compare headers, signed points and CTF sampling.",
    )
    add(
        "kV",
        "int",
        300,
        "Set accelerating voltage for native optics and dose operations.",
        "Positive physical voltage per help. H0’s 0 is an undocumented stack-only CTF bypass. Retain the acquisition voltage separately.",
        units="kV",
        minimum=0,
        role="estimation dose",
        needs=("PixSize",),
        overrides=("CorrCTF 0 can still allow CTF estimation at 300 kV",),
        test="Verify spectra, emitted optics and distinct acquisition voltage.",
        refs=(BASELINE,),
    )
    add(
        "Cs",
        "float",
        2.7,
        "Set the microscope spherical aberration coefficient.",
        "The 2.2.0 manual gives the default. Use the calibrated value for this acquisition.",
        role="estimation",
        units="mm",
        needs=("PixSize", "kV"),
        test="Compare per-view CTF fits.",
    )
    add(
        "FmDose",
        "float",
        None,
        "Assign dose per raw frame before integration.",
        "Nonnegative. If absent the manual describes a post-specimen MDOC estimate. H0 supplies zero on prepared stacks, preserving per-view dose separately.",
        units="e⁻/Å² per raw frame",
        minimum=0,
        role="dose motion",
        overrides=("Supersedes the MDOC-derived dose in the movie path",),
        conflicts=("Accumulated or rendered-frame dose in this field",),
        refs=("AreTomo3/at-manual.txt:381-391",),
        test="Check frame count, integrated dose and acquisition order including excluded views.",
    )
    add(
        "SplitSum",
        "int",
        1,
        "Save parity products alongside the full result.",
        "1 requests odd and even outputs. 0 suppresses their publication. Stack inputs still require genuine matching half stacks.",
        role="assembly reconstruction",
        choices=SWITCH,
        products=("Full stack or volume", "Optional _ODD and _EVN partners"),
        test="Check partner identities even with output splitting disabled.",
        refs=("AreTomo3/at-manual.txt:397-407",),
    )
    add(
        "Gain",
        "path",
        None,
        "Apply a gain reference to movie frames.",
        "Omitted in the control. Help lists MRC, TIFF and .gain. The lower-case -gain example does not prove alias support.",
        role="motion calibration",
        units="path",
        needs=("Cmd 0", "Matching gain grid and orientation"),
        conflicts=("Previously gain-corrected pixels",),
        refs=("AreTomo3/at-manual.txt:174",),
        test="Compare asymmetric gain pixels and signal normalization.",
    )
    add(
        "Dark",
        "path",
        None,
        "Subtract an MRC dark reference from movies.",
        "Omission skips subtraction. The dark follows gain rotation and reflection.",
        role="motion calibration",
        units="path",
        needs=("Cmd 0", "Detector-matched dark reference"),
        coverage="advanced",
        overrides=("RotGain and FlipGain also transform the dark reference",),
    )
    add(
        "DefectFile",
        "path",
        None,
        "Replace bad detector rectangles from neighbouring pixels.",
        "Optional text file. Each row gives x, y, width and height in detector pixels. Verify origin and orientation.",
        role="motion calibration",
        units="path",
        needs=("Cmd 0",),
        coverage="advanced",
    )
    for name, choices, summary, limits in (
        (
            "RotGain",
            [0, 1, 2, 3],
            "Rotate calibration images by quarter turns.",
            "Counter-clockwise. 0, 1, 2 and 3 mean 0°, 90°, 180° and 270° before reflection.",
        ),
        (
            "FlipGain",
            [0, 1, 2],
            "Reflect calibration images after rotation.",
            "0 leaves axes unchanged, 1 reverses rows and 2 reverses columns.",
        ),
        (
            "InvGain",
            SWITCH,
            "Reciprocate the gain field.",
            "The control echoes 0. Inversion preserves zero-valued entries. Verify the resulting convention.",
        ),
    ):
        add(
            name,
            "int",
            0,
            summary,
            limits,
            choices=choices,
            role="motion calibration",
            needs=(
                "Cmd 0",
                "Gain or applicable dark reference" if name != "InvGain" else "Gain",
            ),
            test="Compare the oriented field on a nonsquare detector and verify correction is applied once.",
        )
    add(
        "Mag",
        "float_list",
        [1.0, 1.0, 0.0],
        "Correct anisotropic magnification.",
        "Two positive major and minor magnifications followed by the major-axis angle from image X. Default is identity.",
        units="ratio, ratio, degrees",
        arity=3,
        role="motion geometry",
        needs=("Cmd 0",),
        coverage="advanced",
    )
    add(
        "EerSampling",
        "int",
        1,
        "Choose EER render sampling.",
        "The 2.2.0 manual pairs physical and 2× sampling with matching McBin. Absent from 2.2.2 help.",
        units="samples per physical pixel axis",
        choices=[1, 2],
        role="motion",
        needs=("Cmd 0", "EER movies", "McBin consistent with the output pitch"),
        test="Check quadrant addresses, integrated counts and partial frame groups.",
    )
    add(
        "FmInt",
        "int",
        10,
        "Integrate raw frames before motion estimation.",
        "Positive group size. The 2.2.0 manual gives 15. The Cmd 2 parameter echo shows 10 with no movie processing. Confirm in Cmd 0 and set explicitly.",
        role="motion dose",
        units="raw frames",
        minimum=1,
        needs=("Cmd 0",),
        test="Check every event including a partial last group. Refuse loss.",
    )
    add(
        "Group",
        "int_list",
        [1, 3],
        "Group rendered frames for global and local motion fits.",
        "Two positive sizes. Require at least three groups for each fit. The 2.2.0 manual gives 1 4. Cmd 2 echoes 1 3. Confirm in Cmd 0.",
        role="motion",
        units="rendered frames per group",
        minimum=1,
        arity=2,
        needs=("Cmd 0", "FmInt and movie length"),
        refs=("AreTomo3/at-manual.txt:481-485",),
        test="Compare global and local motion interpolated to the rendered frames.",
    )
    add(
        "McPatch",
        "int_list",
        [1, 1],
        "Set the movie motion grid in X and Y.",
        "Two positive counts. Help gives 1 1 for global motion. The old stack-only recipe supplies three zeros. The third field is undocumented.",
        role="motion",
        units="patches",
        arity=2,
        minimum=1,
        needs=("Cmd 0 for movie fitting",),
        test="Check local residuals, interpolated shifts and corrected averages.",
    )
    add(
        "McIter",
        "int",
        15,
        "Bound iterative movie alignment.",
        "Positive. Help gives 7. Cmd 2 echoes 15 without a motion fit. Confirm in Cmd 0.",
        role="motion",
        units="iterations",
        minimum=1,
        needs=("Cmd 0",),
        coverage="advanced",
    )
    add(
        "McTol",
        "float",
        0.1,
        "Set movie alignment convergence tolerance.",
        "Positive. Help gives 0.5. Cmd 2 echoes 0.10 without a motion fit. Confirm in Cmd 0.",
        role="motion",
        units="px",
        minimum=0,
        needs=("Cmd 0",),
        coverage="advanced",
    )
    add(
        "McBin",
        "float",
        1.0,
        "Bin motion-corrected frames in Fourier space.",
        "Positive factor. With EerSampling 2 the manual recommends a factor of 2 to restore physical sampling.",
        units="factor",
        minimum=0,
        role="motion",
        needs=("Cmd 0", "EerSampling and PixSize"),
        test="Check output size and measured pitch.",
    )
    add(
        "FmRef",
        "int",
        -1,
        "Choose the reference frame for movie alignment.",
        "One-based input index. Help defaults to the central frame. The Cmd 2 echo uses -1. Confirm that sentinel before exposing it.",
        role="motion",
        units="raw frame index",
        needs=("Cmd 0",),
        coverage="advanced",
    )
    add(
        "InFmMotion",
        "int",
        0,
        "Request correction for motion within a frame.",
        "The Cmd 2 echo shows 0. Confirm the active movie default and effect.",
        role="motion",
        needs=("Cmd 0",),
        choices=SWITCH,
        coverage="advanced",
    )
    add(
        "TiffOrder",
        "int",
        None,
        "Observed TIFF order field in the parameter echo.",
        "The worker prints 1 on stack reload. Argument acceptance, orientation and movie default are unknown. The TIFF dependency warns about versioning.",
        role="motion input",
        coverage="undocumented",
        test="Check the actual decoded raster orientation independently.",
    )
    add(
        "TiltAxis",
        "float_list",
        None,
        "Set the axis angle from image Y and optional refinement mode.",
        "Omission requests full search. The manual gives 0 for ±10°, positive for ±3° and negative for fixed. Compare fitted axes even when supplied.",
        units="degrees, mode",
        role="alignment",
        needs=("Tilt series",),
        overrides=("Check for a 180° change after defocus-hand estimation",),
        refs=(BASELINE, "AreTomo3/at-manual.txt:361-371"),
        test="Compare asymmetric projections and verify fixed versus refined axes.",
    )
    add(
        "TiltCor",
        "float_list",
        [0.0],
        "Control tilt-offset measurement and application.",
        "First value −1 disables, 0 measures for alignment, 1 applies to reconstruction per help. An optional second value is a supplied offset. Verify the zero-offset case.",
        units="mode, degrees",
        role="alignment",
        needs=("Tilt angles",),
        overrides=("Supplied offset suppresses measurement per help",),
        test="Compare AlphaOffset, nominal angles, output angles and signed depths.",
    )
    add(
        "Align",
        "int",
        1,
        "Request fitting or use already aligned projections.",
        "Help assigns 0 to skip fitting. Require direct evidence of reuse before relying on it. H0 Cmd 1 always fits.",
        choices=SWITCH,
        role="alignment",
        needs=("Verified pixel alignment history for 0",),
        conflicts=("Double alignment",),
        test="Check for new transforms and changed projection images.",
    )
    add(
        "AlignZ",
        "int",
        None,
        "Set axial depth for alignment.",
        "Nonnegative. Help gives 256. The manual describes automatic estimation if omitted or zero. H0 explicitly supplies 128.",
        role="alignment",
        units="input px",
        minimum=0,
        needs=("Alignment enabled",),
        test="Check fitted thickness against the requested and estimated depths.",
    )
    add(
        "AtPatch",
        "int_list",
        None,
        "Choose an X/Y grid for local tilt-series alignment.",
        "Two positive counts enable local fits per the 2.2.0 manual. Explicit 0 0 gave global-only H0. No 2.2.2 help entry or confirmed omission default.",
        role="alignment",
        units="patches",
        arity=2,
        minimum=0,
        needs=("Global tilt-series alignment",),
        products=(
            "ALN global transforms",
            "Local residual vectors, patch centres and reliability flags when enabled",
            "Coupled volume",
        ),
        test="Check every local row, signed off-axis coordinates, rejected patches and the reloaded displacement field.",
        refs=("AreTomo3/at-manual.txt:455-463",),
    )
    add(
        "DarkTol",
        "float",
        0.7,
        "Reject dark images before fitting.",
        "Help gives the open interval (0,1). The historical explicit 0 disabled rejection. Treat that endpoint as undocumented.",
        units="fraction",
        minimum=0,
        maximum=1,
        role="alignment selection",
        products=("DarkFrame records", "Surviving view identities"),
        test="Verify excluded sections and remaining half stacks against acquisition order.",
        refs=("AreTomo3/at-manual.txt:431-436",),
    )
    add(
        "ReconRange",
        "float_list",
        [-90.0, 90.0],
        "Restrict the tilts contributing to the reconstruction.",
        "Minimum then maximum. Cmd 2 echoes −90 and 90. Verify boundary inclusion and distinguish rejection during fitting.",
        units="degrees",
        arity=2,
        role="reconstruction selection",
        needs=("Known tilt and section order",),
        test="Compare used and excluded view identities at both endpoints.",
    )
    add(
        "AmpContrast",
        "float",
        0.07,
        "Set amplitude contrast for CTF estimation.",
        "Physical fraction. Require a physically valid phase contrast component.",
        units="fraction",
        minimum=0,
        maximum=1,
        role="estimation",
        needs=("CTF estimation enabled",),
        test="Check fitted defocus and phase.",
    )
    add(
        "ExtPhase",
        "float_list",
        None,
        "Provide a phase-plate shift estimate and search range.",
        "Two angles, with nonnegative range. H0 supplied 0 0. No omission default established.",
        units="degrees",
        arity=2,
        role="estimation",
        needs=("Phase plate", "CTF estimation enabled"),
        coverage="advanced",
        test="Check the phase convention against the fitted CTF output.",
    )
    add(
        "CorrCTF",
        "int",
        1,
        "Enable local CTF correction of tilt images.",
        "The help documents a single switch. Cmd 2 echoed an additional undocumented 15. Do not infer its meaning or expose it.",
        choices=SWITCH,
        role="correction reconstruction",
        needs=("Valid per-view optics and defocus hand for 1",),
        overrides=(
            "0 disables correction but can leave estimation active",
            "Manual second AtBin output omits correction",
        ),
        test="Check corrected pixels, CTF metadata and correction order separately for each output.",
        refs=(BASELINE, "AreTomo3/at-manual.txt:317-321"),
    )
    add(
        "IntpCor",
        "int",
        0,
        "Request compensation for interpolation loss.",
        "Help claims default 1. Cmd 2 echoed 0. Check actual filtering before claiming an effect.",
        choices=SWITCH,
        role="correction",
        needs=("Interpolated projections",),
        coverage="advanced",
        products=("Resampled projections",),
        test="Compare frequency response with the switch on and off.",
    )
    add(
        "VolZ",
        "int",
        None,
        "Set the unbinned depth for reconstruction.",
        "Positive depth is divided by AtBin. Help gives 0 as the default for alignment only. The manual describes automatic thickness if omitted or −1. H0 used 128.",
        units="input px",
        minimum=-1,
        overrides=("−1 uses estimated thickness plus ExtZ",),
        test="Verify actual volume dimensions and any coupled outputs.",
    )
    add(
        "ExtZ",
        "int",
        300,
        "Pad the estimated sample depth.",
        "Nonnegative additional depth. Inactive when VolZ fixes the depth.",
        units="input px",
        minimum=0,
        needs=("VolZ −1",),
        coverage="advanced",
    )
    add(
        "AtBin",
        "float_list",
        [1.0],
        "Set Fourier binning relative to the input tilt stack.",
        "Positive first factor and optional extra factors, with zero disabling extra outputs. Help documents two values. The 2.2.0 manual and Cmd 2 echo show space for three.",
        units="factors",
        minimum=0,
        needs=("Calibrated input stack",),
        overrides=(
            "Manual second volume uses uncorrected WBP",
            "Manual third volume uses SART",
        ),
        products=("Primary volume", "Optional _2ND_Vol and _3RD_Vol products"),
        test="Check each output’s dimensions, pitch, algorithm and correction history.",
        refs=("AreTomo3/at-manual.txt:317-321",),
    )
    add(
        "Wbp",
        "int",
        None,
        "Select weighted backprojection in place of SART.",
        "1 enables WBP. H0 explicitly supplies 1. The omission default needs a pinned native control.",
        choices=SWITCH,
        overrides=("1 bypasses the primary SART reconstruction",),
        test="Confirm the algorithm, spectral response and device activity for each volume.",
    )
    add(
        "Sart",
        "int_list",
        [20, 5],
        "Choose SART iterations and views per update.",
        "Two positive counts. Help gives 15 5. Cmd 2 echoes 20 5 with WBP selected. Confirm the active SART default.",
        units="iterations, views",
        arity=2,
        minimum=1,
        needs=("SART reconstruction",),
        conflicts=("Wbp 1 on the same product",),
        test="Check algorithm diagnostics, iteration count and physical landmarks.",
    )
    add(
        "FlipVol",
        "int",
        0,
        "Choose the order of slices in the native volume.",
        "0 gives XZ sections. Nonzero rotates around X for XY sections. H0 supplied 1.",
        units="mode",
        test="Verify axis order, signs and handedness at held-out landmarks.",
    )
    add(
        "FlipInt",
        "int",
        0,
        "Invert contrast in the reconstructed map.",
        "Zero leaves intensity unchanged. Nonzero flips contrast.",
        units="mode",
        test="Check sign, offset and intensity statistics.",
    )
    add(
        "CropVol",
        "int_list",
        None,
        "Observed volume crop field.",
        "Cmd 2 prints two zeros. No documented syntax, units, crop centre or omission behavior.",
        units="unknown",
        coverage="undocumented",
        test="Check the lattice origin and size before interpreting any cropped output.",
    )
    add(
        "OutXF",
        "int",
        0,
        "Request an IMOD-format transform file.",
        "Nonzero requests XF per help. Verify actual output independently of OutImod.",
        role="geometry",
        units="mode",
        products=("XF transforms",),
        coverage="advanced",
        test="Check stack partner and signed coordinate mapping.",
    )
    add(
        "OutImod",
        "int",
        0,
        "Export alignment products for downstream readers.",
        "0 disables export. Modes 1 and 2 target RELION and Warp respectively. 3 is for aligned pixels. Only 1 is in the H0 fit.",
        role="geometry",
        choices=[0, 1, 2, 3],
        needs=("Exact input stack, section order and resampling history",),
        products=("Native IMOD directory and transforms",),
        test="Check matching stack, dark exclusions, XF and signed projections. Never apply geometry twice.",
    )

    for name, kind, reason in (
        (
            "FmIntFile",
            "path",
            "The manual replaces the old integration file with FmInt.",
        ),
        (
            "InMdoc",
            "path",
            "Replaced by InPrefix according to section 2, despite a stale Cmd 3 instruction.",
        ),
        (
            "Patch",
            "int_list",
            "The manual names a MotionCor2/3 argument as a comparison. Use McPatch for AreTomo3.",
        ),
        (
            "Kv",
            "int",
            "Case variant in the older manual only. The pinned help and commands spell this kV.",
        ),
        (
            "TotalDose",
            "float",
            "Disabled by the manual. The zero field in Cmd 2 does not establish a working option. Use FmDose for raw-frame dose.",
        ),
        (
            "gain",
            "path",
            "The older example uses lowercase. Only Gain has a help entry.",
        ),
        ("help", "flag", "Double-dash informational switch for native usage."),
        (
            "version",
            "flag",
            "Double-dash informational switch for build identification.",
        ),
    ):
        add(
            name,
            kind,
            False if kind == "flag" else None,
            "Native command information."
            if kind == "flag"
            else "Historical or unconfirmed spelling.",
            reason,
            coverage="excluded",
            role="diagnostic" if kind == "flag" else "legacy",
            units={"Kv": "kV", "TotalDose": "e⁻/Å²", "Patch": "patches"}.get(
                name, "path" if kind == "path" else "dimensionless"
            ),
            refs=tuple(
                f"AreTomo3/at-manual.txt:{line}"
                for line in {"gain": [174], "help": [158], "version": [152]}.get(
                    name, []
                )
            ),
        )

    missing = (set(citations) | set(observed)) - set(rows)
    if missing or any(not r["evidence"] for r in rows.values()):
        raise ValueError(f"Reconcile source coverage {sorted(missing)}")
    return [rows[key] for key in sorted(rows)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = catalogue()
    body = json.dumps(rows, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.write:
        OUTPUT.write_text(body, encoding="utf-8")
    elif OUTPUT.read_text(encoding="utf-8") != body:
        raise SystemExit("AreTomo3 catalogue differs from its frozen evidence")
    print(f"AreTomo3 {VERSION}: {len(rows)} entries")


if __name__ == "__main__":
    main()
