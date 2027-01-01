"""Rebuild the AreTomo3 catalogue from H0, H5 and the 2.2.2 reader sources.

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
SOURCE = "https://github.com/czimaginginstitute/AreTomo3/blob/2e2ad1e6f74c4c7fecd7a4fd7b5046232b5e0243/"
RELEASE = "https://github.com/czimaginginstitute/AreTomo3/releases/tag/v2.2.2"
PARSER = SOURCE + "MaUtil/CParseArgs.cpp#L25-L104"
TOMO = SOURCE + "AreTomo/CAreTomoMain.cpp"
PARAMETERS = {
    "CInput.cpp#L149-L234": "InPrefix InSuffix InSkips TmpDir LogDir OutDir PixSize kV Cs FmDose SplitSum Gpu Serial Cmd Resume",
    "CMcInput.cpp#L159-L248": "Gain Dark DefectFile EerSampling McPatch McIter McTol McBin FmInt Group FmRef RotGain FlipGain InvGain Mag InFmMotion TiffOrder",
    "CAtInput.cpp#L212-L311": "TotalDose TiltAxis AlignZ VolZ ExtZ AtBin TiltCor ReconRange AmpContrast ExtPhase FlipVol FlipInt Sart Wbp AtPatch OutXF Align CropVol OutImod DarkTol IntpCor CorrCTF",
}

SWITCH = [0, 1]
STACK_EXCEPTIONS = {"McPatch", "DarkTol", "LogDir"}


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
        for source, keys in PARAMETERS.items():
            if name in keys.split():
                evidence.append(SOURCE + source)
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
        if name == "CorrCTF":
            support = "Optional 2.2.2 correction. WedgeTomo project jobs default to off. The undocumented filter strength cannot be set separately."
        if name in STACK_EXCEPTIONS or name == "kV":
            if name in STACK_EXCEPTIONS:
                limits += " The undocumented exception applies only to the existing 2.2.2 aretomo3.global stack comparison."
            support = "The 6C stack comparison grants no approval for another mode, build or wrapper."
            strategy = "Verify actual worker behavior, exclusions, optical bypass, logs and coupled output on the pinned stack at 6C."
            evidence.append(
                "docs/design/ARCHITECTURE_DISCUSSIONS.md#6a--retain-the-aretomo3-stack-control-as-a-separate-comparison"
            )
        if coverage == "excluded":
            support = (
                "Duplicate H0 entry. Typed drafts normalize this spelling and reject duplicate settings."
                if name in ("Kv", "gain")
                else "Excluded from executable scientific parameters. " + limits
            )
        if "motion" in role.split() and name != "Cmd":
            support += " Movie use needs separate detector evidence, including the libtiff version warning."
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
        "The 2.2.0 manual and 2.2.2 source also specify 3 for CTF re-estimation and 4 for a 180° axis change and reconstruction. All reuse modes need verified prior files.",
        choices=[0, 1, 2, 3, 4],
        role="motion assembly estimation alignment reconstruction",
        needs=(
            "0 needs series MDOC and movies",
            "The verified matched-pair profile needs full, ODD, EVN and TLT partners",
            "2 also needs matching ALN and any applied CTF inputs",
            "3 and 4 require previous processing",
        ),
        overrides=(
            "Cmd 1 refits even with earlier alignment available or Align 0",
            "Cmd 3 and 4 infer OutImod from previous products",
            "Resume applies to Cmd 0 only in help",
        ),
        products=(
            "Cmd 0 corrected stacks and angles",
            "Cmd 0/1 alignment and fit diagnostics",
            "CTF products when estimated",
            "Reconstructed MRC volumes in 0/1/2 and manual mode 4",
        ),
        test="Check order, dark exclusions and native model reload. H5 Cmd 2 had 0.0149974 relative peak change from rounded alignment. Keep this distinct from an in-memory result.",
        refs=(
            f"{ECHO}:180-185",
            "AreTomo3/at-manual.txt:273-305",
            BASELINE,
            TOMO + "#L59-L262",
            SOURCE + "CProcessThread.cpp#L166-L189",
        ),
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
        "Neither manual nor help names this argument. Cmd 2 echoed log/ and 6C echoed / on omission. Auxiliary CSV files appeared under OutDir. An echo alone cannot establish the log destination.",
        role="quality",
        units="directory",
        products=("Native auxiliary CSV logs",),
        coverage="undocumented",
        refs=(
            f"{ECHO}:183",
            "evidence/stage-6/6C/at-runs/implicit1/native/stdout.log:7",
        ),
        test="Check actual paths on a disposable run with and without the switch.",
    )
    add(
        "Serial",
        "int",
        0,
        "Choose a single file, batch discovery or live polling.",
        "0 selects a literal file, 1 scans a batch, greater values set the manual’s wait interval. Supply explicitly. Omission after an explicit SplitSum can change file discovery.",
        role="input resource",
        units="mode or s",
        minimum=0,
        needs=("InPrefix",),
        overrides=(
            "0 ignores InSuffix and InSkips",
            "Serial takes precedence over a value copied from explicit SplitSum",
        ),
        refs=(SOURCE + "DataUtil/CStackFolder.cpp#L90-L128",),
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
        0,
        "Set accelerating voltage for native optics and dose operations.",
        "Help advertises 300 kV. The 2.2.2 worker reports 0 on omission, disabling estimation as documented in the release notes. Supply physical voltage explicitly. Wedge reserves explicit 0 for the existing aretomo3.global stack comparison. Keep acquisition voltage separately. Kv is the manual synonym.",
        units="kV",
        minimum=0,
        role="estimation dose",
        needs=("PixSize",),
        overrides=("CorrCTF 0 can still allow CTF estimation at 300 kV",),
        test="Verify spectra, emitted optics and distinct acquisition voltage.",
        refs=(
            BASELINE,
            RELEASE,
            PARSER,
            SOURCE + "CInput.cpp#L48-L59",
            "evidence/stage-6/6C/at-runs/implicit1/native/stdout.log:9",
            "evidence/stage-6/6C/at-runs/implicit1/native/out/AreTomo3_Session.json",
            SOURCE + "AreTomo/FindCtf/CFindCtfMain.cpp#L32-L49",
        ),
    )
    add(
        "Cs",
        "float",
        2.7,
        "Set the microscope spherical aberration coefficient.",
        "The 2.2.0 manual gives 2.7. Require a positive calibrated value. Zero suppresses estimation in the 2.2.2 source and is outside supported settings.",
        role="estimation",
        units="mm",
        minimum=0,
        refs=(SOURCE + "AreTomo/FindCtf/CFindCtfMain.cpp#L32-L49",),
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
        overrides=(
            "Positive values times the raw readout count supersede the movie dose in MDOC",
        ),
        conflicts=("Accumulated or rendered-frame dose in this field",),
        refs=(
            "AreTomo3/at-manual.txt:381-391",
            SOURCE + "MotionCor/EerUtil/CLoadEerMain.cpp#L54-L66",
            SOURCE + "MotionCor/TiffUtil/CLoadTiffMain.cpp#L55-L70",
        ),
        test="Check frame count, integrated dose and acquisition order including excluded views.",
    )
    add(
        "SplitSum",
        "int",
        1,
        "Save parity products alongside the full result.",
        "1 requests odd and even outputs. 0 suppresses their publication. The matched-pair profile requires genuine matching half stacks. Even with 0 the worker may process all three series.",
        role="assembly reconstruction",
        choices=SWITCH,
        overrides=(
            "Explicit SplitSum sets Serial to the same value unless Serial is supplied",
        ),
        products=("Full stack or volume", "Optional _ODD and _EVN partners"),
        test="Check partner identities even with output splitting disabled.",
        refs=(
            "AreTomo3/at-manual.txt:397-407",
            SOURCE + "DataUtil/CAsyncSaveVol.cpp#L82-L96",
            TOMO + "#L751-L763",
        ),
    )
    add(
        "Gain",
        "path",
        None,
        "Apply a gain reference to movie frames.",
        "Help lists MRC, TIFF and .gain. Typed gain resolves to Gain. The worker can skip a missing or unsuitable reference. Verify the actual gain load and orientation.",
        role="motion calibration",
        units="path",
        needs=("Cmd 0", "Matching gain grid and orientation"),
        conflicts=("Previously gain-corrected pixels",),
        refs=(
            "AreTomo3/at-manual.txt:174",
            PARSER,
            SOURCE + "MotionCor/CMotionCorMain.cpp#L75-L87",
            SOURCE + "MotionCor/TiffUtil/CLoadTiffImage.cpp#L71-L106",
        ),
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
        "The 2.2.0 manual pairs physical and 2× sampling with matching McBin. The 2.2.2 source uses 4096-wide indexing for super-resolution. Verify final pitch after McBin and any magnification adjustment.",
        units="samples per physical pixel axis",
        choices=[1, 2],
        refs=(
            SOURCE + "MotionCor/EerUtil/CDecodeEerFrame.cpp#L110-L145",
            SOURCE + "MotionCor/EerUtil/CDecodeEerFrame.cpp#L208-L214",
            SOURCE + "CMcInput.cpp#L263-L273",
        ),
        role="motion",
        needs=("Cmd 0", "EER movies", "McBin consistent with the output pitch"),
        test="Check quadrant addresses, integrated counts and partial frame groups.",
    )
    add(
        "FmInt",
        "int",
        10,
        "Integrate raw frames before motion estimation.",
        "Positive group size. The 2.2.0 manual gives 15. The Cmd 2 echo and 2.2.2 source give 10. Set explicitly. The source merges residual readouts into the last group. Seven raw frames with FmInt 2 give 2, 2, 3.",
        role="motion dose",
        units="raw frames",
        minimum=1,
        needs=("Cmd 0",),
        refs=(SOURCE + "MotionCor/DataUtil/CFmIntParam.cpp#L106-L128",),
        test="Check every event including a partial last group. Refuse loss.",
    )
    add(
        "Group",
        "int_list",
        [1, 3],
        "Group rendered frames for global and local motion fits.",
        "Two positive window sizes within the rendered frame count. The 2.2.0 manual gives 1 4. Cmd 2 echoes 1 3. Tagged code uses a sliding window per rendered frame and clamps its start at both ends.",
        role="motion",
        units="rendered frames per group",
        minimum=1,
        arity=2,
        needs=("Cmd 0", "FmInt and movie length"),
        refs=(
            "AreTomo3/at-manual.txt:481-485",
            SOURCE + "MotionCor/DataUtil/CFmGroupParam.cpp#L81-L108",
            SOURCE + "MotionCor/Align/CAlignStack.cpp#L79-L95",
        ),
        test="Compare global and local motion interpolated to the rendered frames.",
    )
    add(
        "McPatch",
        "int_list",
        [1, 1],
        "Set the movie motion grid in X and Y.",
        "Two positive counts. Help gives 1 1 for global motion, echoed as 0 0. For local motion both counts exceed one. The old stack-only recipe supplies three zeros. The third field is undocumented.",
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
        "Choose the full-frame reference before patch motion correction.",
        "One-based rendered frame. The Cmd 2 echo uses −1, selecting floor(n/2) as a zero-based index. The reader clamps oversized indices. Tagged code computes the index in full-frame mode but applies it only before patch correction. The local residuals use a separate reference.",
        role="motion",
        units="rendered frame index",
        refs=(
            SOURCE + "MotionCor/Align/CAlignParam.cpp#L59-L83",
            SOURCE + "MotionCor/Align/CFullAlign.cpp#L76-L146",
            SOURCE + "MotionCor/Align/CPatchAlign.cpp#L51-L67",
            SOURCE + "MotionCor/DataUtil/CStackShift.cpp#L88-L97",
            SOURCE + "MotionCor/DataUtil/CPatchShifts.cpp#L248-L270",
        ),
        needs=("Cmd 0", "Movies with both McPatch counts greater than one"),
        overrides=("The global shift CSV always subtracts the first frame",),
        test="Check the corrected origin and signed shifts independently. A reference-frame request alone does not establish the origin.",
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
        "Initialized to 1 in the source, also printed on stack reload. Undocumented. The EER loader can change disk read order while retaining indices. Verify actual event order and TIFF orientation separately.",
        role="motion input",
        coverage="undocumented",
        refs=(SOURCE + "MotionCor/EerUtil/CLoadEerFrames.cpp#L62-L75",),
        test="Check the actual decoded raster orientation independently.",
    )
    add(
        "TiltAxis",
        "float_list",
        None,
        "Set the axis angle from image Y and optional refinement mode.",
        "One angle with optional mode. The worker starts a full coarse search when the angle is zero. For a supplied nonzero angle a negative mode suppresses refinement. Check the fitted axis even for a fixed request.",
        units="degrees, mode",
        role="alignment",
        needs=("Tilt series",),
        overrides=("Check for a 180° change after defocus-hand estimation",),
        refs=(
            BASELINE,
            "AreTomo3/at-manual.txt:361-371",
            TOMO + "#L346-L355",
            TOMO + "#L394-L454",
        ),
        test="Compare asymmetric projections and verify fixed versus refined axes.",
    )
    add(
        "TiltCor",
        "float_list",
        [0.0],
        "Control tilt-offset measurement and application.",
        "Help gives modes −1, 0 and 1 with an optional offset. Tagged code tests the first field against zero and applies the fitted alpha offset for nonzero values. No use of the second field was found beyond parsing and recording.",
        units="mode, degrees",
        role="alignment",
        needs=("Tilt angles",),
        overrides=("Do not infer that the supplied offset prevents estimation",),
        refs=(TOMO + "#L377-L388", TOMO + "#L570-L582"),
        test="Compare AlphaOffset, nominal angles, output angles and signed depths.",
    )
    add(
        "Align",
        "int",
        1,
        "Request fitting or use already aligned projections.",
        "Help assigns 0 to skip fitting. The 2.2.2 full path still calls the fitter. Use Cmd 2 with matching prior data for a reuse test.",
        choices=SWITCH,
        role="alignment",
        needs=("Verified pixel alignment history for 0",),
        conflicts=("Double alignment",),
        overrides=("Cmd 0 and 1 dispatch the full fit even if Align 0 is parsed",),
        refs=(TOMO + "#L59-L108",),
        test="Check for new transforms and changed projection images.",
    )
    add(
        "AlignZ",
        "int",
        None,
        "Set axial depth for alignment.",
        "Nonnegative. Help gives 256. The 2.2.2 source initializes zero and derives alignment thickness when omitted or zero. H0 explicitly supplies 128.",
        role="alignment",
        units="input px",
        minimum=0,
        needs=("Alignment enabled",),
        refs=(TOMO + "#L543-L567",),
        test="Check fitted thickness against the requested and estimated depths.",
    )
    add(
        "AtPatch",
        "int_list",
        None,
        "Choose an X/Y grid for local tilt-series alignment.",
        "Two positive counts or 0 0 for a global fit. The 2.2.2 source initializes both counts to zero and requires at least four patches for local alignment. H0 explicitly used 0 0.",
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
        overrides=(
            "The target selector may swap grid counts to match stack aspect ratio",
        ),
        refs=(
            "AreTomo3/at-manual.txt:455-463",
            SOURCE + "CAtInput.cpp#L314-L325",
            SOURCE + "AreTomo/PatchAlign/CPatchTargets.cpp#L64-L89",
        ),
    )
    add(
        "DarkTol",
        "float",
        0.7,
        "Reject dark images before fitting.",
        "Help gives the open interval (0,1). A ratio at zero can still be rejected with the undocumented zero threshold. Verify all accepted and rejected identities.",
        units="fraction",
        minimum=0,
        maximum=1,
        role="alignment selection",
        products=("DarkFrame records", "Surviving view identities"),
        test="Verify excluded sections and remaining half stacks against acquisition order.",
        refs=(
            "AreTomo3/at-manual.txt:431-436",
            SOURCE + "AreTomo/MrcUtil/CRemoveDarkFrames.cpp#L52-L94",
        ),
    )
    add(
        "ReconRange",
        "float_list",
        [-90.0, 90.0],
        "Specify a tilt interval for iterative SART updates.",
        "Minimum then maximum. Cmd 2 echoes −90 and 90. Tagged code uses the nearest tilt indices for SART updates. Initial SART backprojection and WBP start with all retained projections. Do not infer a view exclusion from this setting.",
        units="degrees",
        arity=2,
        role="reconstruction SART updates",
        needs=("Known tilt and section order",),
        refs=(
            TOMO + "#L817-L877",
            SOURCE + "AreTomo/Recon/CTomoBase.cpp#L41-L62",
            SOURCE + "AreTomo/Recon/CTomoSart.cpp#L60-L88",
            SOURCE + "AreTomo/Recon/CTomoWbp.cpp#L34-L62",
        ),
        overrides=("No WBP consumer in the tagged source",),
        test="Perturb a projection beyond the requested interval on the same ALN. Compare SART and WBP separately.",
    )
    add(
        "AmpContrast",
        "float",
        0.07,
        "Set amplitude contrast for CTF estimation.",
        "Physical fraction from 0 inclusive to 1 exclusive at native precision.",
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
        "Two angles, with nonnegative range. H0 supplied 0 0. Tagged code initializes both fields to zero.",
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
        "Native default 1. When correction runs, the implicit low-pass setting 15 attenuates fine detail. Attenuation depends on tilt and spatial frequency. Only the documented single switch value is accepted.",
        choices=SWITCH,
        role="correction reconstruction",
        needs=("Valid per-view optics and defocus hand for 1",),
        overrides=(
            "0 disables correction but can leave estimation active",
            "Cmd 3 does not correct. Omitted kV disables correction even with prior CTF results.",
            "Correction precedes the primary full volume and any saved EVN and ODD volumes. Additional AtBin outputs use the full series before correction.",
        ),
        test="Check corrected pixels, CTF metadata and correction order separately for each output.",
        refs=(
            BASELINE,
            "AreTomo3/at-manual.txt:317-321",
            SOURCE + "CInput.cpp#L51-L55",
            SOURCE + "CAtInput.cpp#L77-L78",
            TOMO + "#L118-L129",
            TOMO + "#L584-L601",
            TOMO + "#L750-L798",
            SOURCE + "AreTomo/FindCtf/CCorrCtfMain.cpp#L29-L58",
            SOURCE + "AreTomo/FindCtf/CFindCtfMain.cpp#L32-L49",
            SOURCE + "AreTomo/FindCtf/GCorrCTF2D.cu#L76-L96",
            SOURCE + "AreTomo/FindCtf/GCorrCTF2D.cu#L213-L247",
            SOURCE + "DataUtil/CAsyncSaveVol.cpp#L84-L100",
        ),
    )
    add(
        "IntpCor",
        "int",
        0,
        "Request compensation for interpolation loss.",
        "Help claims default 1. Cmd 2 echoed 0. The correction setup is commented out in the tagged source. A parser echo cannot establish filtering.",
        choices=SWITCH,
        role="correction",
        needs=("Interpolated projections",),
        coverage="advanced",
        products=("Resampled projections",),
        refs=(SOURCE + "AreTomo/Correct/CCorrTomoStack.cpp#L134-L151",),
        test="Compare frequency response with the switch on and off.",
    )
    add(
        "VolZ",
        "int",
        None,
        "Set the unbinned depth for reconstruction.",
        "Help gives 0 for alignment only. Tagged code initializes −1 for estimated thickness, divides by AtBin and enforces an even primary depth of at least 100. A zero request can still reconstruct. H0 used 128.",
        units="input px",
        minimum=-1,
        overrides=(
            "−1 uses estimated thickness plus ExtZ",
            "Primary reconstruction clamps depth to at least 100 after binning",
        ),
        refs=(TOMO + "#L735-L809",),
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
        "One to three factors of at least 1. Zero disables an extra output. Help describes two values. The 2.2.0 manual and Cmd 2 echo show three. Tagged code skips extras at 16 slices or fewer.",
        units="factors",
        minimum=0,
        needs=("Calibrated input stack",),
        overrides=(
            "The second volume uses WBP before CTF correction",
            "The third volume uses SART before CTF correction",
        ),
        products=("Primary volume", "Optional _2ND_Vol and _3RD_Vol products"),
        test="Check each output’s dimensions, pitch, algorithm and correction history.",
        refs=("AreTomo3/at-manual.txt:317-321", TOMO + "#L771-L809"),
    )
    add(
        "Wbp",
        "int",
        None,
        "Select weighted backprojection in place of SART.",
        "1 enables WBP. H0 explicitly supplies 1. The 2.2.2 source initializes 0 for primary SART.",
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
        "0 gives XZ sections. Nonzero gives XY sections. The 2.2.2 source treats 1 differently from other nonzero values. H0 supplied 1. Verify handedness before interpretation.",
        units="mode",
        refs=(TOMO + "#L901-L910",),
        test="Verify axis order, signs and handedness at held-out landmarks.",
    )
    add(
        "FlipInt",
        "int",
        0,
        "Invert contrast in the reconstructed map.",
        "Help requests a sign change for nonzero values. Tagged source reads and echoes FlipInt without an identified inversion step. Verify actual contrast.",
        units="mode",
        test="Check sign, offset and intensity statistics.",
    )
    add(
        "CropVol",
        "int_list",
        None,
        "Observed volume crop field.",
        "Cmd 2 prints two zeros. Tagged code initializes and reads two fields. No documented units, crop centre or supported behavior.",
        units="unknown",
        coverage="undocumented",
        test="Check the lattice origin and size before interpreting any cropped output.",
    )
    add(
        "OutXF",
        "int",
        0,
        "Request an IMOD-format transform file.",
        "Nonzero requests XF per help. Tagged source reads and echoes OutXF without an identified effect separate from OutImod. Check the actual export.",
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
            "Documented synonym for kV. The 2.2.2 parser compares tags without case sensitivity. Typed settings normalize Kv to kV.",
        ),
        (
            "TotalDose",
            "float",
            "Disabled by the manual. Parsed and echoed without an identified dose consumer. Use FmDose for raw-frame dose.",
        ),
        (
            "gain",
            "path",
            "Documented synonym for Gain. The 2.2.2 parser compares tags without case sensitivity. Typed settings normalize gain to Gain.",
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
            refs=((PARSER,) if name in ("Kv", "gain") else ())
            + tuple(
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
