"""Native control files for the single qualified geometry. Stack is already aligned."""

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mrcfile

from .geometry import Pixels, project, read_mrc, require, spot


@dataclass(frozen=True)
class Row:
    uid: str
    angle: float
    exposure: float
    defocus: float


TILT = """InputProjections aligned.mrc
OutputFile volume.mrc
IMAGEBINNED 1
TILTFILE angles.tlt
THICKNESS 64
RADIAL .35 .035
FalloffIsTrueSigma 1
XAXISTILT 0
PERPENDICULAR
MODE 2
FULLIMAGE 160 160
SUBSETSTART 0 0
SHIFT 0 0
AdjustOrigin 1
"""
GLOBAL = """data_global

loop_
_rlnTomoName
_rlnTomoTiltSeriesStarFile
_rlnTomoTiltSeriesPixelSize
_rlnTomoHand
_rlnVoltage
_rlnSphericalAberration
_rlnAmplitudeContrast
P1 views.star 10 -1 300 2.7 0.1

"""
VIEWS = """data_P1

loop_
_rlnMicrographName
_rlnMicrographPreExposure
_rlnDefocusU
_rlnDefocusV
_rlnDefocusAngle
_rlnTomoXTilt
_rlnTomoYTilt
_rlnTomoZRot
_rlnTomoXShiftAngst
_rlnTomoYShiftAngst
"""


def controls(engine: str, rows: Sequence[Row]) -> tuple[list[str], dict[str, str]]:
    require(
        [r.angle for r in rows] == list(range(-60, 61, 4))
        and len({r.uid for r in rows}) == 31,
        "invalid selection or angles",
    )
    for row in rows:
        require(
            re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", row.uid), "unsafe exposure ID"
        )
        require(
            math.isfinite(row.exposure)
            and row.exposure >= 0
            and math.isfinite(row.defocus)
            and row.defocus > 0,
            "invalid metadata",
        )
    if engine == "imod":
        return ["tilt", "-StandardInput"], {
            "angles.tlt": "".join(f"{r.angle:g}\n" for r in rows),
            "tilt.in": TILT,
        }
    require(engine == "relion", "unsupported reader")
    lines = "".join(
        f"{r.uid}.mrc {r.exposure} {r.defocus} {r.defocus} 0 0 {r.angle:g} 0 -5 -5\n"
        for r in rows
    )
    return [
        "relion_tomo_reconstruct_tomogram",
        "--t",
        "global.star",
        "--tn",
        "P1",
        "--o",
        "./",
        "--w",
        "160",
        "--h",
        "160",
        "--d",
        "64",
        "--x0",
        "0.5",
        "--y0",
        "0.5",
        "--z0",
        "0.5",
        "--j",
        "1",
        "--no_weight",
    ], {"global.star": GLOBAL, "views.star": VIEWS + lines + "\n"}


def fingerprint(plane: Pixels) -> str:
    return hashlib.sha256(plane.tobytes()).hexdigest()


def check_stack(
    stack: Pixels,
    rows: Sequence[Row],
    expected: dict[str, str],
    landmarks: Sequence[Sequence[float]],
) -> float:
    require(
        stack.shape == (31, 160, 160) and len(rows) == len(expected) == 31,
        "missing view",
    )
    require([r.uid for r in rows] == list(expected), "ordered identities disagree")
    worst = 0.0
    for plane, row in zip(stack, rows, strict=True):
        require(fingerprint(plane) == expected[row.uid], f"changed plane for {row.uid}")
        for xyz in landmarks:
            worst = max(worst, spot(plane, project(xyz, row.angle), 0.8))
    return worst


def stage_reader(
    directory: Path, engine: str, rows: Sequence[Row], *, oracle: bool = False
) -> list[str]:
    argv, files = controls(engine, rows)
    stack = read_mrc(
        directory / "aligned.mrc",
        (31, 160, 160),
        native="input" if oracle else "aligned",
    )
    for name, body in files.items():
        with (directory / name).open("x") as f:
            f.write(body)
    if engine == "relion":
        for plane, row in zip(stack, rows, strict=True):
            with mrcfile.new(directory / f"{row.uid}.mrc") as m:
                m.set_data(plane.copy())
                m.voxel_size = 10
                m.header.label[:] = b""
                m.header.nlabl = 0
    return argv


def check_reader(
    directory: Path, engine: str, rows: Sequence[Row], expected: dict[str, str]
) -> None:
    _, files = controls(engine, rows)
    for name, body in files.items():
        path = directory / name
        require(
            not path.is_symlink() and path.read_bytes() == body.encode(),
            f"changed reader input {name}",
        )
    if engine == "relion":
        for row in rows:
            plane = read_mrc(directory / f"{row.uid}.mrc", (1, 160, 160))[0]
            require(fingerprint(plane) == expected[row.uid], f"wrong image {row.uid}")


def check_log(
    engine: str, log: str, rows: Sequence[Row], attempt: str | None = None
) -> None:
    """Require one complete statement of the actual native settings, in order."""
    native_log(engine, log, [r.angle for r in rows], attempt=attempt)


def native_log(
    engine: str,
    log: str,
    angles: Sequence[float],
    *,
    attempt: str | None = None,
    measured: bool = False,
    relion_name: str | None = None,
) -> None:
    """The two qualified log layouts. Header statistics are checked on the actual arrays."""
    w, h, d, n = (348, 474, 78, 41) if measured else (160, 160, 64, 31)
    cutoff = "0.3477" if measured else "0.3500"
    lines = [" ".join(s.split()) for s in log.splitlines() if s.strip()]
    if engine == "relion":
        # e7823d26 reconstruct_tomogram.cpp, lines 200–246. Any angular
        # offset, extra output mode or Fourier inversion changes this block.
        header = [
            "+ Reconstructing 1 tomograms:",
            f"- {relion_name}" if relion_name else ("- TS_1" if measured else "- P1"),
            "+ Using a real-space back-projection algorithm",
            "- applyWeight= 0",
            "- applyPreWeight= 0",
            "- FourierCrop= 0",
            "- applyCtf= 0",
            "- doWiener= 1 with SNR= 10",
            "+ Reconstructing ...",
        ]
        progress = re.sub(r"\x1b\[[0-9;]*m", "", " ".join(lines[len(header) :]))
        # time.cpp prints minutes when the elapsed time exceeds a minute.
        # In this one-tomogram profile the final counter must equal its total.
        progress = " ".join(progress.split())
        art = re.escape('~~(,_,">')
        elapsed = r"(?:(\d+)/ \1 sec|(\d+\.\d{2})/\2 min)"
        require(
            lines[: len(header)] == header
            and re.fullmatch(
                rf"000/\?\?\? sec {art} \[oo\] ■ Backprojecting ■ Writing output {elapsed} \.{{60}}{art} yum!",
                progress,
            ),
            "incomplete RELION run or wrong corrections",
        )
        return
    require(engine == "imod", "unsupported reader")
    # Allocation and numeric display statistics vary with the platform and
    # target. The actual arrays and header statistics are checked separately.
    number = r"[-+0-9.eE]+"
    reports = [
        rf"Mode: 2 Min, max, mean: {number} {number} {number}",
        r"Allocated \d+ MB for main arrays",
        r"-+",
        r"Total floats in main arrays \d+",
        r"Radial weighting function \d+",
        r"Output slice \d+",
        rf"{h} Transposed projections \d+",
        r"Stretching buffer \d+",
        r"TILT: Tomographic reconstruction \d{1,2}-[A-Za-z]{3}-\d{2} \d{1,2}:\d\d:\d\d",
        rf"To scale output to (?:bytes \(10-245\)|-15000 to 15000), use SCALE to add {number}, and scale by {number}",
    ]
    patterns = re.compile("|".join(f"(?:{p})" for p in reports))
    labels = [f"WedgeTomo {attempt}"] if attempt else []
    expected = [
        "Input projection file:: aligned.mrc",
        f"Dimensions: {w} {h} {n} Pixel size: 10 10 10",
        *labels,
        "Output map is sectioned perpendicular to the tilt axis",
        "Data mode of output file is 2",
        "Global alpha tilt of 0.0 will be applied",
        f"Thickness of reconstructed slice is {d} pixels.",
        f"Full aligned stack will be assumed to be {w} by {h} pixels",
        "Aligned stack will be assumed to be a subset starting at 0 0",
        "Tilt angles were entered from a tilt file",
        "NEW image file on unit 2 : volume.mrc",
        "Projection angles:",
        " ".join(f"{a:.2f}" for a in angles),
        f"Radial weighting function Gaussian starts at cutoff = {cutoff} sigma = 0.0350",
        "Final reconstruction file: volume.mrc",
        f"Dimensions: {w} {d} {h} Pixel size: 10 10 10",
        *labels,
        f"Reconstruction of {h} slices complete.",
    ]
    require(
        " ".join(s for s in lines if not patterns.fullmatch(s)) == " ".join(expected)
        and sum(s.startswith("Mode: 2 Min, max, mean:") for s in lines) == 2,
        "incomplete Tilt or wrong angles, settings or geometry",
    )


def volume_path(engine: str) -> str:
    return "volume.mrc" if engine == "imod" else "tomograms/rec_P1.mrc"
