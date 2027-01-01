"""Read single-series AreTomo3 2.2.2 optics and TIFF motion.

Section numbers refer to the complete staged stack, starting at one. Native
defocus azimuth uses the detector before alignment, with positive angles from
the column axis toward increasing MRC rows. The native TIFF loader reverses
rows. The CSV logs corrections relative to frame zero in native pixels.
Source paths in the definitions refer to the tagged 2e2ad1e6 release.
"""

import csv
import math
import re
from pathlib import Path
from typing import Annotated, Literal, Self, cast

import mrcfile
import numpy as np
from pydantic import Field, model_validator

from .geometry import require
from .measured import Angle, Asset, Name, Pair, Positive, Record, Size
from .storage import digest

Hand = Literal[-1, 1]
Mode = Literal["estimated", "disabled", "reuse-input", "reestimated", "rotated"]
Correction = Literal[0, 1, 2]
_MODES: tuple[Mode, ...] = (
    "estimated",
    "estimated",
    "reuse-input",
    "reestimated",
    "rotated",
)
Nonnegative = Annotated[float, Field(ge=0)]


class Movie(Record):
    """One original movie, in the order of sections in the exported stack."""

    name: Name
    acquisition: Size
    mdoc_z: Annotated[int, Field(ge=0)]
    frames: Size
    dose_per_frame: Positive
    prior_e_A2: Nonnegative


class Detector(Record):
    """Echoed gain transformations act in the native raster after TIFF row reversal."""

    xy: tuple[Size, Size]
    gain: Name | None
    rotation_quarters: Annotated[int, Field(ge=0, le=3)]
    flip: Literal[0, 1, 2]
    inverse: Literal[0, 1]
    patch_grid: tuple[Size, Size] | None = None


class LocalMotion(Record):
    """Native zero-based patch and center in the MRC raster.

    The CSV contains residual corrections in pixels ordered by raw frame.
    The native bad flags and the local reference choice are unavailable.
    """

    patch: Annotated[int, Field(ge=0)]
    center_px: Pair
    corrections_px: tuple[Pair, ...]
    valid: None = None


class Trajectory(Record):
    """Native and displayed pairs are corrections relative to frame one.

    TIFF pairs are raw frame displacements in staged TIFF coordinates
    relative to the requested reference. The native sum's translation
    cannot be inferred from relative shifts alone.
    """

    section: Size
    movie: Movie
    reference_frame: Size
    native_from_first_px: tuple[Pair, ...]
    tiff_from_reference_px: tuple[Pair, ...]
    displayed_from_first_px: tuple[Pair, ...]
    patches: tuple[LocalMotion, ...] = ()

    def source_from_reference_px(
        self, *, rows_reversed_in_staging: bool
    ) -> tuple[Pair, ...]:
        """Return raw-frame displacements in the original source raster.

        Positive X increases column and positive Y increases row. The staged
        TIFF has the opposite Y direction when staging reversed the source
        rows. A reference fixes only the relative trajectory. These values
        cannot determine the absolute location of the motion-corrected sum.
        """
        require(
            type(rows_reversed_in_staging) is bool,
            "specify the TIFF row orientation used in staging",
        )
        if not rows_reversed_in_staging:
            return self.tiff_from_reference_px
        x0, y0 = self.native_from_first_px[self.reference_frame - 1]
        return tuple((x0 - u, y0 - v) for u, v in self.native_from_first_px)

    @model_validator(mode="after")
    def validate_motion(self) -> Self:
        x = self.native_from_first_px
        require(
            len(x) == self.movie.frames and self.reference_frame <= len(x),
            "movie frame count or reference differs",
        )
        for i, p in enumerate(self.patches):
            require(
                i == p.patch and len(p.corrections_px) == len(x),
                "incomplete movie patch",
            )
        require(x[0] == (0, 0), "motion log is not relative to the first frame")
        # CStackShift.cpp:107-113 truncates each absolute component to
        # hundredths before DisplayShift subtracts the first frame. The CSV
        # instead rounds the difference. The two errors are bounded by
        # 2*0.01 + 0.005 plus half the final display unit.
        for logged, displayed in zip(x, self.displayed_from_first_px, strict=True):
            for a, b in zip(logged, displayed, strict=True):
                _close(a, b, 0.0255, "displayed frame shift")
        x0, y0 = x[self.reference_frame - 1]
        require(
            self.tiff_from_reference_px == tuple((x0 - u, v - y0) for u, v in x),
            "incorrect frame reference or TIFF row convention",
        )
        return self


class Fit(Record):
    section: Size
    tilt_deg: Angle
    maximum_A: Positive
    minimum_A: Positive
    azimuth_deg: float
    phase_rad: float
    score: float
    ring_spacing_A: Positive
    hand: Hand

    @model_validator(mode="after")
    def ordered(self) -> Self:
        require(self.maximum_A >= self.minimum_A, "reversed defocus axes")
        return self

    @property
    def mean_A(self) -> float:
        return (self.maximum_A + self.minimum_A) * 0.5

    @property
    def anisotropy_A(self) -> Pair:
        """Cosine and sine coefficients of twice the physical frequency azimuth."""
        a = math.radians(2 * self.azimuth_deg)
        h = (self.maximum_A - self.minimum_A) * 0.5
        return h * math.cos(a), h * math.sin(a)


class Model(Record):
    """The complete pre-alignment fit and a separate retained-view map."""

    stem: Name
    pitch_A: Positive
    voltage_kv: Size
    cs_mm: Positive
    amplitude: Annotated[float, Field(ge=0, lt=1)]
    sections: tuple[Size, ...]
    angles: tuple[Angle, ...]
    retained: tuple[Size, ...]
    fit: tuple[Fit, ...]
    table: Asset | None

    @model_validator(mode="after")
    def associated(self) -> Self:
        require(
            self.sections == tuple(range(1, len(self.angles) + 1)),
            "expected all one-based source sections in stack order",
        )
        require(
            self.retained
            and tuple(sorted(set(self.retained))) == self.retained
            and self.retained[-1] <= len(self.sections),
            "invalid retained sections",
        )
        require(bool(self.fit) == bool(self.table), "CTF table association")
        if self.fit:
            require(
                tuple(t.section for t in self.fit) == self.sections
                and tuple(t.tilt_deg for t in self.fit) == self.angles,
                "CTF identity differs from input",
            )
            require(
                len({t.hand for t in self.fit}) == 1, "inconsistent defocus handedness"
            )
        return self

    @property
    def selected(self) -> tuple[Fit, ...]:
        return tuple(self.fit[i - 1] for i in self.retained) if self.fit else ()


class Quality(Record):
    """Printed full-run diagnostics. Offset estimates need not be applied angles."""

    hand_scores: Pair | None = None
    offsets_deg: Pair | None = None
    zero_section: Size | None = None
    metrics_hand: Hand | None = None
    refined_hand: Hand | None = None
    spectrum_xy: tuple[Size, Size] | None = None
    spectrum_range: tuple[Pair, ...] = ()
    definitions: tuple[Name, ...] = (
        "Fit.score is the native 2D spectrum cross correlation, dimensionless. See AreTomo/FindCtf/CFindDefocus2D.cpp:357-373.",
        "Fit.ring_spacing_A is tile width times sampling divided by the last shell at or above 0.143 after the peak, or the peak shell if below threshold. See GSpectralCC2D.cu DoIt and CFindDefocus2D.cpp:376-393.",
        "Fit.hand is the file sign. Refined_hand is the fitted gradient sign before any reset on export. Scores are ordered (+1,-1). See CRefineCtfMain.cpp:60-99 and CAreTomoMain.cpp:338-367.",
        "Offsets are the fitted alpha and beta in degrees from stdout. Metrics describe the nearest original tilt to zero after internal hand reset. See CTsMetrics.cpp:142-153.",
        "Spectrum ranges are per-section min and max from the native display MRC. Its header sampling is not the physical detector pitch. See CSaveCtfResults.cpp:46-67.",
        "Global corrections are relative to the first logged frame. They do not locate the full-frame sum at FmRef. See MotionCor/Align/CFullAlign.cpp:88-123.",
        "tiff_from_reference_px gives displacements relative to the requested frame in the privately staged TIFF. source_from_reference_px undoes the recorded staging row reversal to recover original detector displacements. Neither gives the absolute position of a summed image.",
        "Patch centers and residuals are in native raster pixels. CPatchAlign.cpp:51-62,95-133 rebases global corrections for this path. CPatchShifts.cpp:248-273 selects a local reference internally. Validity flags are absent from the CSV.",
        "The logged motion is a correction. CCorrectFullShift.cpp:185-191 negates it for positive Fourier phase in MaUtil/GPhaseShift2D.cu:24-30,55-58. TIFF displacement also reverses Y. See CLoadTiffImage.cpp:86-106.",
    )


class Report(Record):
    format: Literal["wedge.aretomo-optics/1"] = "wedge.aretomo-optics/1"
    cmd: int
    mode: Mode
    correction: Correction
    model: Model
    qc: Quality
    motion: tuple[Trajectory, ...]
    detector: Detector | None = None
    sources: tuple[Asset, ...]

    @model_validator(mode="after")
    def workflow(self) -> Self:
        require(self.cmd in range(5), "unexpected processing command")
        if self.mode == "disabled":
            require(
                self.cmd in (0, 1) and not self.model.fit and not self.correction,
                "disabled optical workflow conflict",
            )
        else:
            require(
                self.model.fit and self.mode == _MODES[self.cmd],
                "optical operation mismatch",
            )
        expected = self.model.sections if self.cmd == 0 else ()
        require(
            tuple(m.section for m in self.motion) == expected, "movie sections differ"
        )
        require(
            (self.cmd == 0) == bool(self.detector),
            "missing or unexpected detector calibration",
        )
        if self.detector:
            grid = self.detector.patch_grid
            count = math.prod(grid) if grid else 0
            for trajectory in self.motion:
                require(len(trajectory.patches) == count, "movie patch grid differs")
                for patch in trajectory.patches:
                    require(
                        all(
                            0 <= x < size
                            for x, size in zip(
                                patch.center_px, self.detector.xy, strict=True
                            )
                        ),
                        "movie patch center outside the detector",
                    )
        estimated = self.mode in ("estimated", "reestimated")
        require(
            (self.qc.refined_hand is not None) == estimated
            and (self.qc.offsets_deg is not None) == estimated
            and (self.qc.hand_scores is not None) == estimated
            and (self.qc.spectrum_xy is not None) == estimated
            and len(self.qc.spectrum_range)
            == (len(self.model.fit) if estimated else 0),
            "incomplete optical diagnostics",
        )
        require(
            all(low < high for low, high in self.qc.spectrum_range),
            "degenerate spectrum",
        )
        return self


def _lines(path: Path) -> list[list[str]]:
    return [
        line.split()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def _table(path: Path, angles: tuple[float, ...]) -> tuple[Fit, ...]:
    result = []
    rows = _lines(path)
    # CLoadCtfResults consumes the first column starting at character two.
    require(
        all(line.startswith((" ", "#")) for line in path.read_text().splitlines()),
        "CTF table lacks native leading space",
    )
    for i, (a, row) in enumerate(zip(angles, rows, strict=True), 1):
        number, maximum, minimum, azimuth, phase, score, spacing, hand = row
        require(i == int(number), "unexpected CTF section")
        result.append(
            Fit(
                section=i,
                tilt_deg=a,
                maximum_A=float(maximum),
                minimum_A=float(minimum),
                azimuth_deg=float(azimuth),
                phase_rad=float(phase),
                score=float(score),
                ring_spacing_A=float(spacing),
                hand=cast(Hand, int(hand)),
            )
        )
    return tuple(result)


def _close(a: float, b: float, delta: float, label: str) -> None:
    # Half a printed unit per independently rounded value, including fp32 conversion.
    require(abs(a - b) <= delta + 1e-7, f"{label} differs from expected value")


def _same_defocus(angstrom: float, nm: float) -> bool:
    """Check that one binary32 value can produce both printed defoci.

    CSaveCtfResults.cpp prints the native float in Å, then multiplies by
    0.1f for the IMOD file. Both formats have two decimal places. Check
    the center and the innermost floats at the two rounding boundaries.
    The 0.01 Å interval spans at most one printed nm rounding boundary.
    """
    center = np.float32(angstrom)
    candidates = [center]
    for boundary in (angstrom - 0.005, angstrom + 0.005):
        edge = np.float32(boundary)
        candidates.extend((edge, np.nextafter(edge, center)))
    return any(
        round(float(a), 2) == angstrom and round(float(a * np.float32(0.1)), 2) == nm
        for a in candidates
    )


def _imod(path: Path, fits: tuple[Fit, ...]) -> None:
    header, *rows = _lines(path)
    require(
        header
        in (["1", "0", "0.0", "0.0", "0.0", "3"], ["5", "0", "0.0", "0.0", "0.0", "3"]),
        "unexpected native IMOD defocus header",
    )
    for fit, row in zip(fits, rows, strict=True):
        i, j, a, b, dmin, dmax, axis, *phase = row
        require(int(i) == int(j) == fit.section, "IMOD CTF section mismatch")
        for angle in (a, b):
            _close(float(angle), fit.tilt_deg, 0.00501, "IMOD CTF tilt")
        require(
            _same_defocus(fit.minimum_A, float(dmin)), "IMOD minimum defocus mismatch"
        )
        require(
            _same_defocus(fit.maximum_A, float(dmax)), "IMOD maximum defocus mismatch"
        )
        _close(float(axis), fit.azimuth_deg, 0, "IMOD astigmatism")
        require(len(phase) == int(header[0] == "5"), "unexpected IMOD phase column")
        _close(
            float(phase[0]) * 0.017453 if phase else 0,
            fit.phase_rad,
            0.00014,
            "IMOD phase",
        )


def _display(stdout: str, fits: tuple[Fit, ...], cmd: int) -> tuple[Pair, Pair, Hand]:
    refined = set()
    blocks = re.findall(
        r"^GPU \d+: Estimated CTFs\n#[^\n]*\n((?:[ \t]*\d+[^\n]*\n)+)", stdout, re.M
    )
    require(len(blocks) == 2, "expected initial and refined native CTF estimates")
    for index, block in enumerate(blocks):
        for line, row in zip(block.splitlines(), fits, strict=True):
            i, angle, dmin, dmax, azi, phase, spacing, score, hand = line.split()
            require(int(i) == row.section, "displayed CTF index mismatch")
            _close(float(angle), row.tilt_deg, 0.00501, "displayed CTF tilt")
            if index == 0:
                continue
            _close(float(dmin), row.minimum_A, 0, "refined minimum defocus")
            _close(float(dmax), row.maximum_A, 0, "refined maximum defocus")
            _close(float(azi), row.azimuth_deg, 0, "refined azimuth")
            _close(float(phase) * 0.017453, row.phase_rad, 0.000052, "refined phase")
            _close(float(spacing), row.ring_spacing_A, 0.0051, "refined resolution")
            _close(float(score), row.score, 0.000055, "refined correlation")
            refined.add(int(hand))
            require(
                row.hand == (1 if cmd == 3 else int(hand)), "refined CTF hand differs"
            )
    matches = re.findall(
        r"Defocus handedness \(GPU \d+\): 1 score: (\S+); -1 score: (\S+)", stdout
    )
    offsets = re.findall(r"tilt and beta offsets:\s+(\S+)\s+(\S+)", stdout)
    require(
        len(matches) == len(offsets) == 1, "missing or repeated optical fit diagnostics"
    )
    require(len(refined) == 1, "inconsistent displayed hand")
    return (
        (float(matches[0][0]), float(matches[0][1])),
        (float(offsets[0][0]), float(offsets[0][1])),
        cast(Hand, refined.pop()),
    )


def _spectrum(path: Path, count: int) -> tuple[tuple[int, int], tuple[Pair, ...]]:
    with mrcfile.mmap(path, mode="r") as mrc:
        data = mrc.data
        require(
            int(mrc.header.mode) == 2 and data.ndim == 3 and data.shape[0] == count,
            "wrong CTF spectrum type or section count",
        )
        return (data.shape[2], data.shape[1]), tuple(
            (float(p.min()), float(p.max())) for p in data
        )


def _metrics(
    path: Path, model: Model, offsets: Pair | None
) -> tuple[int | None, Hand | None]:
    # Despite "Cs(nm)" in the CSV header, this column echoes the input in mm.
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    require(
        len(rows) == 1 and rows[0]["Tilt_Series"] == model.stem + ".mrc",
        "unexpected metrics series",
    )
    row = rows[0]
    _close(float(row["Pix_Size(A)"]), model.pitch_A, 0.00501, "metrics pitch")
    _close(float(row["Cs(nm)"]), model.cs_mm, 0.05001, "metrics Cs")
    _close(float(row["Kv"]), model.voltage_kv if model.fit else 0, 0, "metrics voltage")
    if not model.fit:
        require(
            all(
                float(row[key]) == 0
                for key in ("Defocus(A)", "CTF_Res(A)", "CTF_Score")
            ),
            "unexpected CTF metrics in disabled mode",
        )
        return None, None
    near = min(model.fit, key=lambda r: abs(r.tilt_deg))
    _close(float(row["Defocus(A)"]), near.mean_A, 0.057, "nearest tilt defocus")
    _close(
        float(row["ExtPhase(Deg)"]) * 0.017453, near.phase_rad, 0.00093, "metrics phase"
    )
    _close(float(row["CTF_Res(A)"]), near.ring_spacing_A, 0.0051, "metrics resolution")
    _close(float(row["CTF_Score"]), near.score, 0, "metrics score")
    if offsets:
        _close(float(row["Alpha0"]), offsets[0], 0.0551, "alpha offset")
        _close(float(row["Beta0"]), offsets[1], 0.0551, "beta offset")
    require(int(row["DF_Hand"]) == 1, "unexpected post-fit metrics hand")
    return near.section, 1


def _operation(
    stamps: Path, stdout: str, model: Model, cmd: int, correction: int
) -> None:
    with stamps.open(newline="") as f:
        rows = list(csv.DictReader(f, skipinitialspace=True))
    ops = [r["Operation"] for r in rows if r["Tilt_Series"] == model.stem]
    require(ops and ops[-1] == "ProcessExit", "missing completed series timing")
    estimating = bool(model.fit) and cmd in (0, 1, 3)
    require(("Estimated CTFs" in stdout) == estimating, "CTF fit activity differs")
    require(
        ("Skip CTF estimation" in stdout) == (not model.fit), "unexpected CTF bypass"
    )
    # CAreTomoMain::mCorrectCTF wraps the whole call in timing marks, even
    # when CCorrCtfMain::DoIt fails its input check or skips a loaded sum.
    activity = re.findall(r"^GPU \d+ local CTF correction: (.*)$", stdout, re.M)
    require(
        activity == (["started ...", "done"] if correction else [])
        and "CTF correction is skipped" not in stdout,
        "missing, skipped or unexpected local CTF correction",
    )
    for op, expected in (
        ("CTFestInit", estimating),
        ("CTFestRefine", estimating),
        ("CorrectCTF", bool(correction)),
        ("ProcessMovies", cmd == 0),
    ):
        observed = [name for name in ops if name.startswith(op + ":")]
        require(
            observed == ([op + ":Start", op + ":End"] if expected else []),
            f"unexpected or incomplete {op} activity",
        )
    if cmd in (2, 3, 4):
        require(
            not any(name.startswith("TomoAlign") for name in ops),
            "unexpected alignment refit",
        )
    for key, value, tolerance in (
        ("Cmd", cmd, 0),
        ("kV", model.voltage_kv if model.fit else 0, 0),
        ("PixSize", model.pitch_A, 0.00501),
        ("Cs", model.cs_mm, 0.00501),
        ("AmpContrast", model.amplitude, 0.00501),
        ("CorrCTF", correction, 0),
    ):
        match = re.findall(r"^-" + key + r"[ \t]+(\S+)", stdout, re.M)
        require(len(match) == 1, f"missing or repeated {key} echo")
        _close(float(match[0]), value, tolerance, key)


def _detector(stdout: str, movies: tuple[Movie, ...]) -> Detector:
    layout = r"([0-9]+) +([0-9]+) +([0-9]+) +([0-9]+)"
    raw = re.findall(r"^TIFF file size & mode: +" + layout + "$", stdout, re.M)
    rendered = re.findall(r"^Rendered size & mode: +" + layout + "$", stdout, re.M)
    require(
        len(raw) == len(movies) and raw == rendered, "missing or integrated TIFF frames"
    )
    xy = (int(raw[0][0]), int(raw[0][1]))
    for movie, frame in zip(
        sorted(movies, key=lambda m: m.acquisition), raw, strict=True
    ):
        require(
            (*xy, movie.frames, 6) == tuple(map(int, frame)),
            "expected matched uint16 TIFF movie",
        )

    def flag(key: str) -> str:
        values = re.findall(r"^-" + key + r"[ \t]+([^\n]*)$", stdout, re.M)
        require(len(values) == 1, f"missing or repeated {key} echo")
        return str(values[0]).strip()

    gain = flag("Gain")
    require(
        bool(gain) == ("Gain reference has been loaded." in stdout),
        "gain reference load",
    )
    px, py = map(int, flag("McPatch").split()[:2])
    local = px > 1 and py > 1
    require(
        stdout.count("Patch based alignment") == (len(movies) if local else 0),
        "movie alignment path differs from patch setting",
    )
    return Detector(
        xy=xy,
        patch_grid=(px, py) if local else None,
        gain=Path(gain).name if gain else None,
        rotation_quarters=int(flag("RotGain")),
        flip=cast(Literal[0, 1, 2], int(flag("FlipGain"))),
        inverse=cast(Literal[0, 1], int(flag("InvGain"))),
    )


def _local_motion(
    path: Path, grid: tuple[int, int], movies: tuple[Movie, ...], model: Model
) -> dict[int, tuple[LocalMotion, ...]]:
    """Join each local row to its original MDOC Z and full-frame record."""
    angles = {m.mdoc_z: a for m, a in zip(movies, model.angles, strict=True)}
    centers: dict[tuple[int, int], Pair] = {}
    values: dict[tuple[int, int], list[Pair]] = {}
    count = math.prod(grid)
    for row in _lines(path):
        z, a, pitch, patch, frame, x, y, dx, dy = row
        key = int(z), int(patch)
        require(key[0] in angles and 0 <= key[1] < count, "unknown movie patch")
        _close(float(a), angles[key[0]], 0.00501, "patch tilt")
        _close(float(pitch), model.pitch_A, 0.00501, "patch sampling")
        center = float(x), float(y)
        require(centers.setdefault(key, center) == center, "inconsistent patch center")
        current = values.setdefault(key, [])
        require(int(frame) == len(current), "missing or repeated movie patch frame")
        current.append((float(dx), float(dy)))
    require(len(values) == len(movies) * count, "missing movie patch")
    return {
        z: tuple(
            LocalMotion(
                patch=p, center_px=centers[z, p], corrections_px=tuple(values[z, p])
            )
            for p in range(count)
        )
        for z in angles
    }


def _motion(
    path: Path,
    tilts: Path,
    stdout: str,
    model: Model,
    movies: tuple[Movie, ...],
    reference: int,
    patches: dict[int, tuple[LocalMotion, ...]],
) -> tuple[Trajectory, ...]:
    require(len(movies) == len(model.sections), "missing movie")
    require(len({m.name for m in movies}) == len(movies), "repeated movie")
    order = sorted(movies, key=lambda m: m.acquisition)
    require(
        [m.acquisition for m in order] == list(model.sections),
        "movie acquisition order",
    )
    names = re.findall(r"^GPU \d+: Motion correct (.+)$", stdout, re.M)
    require(
        [Path(n.strip()).name for n in names] == [m.name for m in order],
        "motion source order",
    )
    start = min(m.mdoc_z for m in movies)
    require(
        start in (0, 1) and all(m.mdoc_z == m.acquisition - 1 + start for m in movies),
        "movie Z and acquisition disagree",
    )
    for previous, current in zip(order[:-1], order[1:], strict=True):
        require(
            current.prior_e_A2 + 1e-6
            >= previous.prior_e_A2 + previous.frames * previous.dose_per_frame,
            "overlapping movie exposures",
        )
    for key, expected in (("FmRef", reference), ("FmInt", 1), ("SplitSum", 1)):
        require(
            re.findall(r"^-" + key + r"\s+(\S+)", stdout, re.M) == [str(expected)],
            "unexpected TIFF reference, integration or split",
        )
    fm = re.findall(r"^-FmDose\s+(\S+)", stdout, re.M)
    require(len(fm) == 1, "missing movie dose echo")
    traces: dict[int, list[Pair]] = {m.mdoc_z: [] for m in movies}
    tilt_by_z = {m.mdoc_z: a for m, a in zip(movies, model.angles, strict=True)}
    for row in _lines(path):
        index, z, ang, pitch, x, y = row
        require(
            int(z) in traces and len(traces[int(z)]) == int(index),
            "movie frame identity",
        )
        _close(float(ang), tilt_by_z[int(z)], 0.00501, "movie angle")
        _close(float(pitch), model.pitch_A, 0.00501, "movie pitch")
        traces[int(z)].append((float(x), float(y)))
    shown = re.findall(r"^\.{6} Frame +\( *(\d+)\) shift: +(\S+) +(\S+)", stdout, re.M)
    require(len(shown) == sum(m.frames for m in movies), "missing displayed motion")
    display = {}
    start = 0
    for movie in order:
        rows = shown[start : start + movie.frames]
        require(
            all(int(row[0]) == i for i, row in enumerate(rows, 1)),
            "displayed frame index",
        )
        display[movie.mdoc_z] = tuple((float(x), float(y)) for _, x, y in rows)
        start += movie.frames
    result = []
    for section, (movie, row, a) in enumerate(
        zip(movies, _lines(tilts), model.angles, strict=True), 1
    ):
        angle, rank, exposure = row
        require(movie.acquisition == int(rank), "tilt exposure order")
        _close(float(angle), a, 0.00501, "tilt exposure angle")
        _close(float(fm[0]), movie.dose_per_frame, 0.000005, "frame exposure")
        _close(
            float(exposure),
            movie.frames * movie.dose_per_frame,
            0.00501,
            "tilt exposure",
        )
        trace = tuple(traces[movie.mdoc_z])
        require(1 <= reference <= len(trace), "reference frame missing")
        x0, y0 = trace[reference - 1]
        result.append(
            Trajectory(
                section=section,
                movie=movie,
                reference_frame=reference,
                native_from_first_px=trace,
                displayed_from_first_px=display[movie.mdoc_z],
                patches=patches.get(movie.mdoc_z, ()),
                tiff_from_reference_px=tuple((x0 - u, v - y0) for u, v in trace),
            )
        )
    return tuple(result)


def _asset(folder: Path, path: Path) -> Asset:
    return Asset(path=path.relative_to(folder).as_posix(), sha256=digest(path))


def read(
    folder: Path,
    *,
    stem: str,
    stdout: str,
    cmd: int,
    pitch_A: float,
    voltage_kv: int,
    cs_mm: float,
    amplitude: float,
    angles: tuple[float, ...],
    sections: tuple[int, ...],
    retained: tuple[int, ...],
    correction: int = 0,
    prior: Report | None = None,
    movies: tuple[Movie, ...] = (),
    frame_ref: int = 6,
    disabled: bool = False,
) -> Report:
    """Read one completed job root with input/ and out/ directories.

    For Cmd 2 verify the supplied original table and absence of fitting. A
    recorded correction interval alone does not prove numerical correctness or
    GPU execution. Those comparisons belong to independent processing controls.
    """
    require(
        Path(stem).name == stem and stem not in ("", ".", ".."), "invalid series stem"
    )
    require(type(cmd) is int and cmd in range(5), "unexpected command")
    require(
        type(correction) is int and correction in (0, 1, 2), "invalid CTF correction"
    )
    require(
        not disabled or (cmd in (0, 1) and not correction), "incompatible CTF bypass"
    )
    require(cmd != 3 or not correction, "CTF-only mode cannot correct")
    require((cmd >= 2) == (prior is not None), "unexpected or missing prior report")
    require((cmd == 0) == bool(movies), "unexpected or missing movie metadata")
    out = folder / "out"
    table = out / (stem + "_CTF.txt")
    imag = out / (stem + "_CTF.mrc")
    imod = out / (stem + "_CTF_Imod.txt")
    stamps = out / "TiltSeries_TimeStamp.csv"
    paths = [stamps]
    if prior:
        p = prior.model
        require(
            prior.cmd in ((0, 1) if cmd == 2 else (0,))
            and (p.table or cmd == 3)
            and (p.stem, p.sections, p.angles, p.retained, p.pitch_A)
            == (stem, sections, angles, retained, pitch_A),
            "different prior section, tilt, sampling or selection",
        )
        if cmd != 3:
            require(
                (voltage_kv, cs_mm, amplitude) == (p.voltage_kv, p.cs_mm, p.amplitude),
                "different optical calibration for reuse",
            )
            source = folder / "input" / table.name
            require(
                p.table is not None and digest(source) == p.table.sha256,
                "missing or changed input CTF table",
            )
            paths.append(source)
            if cmd == 2:
                require(not table.exists(), "unexpected new CTF fit during reuse")
                table = source
    if disabled:
        require(not table.exists(), "unexpected CTF result")
    fits = () if disabled else _table(table, angles)
    model = Model(
        stem=stem,
        pitch_A=pitch_A,
        voltage_kv=voltage_kv,
        cs_mm=cs_mm,
        amplitude=amplitude,
        sections=sections,
        angles=angles,
        retained=retained,
        fit=fits,
        table=_asset(folder, table) if fits else None,
    )
    _operation(stamps, stdout, model, cmd, correction)
    hand_scores = offsets = shape = refined = None
    ranges: tuple[Pair, ...] = ()
    if cmd in (2, 4) and prior:
        expected = prior.model.fit
        if cmd == 4:
            expected = tuple(r.model_copy(update={"hand": 1}) for r in expected)
        require(fits == expected, "changed CTF parameters on reuse")
    if fits and cmd in (0, 1, 3):
        hand_scores, offsets, refined = _display(stdout, fits, cmd)
        _imod(imod, fits)
        shape, ranges = _spectrum(imag, len(angles))
        paths.extend([imod, imag])
    else:
        require(not imod.exists() and not imag.exists(), "unexpected CTF products")
    zero = metrics_hand = None
    if cmd in (0, 1):
        metrics = out / "TiltSeries_Metrics.csv"
        zero, metrics_hand = _metrics(metrics, model, offsets)
        paths.append(metrics)
    motion: tuple[Trajectory, ...] = ()
    detector = None
    if cmd == 0:
        detector = _detector(stdout, movies)
        logs = list(out.glob("*_Log/*_MC_GL.csv"))
        require(len(logs) == 1, "expected one movie motion log")
        tilts = out / (stem + "_TLT.txt")
        local: dict[int, tuple[LocalMotion, ...]] = {}
        if detector.patch_grid:
            path = logs[0].with_name(logs[0].name[: -len("GL.csv")] + "LO.csv")
            local = _local_motion(path, detector.patch_grid, movies, model)
            paths.append(path)
        motion = _motion(logs[0], tilts, stdout, model, movies, frame_ref, local)
        paths.extend([logs[0], tilts])
    qc = Quality(
        hand_scores=hand_scores,
        offsets_deg=offsets,
        zero_section=zero,
        metrics_hand=metrics_hand,
        refined_hand=refined,
        spectrum_xy=shape,
        spectrum_range=ranges,
    )
    mode: Mode = "disabled" if disabled else _MODES[cmd]
    return Report(
        cmd=cmd,
        mode=mode,
        correction=cast(Correction, correction),
        model=model,
        qc=qc,
        motion=motion,
        detector=detector,
        sources=tuple(_asset(folder, path) for path in paths),
    )
