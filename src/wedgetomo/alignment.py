"""IMOD 5.1.12 prepared global fiducials and centroid-frame decoding."""

import math
import re
import struct
import time
from pathlib import Path
from statistics import fmean, stdev
from typing import Literal

import mrcfile
import numpy as np
from pydantic import Field

from .bundle import Bundle, Identifier, Strict
from .execution import Execution, Product
from .fit_report import check_fit_report
from .geometry import Pixels, Point, project, read_mrc, require, spot
from .readers import Row, check_stack, fingerprint

_PRIOR_FIT = """ModelFile tracks.fid
ImageFile selected.mrc
OutputModelFile fit.3dmod
OutputResidualFile fit.resid
OutputFidXYZFile fit.xyz
OutputTiltFile fit.tlt
OutputXAxisTiltFile fit.xtilt
OutputTransformFile fit.xf
ImagesAreBinned 1
RotationAngle 0
UnbinnedPixelSize 1
TiltFile angles.tlt
AngleOffset 0
RotOption 0
TiltOption 0
MagReferenceView 16
MagOption 0
XStretchOption 0
SkewOption 0
BeamTiltOption 0
XTiltOption 0
ResidualReportCriterion 3
SurfacesToAnalyze 1
MetroFactor .25
MaximumCycles 1000
KFactorScaling 1
NoSeparateTiltGroups 1
AxisZShift 0
ShiftZFromOriginal 1
LocalAlignments 0
"""
# IMOD_5-1-12 tiltalign.cpp:109,355 reads an otherwise uninitialized option.
# Explicitly request one global solve on all points for every new attempt.
FIT = _PRIOR_FIT + "CrossValidate 0\n"
COMMANDS = [
    ["point2model", "-open", "-image", "selected.mrc", "points.txt", "tracks.fid"],
    ["tiltalign", "-StandardInput"],
    [
        "newstack",
        "-InputFile",
        "selected.mrc",
        "-OutputFile",
        "aligned.mrc",
        "-TransformFile",
        "canonical.xf",
        "-ModeToOutput",
        "2",
        "-ImagesAreBinned",
        "1",
        "-BinByFactor",
        "1",
        "-FillValue",
        "0",
    ],
]
FIT_FILES = ("fit.3dmod", "fit.resid", "fit.xyz", "fit.tlt", "fit.xtilt", "fit.xf")


class Transform(Strict):
    uid: Identifier
    source_section: int
    angle_deg: float
    dx_px: float
    dy_px: float
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class Solution(Strict):
    frame: Literal["fiducial-centroid"]
    pixel_A: float
    axis_deg: float
    source: str
    history: tuple[str, ...]
    transforms: tuple[Transform, ...]
    excluded: dict[str, str]
    native_centroid_px: Point
    mean_residual_nm: float
    max_translation_error_px: float
    max_spot_error_px: float
    max_density_error: float

    worst_translation_uid: Identifier
    worst_density_uid: Identifier
    worst_spot: tuple[Identifier, int]

    def rows(self, b: Bundle) -> list[Row]:
        views = {v.id: v for v in b.views}
        require(
            tuple(t.uid for t in self.transforms) == b.selection,
            "unknown alignment membership",
        )
        return [
            Row(
                t.uid,
                t.angle_deg,
                views[t.uid].pre_exposure_e_A2,
                views[t.uid].defocus_A,
            )
            for t in self.transforms
        ]

    def verify(self, b: Bundle, source: str, stack: Pixels) -> None:
        require(
            self.source == source
            and self.history == (*b.history, "global_translation")
            and self.pixel_A == b.pixel_A
            and self.axis_deg == b.axis_deg,
            "incompatible alignment frame or correction history",
        )
        require(
            self.excluded == {v.id: v.exclusion for v in b.views if v.exclusion},
            "changed exclusions",
        )
        require(
            tuple(t.uid for t in self.transforms) == b.selection,
            "alignment identity mismatch",
        )
        for t, v in zip(self.transforms, b.selected(), strict=True):
            dx, dy = b.expected_shift(v)
            require(
                t.source_section == v.section
                and t.angle_deg == v.angle_deg
                and max(abs(t.dx_px - dx), abs(t.dy_px - dy)) <= 0.2,
                "changed projection or repeated transform",
            )
        require(
            0 <= self.mean_residual_nm <= 0.15
            and 0 <= self.max_spot_error_px <= 0.8
            and 0 <= self.max_translation_error_px <= 0.2
            and 0 <= self.max_density_error <= 0.004,
            "invalid alignment metrics",
        )
        check_stack(
            stack,
            self.rows(b),
            {t.uid: t.sha256 for t in self.transforms},
            b.landmarks_A,
        )


def label(attempt: str) -> bytes:
    return f"WedgeTomo {attempt}".encode()


def check_title(
    path: Path, attempt: str, program: bytes, interval: tuple[int, int] | None = None
) -> None:
    with mrcfile.open(path, header_only=True) as f:
        require(int(f.header.nlabl) == 2, "unexpected MRC labels")
        labels = [bytes(t).strip() for t in f.header.label[: int(f.header.nlabl)]]
        require(
            len(labels) == 2
            and labels[0] == label(attempt)
            and labels[1].startswith(program),
            "stale native output or wrong producer",
        )
    expected = {
        b"TILT:": "TILT: Tomographic reconstruction",
        b"NEWSTACK:": "NEWSTACK: Images copied, transformed",
    }[program]
    title = " ".join(labels[1].decode("ascii").split())
    match = re.fullmatch(
        re.escape(expected) + r" (\d{1,2}-[A-Z][a-z]{2}-\d{2} \d{1,2}:\d\d:\d\d)", title
    )
    if not match:
        raise ValueError("unexpected IMOD output title")
    if interval is not None:
        start, end = interval
        require(0 <= end - start <= 3602, "clock changed during IMOD run")
        for second in range(start, end + 1):
            t = time.gmtime(second)
            month = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[
                t.tm_mon - 1
            ]
            stamp = time.strftime(f"%d-{month}-%y %H:%M:%S", t)
            if stamp.lstrip("0") == match[1].lstrip("0"):
                return
        raise ValueError("stale IMOD output timestamp")


def check_stats(path: Path, data: Pixels, *, rms_optional: bool = True) -> None:
    """Reject contradictory output statistics. IMOD permits RMS unknown."""
    with mrcfile.open(path, header_only=True) as f:
        h = f.header
        require(
            h.dmin == np.min(data)
            and h.dmax == np.max(data)
            and abs(float(h.dmean) - float(np.mean(data, dtype=float))) <= 1e-5
            and (
                (rms_optional and h.rms == -1)
                or abs(float(h.rms) - float(np.std(data, dtype=float))) <= 1e-5
            ),
            f"{path.name} statistics mismatch",
        )


def points(b: Bundle) -> str:
    return "".join(
        f"{i + 1} {v.tracks_px[i][0] + 0.5:.6f} {v.tracks_px[i][1] + 0.5:.6f} {k}\n"
        for i in range(8)
        for k, v in enumerate(b.selected())
    )


def model(path: Path, count: int) -> list[Point]:
    """Only the single-object open contours written by our two pinned commands."""
    data = path.read_bytes()
    require(
        count in (1, 31)
        and len(data) == 420 + 8 * (20 + count * 12) + 108
        and data.startswith(b"IMODV1.2")
        and data.endswith(b"IEOF")
        and struct.unpack_from(">4i", data, 136) == (160, 160, 31, 1),
        "invalid IMOD model header",
    )
    # Pinned IMOD V1.2 model and reference-image fields are big endian.
    # Model units are nm, the MINX image reference uses angstroms.
    require(
        struct.unpack_from(">I", data, 152) == (0xBE00,)
        and struct.unpack_from(">6f", data, 172) == (0, 0, 0, 1, 1, 1)
        and struct.unpack_from(">fi", data, 216) == (1, -9)
        and struct.unpack_from(">3f", data, 228) == (0, 0, 0)
        and data[240:244] == b"OBJT"
        and struct.unpack_from(">4I", data, 372)
        == (8, 0x18000008 if count == 31 else 0x18000200, 0, 1)
        and struct.unpack_from(">2i", data, 412) == (0, 0)
        and struct.unpack_from(">4si", data, -108) == (b"IMAT", 16)
        and struct.unpack_from(">4si", data, -84) == (b"MINX", 72)
        and struct.unpack_from(">18f", data, -76)
        == (1, 1, 1, *([0] * 6), 10, 10, 10, *([0] * 6)),
        "unexpected IMOD model calibration, axes or object layout",
    )
    offset = 420
    result = []
    for _ in range(8):
        require(
            data[offset : offset + 4] == b"CONT"
            and struct.unpack_from(">4i", data, offset + 4) == (count, 16, 0, 0),
            "wrong IMOD contour",
        )
        offset += 20
        for _ in range(count):
            x, y, z = struct.unpack_from(">fff", data, offset)
            result.append((x, y, z))
            offset += 12
    require(
        np.isfinite(result).all() and data.count(b"CONT") == 8,
        "invalid contour coordinates",
    )
    return result


def table(path: Path, n: int, width: int) -> list[list[float]]:
    values = [list(map(float, line.split())) for line in path.read_text().splitlines()]
    require(
        len(values) == n
        and all(len(row) == width and all(map(math.isfinite, row)) for row in values),
        f"invalid {path.name} dimensions or numbers",
    )
    return values


def check_input_header(header: list[str], selected: Pixels, *, rms: bool) -> None:
    """Field-for-field check of an IMOD 5.1.12 prepared-stack header printout."""
    n, h, w = selected.shape
    shape = f"{w} {h}"
    require(len(header) == 12 + int(rms), "unexpected IMOD header count")

    def values(label: str) -> str:
        matches = [line[len(label) :] for line in header if line.startswith(label)]
        require(len(matches) == 1, f"inconsistent IMOD input {label}")
        return re.sub(r"^ *[.]+ +", "", matches[0])

    for field, expected in (
        ("Number of columns, rows, sections", f"{shape} {n}"),
        ("Map mode", "2 (32-bit float)"),
        ("Start cols, rows, sects, grid x,y,z", f"0 0 0 {shape} 1"),
        ("Pixel spacing (Angstroms)", "10.00 10.00 10.00"),
        ("Cell angles", "90.000 90.000 90.000"),
        ("Fast, medium, slow axes", "X Y Z"),
        ("tilt angles (original,current)", "0.0 0.0 0.0 0.0 0.0 0.0"),
        ("Space group,# extra bytes,idtype,lens", "0 0 0 0"),
    ):
        require(values(field) == expected, f"inconsistent IMOD input {field}")
    require(
        list(map(float, values("Origin on x,y,z").split())) == [0, 0, 0],
        "wrong IMOD input origin",
    )
    stats = [
        ("Minimum density", np.min(selected)),
        ("Maximum density", np.max(selected)),
        ("Mean density", selected.mean(dtype=float)),
    ]
    if rms:
        stats.append(("RMS deviation from mean", selected.std(dtype=float)))
    for label, actual in stats:
        require(
            math.isclose(
                float(values(label)), float(actual), rel_tol=0.000051, abs_tol=1e-6
            ),
            f"IMOD input {label} mismatch",
        )


def check_stack_report(
    log: str,
    attempt: str,
    directory: Path | None,
    selected: Pixels,
    aligned: Pixels,
    *,
    measured: bool = False,
    coarse: bool = False,
) -> None:
    """IMOD 5.1.12 prints unscaled transformed extrema in both columns."""
    raw_name, xf, output, size = (
        (
            "raw.mrc",
            "coarse.xg" if coarse else "total.xf",
            "pre.mrc" if coarse else "registered.mrc",
            23559,
        )
        if measured
        else ("selected.mrc", "canonical.xf", "aligned.mrc", 3101)
    )
    n = 41 if measured else 31
    notice = f"NEW image file on unit 2 : {output}"
    raw = [s.strip() for s in log.splitlines() if s.strip()]
    lines = [" ".join(s.split()) for s in raw]
    # The GNU CPU source build can flush the output-open line before the C
    # header. Normalize only this exact ordering, retaining the original log.
    if len(lines) == 19 + n and lines[2] == notice:
        lines.insert(17, lines.pop(2))
    heading = "section input min&max output min&max & mean"
    # IMOD on Linux can print the absolute transform path. Do not accept
    # an arbitrary path with a matching basename or collapse spaces in it.
    opened = re.fullmatch(r"FORMATTED +ro +file opened: +(.+)", raw[0]) if raw else None
    require(
        len(lines) == 19 + n
        and opened is not None
        and (
            opened[1] == xf
            or (directory is not None and opened[1] == str(directory / xf))
        )
        and lines[1] == f"RO image file on unit 1 : {raw_name} Size= {size} K"
        and lines[15:19]
        == [
            "1 Titles :",
            f"WedgeTomo {attempt}",
            notice,
            heading,
        ],
        "unexpected Newstack input, transform or output",
    )

    check_input_header(lines[2:15], selected, rms=True)
    reports = lines[lines.index(heading) + 1 :]
    require(len(reports) == n, "incomplete Newstack output")
    for i, (line, src, dst) in enumerate(zip(reports, selected, aligned, strict=True)):
        fields = list(map(float, line.split()))
        expected_values = (
            dst.min() if measured else src.min(),
            dst.max() if measured else src.max(),
            dst.min(),
            dst.max(),
            dst.mean(dtype=float),
        )
        require(
            len(fields) == 6
            and fields[0] == i
            and all(
                abs(x - float(y)) <= 0.0051
                for x, y in zip(fields[1:], expected_values, strict=True)
            ),
            f"Newstack statistics disagree at section {i}",
        )


def decode(
    d: Path, b: Bundle, log: str, tracks: list[Point]
) -> tuple[list[tuple[float, float]], Point, float, float, str]:
    match = re.findall(
        r"Residual error mean and sd:\s+(\d+\.\d{4})\s+(\d+\.\d{3}) nm", log
    )
    require(
        len(match) == 1
        and float(match[0][0]) <= 0.15
        and re.search(
            r"31 views,\s+0 geometric variables,\s+8 3-D points,\s+248 projection points",
            log,
        ),
        "Tiltalign fit or coverage failed",
    )
    mean_nm, sd_nm = map(float, match[0])
    vectors = []
    residuals = (d / "fit.resid").read_text().splitlines()
    require(
        len(residuals) == 249 and residuals[0].split() == ["248", "residuals"],
        "incomplete residuals",
    )
    vs = b.selected()
    for i, line in enumerate(residuals[1:]):
        require(
            re.fullmatch(
                r"\s*-?\d+\.\d{2}\s+-?\d+\.\d{2}\s+\d+\s+-?\d+\.\d{2}\s+-?\d+\.\d{2}\s*",
                line,
            ),
            "invalid native residual fields",
        )
        x, y, k, rx, ry = map(float, line.split())
        vectors.append((rx, ry))
        u, v = vs[i % 31].tracks_px[i // 31]
        require(
            all(map(math.isfinite, (x, y, k, rx, ry)))
            and k == i % 31
            and max(abs(x - u - 0.5), abs(y - v - 0.5)) <= 0.006
            and math.hypot(rx, ry) <= 0.158,
            "residual identity or magnitude mismatch",
        )
    lengths = [math.hypot(*pair) for pair in vectors]
    require(
        abs(fmean(lengths) - mean_nm) <= 0.0072
        and abs(stdev(lengths) - sd_nm) <= 0.0077,
        "residual statistics disagree with Tiltalign log",
    )
    fitted = model(d / "fit.3dmod", 1)
    xyz = (d / "fit.xyz").read_text().splitlines()
    require(len(xyz) == 8, "incomplete XYZ")
    for i, (line, coords) in enumerate(zip(xyz, fitted, strict=True)):
        fields = line.split()
        suffix = ["Pix:", "10.00000", "Dim:", "160", "160"] if i == 0 else []
        require(fields[6:] == suffix, "unexpected XYZ sampling, dimensions or fields")
        require(
            int(fields[0]) == i + 1
            and fields[4:6] == ["1", str(i + 1)]
            and all(
                abs(float(a) - v) <= 0.006
                for a, v in zip(fields[1:4], coords, strict=True)
            ),
            "wrong fitted coordinates",
        )
    cx, cy, cz = [float(x) for x in np.mean(fitted, axis=0) - [80, 80, 0]]
    centered = np.array(fitted) - [80 + cx, 80 + cy, cz]
    require(
        np.max(np.abs(centered - np.array(b.landmarks_A[:8]) / b.pixel_A)) <= 0.2,
        "fitted landmark coordinates disagree with calibration",
    )
    # Tiltalign moves the centroid to reduce clipping. Remove only its projection.
    transforms = table(d / "fit.xf", 31, 6)
    angles = table(d / "fit.tlt", 31, 1)
    xtilt = table(d / "fit.xtilt", 31, 1)
    shifts = []
    worst = -1.0
    worst_uid = vs[0].id
    for view, xf, (a,), (x,) in zip(vs, transforms, angles, xtilt, strict=True):
        require(
            a == view.angle_deg
            and x == 0
            and max(
                abs(val - ref) for val, ref in zip(xf[:4], (1, 0, 0, 1), strict=True)
            )
            <= 0.000002,
            "unsupported affine, tilt or X tilt",
        )
        t = math.radians(a)
        dx, dy = xf[4] - cx * math.cos(t) - cz * math.sin(t), xf[5] - cy
        refx, refy = b.expected_shift(view)
        bound = max(abs(dx - refx), abs(dy - refy))
        if bound > worst:
            worst, worst_uid = bound, view.id
        shifts.append((round(dx, 7), round(dy, 7)))
    require(worst <= 0.2, "translation error exceeds 0.2 pixel")
    # In this fixed-angle profile 1 pixel = 1 nm. Project the fitted
    # model in its native frame. Residuals are predicted minus observed.
    predicted = []
    for i, (rx, ry) in enumerate(vectors):
        view = vs[i % 31]
        x3, y3, z3 = fitted[i // 31]
        theta = math.radians(view.angle_deg)
        tx, ty = transforms[i % 31][4:]
        u, v = view.tracks_px[i // 31]
        ex = 80 + (x3 - 80) * math.cos(theta) + z3 * math.sin(theta) - tx - (u + 0.5)
        ey = y3 - ty - (v + 0.5)
        require(
            max(abs(ex - rx), abs(ey - ry)) <= 0.006,
            f"residual disagrees with fitted model at {view.id}, bead {i // 31}",
        )
        predicted.append(math.hypot(ex, ey))
    require(
        abs(fmean(predicted) - mean_nm) <= 0.0015
        and abs(stdev(predicted) - sd_nm) <= 0.002,
        "fitted residuals disagree with Tiltalign log",
    )
    check_fit_report(
        log, b, centered, tracks, residuals, lengths, predicted, mean_nm, sd_nm
    )
    return shifts, (cx, cy, cz), mean_nm, worst, worst_uid


def _tracks(d: Path, b: Bundle, log: str) -> list[Point]:
    require(
        " ".join(log.split()) == "Model created with 1 objects, 8 contours, 248 points",
        "incomplete fiducial model",
    )
    vs = b.selected()
    tracks = model(d / "tracks.fid", 31)
    for i, (x, y, k) in enumerate(tracks):
        u, v = vs[i % 31].tracks_px[i // 31]
        require(
            k == i % 31 and max(abs(x - u - 0.5), abs(y - v - 0.5)) <= 0.00002,
            "track association mismatch",
        )
    return tracks


def _controls(b: Bundle) -> dict[str, str]:
    return {
        "angles.tlt": "".join(f"{v.angle_deg:g}\n" for v in b.selected()),
        "fit.in": FIT,
        "points.txt": points(b),
    }


def _canonical(shifts: list[tuple[float, float]]) -> str:
    return "".join(f"1 0 0 1 {x:.7f} {y:.7f}\n" for x, y in shifts)


def _check_controls(d: Path, controls: dict[str, str], *, replay: bool) -> None:
    for name, body in controls.items():
        saved = (d / name).read_bytes()
        # Older sealed fits omitted the switch. Only accept that exact input
        # after validating a complete single-solve transcript and its model.
        if replay and name == "fit.in" and saved == _PRIOR_FIT.encode():
            continue
        require(saved == body.encode(), f"changed alignment control {name}")


def recheck_fit(
    d: Path,
    b: Bundle,
    solution: Solution,
    logs: dict[str, str],
    roles: set[str],
) -> None:
    """Repeat the fit checks on a published parent, including on a new host."""
    controls = _controls(b)
    require(
        roles
        == {
            *controls,
            *FIT_FILES,
            "tracks.fid",
            "canonical.xf",
            "selected.mrc",
            "aligned.mrc",
        },
        "incomplete alignment evidence",
    )
    tracks = _tracks(d, b, logs["point2model"])
    shifts, centroid, residual, error, worst_uid = decode(
        d, b, logs["tiltalign"], tracks
    )
    controls["canonical.xf"] = _canonical(shifts)
    _check_controls(d, controls, replay=True)
    require(
        shifts == [(t.dx_px, t.dy_px) for t in solution.transforms]
        and centroid == solution.native_centroid_px
        and residual == solution.mean_residual_nm
        and abs(error - solution.max_translation_error_px) <= 1e-9
        and worst_uid == solution.worst_translation_uid,
        "published alignment disagrees with native fit",
    )


def align(ctx: Execution, source: str, b: Bundle, raw: Pixels) -> Product:
    d = ctx.directory
    vs = b.selected()
    selected = raw[[v.section for v in vs]]
    with mrcfile.new(d / "selected.mrc") as f:
        f.set_data(selected)
        f.set_image_stack()
        f.voxel_size = 10
        f.header.label[0] = label(ctx.attempt)
    controls = _controls(b)
    for name, body in controls.items():
        with (d / name).open("x") as out:
            out.write(body)
    require(not (d / "tracks.fid").exists(), "stale tracks")
    tracks = _tracks(d, b, ctx.run())
    require(
        not any((d / file).exists() for file in FIT_FILES), "stale alignment evidence"
    )
    log = ctx.run(d / "fit.in")
    shifts, centroid, residual, error, worst_uid = decode(d, b, log, tracks)
    controls["canonical.xf"] = _canonical(shifts)
    with (d / "canonical.xf").open("x") as out:
        out.write(controls["canonical.xf"])
    require(not (d / "aligned.mrc").exists(), "stale aligned stack")
    started = int(time.time())
    stack_log = ctx.run()
    finished = int(time.time())
    _check_controls(d, controls, replay=False)
    require(
        np.array_equal(read_mrc(d / "selected.mrc", (31, 160, 160)), selected),
        "selection changed",
    )
    aligned = read_mrc(d / "aligned.mrc", (31, 160, 160), native="aligned")
    check_title(d / "aligned.mrc", ctx.attempt, b"NEWSTACK:", (started, finished))
    check_stats(d / "aligned.mrc", aligned)
    check_stack_report(stack_log, ctx.attempt, d, selected, aligned)
    transforms = []
    density_error = -1.0
    density_uid = vs[0].id
    for i, (view, (dx, dy)) in enumerate(zip(vs, shifts, strict=True)):
        sx, sy = b.expected_shift(view)
        # P1 has known integer translations bounded by five. Include
        # the entire zero-filled perimeter, with no circular wraparound.
        padded = np.pad(selected[i], 5)
        ideal = padded[5 - sy : 165 - sy, 5 - sx : 165 - sx]
        delta = np.abs(aligned[i] - ideal)
        if float(np.max(delta)) > density_error:
            density_error, density_uid = float(np.max(delta)), view.id
        transforms.append(
            Transform(
                uid=view.id,
                source_section=view.section,
                angle_deg=view.angle_deg,
                dx_px=dx,
                dy_px=dy,
                sha256=fingerprint(aligned[i]),
            )
        )
    peak, peak_uid, bead = max(
        (spot(plane, project(xyz, v.angle_deg), 0.8), v.id, k)
        for plane, v in zip(aligned, vs, strict=True)
        for k, xyz in enumerate(b.landmarks_A)
    )
    solution = Solution(
        frame="fiducial-centroid",
        pixel_A=b.pixel_A,
        axis_deg=b.axis_deg,
        source=source,
        history=(*b.history, "global_translation"),
        transforms=tuple(transforms),
        excluded={v.id: v.exclusion for v in b.views if v.exclusion},
        native_centroid_px=centroid,
        mean_residual_nm=residual,
        max_translation_error_px=error,
        max_spot_error_px=peak,
        max_density_error=density_error,
        worst_translation_uid=worst_uid,
        worst_density_uid=density_uid,
        worst_spot=(peak_uid, bead),
    )
    solution.verify(b, source, aligned)
    files = {
        name: d / name
        for name in (*controls, *FIT_FILES, "tracks.fid", "selected.mrc", "aligned.mrc")
    }
    require(
        {p.name for p in d.iterdir()} == set(files) | {"run.log"},
        "unexpected alignment files",
    )
    return Product("alignment", solution.model_dump(mode="json"), files)
