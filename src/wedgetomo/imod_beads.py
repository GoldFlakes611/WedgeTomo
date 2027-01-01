"""Seeded IMOD alignment and replay of a rigid or locally stretched specimen.

The input is the original, unbinned float32 stack. All sections, including
skipped sections, keep their original indices. Only the IMOD controls count
views from one. IMOD model pixels have centers at (i + 0.5, j + 0.5).
The projection model takes centered specimen coordinates in Å and returns
centered detector coordinates in Å, +Y up, +Z toward the viewer.
"""

import hashlib
import math
import re
import struct
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, Self

import mrcfile
import numpy as np
from pydantic import Field, JsonValue, model_validator

from . import imod_options
from .adapter_io import Step
from .backend_settings import Settings
from .geometry import require
from .measured import XY, Angle, Pair, Positive, Record, Sha, Size, Transform
from .storage import digest

Index = Annotated[int, Field(ge=0)]
Rotation = Annotated[float, Field(ge=-180, le=180)]
Vector = tuple[float, float, float]
Affine = tuple[float, float, float, float, float, float]
Plan = tuple[tuple[Step, ...], dict[str, str]]


class Options(Record):
    """One seed per contour, optionally repeated on up to two adjacent sections.

    List each section's seeds in the same contour order as seed_xy_px.
    Local area tracking and a local alignment are independent operations.
    """

    seed_xy_px: list[float] = Field(min_length=6)
    seed_section: Index
    extra_sections: list[Index] = Field(default_factory=list, max_length=2)
    extra_xy_px: list[float] = Field(default_factory=list)
    diameter_px: Positive = 10.0
    box_px: Size = 32
    light_beads: bool = False
    rounds: Size = 1
    fill_gaps: bool = False
    sobel: bool = False
    tilt_group: Size = 5
    mag_group: Size = 4
    rotation_group: Size = 1
    local_tracking: bool = False
    tracking_area_px: Size = 170
    min_beads: Size = 12
    min_overlap: Size = 3
    surfaces: Annotated[int, Field(ge=1, le=2)] = 2
    robust: bool = False
    robust_k: Positive = 1.0
    residual_criterion: Positive = 3.0
    local: bool = False
    grid_x: Annotated[int, Field(ge=2)] = 2
    grid_y: Annotated[int, Field(ge=2)] = 2
    overlap: Annotated[float, Field(ge=0, lt=1)] = 0.1
    min_fids: Size = 12
    min_per_surface: Index = 5

    @property
    def count(self) -> int:
        return len(self.seed_xy_px) // 2

    @model_validator(mode="after")
    def check(self) -> Self:
        sections = [self.seed_section, *self.extra_sections]
        require(
            len(self.seed_xy_px) == 2 * self.count
            and len(self.extra_xy_px) == len(self.extra_sections) * 2 * self.count,
            "expected flat XY pairs for every seed on each section",
        )
        require(
            sorted(sections)
            == list(range(min(sections), min(sections) + len(sections))),
            "seed sections must be unique and consecutive",
        )
        require(self.box_px > self.diameter_px, "search box must exceed bead diameter")
        require(self.robust or self.robust_k == 1, "robust_k needs robust fitting")
        if self.local_tracking:
            require(
                self.min_overlap < self.min_beads <= self.count
                and self.tracking_area_px >= self.box_px,
                "insufficient seeds or invalid local tracking constraints",
            )
        else:
            require(
                (self.tracking_area_px, self.min_beads, self.min_overlap)
                == (170, 12, 3),
                "local tracking controls need local_tracking",
            )
        if self.local:
            require(
                self.min_fids <= self.count
                and (
                    self.surfaces == 2
                    and 2 * self.min_per_surface <= self.count
                    or self.surfaces == 1
                    and self.min_per_surface == 0
                ),
                "check local fiducial and surface counts",
            )
        else:
            require(
                (
                    self.grid_x,
                    self.grid_y,
                    self.overlap,
                    self.min_fids,
                    self.min_per_surface,
                )
                == (2, 2, 0.1, 12, 5),
                "local alignment controls need local",
            )
        return self


class Layout(Record):
    xy: XY
    pitch_A: Positive
    angles: tuple[Angle, ...]
    axis_deg: Rotation
    excluded: tuple[Index, ...]

    @property
    def included(self) -> tuple[int, ...]:
        omitted = set(self.excluded)
        return tuple(i for i in range(len(self.angles)) if i not in omitted)

    @model_validator(mode="after")
    def check_layout(self) -> Self:
        sections = self.included
        require(
            len(sections) + len(self.excluded) == len(self.angles),
            "invalid or duplicate excluded section",
        )
        require(
            len(sections) >= 3 and len({self.angles[k] for k in sections}) >= 3,
            "insufficient tilt coverage",
        )
        return self


def _seeds(g: Layout, p: Options) -> str:
    require(p.box_px <= min(g.xy), "search box exceeds detector")
    require(
        not p.local or (p.grid_x <= g.xy[0] and p.grid_y <= g.xy[1]),
        "local grid exceeds detector",
    )
    sections = [p.seed_section, *p.extra_sections]
    coords = [*p.seed_xy_px, *p.extra_xy_px]
    lines = []
    for j, k in enumerate(sections):
        require(k in g.included, "unknown or excluded seed section")
        seen = set()
        for i in range(p.count):
            start = 2 * (j * p.count + i)
            x, y = coords[start : start + 2]
            require(0 <= x < g.xy[0] and 0 <= y < g.xy[1], "seed outside detector")
            require((x, y) not in seen, "duplicate seed position")
            seen.add((x, y))
            lines.append((i + 1, k, x, y))
    return "".join(f"{i} {x} {y} {k}\n" for i, k, x, y in sorted(lines))


def _pip(program: str, **values: JsonValue) -> str:
    invocation = imod_options.compile(
        Settings(
            format="wedge.native-settings/1",
            package="IMOD",
            build="5.1.12",
            tool=program,
            parameters={"StandardInput": True, **values},
        )
    )
    require(invocation.argv == ["-StandardInput"], "unexpected native transport")
    return invocation.stdin


def _angles(g: Layout) -> str:
    return "".join(f"{angle}\n" for angle in g.angles)


def plan(
    xy: XY,
    pitch_A: float,
    angles: tuple[float, ...],
    axis_deg: float,
    excluded: tuple[int, ...],
    params: Options,
) -> Plan:
    """Generate point2model → beadtrack → model2point → tiltalign controls."""
    g = Layout(
        xy=xy, pitch_A=pitch_A, angles=angles, axis_deg=axis_deg, excluded=excluded
    )
    p = Options.model_validate(params)
    seeds = _seeds(g, p)
    track: dict[str, JsonValue] = {}
    fit: dict[str, JsonValue] = {}
    if g.excluded:
        track["SkipViews"] = [k + 1 for k in g.excluded]
        fit["ExcludeList"] = [k + 1 for k in g.excluded]
    if p.local_tracking:
        track.update(
            LocalAreaTargetSize=p.tracking_area_px,
            MinBeadsInArea=p.min_beads,
            MinOverlapBeads=p.min_overlap,
        )
    if p.local:
        # Current overlap semantics require a CreatedDayStamp >= 1658.
        fit.update(
            OutputLocalFile="fit.local",
            NumberOfLocalPatchesXandY=[p.grid_x, p.grid_y],
            MinSizeOrOverlapXandY=[p.overlap, p.overlap],
            MinFidsTotalAndEachSurface=[p.min_fids, p.min_per_surface],
            FixXYZCoordinates=True,
            LocalOutputOptions=[1, 0, 0],
            LocalRotOption=0,
            LocalTiltOption=0,
            LocalMagOption=0,
            LocalXStretchOption=1,
            LocalSkewOption=0,
            LocalXTiltOption=0,
            CreatedDayStamp=2000,
        )
    controls = {
        "seeds.txt": seeds,
        "angles.tlt": _angles(g),
        "track.in": _pip(
            "beadtrack",
            InputSeedModel="seed.fid",
            OutputModel="tracks.fid",
            ImageFile="source.mrc",
            XYZOutputFile="track.xyz",
            ElongationOutputFile="track.elong",
            ImagesAreBinned=1,
            PixelSize=g.pitch_A / 10,
            RotationAngle=g.axis_deg,
            TiltFile="angles.tlt",
            AngleOffset=0,
            TiltDefaultGrouping=p.tilt_group,
            MagDefaultGrouping=p.mag_group,
            RotDefaultGrouping=p.rotation_group,
            BeadDiameter=p.diameter_px,
            BoxSizeXandY=[p.box_px, p.box_px],
            RoundsOfTracking=p.rounds,
            LightBeads=p.light_beads,
            FillGaps=p.fill_gaps,
            SobelFilterCentering=p.sobel,
            LocalAreaTracking=p.local_tracking,
            **track,
        ),
        "fit.in": _pip(
            "tiltalign",
            ModelFile="tracks.fid",
            ImageFile="source.mrc",
            OutputModelFile="fit.3dmod",
            OutputResidualFile="fit.resid",
            OutputFidXYZFile="fit.xyz",
            OutputTiltFile="fit.tlt",
            OutputXAxisTiltFile="fit.xtilt",
            OutputTransformFile="fit.xf",
            OutputZFactorFile="fit.zfac",
            ImagesAreBinned=1,
            UnbinnedPixelSize=g.pitch_A / 10,
            RotationAngle=g.axis_deg,
            TiltFile="angles.tlt",
            AngleOffset=0,
            RotOption=0,
            TiltOption=0,
            MagReferenceView=p.seed_section + 1,
            MagOption=0,
            XStretchOption=0,
            SkewOption=0,
            BeamTiltOption=0,
            XTiltOption=0,
            ResidualReportCriterion=p.residual_criterion,
            SurfacesToAnalyze=p.surfaces,
            MetroFactor=0.25,
            MaximumCycles=1000,
            KFactorScaling=p.robust_k,
            AxisZShift=0,
            ShiftZFromOriginal=True,
            RobustFitting=p.robust,
            CrossValidate=0,
            LocalAlignments=p.local,
            **fit,
        ),
    }
    fit_outputs: tuple[str, ...] = (
        "fit.3dmod",
        "fit.resid",
        "fit.xyz",
        "fit.tlt",
        "fit.xtilt",
        "fit.xf",
        "fit.zfac",
    )
    if p.local:
        fit_outputs += ("fit.local",)
    steps = (
        Step(
            ("point2model", "-open", "-image", "source.mrc", "seeds.txt", "seed.fid"),
            ("seed.fid",),
            "seed.log",
        ),
        Step(
            ("beadtrack", "-StandardInput"),
            ("tracks.fid", "track.xyz", "track.elong"),
            "track.log",
            "track.in",
        ),
        Step(
            ("model2point", "-float", "-object", "tracks.fid", "found.txt"),
            ("found.txt",),
            "points.log",
        ),
        Step(("tiltalign", "-StandardInput"), fit_outputs, "fit.log", "fit.in"),
    )
    return steps, controls


class Area(Record):
    """Per-view sampling of one local solution, in original section order."""

    transforms: tuple[Affine, ...]
    z_factors: tuple[Pair, ...]


class Local(Record):
    grid_xy: XY
    start_xy: tuple[int, int]
    step_xy: XY
    areas: tuple[Area, ...]  # X varies fastest

    @model_validator(mode="after")
    def validate_grid(self) -> Self:
        require(
            min(self.grid_xy) >= 2 and len(self.areas) == math.prod(self.grid_xy),
            "incomplete local grid",
        )
        return self

    def sample(self, k: int, x: float, y: float, z: float, u: float, xy: XY) -> Pair:
        """Interpolate IMOD local projection factors at a specimen column."""
        # Grid centers are one-based, while the centered specimen origin
        # lies at the image center. Clamp beyond the outer grid centers.
        nx, ny = self.grid_xy
        gx = min(
            nx - 1, max(0.0, (x + (xy[0] + 1) / 2 - self.start_xy[0]) / self.step_xy[0])
        )
        gy = min(
            ny - 1, max(0.0, (y + (xy[1] + 1) / 2 - self.start_xy[1]) / self.step_xy[1])
        )
        i, j = min(int(gx), nx - 2), min(int(gy), ny - 2)
        fx, fy = gx - i, gy - j
        sx = sy = 0.0
        for row, wy in ((j, 1 - fy), (j + 1, fy)):
            for col, wx in ((i, 1 - fx), (i + 1, fx)):
                area = self.areas[row * nx + col]
                a, b, c, d, tx, ty = area.transforms[k]
                zx, zy = area.z_factors[k]
                # Tilt stores depth as -Z and negates the supplied factors.
                px, py = u + z * zx, y + z * zy
                sx += wx * wy * (a * px + b * py + tx)
                sy += wx * wy * (c * px + d * py + ty)
        return sx, sy


class Model(Layout):
    """Fixed signed tilts and rotation, fitted shifts, optional local X stretch."""

    source_sha256: Sha
    transforms: tuple[Transform, ...]
    printed_angles_deg: tuple[Angle, ...]
    local: Local | None

    @model_validator(mode="after")
    def consistency(self) -> Self:
        n = len(self.angles)
        require(
            len(self.transforms) == len(self.printed_angles_deg) == n,
            "global model does not cover original sections",
        )
        theta = math.radians(self.axis_deg)
        c, s = math.cos(theta), math.sin(theta)
        for k in self.included:
            require(
                abs(self.printed_angles_deg[k] - self.angles[k]) <= 0.00501,
                "tiltalign changed fixed angle or section order",
            )
            require(
                max(
                    abs(a - b)
                    for a, b in zip(
                        self.transforms[k].matrix, (c, s, -s, c), strict=True
                    )
                )
                < 2e-6,
                "tiltalign changed fixed rotation",
            )
        if self.local:
            for area in self.local.areas:
                require(
                    len(area.transforms) == len(area.z_factors) == n,
                    "local model does not cover original sections",
                )
                for k in self.included:
                    a, b, e, d, _, _ = area.transforms[k]
                    require(
                        a * d - b * e > 0, "non-invertible or inverted local transform"
                    )
        return self

    def sample_A(self, section: int, x_A: float, y_A: float, z_A: float) -> Pair:
        """Centered detector Å to sample in the globally aligned stack."""
        require(
            0 <= section < len(self.angles) and section not in self.excluded,
            "unknown or excluded projection",
        )
        pitch = self.pitch_A
        x, y, z = x_A / pitch, y_A / pitch, z_A / pitch
        beta = math.radians(self.angles[section])
        u = x * math.cos(beta) + z * math.sin(beta)
        if self.local:
            u, y = self.local.sample(section, x, y, z, u, self.xy)
        return u * pitch, y * pitch

    def project_A(self, section: int, x_A: float, y_A: float, z_A: float) -> Pair:
        """Predict centered raw detector Å from centered specimen Å."""
        u, v = self.sample_A(section, x_A, y_A, z_A)
        x, y = self.transforms[section].inverse(u / self.pitch_A, v / self.pitch_A)
        return x * self.pitch_A, y * self.pitch_A


class Observation(Record):
    contour: Size  # one-based IMOD contour
    section: Index
    xy_px: Pair  # edge origin
    residual_px: Pair  # global fit projection minus observed


class Marker(Record):
    """One tracked contour. XYZ estimates use the image center as XY origin."""

    contour: Size
    tracking_xyz_px: Vector
    tracking_mean_px: float
    edge_elongation: Vector  # mean, median, standard deviation
    threshold_elongation: Vector
    integral: float
    fitted_xyz_px: Vector
    missing: tuple[Index, ...]


class Fit(Record):
    views: Size
    variables: Index
    markers: Size
    points: Size
    mean_nm: float
    sd_nm: float
    weighted_mean_nm: float | None


class AreaQC(Record):
    index_xy: XY
    center_xy_px: tuple[int, int]
    size_xy_px: XY
    fit: Fit


class Quality(Record):
    missing: Index
    coverage: Annotated[float, Field(gt=0, le=1)]
    per_section: tuple[Index, ...]
    tracking_areas: Size
    global_fit: Fit
    local_fits: tuple[AreaQC, ...]
    local_mean_nm: float | None


class Report(Record):
    format: Literal["wedge.imod-beads/1"] = "wedge.imod-beads/1"
    params: Options
    model: Model
    tracks: tuple[Observation, ...]
    markers: tuple[Marker, ...]
    qc: Quality

    @model_validator(mode="after")
    def consistency(self) -> Self:
        n = self.params.count
        layout = self.model
        local = layout.local
        require(
            (local is not None) == self.params.local, "local fit missing or unexpected"
        )
        if local:
            require(
                local.grid_xy == (self.params.grid_x, self.params.grid_y)
                and len(self.qc.local_fits) == len(local.areas),
                "local area count mismatch",
            )
        require(
            len(self.markers) == n == self.qc.global_fit.markers
            and len(self.tracks) == self.qc.global_fit.points
            and len(self.qc.per_section) == len(layout.angles)
            and sum(self.qc.per_section) == len(self.tracks)
            and len(self.tracks) + self.qc.missing == n * len(layout.included),
            "incomplete bead report",
        )
        return self


class Application(Record):
    format: Literal["wedge.imod-beads-application/1"] = "wedge.imod-beads-application/1"
    source_sha256: Sha
    report_sha256: Sha
    pitch_A: Positive
    applied_sections: tuple[Index, ...]
    excluded: tuple[Index, ...]
    local: bool
    # Array order. A perpendicular IMOD volume is indexed [Y, -Z, X].
    global_shape: tuple[Size, Size, Size]
    volume_shape: tuple[Size, Size, Size]
    global_sha256: Sha
    global_pixels_sha256: Sha
    volume_sha256: Sha
    volume_pixels_sha256: Sha


def _image(
    path: Path, shape: tuple[int, int, int], pitch: float, *, volume: bool = False
) -> str:
    """Check the calibrated layout and hash native pixels independent of titles."""
    require(
        path.stat().st_size == 1024 + math.prod(shape) * 4,
        f"{path.name} must be a complete float32 MRC without extended header",
    )
    with mrcfile.mmap(path, mode="r") as image:
        h = image.header
        require(
            h.mode == 2
            and h.nsymbt == 0
            and image.data.shape == shape
            and h.ispg == int(volume)
            and (h.mx, h.my, h.mz) == (shape[2], shape[1], shape[0] if volume else 1)
            and (h.mapc, h.mapr, h.maps) == (1, 2, 3)
            and (h.nxstart, h.nystart, h.nzstart) == (0, 0, 0)
            and tuple(h.cellb.tolist()) == (90, 90, 90)
            and struct.unpack_from("<fff", h.tobytes(), 184)
            == ((90, 0, 0) if volume else (0, 0, 0)),
            f"{path.name} shape, axes or origin convention changed",
        )
        require(
            all(
                math.isclose(float(value), pitch, rel_tol=1e-6, abs_tol=1e-5)
                for value in image.voxel_size.tolist()
            )
            and np.allclose(
                h.origin.tolist(),
                (0, -pitch * shape[1] / 2 if volume else 0, 0),
                rtol=1e-6,
                atol=1e-5,
            ),
            f"{path.name} sampling or origin changed",
        )
        data = hashlib.sha256()
        for plane in image.data:
            require(np.isfinite(plane).all(), f"{path.name} contains nonfinite pixels")
            data.update(plane)
        return data.hexdigest()


def _rows(path: Path, columns: int, *, skip: int = 0) -> list[list[float]]:
    result = []
    for line in path.read_text().splitlines()[skip:]:
        row = list(map(float, line.split()))
        require(
            len(row) == columns and all(map(math.isfinite, row)),
            f"invalid {path.name} row",
        )
        result.append(row)
    require(result, f"empty {path.name}")
    return result


def _local(path: Path, g: Layout, p: Options) -> Local:
    lines = path.read_text().splitlines()
    header = lines[0].split()
    require(
        len(header) == 9 and header[6] == "0" and header[8] == "1",
        "expected local stretch with Z factors and no alpha correction",
    )
    nx, ny, x0, y0, sx, sy = map(int, header[:6])
    require(
        (nx, ny) == (p.grid_x, p.grid_y) and abs(float(header[7]) - g.pitch_A) <= 1e-5,
        "local grid or sampling does not match the input",
    )
    n = len(g.angles)
    values = [float(v) for line in lines[1:] for v in line.split()]
    require(len(values) == 9 * n * nx * ny, "incomplete local coefficients")
    areas = []
    for i in range(0, len(values), 9 * n):
        require(not any(values[i : i + n]), "unexpected local tilt correction")
        zs = tuple((values[j], values[j + 1]) for j in range(i + n, i + 3 * n, 2))
        matrices = tuple(
            (
                values[j],
                values[j + 1],
                values[j + 2],
                values[j + 3],
                values[j + 4],
                values[j + 5],
            )
            for j in range(i + 3 * n, i + 9 * n, 6)
        )
        areas.append(Area(transforms=matrices, z_factors=zs))
    return Local(
        grid_xy=(nx, ny), start_xy=(x0, y0), step_xy=(sx, sy), areas=tuple(areas)
    )


def _model(folder: Path, g: Layout, p: Options) -> Model:
    n = len(g.angles)
    _image(folder / "source.mrc", (n, g.xy[1], g.xy[0]), g.pitch_A)
    for name, width in (("fit.xtilt", 1), ("fit.zfac", 2)):
        values = _rows(folder / name, width)
        require(
            len(values) == n and not any(any(row) for row in values),
            f"unexpected nonzero or missing {name}",
        )
    xf = tuple(
        Transform(matrix=(a, b, c, d), shift_px=(x, y))
        for a, b, c, d, x, y in _rows(folder / "fit.xf", 6)
    )
    return Model(
        **g.model_dump(),
        source_sha256=digest(folder / "source.mrc"),
        transforms=xf,
        printed_angles_deg=tuple(r[0] for r in _rows(folder / "fit.tlt", 1)),
        local=_local(folder / "fit.local", g, p) if p.local else None,
    )


def _observations(folder: Path, g: Layout, p: Options) -> tuple[Observation, ...]:
    found = _rows(folder / "found.txt", 5)
    residuals = _rows(folder / "fit.resid", 5, skip=1)
    with (folder / "fit.resid").open() as file:
        require(
            file.readline().split() == [str(len(found)), "residuals"],
            "residual population differs from beadtrack",
        )
    present = set()
    points = []
    included = set(g.included)
    for (obj, contour, x, y, k), (rx, ry, rk, dx, dy) in zip(
        found, residuals, strict=True
    ):
        require(
            obj == 1
            and contour.is_integer()
            and 1 <= contour <= p.count
            and k in included
            and (contour, k) not in present
            and 0 <= x < g.xy[0]
            and 0 <= y < g.xy[1],
            "invalid contour, duplicate point or excluded observation",
        )
        # Both files round independently to 0.01 pixels.
        require(
            k == rk and max(abs(rx - x), abs(ry - y)) <= 0.010001,
            "residual belongs to a different observation",
        )
        present.add((contour, k))
        points.append(
            Observation(
                contour=int(contour), section=int(k), xy_px=(x, y), residual_px=(dx, dy)
            )
        )
    require(
        {i for i, _ in present} == set(range(1, p.count + 1))
        and {s for _, s in present} == included,
        "missing contour or view",
    )
    return tuple(points)


def _markers(
    folder: Path, g: Layout, p: Options, tracks: tuple[Observation, ...]
) -> tuple[Marker, ...]:
    tracking = _rows(folder / "track.xyz", 5)
    elongation = _rows(folder / "track.elong", 10)
    fitted = (folder / "fit.xyz").read_text().splitlines()
    require(len(fitted) == p.count, "missing fitted marker coordinates")
    values = fitted[0].split()
    require(
        len(values) == 11
        and values[6] == "Pix:"
        and values[8] == "Dim:"
        and abs(float(values[7]) - g.pitch_A) <= 1e-5
        and (int(values[9]), int(values[10])) == g.xy,
        "fitted marker grid does not match detector",
    )
    fitted[0] = " ".join(values[:6])
    seen = {(pt.contour, pt.section) for pt in tracks}
    result = []
    for i, (a, b, c) in enumerate(zip(tracking, elongation, fitted, strict=True), 1):
        ident, x, y, z, obj, contour = map(float, c.split())
        require(
            a[0] == b[1] == ident == contour == i and obj == b[0] == 1,
            "marker ID mismatch",
        )
        require(abs(a[4] - b[2]) <= 0.000551, "tracking residual summaries disagree")
        result.append(
            Marker(
                contour=i,
                tracking_xyz_px=(a[1], a[2], a[3]),
                tracking_mean_px=b[2],
                edge_elongation=(b[3], b[4], b[5]),
                threshold_elongation=(b[6], b[7], b[8]),
                integral=b[9],
                fitted_xyz_px=(x - g.xy[0] / 2, y - g.xy[1] / 2, z),
                missing=tuple(k for k in g.included if (i, k) not in seen),
            )
        )
    return tuple(result)


def _quality(
    folder: Path, m: Model, p: Options, tracks: tuple[Observation, ...]
) -> Quality:
    log = (folder / "fit.log").read_text()
    tracking = (folder / "track.log").read_text()
    if p.local_tracking:
        areas = re.findall(r"For area\s+(\d+), round\s+(\d+):", tracking)
        area_count = len({a for a, r in areas if int(r) == p.rounds})
        require(area_count > 0, "local area tracking did not finish")
    else:
        area_count = 1
        require(
            re.search(
                rf"For object\s+1, round\s+{p.rounds}:\s+{p.count} contours", tracking
            ),
            "unexpected tracked object, rounds or seed count",
        )
    count = p.count * len(m.included)
    missing = count - len(tracks)
    require(
        re.findall(r"Total points missing\s*=\s*(\d+)", tracking) == [str(missing)],
        "missing observation count disagrees with beadtrack",
    )
    populations = re.findall(
        r"(\d+) views,\s+(\d+) geometric variables,\s+(\d+) 3-D points,\s+(\d+) projection points",
        log,
    )
    errors = re.findall(
        r"Residual error mean and sd:\s+([\d.eE+-]+)\s+([\d.eE+-]+) nm", log
    )
    weighted = re.findall(r"Residual error weighted mean:\s+([\d.eE+-]+)\s+nm", log)
    cells = re.findall(
        r"Doing local area\s+(\d+)\s+(\d+), centered on\s+(-?\d+)\s+(-?\d+),"
        r" size\s+(\d+)\s+(\d+),\s+(\d+) fiducials",
        log,
    )
    local = m.local
    require(
        len(populations) == len(errors) == 1 + len(cells)
        and len(cells) == (len(local.areas) if local else 0)
        and len(weighted) == (len(errors) if p.robust else 0),
        "missing global, local or robust solution diagnostics",
    )
    fits = []
    for i, ((views, variables, markers, points), (mean, sd)) in enumerate(
        zip(populations, errors, strict=True)
    ):
        require(
            int(views) == len(m.included) and int(points) <= int(views) * int(markers),
            "invalid fit population",
        )
        fits.append(
            Fit(
                views=int(views),
                variables=int(variables),
                markers=int(markers),
                points=int(points),
                mean_nm=float(mean),
                sd_nm=float(sd),
                weighted_mean_nm=float(weighted[i]) if p.robust else None,
            )
        )
    # The vector components are rounded independently to 0.01 px. Mean
    # residuals printed to three or more decimal places are in nm.
    mean_nm = (
        math.fsum(math.hypot(*t.residual_px) for t in tracks)
        * m.pitch_A
        / (10 * len(tracks))
    )
    require(
        abs(mean_nm - fits[0].mean_nm)
        <= math.sqrt(2) * 0.005 * m.pitch_A / 10 + 0.00051,
        "residuals inconsistent with global fit or pixel size",
    )
    patches = []
    local_mean = None
    if local:
        means = re.findall(r"Residual error local mean:\s+([\d.eE+-]+)", log)
        require(len(means) == 1, "missing local mean")
        local_mean = float(means[0])
        for idx, row in enumerate(cells):
            x, y, cx, cy, sx, sy, n = map(int, row)
            require(
                idx == (y - 1) * local.grid_xy[0] + x - 1
                and (cx, cy)
                == (
                    local.start_xy[0] + (x - 1) * local.step_xy[0],
                    local.start_xy[1] + (y - 1) * local.step_xy[1],
                )
                and n == fits[idx + 1].markers >= p.min_fids,
                "local area does not match grid or fit",
            )
            patches.append(
                AreaQC(
                    index_xy=(x, y),
                    center_xy_px=(cx, cy),
                    size_xy_px=(sx, sy),
                    fit=fits[idx + 1],
                )
            )
    counts = Counter(t.section for t in tracks)
    return Quality(
        missing=missing,
        coverage=len(tracks) / count,
        tracking_areas=area_count,
        per_section=tuple(counts[i] for i in range(len(m.angles))),
        global_fit=fits[0],
        local_fits=tuple(patches),
        local_mean_nm=local_mean,
    )


def _controls(folder: Path, planned: Plan) -> None:
    steps, controls = planned
    for name, content in controls.items():
        require((folder / name).read_text() == content, f"unexpected control {name}")
    for step in steps:
        text = (folder / step.log).read_text()
        require(
            text.strip()
            and not re.search(r"ERROR:|WARNING:|FATAL:|ABORTED", text, re.I),
            f"unexpected {step.argv[0]} diagnostics",
        )
        for name in step.outputs:
            require((folder / name).stat().st_size > 0, f"empty output {name}")


def read(
    folder: Path,
    xy: XY,
    pitch_A: float,
    angles: tuple[float, ...],
    axis_deg: float,
    excluded: tuple[int, ...],
    params: Options,
) -> Report:
    """Read the fitted model, all observations and global and per-area diagnostics."""
    _controls(folder, plan(xy, pitch_A, angles, axis_deg, excluded, params))
    g = Layout(
        xy=xy, pitch_A=pitch_A, angles=angles, axis_deg=axis_deg, excluded=excluded
    )
    m = _model(folder, g, params)
    tracks = _observations(folder, g, params)
    markers = _markers(folder, g, params, tracks)
    qc = _quality(folder, m, params, tracks)
    return Report(params=params, model=m, tracks=tracks, markers=markers, qc=qc)


def _local_text(local: Local, pitch: float, n: int) -> str:
    header = (*local.grid_xy, *local.start_xy, *local.step_xy, 0, pitch, 1)
    lines = [" ".join(map(str, header))]
    for area in local.areas:
        # Tilt reads a separate beta, Z-factor and affine block for every
        # grid position. One complete record per line preserves boundaries.
        lines.extend(["0"] * n)
        lines.extend(f"{u} {v}" for u, v in area.z_factors)
        lines.extend(" ".join(map(str, row)) for row in area.transforms)
    return "\n".join(lines) + "\n"


def plan_apply(report: Report, thickness_px: int) -> Plan:
    """Emit only newstack and tilt, with no dependency on the fitting folder."""
    require(
        type(thickness_px) is int and thickness_px > 0 and thickness_px % 2 == 0,
        "expected a positive even volume thickness",
    )
    m = Report.model_validate(report).model
    n = len(m.angles)
    controls = {
        "apply.xf": "".join(
            " ".join(map(str, (*t.matrix, *t.shift_px))) + "\n" for t in m.transforms
        ),
        # The fixed signed input angles retain the precision lost in fit.tlt.
        "apply.tlt": _angles(m),
        "apply.xtilt": "0\n" * n,
        # Supplying the global zero file enables Tilt's local Z corrections.
        "apply.zfac": "0 0\n" * n,
    }
    options: dict[str, JsonValue] = {}
    if m.local:
        controls["apply.local"] = _local_text(m.local, m.pitch_A, n)
        options["LOCALFILE"] = "apply.local"
    if m.excluded:
        options["EXCLUDELIST2"] = [[k + 1 for k in m.excluded]]
    controls["apply.in"] = _pip(
        "tilt",
        InputProjections="global.mrc",
        OutputFile="tomogram.mrc",
        TILTFILE="apply.tlt",
        XTILTFILE="apply.xtilt",
        ZFACTORFILE="apply.zfac",
        WIDTH=m.xy[0],
        THICKNESS=thickness_px,
        IMAGEBINNED=1,
        RADIAL=[0.35, 0.035],
        FalloffIsTrueSigma=True,
        XAXISTILT=0,
        PERPENDICULAR=True,
        MODE=2,
        FULLIMAGE=[m.xy[0], m.xy[1]],
        SUBSETSTART=[0, 0],
        SHIFT=[0, 0],
        AdjustOrigin=True,
        COSINTERP=[0],
        **options,
    )
    return (
        Step(
            (
                "newstack",
                "-xform",
                "apply.xf",
                "-mode",
                "2",
                "-fill",
                "0",
                "source.mrc",
                "global.mrc",
            ),
            ("global.mrc",),
            "global.log",
        ),
        Step(
            ("tilt", "-StandardInput"),
            ("tomogram.mrc",),
            "reconstruction.log",
            "apply.in",
        ),
    ), controls


def read_apply(folder: Path, report: Report, thickness_px: int) -> Application:
    """Verify reuse on the original stack with the original exclusion map."""
    _controls(folder, plan_apply(report, thickness_px))
    m = report.model
    require(
        digest(folder / "source.mrc") == m.source_sha256, "alignment source changed"
    )
    log = (folder / "reconstruction.log").read_text()
    require(
        ("Local tilt alignment information read from file" in log) == bool(m.local)
        and "Z-dependent shifts to be applied with factors from file" in log
        and "Output map is sectioned perpendicular to the tilt axis" in log
        and f"Reconstruction of {m.xy[1]} slices complete." in log,
        "incomplete tilt reconstruction or missing geometry",
    )
    matches = re.findall(r"Projection angles:\s*([\d.\s+-]+)", log)
    require(len(matches) == 1, "missing reconstruction angles")
    angles = tuple(map(float, matches[0].split()))
    require(
        len(angles) == len(m.included)
        and all(
            abs(a - m.angles[k]) <= 0.00501
            for a, k in zip(angles, m.included, strict=True)
        ),
        "incorrect reconstruction sections or signed angles",
    )
    w, h = m.xy
    stack = folder / "global.mrc"
    volume = folder / "tomogram.mrc"
    stack_shape = (len(m.angles), h, w)
    volume_shape = (h, thickness_px, w)
    return Application(
        source_sha256=m.source_sha256,
        report_sha256=hashlib.sha256(report.model_dump_json().encode()).hexdigest(),
        pitch_A=m.pitch_A,
        applied_sections=m.included,
        excluded=m.excluded,
        local=bool(m.local),
        global_shape=stack_shape,
        volume_shape=volume_shape,
        global_sha256=digest(stack),
        volume_sha256=digest(volume),
        global_pixels_sha256=_image(stack, stack_shape, m.pitch_A),
        volume_pixels_sha256=_image(volume, volume_shape, m.pitch_A, volume=True),
    )
