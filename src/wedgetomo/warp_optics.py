"""WarpTools 2.0.0dev41 optical estimates in native detector coordinates.

Grid coordinates are fractions of the original field, increasing with the
stored column and row. The film CTF and tilt series CTF are distinct fits.
A positive defocus denotes underfocus. A hand flag applies to the defocus
gradient and does not establish specimen hand.
"""

import hashlib
import math
import re
import statistics
import struct
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from xml.etree import ElementTree as ET

import numpy as np
from pydantic import Field, model_validator

from . import warp_native as native
from . import warp_options
from .backend_settings import Settings
from .bundle import parse_json
from .geometry import require
from .measured import Asset, Name, Pair, Positive, Record, Sha, Size

Dims = tuple[Size, Size, Size]


def asset(folder: Path, name: str) -> Asset:
    with (folder / name).open("rb") as source:
        return Asset(
            path=name, sha256=hashlib.file_digest(source, "sha256").hexdigest()
        )


@lru_cache(maxsize=256)
def _weights(n: int, coord: float) -> tuple[float, ...]:
    """Natural cubic interpolation on uniform knots, including both endpoints.

    Apply the transposed tridiagonal system to the two coefficients of the
    interval's second derivatives. This costs O(n) storage even for long movies.
    """
    require(0 <= coord <= 1, "Warp coordinate outside grid")
    if n == 1:
        return (1.0,)
    pos = coord * (n - 1)
    i = min(int(pos), n - 2)
    b = pos - i
    a = 1 - b
    w = [0.0] * n
    w[i], w[i + 1] = a, b
    if n == 2 or b == 0 or b == 1:
        return tuple(w)
    v = [0.0] * n
    v[i], v[i + 1] = a**3 - a, b**3 - b
    v[0] = v[-1] = 0.0
    upper = [0.0] * n
    for k in range(1, n - 1):
        upper[k] = 1 / (4 - upper[k - 1])
        v[k] = (v[k] - v[k - 1]) * upper[k]
    for k in range(n - 2, 0, -1):
        v[k] -= upper[k] * v[k + 1]
        w[k - 1] += v[k]
        w[k] -= 2 * v[k]
        w[k + 1] += v[k]
    return tuple(w)


class Grid(Record):
    """Samples at equally spaced knots, serialized with X varying fastest."""

    xyz: Dims
    values: tuple[float, ...]

    @model_validator(mode="after")
    def _shape(self) -> Self:
        require(len(self.values) == math.prod(self.xyz), "incomplete Warp grid")
        return self

    def at(self, x: float, y: float, z: float) -> float:
        """Evaluate a zero-margin Warp cubic field at normalized coordinates."""
        nx, ny, nz = self.xyz
        wx, wy, wz = _weights(nx, x), _weights(ny, y), _weights(nz, z)
        return math.fsum(
            c * b * a * self.values[(k * ny + j) * nx + i]
            for k, c in enumerate(wz)
            if c
            for j, b in enumerate(wy)
            if b
            for i, a in enumerate(wx)
            if a
        )


def grid(doc: ET.Element, name: str, expected: Dims | None = None) -> Grid:
    node = native.child(doc, "Grid" + name)
    nx, ny, nz = (int(node.get(key, "0")) for key in ("Width", "Height", "Depth"))
    require(
        min(nx, ny, nz) > 0
        and len(node) == nx * ny * nz
        and (expected is None or expected == (nx, ny, nz)),
        f"unexpected Warp {name} lattice",
    )
    native.expect(node.attrib, MarginX=0, MarginY=0, MarginZ=0)
    values: list[float | None] = [None] * len(node)
    for point in node:
        x, y, z = (int(point.get(key, "-1")) for key in "XYZ")
        require(
            point.tag == "Node"
            and not len(point)
            and 0 <= x < nx
            and 0 <= y < ny
            and 0 <= z < nz,
            f"invalid Warp {name} coordinate",
        )
        idx = (z * ny + y) * nx + x
        require(values[idx] is None, f"duplicate Warp {name} coordinate")
        values[idx] = native.number(point.get("Value"))
    return Grid(xyz=(nx, ny, nz), values=tuple(v for v in values if v is not None))


class Optics(Record):
    """Fitting options. Search limits in micrometres and resolution in Å."""

    window: Size
    range_low_A: Positive
    range_high_A: Positive
    defocus_min_um: float
    defocus_max_um: Positive
    voltage_kv: Size
    cs_mm: Annotated[float, Field(ge=0)]
    amplitude: Annotated[float, Field(ge=0, lt=1)]
    fit_phase: bool
    use_sum: bool

    @model_validator(mode="after")
    def _valid(self) -> Self:
        require(
            self.window >= 128
            and self.window % 2 == 0
            and self.range_low_A > self.range_high_A
            and self.defocus_min_um < self.defocus_max_um,
            "invalid CTF window, band or search interval",
        )
        return self

    def check(self, doc: ET.Element, pitch_A: float) -> None:
        native.expect(
            native.options(doc, "OptionsCTF"),
            Window=self.window,
            RangeMin=2 * pitch_A / self.range_low_A,
            RangeMax=2 * pitch_A / self.range_high_A,
            Voltage=self.voltage_kv,
            Cs=self.cs_mm,
            Amplitude=self.amplitude,
            DoPhase=self.fit_phase,
            UseMovieSum=self.use_sum,
            ZMin=self.defocus_min_um,
            ZMax=self.defocus_max_um,
        )
        native.expect(
            native.options(doc, "CTF"),
            PixelSize=pitch_A,
            Voltage=self.voltage_kv,
            Cs=self.cs_mm,
            Amplitude=self.amplitude,
            Scale=1,
            Bfactor=0,
            BfactorDelta=0,
            BeamTilt="0,0",
            BeamTilt2="1,0,1",
            ZernikeCoeffsOdd="",
            ZernikeCoeffsEven="",
            Distortion="1, 0, 0, 1",
            PixelSizeDeltaPercent=0,
            Thickness=0,
        )


def fitting(values: dict[str, Any], *, tilt: bool = False, prefix: str = "") -> Optics:
    """Use validated, default-expanded WarpTools arguments."""
    p = {k.removeprefix(prefix): v for k, v in values.items() if k.startswith(prefix)}
    return Optics(
        window=p["window"],
        range_low_A=p["range_low" if tilt else "range_min"],
        range_high_A=p["range_high" if tilt else "range_max"],
        defocus_min_um=p["defocus_min"],
        defocus_max_um=p["defocus_max"],
        voltage_kv=p["voltage"],
        cs_mm=p["cs"],
        amplitude=p["amplitude"],
        fit_phase=bool(p.get("fit_phase")),
        use_sum=bool(p.get("use_sum")),
    )


class Focus(Record):
    """Signed Warp parameters. Azimuth increases from column toward row."""

    mean_um: float
    delta_um: float
    angle_deg: float
    phase_pi: float

    @property
    def principal_A(self) -> Pair:
        d = abs(self.delta_um) / 2
        return ((self.mean_um + d) * 1e4, (self.mean_um - d) * 1e4)

    @property
    def major_deg(self) -> float:
        return (self.angle_deg + (90 if self.delta_um < 0 else 0)) % 180

    @property
    def phase_rad(self) -> float:
        return self.phase_pi * math.pi

    def directional_A(self, azimuth_deg: float) -> float:
        return 1e4 * (
            self.mean_um
            + self.delta_um
            / 2
            * math.cos(math.radians(2 * (azimuth_deg - self.angle_deg)))
        )


def _focus(doc: ET.Element) -> Focus:
    c = native.options(doc, "CTF")
    return Focus(
        mean_um=native.number(c.get("Defocus")),
        delta_um=native.number(c.get("DefocusDelta")),
        angle_deg=native.number(c.get("DefocusAngle")),
        phase_pi=native.number(c.get("PhaseShift")),
    )


def _curve(node: ET.Element) -> tuple[Pair, ...]:
    result = []
    for point in (node.text or "").split(";"):
        x, y = point.split("|")
        result.append((native.number(x), native.number(y)))
    return tuple(result)


class Spectrum(Record):
    """Native PS1D coordinates in cycles/pixel and native intensity units."""

    radial: tuple[Pair, ...]
    simulated_scale: tuple[Pair, ...]
    resolution_A: Positive
    display: Asset

    @model_validator(mode="after")
    def _radial(self) -> Self:
        n = len(self.radial) * 2
        require(
            n >= 128
            and all(abs(x - i / n) < 1e-7 for i, (x, _) in enumerate(self.radial))
            and len({p[1] for p in self.radial}) > 1,
            "invalid radial spectrum",
        )
        require(
            len(self.simulated_scale) >= 2
            and all(
                b[0] > a[0]
                for a, b in zip(
                    self.simulated_scale[:-1], self.simulated_scale[1:], strict=True
                )
            ),
            "invalid Warp CTF scale",
        )
        return self


def _spectrum(
    folder: Path,
    stem: str,
    doc: ET.Element,
    profile: Optics,
    pitch_A: float,
    *,
    tilts: int = 0,
) -> Spectrum:
    path = f"proc/powerspectrum/{stem}.mrc"
    if tilts:
        _display_stack(folder / path, profile.window, tilts)
    else:
        native.raster(
            (folder / path).read_bytes(),
            (profile.window, profile.window // 2),
            1.0,
            half=False,
        )
    spectrum = Spectrum(
        radial=_curve(native.child(doc, "PS1D")),
        simulated_scale=_curve(native.child(doc, "SimulatedScale")),
        resolution_A=native.number(doc.get("CTFResolutionEstimate")),
        display=asset(folder, path),
    )
    require(
        len(spectrum.radial) * 2 == profile.window
        and spectrum.resolution_A >= 2 * pitch_A - 0.051,
        "CTF spectrum and sampling disagree",
    )
    return spectrum


class FrameModel(Record):
    format: Literal["wedge.warp-frame-ctf/1"] = "wedge.warp-frame-ctf/1"
    settings: Optics
    pitch_A: Positive
    estimate: Focus
    defocus_um: Grid
    phase_pi: Grid
    spectrum: Spectrum
    input_kind: Literal["individual", "frame_mean", "saved_average", "aligned_average"]
    definitions: tuple[Name, ...] = (
        "Defocus is the mean of the optimization knots. Delta is the signed full split in µm. Phase is a fraction of π. Movie.ProcessCTF.cs:637–651.",
        "Resolution is the first bin with quality ≤0.3 or the endpoint after starting halfway into the fitted band, rounded to 0.1 Å. Movie.ProcessCTF.cs:778–804.",
        "PS1D is the radial spectrum after background subtraction. The 2D MRC is a display product. Movie.ProcessCTF.cs:722–775.",
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        e = self.estimate
        require(
            self.defocus_um.xyz[2] == 1 and self.phase_pi.xyz == (1, 1, 1),
            "temporal CTF is experimental",
        )
        mean = math.fsum(self.defocus_um.values) / len(self.defocus_um.values)
        require(
            math.isclose(mean, e.mean_um, abs_tol=1.1e-6, rel_tol=1e-6)
            and abs(self.phase_pi.values[0] - e.phase_pi) <= 1.1e-6
            and (self.settings.fit_phase or e.phase_pi == 0),
            "CTF grid disagrees with aggregate fit",
        )
        require(
            self.settings.use_sum == (self.input_kind != "individual"),
            "incorrect CTF source",
        )
        require(
            2 * len(self.spectrum.radial) == self.settings.window,
            "incorrect CTF spectrum length",
        )
        return self

    def at(self, x: float, y: float) -> Focus:
        """Optical model at a normalized detector position, before any binning."""
        return self.estimate.model_copy(update={"mean_um": self.defocus_um.at(x, y, 0)})


def read_frame(
    folder: Path,
    *,
    stem: str,
    doc: ET.Element,
    profile: Optics,
    pitch_A: float,
    effective_grid: Dims,
    input_kind: Literal["individual", "frame_mean", "saved_average", "aligned_average"],
) -> FrameModel:
    profile.check(doc, pitch_A)
    for name in ("CTFDoming", "CTFDefocusDelta", "CTFDefocusAngle", "CTFCs"):
        require(native.grid(doc, name) == (0.0,), "unrepresented movie CTF term")
    return FrameModel(
        settings=profile,
        pitch_A=pitch_A,
        estimate=_focus(doc),
        input_kind=input_kind,
        defocus_um=grid(doc, "CTF", effective_grid),
        phase_pi=grid(doc, "CTFPhase", (1, 1, 1)),
        spectrum=_spectrum(folder, stem, doc, profile, pitch_A),
    )


class TiltRow(Record):
    """One projection in TOMOSTAR order. Doses are e⁻/Å², angles are degrees."""

    id: Name
    name: Name
    angle: Annotated[float, Field(gt=-90, lt=90)]
    axis: float
    prior: Annotated[float, Field(ge=0)]
    dose: Annotated[float, Field(ge=0)]
    acquisition: Annotated[int, Field(ge=0)]
    active: bool = True
    offset_A: Pair = (0.0, 0.0)

    @model_validator(mode="after")
    def _filename(self) -> Self:
        require(
            self.name == Path(self.name).name
            and "\\" not in self.name
            and Path(self.name).suffix.lower() in (".mrc", ".mrcs", ".tif", ".tiff"),
            "expected staged movie name",
        )
        return self


class TiltSpec(Record):
    """The supported optical route uses an unwarped detector and aligned fiducial axes."""

    name: Name
    size: Dims
    pitch_A: Positive
    rows: tuple[TiltRow, ...]
    inverted: bool = False
    level_deg: Pair = (0.0, 0.0)

    @property
    def stem(self) -> str:
        return Path(self.name).stem

    @property
    def regions_xy(self) -> tuple[int, int]:
        return (
            math.ceil((self.size[0] - 768) / 768),
            math.ceil((self.size[1] - 768) / 768),
        )

    @model_validator(mode="after")
    def _ledger(self) -> Self:
        require(
            self.name == Path(self.name).name
            and "\\" not in self.name
            and self.name.endswith(".tomostar"),
            "expected staged TOMOSTAR name",
        )
        n = len(self.rows)
        require(
            n >= 2
            and len({r.id for r in self.rows})
            == len({Path(r.name).stem for r in self.rows})
            == len({r.acquisition for r in self.rows})
            == n,
            "missing or duplicate tilt identity",
        )
        by_time = sorted(self.rows, key=lambda row: row.acquisition)
        for a, b in zip(by_time, by_time[1:], strict=False):
            # Missing acquisition numbers can identify omitted exposures. Their
            # dose belongs to the recorded history of the next retained view.
            require(
                a.prior + a.dose <= b.prior + 1.0e-6,
                "overlapping tilt exposure history",
            )
        return self


Action = Literal[
    "fit", "auto_hand", "check", "set_auto", "set_switch", "set_flip", "set_noflip"
]


class TiltPlan(Record):
    format: Literal["wedge.warp-tilt-ctf-plan/1"] = "wedge.warp-tilt-ctf-plan/1"
    spec: TiltSpec
    settings: Settings
    argv: tuple[str, ...]
    action: Action
    passes: Literal[0, 1, 2]
    fit: Optics | None
    products: tuple[Name, ...]
    prior_xml: Sha | None

    @property
    def requires_local(self) -> bool:
        return self.action in ("check", "set_auto", "auto_hand")


class Seed(Record):
    """Actual frame CTF from the XML opened by the tilt estimator."""

    id: Name
    mean_um: float
    defocus_um: Grid
    xml: Asset

    @model_validator(mode="after")
    def _layout(self) -> Self:
        require(
            self.defocus_um.xyz[2] == 1
            and math.isclose(
                statistics.fmean(self.defocus_um.values),
                self.mean_um,
                rel_tol=1.0e-6,
                abs_tol=1.1e-6,
            ),
            "invalid frame defocus initialization",
        )
        return self


class Hand(Record):
    """Gradients at the two projected X-edge rays, with absolute and native Y."""

    native_gradient_A: tuple[float, ...]
    projected_gradient_A: tuple[float, ...]
    assumed_gradient_A: tuple[float, ...]
    native_correlation: float
    projected_correlation: float
    printed_correlation: float
    relative_to_inverted: bool
    definitions: tuple[Name, ...] = (
        "Native hand probes use the projected Y of the first tilt for every view. The projected diagnostic uses each view's own Y. DefocusHandTiltseries.cs:104–131 and CTFTiltseries.cs:191–232.",
        "ts_defocus_hand check/set_auto compare against a noninverted model. ts_ctf auto_hand compares against the entering flag. Neither establishes specimen hand.",
    )

    @model_validator(mode="after")
    def _controls(self) -> Self:
        require(
            len(self.native_gradient_A)
            == len(self.projected_gradient_A)
            == len(self.assumed_gradient_A)
            >= 2,
            "incomplete hand sensitivities",
        )
        require(
            abs(self.printed_correlation - self.native_correlation) <= 0.00051
            and self.native_correlation * self.projected_correlation > 0,
            "ambiguous or inconsistent signed hand measurement",
        )
        return self


def _correlation(a: list[float], b: list[float]) -> float:
    x, y = np.array(a), np.array(b)
    x -= x.mean()
    y -= y.mean()
    divisor = float(np.linalg.norm(x) * np.linalg.norm(y))
    require(divisor > 0, "defocus hand has no measurable gradient variation")
    return float((x @ y) / divisor)


def hand(
    spec: TiltSpec, seeds: tuple[Seed, ...], *, relative: bool, printed: float
) -> Hand:
    """Reconstruct the two IMPLICIT hand tests from structured projection fields."""
    require(len(seeds) == len(spec.rows), "one local CTF per tilt required")
    nx, ny = spec.size[:2]
    w, h = nx * spec.pitch_A, ny * spec.pitch_A
    gradients = []
    sampled = []
    correct = []
    first = None
    for row, seed in zip(spec.rows, seeds, strict=True):
        require(
            row.id == seed.id and len(seed.defocus_um.values) > 1 and row.active,
            "missing tilt or spatial CTF for hand",
        )
        a, b = map(math.radians, (row.angle + spec.level_deg[1], row.axis))
        gradients.append(w * math.sin(a) * (-1 if relative else 1))
        ux = 0.5 + row.offset_A[0] / w
        uy = 0.5 + row.offset_A[1] / h
        rx = 0.5 * math.cos(a) * math.cos(b)
        ry = 0.5 * w / h * math.cos(a) * math.sin(b)
        if first is None:
            first = (uy - ry, uy + ry)
        g = seed.defocus_um
        lhs, rhs = ux - rx, ux + rx
        sampled.append(1.0e4 * (g.at(rhs, first[1], 0.5) - g.at(lhs, first[0], 0.5)))
        correct.append(1.0e4 * (g.at(rhs, uy + ry, 0.5) - g.at(lhs, uy - ry, 0.5)))
    return Hand(
        native_gradient_A=tuple(sampled),
        projected_gradient_A=tuple(correct),
        assumed_gradient_A=tuple(gradients),
        native_correlation=_correlation(sampled, gradients),
        projected_correlation=_correlation(correct, gradients),
        printed_correlation=printed,
        relative_to_inverted=relative,
    )


class TiltView(Record):
    """Per-view estimate and native spectrum. Resolution is a series-level QC."""

    id: Name
    center: Focus
    radial: tuple[Pair, ...]
    simulated_scale: tuple[Pair, ...]


class TiltModel(Record):
    settings: Optics
    inverted: bool
    plane_normal: tuple[float, float, float]
    global_estimate: Focus
    means_um: Grid
    deltas_um: Grid
    azimuth_deg: Grid
    phase_pi: Grid
    fitted_phase_knots_pi: tuple[float, ...]
    views: tuple[TiltView, ...]
    spectrum: Spectrum
    definitions: tuple[Name, ...] = (
        "The estimator fits the ray-plane intersection at detector positions centered on N/2, using Rz(axis) Ry(−signed tilt) times the stored unit plane normal. TiltSeries.ProcessCTFSimultaneous.cs:31–86.",
        "The output grid uses ordinal tilt order. Phase knots use prior exposure divided by the largest prior. The global phase averages the optimizer knots. TiltSeries.ProcessCTFSimultaneous.cs:451–464,607–629.",
        "Each view has a radial spectrum and simulated scale. Only the series has a resolution estimate, starting at quality ≥0.8 and continuing above 0.3. TiltSeries.ProcessCTFSimultaneous.cs:698–854.",
        "The fitted plane normal affects defocus. It does not update tilt alignment, level or axis geometry.",
    )

    @model_validator(mode="after")
    def _match(self) -> Self:
        n = len(self.views)
        require(
            n >= 2
            and all(
                g.xyz == (1, 1, n)
                for g in (
                    self.means_um,
                    self.deltas_um,
                    self.azimuth_deg,
                    self.phase_pi,
                )
            ),
            "incomplete per-tilt optical fields",
        )
        require(
            abs(math.hypot(*self.plane_normal) - 1) < 2.0e-6,
            "expected a unit defocus plane normal",
        )
        g = self.global_estimate
        require(
            math.isclose(
                statistics.fmean(self.means_um.values),
                g.mean_um,
                rel_tol=1.0e-6,
                abs_tol=1.1e-6,
            )
            and len(self.fitted_phase_knots_pi) == max(1, n // 3)
            and abs(statistics.fmean(self.fitted_phase_knots_pi) - g.phase_pi)
            <= 2.0e-6,
            "inconsistent tilt CTF fit aggregates",
        )
        require(
            self.settings.fit_phase
            or all(abs(p) < 1.0e-6 for p in self.phase_pi.values),
            "unexpected fitted phase",
        )
        for i, view in enumerate(self.views):
            f = view.center
            require(
                (f.mean_um, f.delta_um, f.angle_deg, f.phase_pi)
                == (
                    self.means_um.values[i],
                    self.deltas_um.values[i],
                    self.azimuth_deg.values[i],
                    self.phase_pi.values[i],
                )
                and abs(f.angle_deg - g.angle_deg) < 1e-4
                and abs(f.delta_um - g.delta_um) < 1e-6,
                "per-tilt astigmatism or ordering mismatch",
            )
            require(
                len(view.radial) * 2 == self.settings.window,
                "per-tilt spectrum size differs",
            )
            Spectrum(
                radial=view.radial,
                simulated_scale=view.simulated_scale,
                resolution_A=self.spectrum.resolution_A,
                display=self.spectrum.display,
            )
        return self

    def at(self, spec: TiltSpec, view_id: str, x: float = 0.5, y: float = 0.5) -> Focus:
        """Defocus on a detector ray, with x and y normalized by image size."""
        require(0 <= x <= 1 and 0 <= y <= 1, "ray outside fitted field")
        for row, view in zip(spec.rows, self.views, strict=True):
            if row.id == view_id and view.id == view_id:
                theta = math.radians(row.angle) * (-1 if self.inverted else 1)
                axis = math.radians(row.axis)
                nx, ny, nz = self.plane_normal
                qx = math.cos(theta) * nx - math.sin(theta) * nz
                qz = math.sin(theta) * nx + math.cos(theta) * nz
                require(abs(qz) > 1.0e-6, "detector ray parallel to fitted plane")
                dx = (x - 0.5) * spec.size[0] * spec.pitch_A
                dy = (y - 0.5) * spec.size[1] * spec.pitch_A
                u = math.cos(axis) * dx + math.sin(axis) * dy
                v = math.cos(axis) * dy - math.sin(axis) * dx
                shift_A = -(u * qx + v * ny) / qz
                return view.center.model_copy(
                    update={"mean_um": view.center.mean_um + shift_A * 1.0e-4}
                )
        raise ValueError("unknown tilt identity")


class TiltReport(Record):
    format: Literal["wedge.warp-tilt-ctf/1"] = "wedge.warp-tilt-ctf/1"
    plan: TiltPlan
    inverted: bool
    seeds: tuple[Seed, ...]
    hand: Hand | None
    fit: TiltModel | None
    sources: tuple[Asset, ...]

    @property
    def xml(self) -> Asset:
        return next(
            s for s in self.sources if s.path == f"proc/{self.plan.spec.stem}.xml"
        )

    @property
    def current(self) -> bool:
        return self.fit is not None and self.fit.inverted == self.inverted

    def at(self, view_id: str, x: float = 0.5, y: float = 0.5) -> Focus:
        if self.fit is None or not self.current:
            raise ValueError(
                "defocus hand changed or missing. Refit tilt CTF before use"
            )
        return self.fit.at(self.plan.spec, view_id, x, y)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        spec = self.plan.spec
        if self.plan.fit:
            require(
                self.current and self.fit and self.fit.settings == self.plan.fit,
                "unconfirmed tilt refit",
            )
        if self.fit:
            require(
                tuple(v.id for v in self.fit.views) == tuple(r.id for r in spec.rows),
                "tilt view identity differs",
            )
        if self.hand or self.plan.fit:
            require(
                tuple(s.id for s in self.seeds) == tuple(r.id for r in spec.rows),
                "missing tilt frame seeds",
            )
        require(
            bool(self.hand) == self.plan.requires_local, "missing or extra hand check"
        )
        require(
            set(self.plan.products) <= {s.path for s in self.sources},
            "missing native tilt CTF products",
        )
        return self


def plan_tilt(
    spec: TiltSpec, settings: Settings, *, prior: TiltReport | None = None
) -> TiltPlan:
    """Plan an optical command over one series. Queue supervision stays with the caller."""
    call = warp_options.compile(settings)
    v: dict[str, Any] = {**call.defaults, **call.canonical}
    require(
        v["settings"] == "tilt.settings" and call.tool in ("ts_ctf", "ts_defocus_hand"),
        "expected a staged tilt optical command",
    )
    require(
        all(
            v.get(k) in (None, "proc")
            for k in ("input_processing", "output_processing")
        ),
        "expected staged tilt metadata under proc",
    )
    if prior:
        require(
            prior.plan.spec.model_copy(update={"inverted": prior.inverted}) == spec,
            "changed prior tilt geometry or hand",
        )
    paths = ["tilt.settings", f"data/{spec.name}", f"proc/{spec.stem}.xml"]
    profile = None
    action: Action
    passes: Literal[0, 1, 2] = 0
    if call.tool == "ts_ctf":
        require(
            min(spec.regions_xy) >= 1 and max(r.prior for r in spec.rows) > 0,
            "insufficient tilt field or missing prior exposure for CTF",
        )
        profile = fitting(v, tilt=True)
        require(
            profile.range_high_A > 2 * spec.pitch_A,
            "tilt CTF band reaches or exceeds Nyquist",
        )
        require(
            v.get("auto_hand", 0) in (None, 0, 1),
            "automatic hand stage is bound to one series",
        )
        action = "auto_hand" if v.get("auto_hand") else "fit"
        passes = 2 if action == "auto_hand" else 1
        paths.extend(
            [
                "proc/processed_items.json",
                "proc/ctf_tiltseries.settings",
                f"proc/powerspectrum/{spec.stem}.mrc",
            ]
        )
    else:
        if not prior:
            raise ValueError(
                "checking or setting optical hand requires a prior tilt solution"
            )
        action = next(
            key
            for key in ("check", "set_auto", "set_switch", "set_flip", "set_noflip")
            if v.get(key)
        )
    if profile or action in ("check", "set_auto"):
        require(
            all(r.active for r in spec.rows),
            "native tilt optics uses all views. Remove excluded rows and preserve accumulated dose",
        )
    return TiltPlan(
        spec=spec,
        settings=settings,
        argv=call.argv,
        action=action,
        passes=passes,
        fit=profile,
        products=tuple(paths),
        prior_xml=prior.xml.sha256 if prior else None,
    )


def _display_stack(path: Path, n: int, tilts: int) -> None:
    """Check the display plane of every view, without retaining the full stack."""
    width, height = n, n // 2
    stamp = (width, height, tilts)
    require(
        path.stat().st_size == 1024 + 4 * width * height * tilts,
        "incomplete tilt spectrum stack",
    )
    with path.open("rb") as source:
        header = source.read(1024)
        require(
            struct.unpack_from("<10i", header) == (*stamp, 2, 0, 0, 0, *stamp)
            and struct.unpack_from("<6f3i", header, 40)
            == (*stamp, 90.0, 90.0, 90.0, 1, 2, 3)
            and struct.unpack_from("<ii", header, 88) == (0, 0)
            and header[208:212] == b"MAP ",
            "incorrect tilt spectrum raster",
        )
        low, high = math.inf, -math.inf
        for _ in range(tilts):
            data = np.frombuffer(source.read(4 * width * height), dtype="<f4")
            require(
                np.isfinite(data).all() and np.ptp(data) > 0,
                "empty or nonfinite tilt spectrum",
            )
            low, high = min(low, float(data.min())), max(high, float(data.max()))
        require(
            (low, high) == struct.unpack_from("<2f", header, 76),
            "incorrect tilt spectrum extrema",
        )


def _tilt_rows(folder: Path, doc: ET.Element, spec: TiltSpec) -> None:
    star = folder / "data" / spec.name
    lines = [
        line.split()
        for line in star.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    require(
        [t[0] for t in lines[:6]]
        == [
            "data_",
            "loop_",
            "_wrpMovieName",
            "_wrpAngleTilt",
            "_wrpAxisAngle",
            "_wrpDose",
        ]
        and len(lines) == 6 + len(spec.rows),
        "unexpected staged TOMOSTAR layout",
    )

    def column(tag: str) -> list[str]:
        return (native.child(doc, tag).text or "").splitlines()

    cols = [
        column(k)
        for k in (
            "MoviePath",
            "Angles",
            "AxisAngle",
            "Dose",
            "UseTilt",
            "AxisOffsetX",
            "AxisOffsetY",
        )
    ]
    for i, (row, line) in enumerate(zip(spec.rows, lines[6:], strict=True)):
        require(
            len(line) == 4
            and line[0] == row.name
            and all(len(c) == len(spec.rows) for c in cols),
            "incorrect projection binding",
        )
        require(
            cols[0][i] == row.name and cols[4][i] == str(row.active),
            "wrong tilt order or exclusion",
        )
        values = (row.angle, row.axis, row.prior)
        for observed, want in (
            (line[1:], values),
            ([cols[k][i] for k in (1, 2, 3, 5, 6)], (*values, *row.offset_A)),
        ):
            require(
                all(
                    math.isclose(native.number(a), b, abs_tol=1.0e-6, rel_tol=1.0e-6)
                    for a, b in zip(observed, want, strict=True)
                ),
                "incorrect signed tilt, assignment or exposure",
            )


def _seed(folder: Path, spec: TiltSpec, row: TiltRow) -> Seed:
    name = f"data/{Path(row.name).stem}.xml"
    doc = native.xml((folder / name).read_bytes(), "Movie")
    c = native.options(doc, "OptionsCTF")
    dims = tuple(map(native.number, c["Dimensions"].split(",")))
    require(
        len(dims) == 3
        and all(
            math.isclose(d, v * spec.pitch_A, rel_tol=2.0e-6)
            for v, d in zip(spec.size[:2], dims[:2], strict=True)
        ),
        "frame and tilt optical fields have different extents",
    )
    require(
        native.number(doc.get("CTFResolutionEstimate")) > 0,
        "missing seed CTF resolution",
    )
    return Seed(
        id=row.id,
        xml=asset(folder, name),
        defocus_um=grid(doc, "CTF"),
        mean_um=_focus(doc).mean_um,
    )


def _registered(folder: Path, doc: ET.Element, spec: TiltSpec) -> None:
    settings = native.xml((folder / "tilt.settings").read_bytes(), "Settings")
    native.expect(
        native.options(settings, "Import"),
        DataFolder="data",
        ProcessingFolder="proc",
        Extension="*.tomostar",
        PixelSize=spec.pitch_A,
        BinTimes=0,
        DosePerAngstromFrame=0,
    )
    native.expect(
        native.options(settings, "Tomo"),
        DimensionsX=spec.size[0],
        DimensionsY=spec.size[1],
        DimensionsZ=spec.size[2],
    )
    native.expect(
        doc.attrib,
        LevelAngleX=spec.level_deg[0],
        LevelAngleY=spec.level_deg[1],
        Bfactor=0,
        Weight=1,
        MagnificationCorrection="1, 0, 0, 1",
        UnselectFilter=False,
    )
    image = tuple(map(native.number, doc.attrib["ImageDimensionsAngstrom"].split(",")))
    require(
        len(image) == 2
        and all(
            math.isclose(a, b * spec.pitch_A, rel_tol=1.0e-6)
            for a, b in zip(image, spec.size[:2], strict=True)
        ),
        "incorrect tilt image dimensions",
    )
    _tilt_rows(folder, doc, spec)
    for kind in ("MovementX", "MovementY", "AngleX", "AngleY", "AngleZ"):
        require(
            native.grid(doc, kind) == (0.0,),
            "hand projection with additional deformations is unqualified",
        )
    for key in ("X", "Y", "Z"):
        volume = native.child(doc, "GridVolumeWarp" + key)
        native.expect(volume.attrib, Width=1, Height=1, Depth=1, Duration=1)
        native.expect(native.child(volume, "Node").attrib, Value=0)


def _phase_knots(spec: TiltSpec, phases: Grid) -> tuple[float, ...]:
    """Recover the phase knots by solving the overdetermined dose interpolation."""
    denom = max(r.prior for r in spec.rows)
    count = max(1, len(spec.rows) // 3)
    require(denom > 0, "no dose coordinate for phase interpolation")
    basis = np.array([_weights(count, r.prior / denom) for r in spec.rows])
    coeff, _, rank, _ = np.linalg.lstsq(basis, phases.values, rcond=None)
    require(
        rank == count
        and np.allclose(basis @ coeff, phases.values, rtol=2.0e-6, atol=2.0e-6),
        "inconsistent CTF phase and dose coordinates",
    )
    return tuple(map(float, coeff))


def _per_view(doc: ET.Element, key: str, n: int) -> tuple[tuple[Pair, ...], ...]:
    rows = doc.findall(key)
    require(
        len(rows) == n and all(r.get("ID") == str(i) for i, r in enumerate(rows)),
        "missing or disordered tilt spectra",
    )
    return tuple(_curve(row) for row in rows)


def _tilt_model(
    folder: Path, doc: ET.Element, spec: TiltSpec, profile: Optics, inverted: bool
) -> TiltModel:
    n = len(spec.rows)
    profile.check(doc, spec.pitch_A)
    native.expect(
        native.options(doc, "OptionsCTF"),
        PixelSize=spec.pitch_A,
        BinTimes=0,
        DosePerAngstromFrame=0,
    )
    normal = (doc.get("PlaneNormal") or "").split(",")
    require(len(normal) == 3, "missing tilt plane normal")
    means = grid(doc, "CTF", (1, 1, n))
    deltas = grid(doc, "CTFDefocusDelta", (1, 1, n))
    angles = grid(doc, "CTFDefocusAngle", (1, 1, n))
    phases = grid(doc, "CTFPhase", (1, 1, n))
    radial = _per_view(doc, "TiltPS1D", n)
    scales = _per_view(doc, "TiltSimulatedScale", n)
    views = tuple(
        TiltView(
            id=row.id,
            center=Focus(
                mean_um=means.values[i],
                delta_um=deltas.values[i],
                angle_deg=angles.values[i],
                phase_pi=phases.values[i],
            ),
            radial=radial[i],
            simulated_scale=scales[i],
        )
        for i, row in enumerate(spec.rows)
    )
    return TiltModel(
        settings=profile,
        inverted=inverted,
        plane_normal=(
            native.number(normal[0]),
            native.number(normal[1]),
            native.number(normal[2]),
        ),
        global_estimate=_focus(doc),
        means_um=means,
        deltas_um=deltas,
        azimuth_deg=angles,
        phase_pi=phases,
        fitted_phase_knots_pi=_phase_knots(spec, phases),
        views=views,
        spectrum=_spectrum(folder, spec.stem, doc, profile, spec.pitch_A, tilts=n),
    )


def _tilt_summary(folder: Path, spec: TiltSpec, model: TiltModel) -> None:
    data = parse_json(
        (folder / "proc/processed_items.json").read_text(encoding="utf-8-sig")
    )
    if not isinstance(data, list):
        raise ValueError("expected Warp series summary")
    rows = [v for v in data if isinstance(v, dict) and v.get("Path") == spec.name]
    require(len(rows) == 1, "missing or duplicate Warp tilt summary")
    s = rows[0]
    native.fields(s, ProcessingStatus=1, Tilts=[r.name for r in spec.rows])
    native.expect(
        s,
        MinTilt=min(r.angle for r in spec.rows),
        MaxTilt=max(r.angle for r in spec.rows),
        MeanAxis=statistics.fmean(r.axis for r in spec.rows),
        Astigmatism=model.global_estimate.delta_um,
        CtfResolution=model.spectrum.resolution_A,
    )
    for key, values in (
        ("Defocus", model.means_um.values),
        ("Phase", model.phase_pi.values),
    ):
        for prefix, value in (
            ("Min", min(values)),
            ("Max", max(values)),
            ("Mean", statistics.fmean(values)),
        ):
            require(
                math.isclose(
                    native.number(s.get(prefix + key)),
                    value,
                    rel_tol=2.0e-6,
                    abs_tol=1.0e-6,
                ),
                "tilt CTF summary differs",
            )


def read_tilt(
    folder: Path,
    *,
    spec: TiltSpec,
    settings: Settings,
    prior: TiltReport | None = None,
    stdout: str = "",
) -> TiltReport:
    """Read one completed series after the caller checks exits and worker evidence."""
    request = plan_tilt(spec, settings, prior=prior)
    doc = native.xml((folder / f"proc/{spec.stem}.xml").read_bytes(), "TiltSeries")
    _registered(folder, doc, spec)
    seeds = tuple(_seed(folder, spec, row) for row in spec.rows)
    if prior:
        require(seeds == prior.seeds, "tilt optical seed changed")
    inverted = spec.inverted
    result = None
    if request.requires_local:
        values = re.findall(r"Average correlation:\s*([+-]?\d+\.\d+)", stdout)
        require(len(values) == 1, "expected one reported hand correlation")
        relative = request.action == "auto_hand" and spec.inverted
        result = hand(spec, seeds, relative=relative, printed=native.number(values[0]))
        if request.action == "auto_hand":
            require(
                "Estimating the CTF for 1 tilt series" in stdout
                and "Now running CTF estimation for all tilt series" in stdout,
                "missing native hand/refit pass",
            )
        if request.action != "check":
            inverted = relative != (result.native_correlation < 0)
    elif request.action != "fit":
        inverted = request.action == "set_flip" or (
            request.action == "set_switch" and not spec.inverted
        )
    native.expect(doc.attrib, AreAnglesInverted=inverted)
    fit = None
    if request.fit:
        fit = _tilt_model(folder, doc, spec, request.fit, inverted)
        _tilt_summary(folder, spec, fit)
    elif prior and prior.fit:
        fit = _tilt_model(folder, doc, spec, prior.fit.settings, prior.fit.inverted)
        require(fit == prior.fit, "hand edit changed the previous tilt CTF solution")
    paths = list(request.products) + [s.xml.path for s in seeds]
    if fit:
        paths.append(fit.spectrum.display.path)
    return TiltReport(
        plan=request,
        inverted=inverted,
        seeds=seeds,
        hand=result,
        fit=fit,
        sources=tuple(asset(folder, p) for p in dict.fromkeys(paths)),
    )
