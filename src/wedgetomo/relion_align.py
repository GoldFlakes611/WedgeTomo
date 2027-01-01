"""Unapplied RELION 5.1.1 tilt-series alignments and manager/worker handoff."""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

import mrcfile
from pydantic import Field, JsonValue, model_validator

from . import (
    bundle,
    pixelio,
    relion_etomo,
    relion_options,
    relion_star,
    science,
    storage,
)
from .backend_settings import Settings
from .geometry import Point, require
from .measured import XY, Angle, Asset, Name, Pair, Positive, Record, Sha, Size
from .relion_import import Token

if TYPE_CHECKING:
    from . import relion_align_at2

AT2 = "relion.aretomo2"
AT2_WBP = "relion.aretomo2-wbp"
PATCH = "relion.imod-patches"
PY_PATCH = "relion.python-imod-patches"
FID = "relion.imod-fiducials"
PY_FID = "relion.python-imod-fiducials"
IMOD = (PATCH, FID, PY_PATCH, PY_FID)
KEYS = (*IMOD, AT2, AT2_WBP)
OUT = "out/aligned_tilt_series.star"
FOLDER = relion_etomo.FOLDER


class Options(Record):
    optics_group_name: Token = "WC"
    invert_defocus_handedness: bool | None = None
    patch_size_nm: Positive | None = None
    patch_overlap_percent: float | None = Field(default=None, ge=0, lt=100)
    thickness_nm: Positive | None = None
    wbp_depth_px: Literal[128] | None = None
    wbp_bin: Literal[2] | None = None
    fiducial_diameter_nm: Positive | None = None
    fiducial_template: Literal["bin2"] | None = None


class Exposure(Record):
    id: Name
    section: science.Index0
    acquisition: Size
    nominal_deg: Angle
    prior_e_A2: science.Nonnegative
    dose_e_A2: Positive
    exclusion: bundle.Text | None
    image: Asset
    plane_sha256: Sha


class Ledger(Record):
    """All original sections. The STAR input is chronological, the fit is tilt sorted."""

    xy: XY
    pitch_A: Positive
    axis_deg: science.Rotation
    voltage_kV: Positive
    cs_mm: science.Nonnegative
    amplitude_contrast: science.Fraction
    defocus_hand: Literal[-1, 1]
    specimen_hand: science.Hand
    group: Token
    exposures: tuple[Exposure, ...]

    @property
    def active(self) -> tuple[Exposure, ...]:
        return tuple(
            sorted(
                (x for x in self.exposures if x.exclusion is None),
                key=lambda x: x.nominal_deg,
            )
        )

    @model_validator(mode="after")
    def coverage(self) -> Self:
        rows = self.exposures
        n = len(rows)
        require(
            [v.section for v in rows] == list(range(n))
            and sorted(v.acquisition for v in rows) == list(range(1, n + 1))
            and len({v.id for v in rows}) == len({v.image.path for v in rows}) == n,
            "ambiguous RELION image association",
        )
        prior = 0.0
        for v in sorted(rows, key=lambda x: x.acquisition):
            require(
                v.prior_e_A2 + 1e-7 >= prior,
                "missing exposure dose in alignment ledger",
            )
            prior = v.prior_e_A2 + v.dose_e_A2
        active = self.active
        require(
            len(active) >= 2 and len({v.nominal_deg for v in active}) == len(active),
            "RELION needs distinct active tilt angles",
        )
        require(
            len({v.dose_e_A2 for v in active}) == 1,
            "RELION uses one fractional dose per series",
        )
        return self

    def header(self, path: str) -> dict[str, str | float]:
        return dict(
            TomoName="S4",
            TomoTiltSeriesStarFile=path,
            Voltage=self.voltage_kV,
            SphericalAberration=self.cs_mm,
            AmplitudeContrast=self.amplitude_contrast,
            MicrographOriginalPixelSize=self.pitch_A,
            OpticsGroupName=self.group,
            TomoHand=float(self.defocus_hand),
            TomoTiltSeriesPixelSize=self.pitch_A,
            TomoImportFractionalDose=self.active[0].dose_e_A2,
        )

    def row(self, v: Exposure) -> dict[str, str | float]:
        return dict(
            TomoNominalStageTiltAngle=v.nominal_deg,
            TomoNominalTiltAxisAngle=self.axis_deg,
            MicrographPreExposure=v.prior_e_A2,
            MicrographName=v.image.path,
        )


class StarRow(Record):
    id: Name
    section: science.Index0
    acquisition: Size
    x_deg: Angle
    y_deg: Angle
    z_deg: science.Rotation
    shift_A: Pair

    def _reported_displacement(self, xyz_A: Point) -> Pair:
        """Signed STAR displacement from the RELION center in Å."""
        x, y, z = xyz_A
        require(self.x_deg == 0, "nonzero X tilt is outside this manager profile")
        b, c = math.radians(self.y_deg), math.radians(self.z_deg)
        x = x * math.cos(b) + z * math.sin(b)
        return (
            x * math.cos(c) - y * math.sin(c) + self.shift_A[0],
            x * math.sin(c) + y * math.cos(c) + self.shift_A[1],
        )


StarStatus = Literal["diagnostic-only", "within-0.001-px"]
LIMIT_PX = 0.001


def _field_error(
    src: Ledger, rows: tuple[StarRow, ...], fit: relion_etomo.Fit
) -> float:
    """Maximum center-normalized STAR vs XF error over the full unbinned detector."""
    # The Euclidean norm of this affine difference is convex on the rectangle.
    # Its maximum is attained at a corner.
    worst = 0.0
    w, h = src.xy
    for v, row in zip(rows, fit.views, strict=True):
        a = math.radians(v.z_deg)
        for u in (-1, 1):
            for t in (-1, 1):
                x, y = u * (w - 1) / 2, t * (h - 1) / 2
                p = (
                    x * math.cos(a) - y * math.sin(a) + v.shift_A[0] / src.pitch_A,
                    x * math.sin(a) + y * math.cos(a) + v.shift_A[1] / src.pitch_A,
                )
                worst = max(worst, math.dist(p, row.xf.inverse(x, y)))
    return worst


def _status(error: float) -> StarStatus:
    return "diagnostic-only" if error > LIMIT_PX else "within-0.001-px"


class Model(Record):
    authority: Literal["IMOD XF and offset-corrected TLT"] = (
        "IMOD XF and offset-corrected TLT"
    )
    star_status: StarStatus
    star_max_field_error_px: science.Nonnegative
    star_limit_px: float = Field(default=LIMIT_PX, ge=LIMIT_PX, le=LIMIT_PX)
    star_comparison: Literal[
        "Maximum after converting floor(N/2) to (N-1)/2 on the unbinned detector"
    ] = "Maximum after converting floor(N/2) to (N-1)/2 on the unbinned detector"
    ledger: Ledger
    views: tuple[StarRow, ...]
    etomo: relion_etomo.Fit

    @model_validator(mode="after")
    def agreement(self) -> Self:
        src = self.ledger
        fit = self.etomo
        require(
            len(self.views) == len(src.active) == len(fit.views)
            and fit.settings.pitch_A == src.pitch_A
            and fit.settings.axis_deg == src.axis_deg,
            "RELION fit and input disagree",
        )
        for original, v, row in zip(src.active, self.views, fit.views, strict=True):
            require(
                (v.id, v.section, v.acquisition)
                == (original.id, original.section, original.acquisition),
                "lost projection identity",
            )
            require(
                v.x_deg == row.x_tilt_deg
                and abs(v.y_deg - (row.tlt_deg - fit.angle_offset_deg)) <= 1e-5
                and abs(v.y_deg - original.nominal_deg) <= 1e-5,
                "STAR does not preserve signed IMOD angles",
            )
            # RELION 5.1.1 readIMODResults uses acos(textToFloat(A11))
            # and chooses the sign nearest the requested nominal axis. The
            # Python wrapper uses atan2(-A21,A11). Resolve both against the
            # original signed rotation and reject any orientation reversal.
            a, _, c, _ = row.xf.matrix
            signed = math.degrees(math.atan2(-c, a))
            expected = signed
            if not fit.settings.python:
                (first,) = struct.unpack("f", struct.pack("f", a))
                expected = math.degrees(math.acos(first))
                if src.axis_deg < 0:
                    expected = -expected
            require(
                abs(expected - v.z_deg) <= 1e-5 and signed * v.z_deg >= 0,
                "RELION changed IMOD rotation or sign",
            )
            dx, dy = row.xf.inverse(0.0, 0.0)
            require(
                math.dist(v.shift_A, (dx * src.pitch_A, dy * src.pitch_A)) <= 1e-5,
                "RELION changed IMOD specimen shifts in Angstroms",
            )
        error = _field_error(src, self.views, fit)
        require(
            math.isclose(self.star_max_field_error_px, error, abs_tol=1e-10)
            and self.star_status == _status(error),
            "incorrect STAR field error or qualification",
        )
        return self

    def star_px(self, index: int, xyz_A: Point) -> Pair:
        """Native RELION coordinates only when the full detector passes."""
        require(
            self.star_status == "within-0.001-px",
            "STAR is diagnostic only. Use the authoritative IMOD fit",
        )
        dx, dy = self.views[index]._reported_displacement(xyz_A)
        w, h = self.ledger.xy
        return w // 2 + dx / self.ledger.pitch_A, h // 2 + dy / self.ledger.pitch_A

    def detector_px(self, index: int, xyz_A: Point) -> Pair:
        """Physical IMOD projection, 0-based at the first pixel center."""
        x, y, z = (q / self.ledger.pitch_A for q in xyz_A)
        row = self.etomo.views[index]
        a = math.radians(row.tlt_deg - self.etomo.angle_offset_deg)
        dx, dy = row.xf.inverse(x * math.cos(a) + z * math.sin(a), y)
        w, h = self.ledger.xy
        return (w - 1) / 2 + dx, (h - 1) / 2 + dy

    imod_px = detector_px


class Result(Record):
    format: Literal["wedge.relion-align/1"] = "wedge.relion-align/1"
    operation: Name
    view_ids: tuple[Name, ...]
    model: Model
    assets: tuple[Asset, ...]

    @model_validator(mode="after")
    def coverage(self) -> Self:
        cfg = self.model.etomo.settings
        key = (
            (PY_PATCH if cfg.python else PATCH)
            if cfg.patches
            else (PY_FID if cfg.python else FID)
        )
        require(
            self.operation == key
            and self.view_ids == tuple(v.id for v in self.model.views),
            "wrong RELION alignment profile or output order",
        )
        require(
            tuple(a.path for a in self.assets) == _paths(self.model.etomo),
            "missing alignment product",
        )
        return self


def _paths(fit: relion_etomo.Fit) -> tuple[str, ...]:
    table = (
        "out/tilt_series/S4.star"
        if fit.settings.python
        else "out/out/original_views.star"
    )
    return (OUT, table, *fit.assets) + (
        () if fit.settings.python else ("out/logfile.pdf",)
    )


def _trace(root: Path, python: bool) -> None:
    trace = json.loads((root / "trace.json").read_text())
    expected = ["batchruntomo"] if python else ["batchruntomo", "gs"]
    require(
        isinstance(trace, list)
        and all(isinstance(x, dict) and x.get("exit") == 0 for x in trace)
        and [x.get("program") for x in trace] == expected,
        "missing or failed RELION child process",
    )
    a = trace[0].get("arguments")
    require(
        isinstance(a, list)
        and len(a) == 8
        and all(isinstance(x, str) for x in a)
        and a[::2] == ["-DirectiveFile", "-CurrentLocation", "-RootName", "-EndingStep"]
        and a[3].rstrip("/") == FOLDER
        and a[5] == "S4"
        and a[7] == "6"
        and (
            Path(a[1]).name == "directive.adoc"
            if python
            else a[1] == FOLDER + "/batchDirective.adoc"
        ),
        "wrong Etomo invocation",
    )


def _stack(root: Path, ledger: Ledger, cfg: relion_etomo.Settings) -> None:
    active = ledger.active
    angles = (root / FOLDER / "S4.rawtlt").read_text().splitlines()
    require(
        len(angles) == len(active)
        and all(
            abs(float(t) - v.nominal_deg) <= 1e-6
            for t, v in zip(angles, active, strict=True)
        ),
        "wrong IMOD tilt file",
    )
    with mrcfile.mmap(root / FOLDER / "S4.mrc", mode="r") as image:
        # Both managers pass the real pitch in the directive. Their stack
        # headers have placeholder values (C++ 1, Python 0 Angstrom).
        require(
            int(image.header.mode) == 2
            and image.data.shape == (len(active), ledger.xy[1], ledger.xy[0])
            and all(
                float(image.voxel_size[k]) == (0 if cfg.python else 1)
                for k in ("x", "y")
            ),
            "wrong RELION delegated stack layout",
        )
        require(
            all(
                pixelio.plane_sha256(plane) == v.plane_sha256
                for plane, v in zip(image.data, active, strict=True)
            ),
            "RELION delegated different images or section order",
        )


def _verify(r: dict[str, str], expected: dict[str, str | float]) -> None:
    for k, v in expected.items():
        require(
            k in r
            and (r[k] == v if isinstance(v, str) else abs(float(r[k]) - v) <= 1e-6),
            f"RELION alignment changed {k}",
        )


def _table(path: Path, block: str, count: int) -> list[dict[str, str]]:
    parsed = relion_star.read(path)
    require(
        list(parsed) == [block] and len(parsed[block]) == count,
        "missing or extra RELION alignment rows",
    )
    return parsed[block]


def _assets(root: Path, paths: tuple[str, ...]) -> tuple[Asset, ...]:
    results = []
    for path in paths:
        f = root / path
        require(
            f.is_file() and f.stat().st_size > 0, f"missing alignment product {path}"
        )
        results.append(Asset(path=path, sha256=storage.digest(f)))
    return tuple(results)


@dataclass(frozen=True)
class Plan:
    command: science.Command
    inputs: dict[str, str]
    sources: dict[str, science.Resource]
    controls: dict[str, bytes]
    ledger: Ledger
    key: str
    settings: relion_etomo.Settings

    def read(self, directory: Path, log: str) -> Result:
        cfg = self.settings
        _trace(directory, cfg.python)
        _stack(directory, self.ledger, cfg)
        active = self.ledger.active
        (global_row,) = _table(directory / OUT, "global", 1)
        table = (
            "out/tilt_series/S4.star" if cfg.python else "out/out/original_views.star"
        )
        common = self.ledger.header(table)
        common["EtomoDirectiveFile"] = FOLDER + "/S4.edf"
        _verify(global_row, common)
        extras = (
            set()
            if cfg.python
            else {
                "IMODResidualErrorMean",
                "IMODResidualErrorStddev",
                "IMODLeaveOutError",
            }
        )
        require(
            global_row.keys() == common.keys() | extras,
            "unexpected alignment global labels",
        )
        fit = relion_etomo.read(directory, cfg, len(active), global_row)
        views = star_rows(directory, table, self.ledger)
        error = _field_error(self.ledger, tuple(views), fit)
        return Result(
            operation=self.key,
            view_ids=tuple(v.id for v in views),
            model=Model(
                ledger=self.ledger,
                views=tuple(views),
                etomo=fit,
                star_max_field_error_px=error,
                star_status=_status(error),
            ),
            assets=_assets(directory, _paths(fit)),
        )


def star_rows(directory: Path, table: str, ledger: Ledger) -> tuple[StarRow, ...]:
    """Signed unbinned STAR values, checked against every source exposure."""
    active = ledger.active
    data = _table(directory / table, "S4", len(active))
    labels = {
        "TomoXTilt",
        "TomoYTilt",
        "TomoZRot",
        "TomoXShiftAngst",
        "TomoYShiftAngst",
    }
    views = []
    for source, row in zip(active, data, strict=True):
        pre = ledger.row(source)
        require(row.keys() == pre.keys() | labels, "unexpected alignment labels")
        _verify(row, pre)
        views.append(
            StarRow(
                id=source.id,
                section=source.section,
                acquisition=source.acquisition,
                x_deg=float(row["TomoXTilt"]),
                y_deg=float(row["TomoYTilt"]),
                z_deg=float(row["TomoZRot"]),
                shift_A=(
                    float(row["TomoXShiftAngst"]),
                    float(row["TomoYShiftAngst"]),
                ),
            )
        )
    return tuple(views)


def _ledger(m: science.Member, o: Options) -> Ledger:
    if m.frame is None or m.axis_deg is None or m.stage != "views":
        raise ValueError(
            "supply unaligned individual motion-corrected unweighted views"
        )
    cal = m.optics
    if cal.voltage_kV is None or cal.cs_mm is None or cal.amplitude_contrast is None:
        raise ValueError("supply calibrated voltage, Cs and amplitude contrast")
    inverted = o.invert_defocus_handedness
    if inverted is None:
        require(cal.defocus_hand != "unknown", "declare the defocus hand explicitly")
        inverted = cal.defocus_hand == "negative"
    require(
        cal.defocus_hand == "unknown" or inverted == (cal.defocus_hand == "negative"),
        "defocus hand disagrees with input",
    )
    assets = m.resources()
    exposures = []
    for v in m.views:
        if (
            v.image is None
            or v.plane_sha256 is None
            or v.prior_e_A2 is None
            or v.acquisition is None
            or v.dose_e_A2 is None
            or v.source_label is None
        ):
            raise ValueError("require images and acquisition, tilt and prior history")
        require(
            v.nominal_deg == v.effective_deg
            and v.transform is None
            and v.projection_A is None
            and v.focus is None,
            "use unaligned, uncorrected input projections",
        )
        require(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_+.-]*[.]mrc", v.source_label),
            "use unique simple MRC basenames in the alignment series",
        )
        exposures.append(
            Exposure(
                id=v.id,
                section=v.section,
                acquisition=v.acquisition,
                nominal_deg=v.nominal_deg,
                prior_e_A2=v.prior_e_A2,
                dose_e_A2=v.dose_e_A2,
                exclusion=v.exclusion,
                image=Asset(
                    path="full/" + v.source_label, sha256=assets[v.image].sha256
                ),
                plane_sha256=v.plane_sha256,
            )
        )
    require(
        m.projection_ids == tuple(x.id for x in exposures if x.exclusion is None),
        "inconsistent selected projections",
    )
    return Ledger(
        xy=m.frame.xy,
        pitch_A=m.frame.angpix,
        axis_deg=m.axis_deg,
        voltage_kV=cal.voltage_kV,
        cs_mm=cal.cs_mm,
        amplitude_contrast=cal.amplitude_contrast,
        defocus_hand=-1 if inverted else 1,
        specimen_hand=cal.specimen_hand,
        group=o.optics_group_name,
        exposures=tuple(exposures),
    )


def _settings(src: Ledger, key: str, o: Options) -> relion_etomo.Settings:
    require(key in IMOD, "unknown RELION alignment mode")
    py = key in (PY_PATCH, PY_FID)
    patch = key in (PY_PATCH, PATCH)
    require(
        (o.thickness_nm is not None) == (key == PATCH)
        and (o.fiducial_template is not None) == (key == FID),
        "C++ patches require thickness_nm, C++ fiducials require fiducial_template=bin2",
    )
    require(
        (o.fiducial_diameter_nm is None) == patch
        and (o.patch_size_nm is not None) == patch
        and (o.patch_overlap_percent is not None) == patch,
        "choose patch size and overlap or fiducial diameter",
    )
    require(
        10 / 3 < src.pitch_A < 20 / 3
        and min(src.xy) >= 128
        and all(x % 2 == 0 for x in src.xy),
        "use an even detector with a 2x prealignment matching 10 Å target sampling",
    )
    require(
        all(abs(round(x.nominal_deg, 2) - x.nominal_deg) < 1e-7 for x in src.active),
        "IMOD tilt export is limited to 0.01 degree",
    )
    patch_px = None
    if o.patch_size_nm is not None:
        if py:
            # cli_patch_tracking.py first truncates to whole Å. The IMOD
            # wrapper then truncates unbinned pixels before dividing by two.
            angstroms = int(o.patch_size_nm * 10)
            patch_px = int(angstroms / src.pitch_A) // 2
        else:
            width = o.patch_size_nm * 10 / (src.pitch_A * 2)
            patch_px = math.floor(width + 0.5)
        require(
            1 < patch_px < min(src.xy) // 2,
            "patch not representable on prealigned data",
        )
    return relion_etomo.Settings(
        python=py,
        pitch_A=src.pitch_A,
        axis_deg=src.axis_deg,
        binned_patch_px=patch_px,
        overlap_percent=o.patch_overlap_percent,
        diameter_nm=o.fiducial_diameter_nm,
        thickness_nm=o.thickness_nm,
    )


def plan(
    root: Path, m: science.Member, key: str, params: storage.Record
) -> Plan | relion_align_at2.Plan:
    o = Options.model_validate(params)
    ledger = _ledger(m, o)
    chronological = sorted(ledger.active, key=lambda x: x.acquisition)
    controls = {
        "alignment.star": relion_star.encode(
            "global", [ledger.header("original_views.star")]
        ),
        "original_views.star": relion_star.encode(
            "S4", [ledger.row(v) for v in chronological]
        ),
    }
    resources = m.resources()
    sources = {}
    for v in chronological:
        role = m.views[v.section].image
        assert role
        sources[v.image.path] = resources[role]
    wbp = key == AT2_WBP
    require(
        (o.wbp_depth_px is not None) == wbp and (o.wbp_bin is not None) == wbp,
        "set wbp_depth_px=128 and wbp_bin=2 only for RELION AreTomo2 WBP",
    )
    if key in (AT2, AT2_WBP):
        from . import relion_align_at2 as at2

        return at2.plan(ledger, o, sources, controls, wbp=wbp)
    cfg = _settings(ledger, key, o)
    p: dict[str, JsonValue]
    if cfg.python:
        p = {"tilt-series-star-file": "alignment.star", "output-directory": "out"}
        if cfg.patches:
            tool = relion_options.IMOD_PATCH
            p["patch-size-nanometers"] = o.patch_size_nm
            p["patch-overlap-percentage"] = o.patch_overlap_percent
        else:
            tool = relion_options.IMOD_FID
            p["nominal-fiducial-diameter-nanometers"] = o.fiducial_diameter_nm
    else:
        tool = relion_options.ALIGN
        p = {"i": "alignment.star", "o": "out/", "batchtomo_exe": "batchruntomo"}
        if cfg.patches:
            p.update(
                imod_patchtrack=True,
                patch_size=o.patch_size_nm,
                patch_overlap=o.patch_overlap_percent,
                tomogram_thickness=o.thickness_nm,
            )
        else:
            p.update(
                imod_fiducials=True,
                fiducial_diameter=o.fiducial_diameter_nm,
                adoc_template="fiducials2.adoc",
            )
            controls["fiducials2.adoc"] = relion_etomo.TEMPLATE
    cmd = relion_options.compile(
        Settings(
            format="wedge.native-settings/1",
            package="RELION",
            build="5.1.1 e7823d2",
            tool=tool,
            parameters=p,
        )
    )
    return Plan(
        science.Command(program=cmd.program, arguments=cmd.argv),
        {f.role: f.sha256 for f in sources.values()},
        sources,
        controls,
        ledger,
        key,
        cfg,
    )


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    p = plan(Path("."), m, key, params)
    n = len(p.sources)
    pixels = 4 * math.prod(p.ledger.xy)
    # Store CR/LF logs, native contours and residuals as well as the stack.
    # Extra space covers prealignment, seed maps and Etomo temporary files.
    staged = sum(r.size or (1024 + pixels) for r in p.sources.values())
    if key in (AT2, AT2_WBP):
        # Keep native stack and alignment, command record, raw fit and logs.
        retained = (24 << 20) + 2 * n * pixels
        return retained, staged + retained + (64 << 20) + 2 * n * pixels
    retained = (48 << 20) + 2 * n * pixels
    extra = staged + retained + (128 << 20) + 3 * n * pixels
    return retained, extra
