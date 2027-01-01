"""Read calibrated, unapplied RELION 5 projection parameters from native tables.

These are full 3-D rotations. Do not replace them with the stage-4
single-axis transform or treat a stored tilt angle as the fitted axis.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from . import native_input, relion_star
from . import science as s
from .geometry import Point, require
from .measured import XY, Angle, Asset, Name, Pair, Positive, Record, Size

PROFILE = "relion-projections-5.1.1-e7823d2"
GLOBAL = "global.star"
TABLE = "views.star"
_HDR = {
    "TomoName",
    "TomoTiltSeriesStarFile",
    "OpticsGroupName",
    "TomoHand",
    "Voltage",
    "SphericalAberration",
    "AmplitudeContrast",
    "TomoTiltSeriesPixelSize",
}
_LABELS = {
    "MicrographName",
    "MicrographPreExposure",
    "TomoNominalStageTiltAngle",
    "TomoNominalTiltAxisAngle",
    "TomoYTilt",
    "TomoZRot",
    "TomoXShiftAngst",
    "TomoYShiftAngst",
    "DefocusU",
    "DefocusV",
    "DefocusAngle",
}
_HALF = {"MicrographNameEven", "MicrographNameOdd"}


class Projection(Record):
    """Pixel centres count from zero. Shifts and specimen coordinates use Å."""

    view_id: Name
    section: s.Index0
    acquisition: Size
    image: Asset
    even: Asset | None
    odd: Asset | None
    pre_exposure_e_A2: s.Nonnegative
    exposure_e_A2: Positive
    stage_deg: Angle
    axis_deg: s.Rotation
    nominal_defocus_um: float | None
    x_deg: Angle
    y_deg: Angle
    z_deg: s.Rotation
    shift_A: Pair
    u_A: float
    v_A: float
    azimuth_deg: float
    phase_deg: float | None
    ctf_scale: Annotated[float, Field(ge=0, le=1)] | None

    @model_validator(mode="after")
    def _partners(self) -> Self:
        require(
            (self.even is None) == (self.odd is None), "incomplete RELION frame halves"
        )
        if self.even and self.odd:
            name = self.image.path.removeprefix("full/")
            require(
                self.even.path == "even/" + name
                and self.odd.path == "odd/" + name
                and len({a.sha256 for a in (self.image, self.even, self.odd)}) == 3,
                f"mismatched or aliased RELION halves for {self.view_id}",
            )
        return self

    def project_A(self, xyz_A: Point, *, tilt_offset_deg: float = 0) -> Pair:
        """From the physical tomogram center to the detector center, before binning."""
        return project(
            xyz_A, self.x_deg, self.y_deg + tilt_offset_deg, self.z_deg, self.shift_A
        )

    def focus(self, role: str) -> s.Focus:
        return s.Focus(
            u_A=self.u_A,
            v_A=self.v_A,
            azimuth_deg=self.azimuth_deg % 180,
            phase_rad=math.radians(self.phase_deg)
            if self.phase_deg is not None
            else None,
            gradient_A_per_A=None,
            evidence=role,
        )


class Series(Record):
    name: Name
    group: Name
    group_id: Size | None
    detector_xy: XY
    pitch_A: Positive
    original_pitch_A: Positive | None
    voltage_kV: Positive
    cs_mm: s.Nonnegative
    amplitude_contrast: Annotated[float, Field(ge=0, lt=1)]
    defocus_hand: Literal[-1, 1]
    views: tuple[Projection, ...] = Field(min_length=2)
    global_table: Asset
    view_table: Asset

    @property
    def halves(self) -> bool:
        return self.views[0].even is not None

    @model_validator(mode="after")
    def _selection(self) -> Self:
        require(
            all((v.even is not None) == self.halves for v in self.views)
            and len({v.view_id for v in self.views}) == len(self.views)
            and len({v.acquisition for v in self.views}) == len(self.views)
            and [v.section for v in self.views]
            == sorted({v.section for v in self.views}),
            "incomplete or repeated RELION projection identity",
        )
        assets = [a for v in self.views for a in (v.image, v.even, v.odd) if a]
        require(
            len({a.path for a in assets})
            == len({a.sha256 for a in assets})
            == len(assets),
            "duplicate RELION full or split images",
        )
        return self

    def detector_px(
        self, view: int, xyz_A: Point, *, tilt_offset_deg: float = 0
    ) -> Pair:
        """RELION centres the image at floor(N/2) in input pixels."""
        x, y = self.views[view].project_A(xyz_A, tilt_offset_deg=tilt_offset_deg)
        return self.detector_xy[0] // 2 + x / self.pitch_A, self.detector_xy[
            1
        ] // 2 + y / self.pitch_A


def _value(row: dict[str, str], key: str) -> float:
    x = float(row[key])
    require(math.isfinite(x), f"nonfinite RELION {key}")
    return x


def _optional(row: dict[str, str], key: str) -> float | None:
    return _value(row, key) if key in row else None


def _same(row: dict[str, str], key: str, expected: float | None) -> float:
    actual = _value(row, key)
    if expected is None or not math.isclose(
        actual, expected, abs_tol=0.000001, rel_tol=1e-7
    ):
        raise ValueError(f"RELION {key} conflicts with image ledger")
    return actual


def _rows(raw: bytes, name: str) -> list[dict[str, str]]:
    blocks = relion_star.parse(raw)
    require(
        list(blocks) == [name] and blocks[name],
        f"expected one nonempty RELION data_{name}",
    )
    return blocks[name]


@dataclass(frozen=True)
class Input:
    series: Series
    sources: dict[str, s.Resource]


def read(m: s.Member, files: native_input.Files) -> Input:
    if not m.frame or m.stage != "views" or files.native.profile != PROFILE:
        raise ValueError(
            "supply unapplied, individual views and RELION projection tables"
        )
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", m.series),
        "expected a simple RELION series name",
    )
    require(m.included == files.native.views, "RELION projection selection changed")
    global_rows = _rows(files.read(GLOBAL), "global")
    require(len(global_rows) == 1, "one RELION tomogram required per member")
    g = global_rows[0]
    require(
        _HDR <= g.keys() <= _HDR | {"MicrographOriginalPixelSize", "OpticsGroup"},
        "missing or unsupported RELION global fields, including precomputed geometry",
    )
    require(
        g["TomoName"] == m.series and g["TomoTiltSeriesStarFile"] == TABLE,
        "RELION series or view table differs",
    )
    rows = _rows(files.read(TABLE), m.series)
    columns = rows[0].keys()
    require(
        _LABELS
        <= columns
        <= _LABELS
        | _HALF
        | {
            "TomoXTilt",
            "TomoNominalDefocus",
            "PhaseShift",
            "CtfScalefactor",
            "CtfBfactor",
            "OpticsGroup",
        },
        "missing or unsupported RELION view fields, deformation or legacy matrix",
    )
    require(not columns & _HALF or _HALF <= columns, "both RELION halves required")
    group = int(g["OpticsGroup"]) if "OpticsGroup" in g else None
    require(
        ("OpticsGroup" in columns) == (group is not None),
        "incomplete RELION optics group",
    )
    selected = tuple(v for v in m.views if v.exclusion is None)
    require(
        len(rows) == len(selected) == len(m.included) and len(rows) > 1,
        "missing RELION projections",
    )
    partners = [GLOBAL, TABLE]
    if _HALF <= columns:
        partners.extend(row[field] for row in rows for field in sorted(_HALF))
    folder = files.exact(tuple(partners))
    sources = {p: files.resource(p) for p in partners}

    def asset(name: str) -> Asset:
        return Asset(path=name, sha256=sources[name].sha256)

    views = []
    for v, r in zip(selected, rows, strict=True):
        if not v.image or v.acquisition is None or v.dose_e_A2 is None:
            raise ValueError(
                "RELION requires an image and known exposure for every selected view"
            )
        path = r["MicrographName"]
        require(
            re.fullmatch(r"full/[a-zA-Z0-9_.-]+[.]mrc", path) and path not in sources,
            "expected a unique RELION full/NAME.mrc",
        )
        files.require_path(v.image, folder + path)
        sources[path] = files.sources[v.image]
        require(
            group is None or int(r["OpticsGroup"]) == group,
            "wrong RELION projection optics group",
        )
        require(
            _optional(r, "CtfBfactor") in (None, 0),
            "nonzero CTF damping is not applied by this reconstruction",
        )
        views.append(
            Projection(
                view_id=v.id,
                section=v.section,
                acquisition=v.acquisition,
                image=asset(path),
                even=asset(r["MicrographNameEven"]) if _HALF <= columns else None,
                odd=asset(r["MicrographNameOdd"]) if _HALF <= columns else None,
                stage_deg=_same(r, "TomoNominalStageTiltAngle", v.nominal_deg),
                axis_deg=_same(r, "TomoNominalTiltAxisAngle", m.axis_deg),
                nominal_defocus_um=_optional(r, "TomoNominalDefocus"),
                pre_exposure_e_A2=_same(r, "MicrographPreExposure", v.prior_e_A2),
                exposure_e_A2=v.dose_e_A2,
                x_deg=_optional(r, "TomoXTilt") or 0.0,
                y_deg=_value(r, "TomoYTilt"),
                z_deg=_value(r, "TomoZRot"),
                shift_A=(_value(r, "TomoXShiftAngst"), _value(r, "TomoYShiftAngst")),
                u_A=_value(r, "DefocusU"),
                v_A=_value(r, "DefocusV"),
                azimuth_deg=_value(r, "DefocusAngle"),
                phase_deg=_optional(r, "PhaseShift"),
                ctf_scale=_optional(r, "CtfScalefactor"),
            )
        )
    hand = m.optics.defocus_hand
    require(
        hand != "unknown",
        "provide the RELION defocus hand independently of specimen hand",
    )
    sign: Literal[-1, 1] = 1 if hand == "positive" else -1
    _same(g, "TomoHand", sign)
    series = Series(
        name=m.series,
        group=g["OpticsGroupName"],
        group_id=group,
        voltage_kV=_same(g, "Voltage", m.optics.voltage_kV),
        cs_mm=_same(g, "SphericalAberration", m.optics.cs_mm),
        amplitude_contrast=_same(g, "AmplitudeContrast", m.optics.amplitude_contrast),
        detector_xy=m.frame.xy,
        pitch_A=_same(g, "TomoTiltSeriesPixelSize", m.frame.angpix),
        original_pitch_A=_optional(g, "MicrographOriginalPixelSize"),
        defocus_hand=sign,
        views=tuple(views),
        global_table=asset(GLOBAL),
        view_table=asset(TABLE),
    )
    return Input(series, sources)


def bind(m: s.Member, files: native_input.Files) -> s.Member:
    table = read(m, files)
    role = table.sources[TABLE].role
    estimates = {v.view_id: v.focus(role) for v in table.series.views}
    treatment = s.Treatment(
        operation="ctf", state="estimated", model=PROFILE, evidence=role
    )
    return s.Member.model_validate(
        m.model_copy(
            update={
                "views": tuple(
                    v.model_copy(update={"focus": estimates.get(v.id)}) for v in m.views
                ),
                "history": (*m.history, treatment),
            }
        )
    )


def attached(root: Path, m: s.Member) -> Input:
    from . import entry_contract

    require("intake.json" in m.resources(), "supply a RELION projection intake")
    doc = entry_contract._original(root, m)
    if not doc.native or doc.native.profile != PROFILE:
        raise ValueError("missing native RELION projection tables")
    return read(m, native_input.Files(doc.native, root, m.resources()))


def project(
    xyz_A: Point, x_deg: float, y_deg: float, z_deg: float, shift_A: Pair
) -> Pair:
    x, y, z = xyz_A
    a, b, c = map(math.radians, (x_deg, y_deg, z_deg))
    y, z = y * math.cos(a) - z * math.sin(a), y * math.sin(a) + z * math.cos(a)
    x = x * math.cos(b) + z * math.sin(b)
    return (
        x * math.cos(c) - y * math.sin(c) + shift_A[0],
        x * math.sin(c) + y * math.cos(c) + shift_A[1],
    )
