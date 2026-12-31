"""RELION movie and CTF managers share the same one-series STAR boundary."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
from pydantic import Field, JsonValue, model_validator

from . import (
    backend_settings,
    entry_contract,
    intake_pixels,
    relion_options,
    relion_star,
    science,
    storage,
)
from .geometry import require
from .measured import XY, Asset, Name, Positive, Record, Size

Row = dict[str, str | int | float]
SERIES = "WT"
MIB = 1 << 20


def command(tool: str, **parameters: JsonValue) -> science.Command:
    result = relion_options.compile(
        backend_settings.Settings(
            format="wedge.native-settings/1",
            package="RELION",
            build="5.1.1 e7823d2",
            tool=tool,
            parameters={"i": "input.star", "j": 1, **parameters},
        )
    )
    return science.Command(program=result.program, arguments=result.argv)


def within(actual: float, target: float) -> bool:
    """Allow the native STAR writer's decimal rounding."""
    return math.isclose(actual, target, rel_tol=1e-5, abs_tol=1e-6)


def check(row: dict[str, str], **expected: str | int | float) -> None:
    for key, value in expected.items():
        found = row.get(key)
        if isinstance(value, str):
            valid = found == value
        elif isinstance(value, int):
            valid = found is not None and int(found) == value
        else:
            valid = found is not None and within(float(found), value)
        require(
            valid,
            f"missing or inconsistent RELION {key}, expected {value}, received {found}",
        )


class View(Record):
    id: Name
    section: science.Index0
    acquisition: Size
    tilt_deg: float
    prior_e_A2: science.Nonnegative
    dose_e_A2: Positive
    frames: int | None = None
    nominal_defocus_um: float | None = None

    @property
    def label(self) -> str:
        return f"v{self.section:04}"

    @property
    def path(self) -> str:
        return ("images" if self.frames is None else "movies") + f"/{self.label}.mrc"

    def metadata(self, axis: float) -> Row:
        row: Row = dict(
            TomoNominalStageTiltAngle=self.tilt_deg,
            TomoNominalTiltAxisAngle=axis,
            MicrographPreExposure=self.prior_e_A2,
        )
        if self.frames is None:
            row["MicrographName"] = self.path
            if self.nominal_defocus_um is not None:
                row["TomoNominalDefocus"] = self.nominal_defocus_um
        else:
            row.update(
                MicrographMovieName=self.path, TomoTiltMovieFrameCount=self.frames
            )
        return row


class Calibration(Record):
    xy: XY
    pitch_A: Positive
    voltage_kV: Positive
    cs_mm: science.Nonnegative
    amplitude_contrast: science.Fraction
    axis_deg: float
    views: tuple[View, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _chronology(self) -> Self:
        acquisitions = [v.acquisition for v in self.views]
        require(
            len({v.id for v in self.views})
            == len({v.section for v in self.views})
            == len(self.views)
            and acquisitions == sorted(set(acquisitions))
            and all(
                a.prior_e_A2 < b.prior_e_A2
                for a, b in zip(self.views, self.views[1:], strict=False)
            ),
            "RELION needs unique acquisition and view identities in increasing pre-exposure order",
        )
        return self

    def global_row(self, directory: str = "", binning: int = 1) -> Row:
        row: Row = dict(
            TomoName=SERIES,
            TomoTiltSeriesStarFile=directory + "views.star",
            Voltage=self.voltage_kV,
            SphericalAberration=self.cs_mm,
            AmplitudeContrast=self.amplitude_contrast,
            MicrographOriginalPixelSize=self.pitch_A,
            OpticsGroupName=SERIES,
        )
        if directory or self.views[0].frames is None:
            row["TomoTiltSeriesPixelSize"] = self.pitch_A * binning
        return row

    def controls(self) -> dict[str, bytes]:
        rows = [view.metadata(self.axis_deg) for view in self.views]
        return {
            "input.star": relion_star.encode("global", [self.global_row()]),
            "views.star": relion_star.encode(SERIES, rows),
        }

    def output(
        self, folder: Path, global_file: str, binning: int = 1
    ) -> list[dict[str, str]]:
        path = folder / global_file
        root = relion_star.read(path).get("global", [])
        require(len(root) == 1, "expected one RELION tomogram")
        check(root[0], **self.global_row(path.parent.name + "/", binning))
        rows = relion_star.read(path.parent / "views.star").get(SERIES, [])
        require(len(rows) == len(self.views), "incomplete RELION tilt series")
        for view, row in zip(self.views, rows, strict=True):
            check(row, **view.metadata(self.axis_deg))
        return rows


@dataclass(frozen=True)
class Inputs:
    calibration: Calibration
    sources: dict[str, science.Resource]
    inputs: dict[str, str]


def prepare(
    m: science.Member, movies: bool, nominal: dict[str, float] | None = None
) -> Inputs:
    entry_contract.chronology(m)
    optics = m.optics
    if not (
        m.frame
        and m.axis_deg is not None
        and optics.voltage_kV
        and optics.cs_mm is not None
        and optics.amplitude_contrast is not None
    ):
        raise ValueError(
            "require calibrated sampling, axis, voltage (kV), Cs (mm) and amplitude fraction"
        )
    require(
        m.stage == ("movies" if movies else "views"),
        "select original movies or individual unweighted views for the requested RELION operation",
    )
    assets = m.resources()
    require(intake_pixels.MANIFEST in assets, "missing source ledger")
    inputs = {intake_pixels.MANIFEST: assets[intake_pixels.MANIFEST].sha256}
    rows: list[View] = []
    sources: dict[str, science.Resource] = {}
    if nominal is not None:
        require(
            set(nominal) == set(m.included) and all(v < 0 for v in nominal.values()),
            "supply negative nominal defocus in µm for every selected view ID",
        )
    for v in sorted(m.views, key=lambda v: v.acquisition or 0):
        if v.id not in m.included:
            continue
        if (
            v.exclusion is not None
            or not v.acquisition
            or v.prior_e_A2 is None
            or not v.dose_e_A2
        ):
            raise ValueError(
                f"missing exposure or pre-exposure for included view {v.id}"
            )
        role = v.frames.movie if movies and v.frames else v.image
        if not role or role not in assets:
            raise ValueError(f"missing input for RELION view {v.id}")
        view = View(
            id=v.id,
            acquisition=v.acquisition,
            section=v.section,
            tilt_deg=v.nominal_deg,
            prior_e_A2=v.prior_e_A2,
            dose_e_A2=v.dose_e_A2,
            frames=v.frames.count if movies and v.frames else None,
            nominal_defocus_um=nominal[v.id] if nominal else None,
        )
        rows.append(view)
        sources[view.path] = assets[role]
        inputs[role] = assets[role].sha256
    if movies:
        if not m.gain or m.gain.asset not in assets:
            raise ValueError("RELION motion requires a verified gain reference")
        sources["gain.mrc"] = assets[m.gain.asset]
        inputs[m.gain.asset] = assets[m.gain.asset].sha256
    return Inputs(
        Calibration(
            xy=m.frame.xy,
            pitch_A=m.frame.angpix,
            axis_deg=m.axis_deg,
            voltage_kV=optics.voltage_kV,
            cs_mm=optics.cs_mm,
            amplitude_contrast=optics.amplitude_contrast,
            views=tuple(rows),
        ),
        sources,
        inputs,
    )


def asset(folder: Path, name: str) -> Asset:
    path = folder / name
    require(
        path.is_file() and path.stat().st_size > 0,
        f"missing or empty RELION product {name}",
    )
    return Asset(path=name, sha256=storage.digest(path))


def text(folder: Path, name: str) -> str:
    with (folder / name).open("rb") as f:
        raw = f.read(4 * MIB + 1)
    require(0 < len(raw) <= 4 * MIB, f"missing or oversized RELION diagnostic {name}")
    return raw.decode("utf-8")


def image(
    folder: Path,
    name: str,
    xy: XY,
    pitch: float | None,
    *,
    expected_plane: str | None = None,
) -> Asset:
    """Check native one-plane float products. The out-of-plane pitch is immaterial."""
    asset, flat = inspect_image(folder, name, xy, pitch, expected_plane=expected_plane)
    require(expected_plane is not None or not flat, f"flat RELION image {name}")
    return asset


def inspect_image(
    folder: Path,
    name: str,
    xy: XY,
    pitch: float | None,
    *,
    expected_plane: str | None = None,
) -> tuple[Asset, bool]:
    """Return byte identity and flatness for explicit tilt review."""
    path = folder / name
    with path.open("rb") as f:
        header = f.read(1024)
        require(
            len(header) == 1024
            and struct.unpack_from("<4i", header) == (*xy, 1, 2)
            and struct.unpack_from("<3i", header, 64) == (1, 2, 3)
            and struct.unpack_from("<i", header, 92) == (0,)
            and path.stat().st_size == 1024 + 4 * math.prod(xy),
            f"wrong size, mode or axes for RELION image {name}",
        )
        if pitch is not None:
            sampling = struct.unpack_from("<2i", header, 28)
            cell = struct.unpack_from("<2f", header, 40)
            require(
                sampling == xy
                and all(
                    abs(c / n - pitch) <= 0.0001 for c, n in zip(cell, xy, strict=True)
                ),
                f"unexpected RELION pixel size for {name}",
            )
        digest = hashlib.sha256(header)
        plane = hashlib.sha256() if expected_plane else None
        low, high = math.inf, -math.inf
        while block := f.read(MIB):
            digest.update(block)
            if plane:
                plane.update(block)
            pixels = np.frombuffer(block, dtype="<f4")
            require(np.isfinite(pixels).all(), f"nonfinite pixels in {name}")
            low, high = min(low, float(pixels.min())), max(high, float(pixels.max()))
        if plane:
            require(
                plane.hexdigest() == expected_plane, "incorrect RELION gain orientation"
            )
    return Asset(path=name, sha256=digest.hexdigest()), high == low


def pdf(folder: Path, name: str) -> Asset:
    """The manager may return success after a failed plot and leave an empty file."""
    path = folder / name
    with path.open("rb") as f:
        require(
            path.stat().st_size > 600 and f.read(5) == b"%PDF-",
            f"missing or empty RELION report {name}",
        )
        f.seek(-512, 2)
        require(b"%%EOF" in f.read(), f"incomplete RELION report {name}")
    return asset(folder, name)
