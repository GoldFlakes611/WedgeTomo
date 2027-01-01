"""The reviewed SerialEM ZValue subset. File order and exposure order are distinct."""

import math
import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Annotated

from pydantic import Field

from .geometry import require
from .measured import XY, Angle, Name, Positive, Record, Size

_HEADER = set("PixelSpacing Voltage ImageFile ImageSize DataMode".split())
_SECTION = set(
    """TiltAngle StagePosition StageZ Magnification Intensity ExposureDose PixelSpacing
SpotSize Defocus ImageShift RotationAngle ExposureTime Binning CameraIndex DividedBy2
OperatingMode MagIndex CountsPerElectron MinMaxMean TargetDefocus PriorRecordDose
SubFramePath NumSubFrames FrameDosesAndNumber DateTime FilterSlitAndLoss""".split()
)
_DATE = re.compile(
    r"([0-9]{1,2})-([A-Z][a-z]{2})-([0-9]{2}|[0-9]{4})\s+([0-9]{2}):([0-9]{2}):([0-9]{2})"
)
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


class Movie(Record):
    section: Annotated[int, Field(ge=0)]
    acquisition: Size
    id: Name
    filename: Name
    acquired_local: Name
    nominal_deg: Angle
    frames: Size
    exposure_e_A2: Positive | None
    pre_exposure_e_A2: Annotated[float, Field(ge=0)] | None
    readout_defocus_um: float | None
    frame_dose_e_A2: Positive | None = None


class Metadata(Record):
    series_id: Name
    detector_xy: XY
    angpix: Positive
    sampling_source: Name
    voltage_kv: Positive | None
    nominal_axis_deg: Annotated[float, Field(ge=-180, le=180)]
    movies: tuple[Movie, ...]


def _required(fields: dict[str, str], name: str) -> str:
    require(name in fields, f"missing MDOC {name}")
    return fields[name]


def _date(value: str) -> str:
    # SerialEM's two-digit years in the supported acquisition era are 2000–2069.
    parts = _DATE.fullmatch(value)
    if parts is None or parts[2] not in _MONTHS:
        raise ValueError(f"unsupported MDOC date {value}")
    year = int(parts[3]) + (2000 if len(parts[3]) == 2 else 0)
    require(2000 <= year < 2070, "unsupported MDOC year")
    return datetime(
        year,
        _MONTHS.index(parts[2]) + 1,
        int(parts[1]),
        int(parts[4]),
        int(parts[5]),
        int(parts[6]),
    ).isoformat()


def _blocks(path: Path) -> tuple[dict[str, str], list[str], list[dict[str, str]]]:
    require(path.stat().st_size <= 16_000_000, "oversized MDOC")
    return parse_blocks(path.read_text(encoding="utf-8-sig"))


def parse_blocks(
    text: str, *, detector: bool = False
) -> tuple[dict[str, str], list[str], list[dict[str, str]]]:
    """Decode ZValue structure. The offline reader also keeps newer source fields."""
    allowed_header = _HEADER | {"Version"} if detector else _HEADER
    allowed_row = (
        _SECTION | {"DoseRate", "LowDoseConSet", "NavigatorLabel", "UncroppedSize"}
        if detector
        else _SECTION
    )
    header: dict[str, str] = {}
    titles: list[str] = []
    sections: dict[int, dict[str, str]] = {}
    active = header
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("["):
            title = re.fullmatch(r"\[T\s*=\s*(.+)\]", line)
            if title:
                require(not sections, "late MDOC title")
                titles.append(title[1].strip())
                continue
            z = re.fullmatch(r"\[ZValue\s*=\s*([0-9]+)\]", line)
            if z is None:
                raise ValueError(f"unsupported MDOC section {line}")
            index = int(z[1])
            require(index not in sections, "duplicate MDOC section")
            active = sections[index] = {}
            continue
        key, sep, value = line.partition("=")
        key = key.strip()
        require(
            sep
            and value.strip()
            and key in (allowed_row if sections else allowed_header),
            f"unsupported MDOC field {key}",
        )
        require(key not in active, f"duplicate MDOC field {key}")
        active[key] = value.strip()
    require(
        len(sections) >= 2 and sorted(sections) == list(range(len(sections))),
        "expected dense MDOC sections from zero",
    )
    return header, titles, [sections[i] for i in range(len(sections))]


def _dose(row: dict[str, str], frames: int) -> tuple[float | None, float | None]:
    dose = float(row["ExposureDose"]) if "ExposureDose" in row else None
    prior = float(row["PriorRecordDose"]) if "PriorRecordDose" in row else None
    if "FrameDosesAndNumber" in row:
        pair = row["FrameDosesAndNumber"].split()
        require(
            len(pair) == 2
            and int(pair[1]) == frames
            and dose is not None
            and math.isclose(float(pair[0]) * frames, dose, rel_tol=1e-5),
            "contradictory MDOC frame count or dose",
        )
    if dose in (0.0, None):
        require(prior in (0.0, None), "prior dose without exposure evidence")
        return None, None
    return dose, prior


def check_dose(
    observations: Iterable[tuple[int, float | None, float | None]],
    *,
    rel_tol: float = 1e-5,
) -> None:
    """Compare successive known priors with every recorded intervening exposure."""
    start = accumulated = 0.0
    for _, prior, exposure in sorted(observations, key=lambda item: item[0]):
        if prior is not None:
            delta = prior - start
            require(
                delta >= accumulated
                or math.isclose(delta, accumulated, rel_tol=rel_tol),
                "MDOC prior dose does not cover the preceding exposures",
            )
            start, accumulated = prior, 0.0
        if exposure is not None:
            accumulated += exposure
            require(math.isfinite(accumulated), "invalid accumulated MDOC dose")


def check_movie_name(name: str, ordinal: int, tilt: float) -> None:
    """Apply the TS_1 naming convention at both intake and transfer."""
    if name.startswith("2Dvs3D_53-1_"):
        match = re.fullmatch(
            r"2Dvs3D_53-1_(\d{5})_(-?\d+\.\d)_Jul31_[0-9.]+\.tif", name
        )
        require(
            match
            and ordinal == int(match[1])
            and abs(tilt - float(match[2])) <= 0.050000001,
            "TS_1 movie tilt or acquisition conflicts with MDOC",
        )


def read(
    path: Path, angpix: float | None = None, *, recorded_name: str | None = None
) -> Metadata:
    header, titles, rows = _blocks(path)
    require(
        len(titles) == 2
        and titles[0].startswith("SerialEM:")
        and titles[1].startswith("Tilt axis angle"),
        "expected supported SerialEM MDOC titles",
    )
    title = re.fullmatch(
        r"Tilt axis angle\s*=\s*([-+0-9.]+),\s*binning\s*=\s*1(?:\s+spot\s*=\s*\d+\s+camera\s*=\s*(\d+)(?:\s+bidir\s*=\s*[-+0-9.]+)?)?",
        titles[1],
    )
    if title is None:
        raise ValueError("unsupported tilt axis or camera binning title")
    axis = float(title[1])
    cameras = {
        int(row["CameraIndex"]) if "CameraIndex" in row else None for row in rows
    }
    require(
        len(cameras) == 1 and all(c is None or c >= 0 for c in cameras),
        "conflicting or incomplete MDOC camera identity",
    )
    image = _required(header, "ImageFile")
    require(
        (recorded_name or path.name) == image + ".mdoc"
        and image.lower().endswith(".mrc")
        and PureWindowsPath(image).name == image,
        "ImageFile and MDOC filename disagree",
    )
    require(
        _required(header, "DataMode") in ("0", "1", "2", "6"),
        "unsupported MDOC image mode",
    )
    size = _required(header, "ImageSize").split()
    require(len(size) == 2, "expected XY image dimensions")
    spacing = [
        float(row["PixelSpacing"]) for row in [header, *rows] if "PixelSpacing" in row
    ]
    require(len(set(spacing)) <= 1, "contradictory MDOC sampling")
    require(
        "PixelSpacing" in header or len(spacing) in (0, len(rows)),
        "incomplete MDOC sampling",
    )
    pitch = spacing[0] if spacing else angpix
    if pitch is None:
        raise ValueError("missing MDOC sampling, supply --angpix in Å/pixel")
    require(angpix is None or angpix == pitch, "supplied sampling conflicts with MDOC")
    dates = [_date(_required(row, "DateTime")) for row in rows]
    require(len(set(dates)) == len(dates), "ambiguous acquisition timestamps")
    chronology = {stamp: i for i, stamp in enumerate(sorted(dates), 1)}
    movies = []
    for z, row in enumerate(rows):
        name = PureWindowsPath(_required(row, "SubFramePath")).name
        require(
            name.lower().endswith((".tif", ".tiff")) and ":" not in name,
            "expected a TIFF basename",
        )
        require(int(_required(row, "Binning")) == 1, "unsupported camera binning")
        if title[2]:
            require(
                int(_required(row, "CameraIndex")) == int(title[2]),
                "conflicting MDOC camera",
            )
        if "RotationAngle" in row:
            require(
                abs(float(row["RotationAngle"]) - 90 - axis) <= 0.051,
                "conflicting MDOC axis and rotation",
            )
        frames = int(_required(row, "NumSubFrames"))
        dose, prior = _dose(row, frames)
        tilt = float(_required(row, "TiltAngle"))
        ordinal = chronology[dates[z]]
        check_movie_name(name, ordinal, tilt)
        movies.append(
            Movie(
                id=f"v{ordinal:02}",
                section=z,
                acquisition=ordinal,
                filename=name,
                acquired_local=dates[z],
                frames=frames,
                nominal_deg=tilt,
                exposure_e_A2=dose,
                frame_dose_e_A2=float(row["FrameDosesAndNumber"].split()[0])
                if dose is not None and "FrameDosesAndNumber" in row
                else None,
                pre_exposure_e_A2=prior,
                readout_defocus_um=float(row["Defocus"]) if "Defocus" in row else None,
            )
        )
    require(
        len({m.filename.casefold() for m in movies}) == len(movies),
        "duplicate MDOC movie basename",
    )
    require(
        len({(m.exposure_e_A2 is None, m.pre_exposure_e_A2 is None) for m in movies})
        == 1,
        "incomplete MDOC dose series",
    )
    check_dose((m.acquisition, m.pre_exposure_e_A2, m.exposure_e_A2) for m in movies)
    return Metadata(
        series_id=image[:-4],
        detector_xy=(int(size[0]), int(size[1])),
        angpix=pitch,
        sampling_source="MDOC" if spacing else "supplied",
        voltage_kv=float(header["Voltage"]) if "Voltage" in header else None,
        nominal_axis_deg=axis,
        movies=tuple(movies),
    )
