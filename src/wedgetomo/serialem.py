"""Bind original projected sections or one movie to its recorded acquisition."""

import math
from pathlib import PureWindowsPath
from typing import Literal

from . import entry, falcon, mdoc, mrc2014
from .detector_records import Request
from .geometry import require
from .measured import XY, Angle, Name, Positive, Record

CONFLICT = "recorded frame doses disagree with exposure, no frame allocation"


class Section(Record):
    section: falcon.Index
    acquisition: falcon.Length
    recorded_local: Name
    movie_basename: Name
    tilt_deg: Angle
    binning: int
    frames: falcon.Length
    reported_exposure_e_A2: falcon.Dose | None
    reported_prior_e_A2: falcon.Dose | None
    reported_frame_e_A2: falcon.Dose | None
    dose_status: Literal["consistent", "unknown", "conflicting"]
    projected_min_max_mean: tuple[float, float, float] | None

    def check_statistics(self, low: float, high: float, mean: float) -> None:
        expected = self.projected_min_max_mean
        require(
            expected is not None
            and (low, high) == expected[:2]
            and abs(mean - expected[2]) <= 0.00051,
            f"projection pixels disagree with MDOC section {self.section}",
        )

    def check_exposure(self, row: entry.Exposure) -> None:
        require(
            row.section == self.section
            and row.acquisition == self.acquisition
            and math.isclose(row.tilt_deg, self.tilt_deg, abs_tol=1e-10, rel_tol=0)
            and row.acquired_local in (None, self.recorded_local),
            "projection identity, timestamp or angle contradicts MDOC",
        )
        for value, reported in (
            (row.exposure_e_A2, self.reported_exposure_e_A2 or None),
            (row.prior_e_A2, self.prior()),
        ):
            if value is not None and reported is not None:
                require(
                    math.isclose(value, reported, rel_tol=1e-6),
                    "exposure or prior contradicts MDOC",
                )

    def prior(self) -> float | None:
        # SerialEM can write zero in both dose fields when dose was not recorded.
        if self.reported_exposure_e_A2 == self.reported_prior_e_A2 == 0:
            return None
        return self.reported_prior_e_A2


def _chronology(
    sections: tuple[Section, ...], spec: Request, warnings: list[str]
) -> None:
    """Check the union of known doses, including retakes and excluded exposures."""
    supplied: dict[int, entry.Exposure] = {}
    if spec.views is not None:
        supplied = {view.section: view for view in spec.views}
    elif spec.exposure is not None:
        supplied[spec.exposure.section] = spec.exposure
    observations = []
    for section in sections:
        view = supplied.get(section.section)
        prior = section.prior()
        exposure = section.reported_exposure_e_A2 or None
        if view:
            if view.prior_e_A2 is not None:
                prior = view.prior_e_A2
            if view.exposure_e_A2 is not None:
                exposure = view.exposure_e_A2
        observations.append((section.acquisition, prior, exposure))
    try:
        mdoc.check_dose(observations, rel_tol=1e-6)
    except ValueError as exc:
        if supplied:
            raise
        # A metadata-only inspection can still report pixels and the original
        # printed values. Never endorse the acquisition history in this case.
        warnings.append(str(exc))


class Association(Record):
    format: Literal["wedge.detector-mdoc/1"] = "wedge.detector-mdoc/1"
    image: Name
    image_xy: XY
    image_pitch_A: Positive
    mode: int
    original_sections: falcon.Length
    matched: tuple[Section, ...]
    warnings: tuple[Name, ...]


def _section(
    row: dict[str, str], index: int, dates: list[str], ranks: dict[str, int]
) -> Section:
    frames = int(mdoc._required(row, "NumSubFrames"))
    exposure = float(row["ExposureDose"]) if "ExposureDose" in row else None
    prior = float(row["PriorRecordDose"]) if "PriorRecordDose" in row else None
    per_frame = None
    status: Literal["consistent", "unknown", "conflicting"] = "unknown"
    if "FrameDosesAndNumber" in row:
        fields = row["FrameDosesAndNumber"].split()
        require(
            len(fields) == 2 and int(fields[1]) == frames,
            "inconsistent MDOC frame counts",
        )
        per_frame = float(fields[0])
        if exposure or per_frame:
            status = (
                "consistent"
                if exposure and math.isclose(per_frame * frames, exposure, rel_tol=1e-6)
                else "conflicting"
            )
    values = None
    if "MinMaxMean" in row:
        lo, hi, mean = map(float, row["MinMaxMean"].split())
        require(lo <= mean <= hi, "invalid MDOC pixel statistics")
        values = (lo, hi, mean)
    binning = int(mdoc._required(row, "Binning"))
    require(binning > 0, "invalid MDOC binning")
    return Section(
        section=index,
        acquisition=ranks[dates[index]],
        recorded_local=dates[index],
        movie_basename=PureWindowsPath(mdoc._required(row, "SubFramePath")).name,
        tilt_deg=float(mdoc._required(row, "TiltAngle")),
        binning=binning,
        frames=frames,
        reported_exposure_e_A2=exposure,
        reported_prior_e_A2=prior,
        reported_frame_e_A2=per_frame,
        dose_status=status,
        projected_min_max_mean=values,
    )


def close_pitch(left: float, right: float) -> bool:
    return abs(left - right) <= 0.0001 and math.isclose(left, right, rel_tol=1e-6)


def associate(spec: Request, text: str, header: mrc2014.Header | None) -> Association:
    """Match original evidence without transferring the stack grid to the movie."""
    meta, titles, rows = mdoc.parse_blocks(text, detector=True)
    require(titles and titles[0].startswith("SerialEM:"), "missing SerialEM MDOC title")
    image = mdoc._required(meta, "ImageFile")
    assert spec.mdoc is not None
    require(
        PureWindowsPath(image).name == image
        and PureWindowsPath(spec.mdoc.path).name == image + ".mdoc",
        "expected MDOC ImageFile and matching filename",
    )
    width, height = map(int, mdoc._required(meta, "ImageSize").split())
    pitch = float(mdoc._required(meta, "PixelSpacing"))
    mode = int(mdoc._required(meta, "DataMode"))
    require(mode in mrc2014.SCALARS, "unsupported MDOC image mode")
    require(
        all("PixelSpacing" not in r or float(r["PixelSpacing"]) == pitch for r in rows),
        "conflicting MDOC projection sampling",
    )
    dates = [mdoc._date(mdoc._required(r, "DateTime")) for r in rows]
    require(len(set(dates)) == len(rows), "ambiguous MDOC timestamps")
    ranks = {date: i for i, date in enumerate(sorted(dates), 1)}
    sections = tuple(_section(row, i, dates, ranks) for i, row in enumerate(rows))
    require(
        len({s.movie_basename.casefold() for s in sections}) == len(sections),
        "ambiguous MDOC movie basename",
    )
    name = PureWindowsPath(spec.file.path).name
    warnings = []
    if spec.role == "movie":
        match = tuple(s for s in sections if s.movie_basename == name)
        require(
            len(match) == 1 and match[0].frames == spec.frames,
            "movie filename or frame count contradicts MDOC",
        )
        row = match[0]
        if spec.exposure is not None:
            row.check_exposure(spec.exposure)
        if spec.sampling is None:
            require(
                header is not None
                and row.binning == 1
                and all(close_pitch(p, pitch) for p in header.pitch_xyz_A[:2]),
                "declare the raw MRC sampling and explain the MDOC discrepancy",
            )
        elif not close_pitch(spec.sampling.angpix, pitch):
            require(
                spec.sampling.origin == "override"
                and spec.sampling.prior_angpix == pitch,
                "document the MDOC pitch override for raw pixels",
            )
        else:
            require(row.binning == 1, "binned MDOC does not establish a raw pixel size")
        if spec.frame_doses_e_A2 is not None:
            require(row.dose_status != "conflicting", CONFLICT)
            if row.reported_exposure_e_A2:
                require(
                    math.isclose(
                        math.fsum(spec.frame_doses_e_A2),
                        row.reported_exposure_e_A2,
                        rel_tol=1e-6,
                    ),
                    "movie dose contradicts MDOC",
                )
            if row.reported_frame_e_A2:
                require(
                    all(
                        math.isclose(d, row.reported_frame_e_A2, rel_tol=1e-6)
                        for d in spec.frame_doses_e_A2
                    ),
                    "individual frame doses contradict MDOC",
                )
        warnings.append(
            "MDOC grid describes the projected image, retain separate raw sampling"
        )
    else:
        match = sections
        require(
            header is not None
            and name == image
            and mode == header.mode
            and header.axes_crs == (1, 2, 3)
            and header.dimensions_crs == (width, height, len(rows))
            and all(close_pitch(p, pitch) for p in header.pitch_xyz_A[:2]),
            "MDOC needs its exact MRC stack, mode, grid, sampling and section count",
        )
        if spec.views is not None:
            for item, view in zip(match, spec.views, strict=True):
                item.check_exposure(view)
    _chronology(sections, spec, warnings)
    if any(s.dose_status == "conflicting" for s in match):
        warnings.append(CONFLICT)
    if any(not s.reported_exposure_e_A2 for s in match):
        warnings.append("no positive MDOC exposure, keep other evidence separate")
    return Association(
        image=image,
        image_xy=(width, height),
        image_pitch_A=pitch,
        mode=mode,
        original_sections=len(rows),
        matched=match,
        warnings=tuple(warnings),
    )
