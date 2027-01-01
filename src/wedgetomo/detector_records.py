"""Validated source descriptions for offline detector inspection, without project state."""

import math
from collections.abc import Iterator
from datetime import datetime
from typing import Literal, Self

from pydantic import Field, model_validator

from . import entry, falcon, mdoc, pixelio, science
from .fractionation import Selection
from .geometry import require
from .measured import Asset, Record, Sha


class View(entry.Exposure):
    """One row in original section order. No matching by tilt angle."""

    plane_sha256: Sha


class Calibration(entry.Gain):
    """An independent digest binds the oriented reference before normalization."""

    encoding: Literal["mrc2014", "tiff"]
    normalization: Literal["none", "mean-one"]


def validate_views(views: tuple[View, ...], count: int) -> None:
    require(
        len(views) == len({v.id for v in views}) == count
        and [v.section for v in views] == list(range(count))
        and sorted(v.acquisition for v in views) == list(range(1, count + 1)),
        "need every original section, distinct view ID and acquisition rank",
    )
    previous = None
    for view in sorted(views, key=lambda v: v.acquisition):
        if view.acquired_local is not None:
            stamp = datetime.fromisoformat(view.acquired_local)
            require(
                stamp.tzinfo is None and (previous is None or stamp > previous),
                "inconsistent local acquisition times",
            )
            previous = stamp
    mdoc.check_dose(
        ((v.acquisition, v.prior_e_A2, v.exposure_e_A2) for v in views),
        rel_tol=1e-6,
    )


class Request(Record):
    """Expected layout and independent physical evidence for one detector asset."""

    format: Literal["wedge.detector/1"]
    file: Asset
    encoding: Literal["mrc2014", "tiff", "falcon4-65001"]
    role: Literal["movie", "views", "gain", "volume", "counts", "events"]
    frames: falcon.Length
    sampling: science.Sampling | None = None
    selection: Selection | None = None
    exposure: entry.Exposure | None = None
    frame_doses_e_A2: tuple[falcon.Dose, ...] | None = Field(
        default=None, min_length=1, max_length=pixelio.MAX_PLANES
    )
    views: tuple[View, ...] | None = Field(
        default=None, min_length=1, max_length=pixelio.MAX_PLANES
    )
    mdoc: Asset | None = None
    gain_state: Literal["unknown", "applied", "uncorrected"] = "unknown"
    defect_state: Literal["unknown", "reported", "corrected", "absent"] = "unknown"
    calibration: Calibration | None = None
    references: tuple[Asset, ...] = Field(default=(), max_length=32)

    def assets(self) -> Iterator[Asset]:
        yield self.file
        if self.mdoc is not None:
            yield self.mdoc
        if self.calibration is not None:
            yield self.calibration.file
        yield from self.references

    @model_validator(mode="after")
    def consistent(self) -> Self:
        require(
            (self.role == "events")
            == (self.encoding == "falcon4-65001")
            == (self.selection is not None),
            "Falcon events need an explicit selection and grouping policy",
        )
        require(
            self.role not in ("volume", "counts") or self.encoding == "mrc2014",
            "expected MRC map or count product",
        )
        require(
            self.role != "gain" or self.frames == 1,
            "gain must have a single plane",
        )
        if self.encoding != "mrc2014" and self.role != "gain":
            require(
                self.sampling is not None and self.sampling.evidence,
                "supply specimen sampling and evidence, separate from display resolution",
            )
        require(
            self.mdoc is None or self.role in ("movie", "views"),
            "MDOC needs a movie or original projection stack",
        )
        if self.views is not None:
            require(self.role == "views", "view associations need a projection stack")
            validate_views(self.views, self.frames)
        if self.exposure is not None or self.frame_doses_e_A2 is not None:
            require(self.role == "movie", "movie exposure needs a movie")
        if self.frame_doses_e_A2 is not None:
            require(
                len(self.frame_doses_e_A2) == self.frames,
                "incomplete frame dose ledger",
            )
            try:
                total = math.fsum(self.frame_doses_e_A2)
            except OverflowError as e:
                raise ValueError("frame dose total outside range") from e
            if self.exposure is not None and self.exposure.exposure_e_A2 is not None:
                require(
                    math.isclose(total, self.exposure.exposure_e_A2, rel_tol=1e-6),
                    "frame doses contradict total exposure",
                )
        if self.calibration is not None:
            require(
                self.role in ("movie", "events") and self.gain_state == "uncorrected",
                "gain needs known uncorrected detector samples, never apply twice",
            )
            require(
                self.defect_state != "reported",
                "reported detector defects have no supported treatment, inspect without calibration",
            )
        if self.role == "events":
            require(
                self.gain_state != "applied", "raw electron counts cannot include gain"
            )
        items = tuple(self.assets())
        require(
            len({a.path for a in items}) == len(items),
            "conflicting or duplicate detector file roles",
        )
        return self
