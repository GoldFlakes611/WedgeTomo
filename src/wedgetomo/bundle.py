"""Strict P1 prepared calibration bundle, independent of persistence."""

import json
from pathlib import Path
from typing import Annotated, Any, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .geometry import Pixels, Point, project, read_mrc, require, spot
from .readers import Row, fingerprint

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")]
Text = Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]


class Strict(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    require(len(dict(items)) == len(items), "duplicate JSON field")
    return dict(items)


def parse_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_unique)


class Optics(Strict):
    voltage_kV: float
    cs_mm: float
    amplitude_contrast: float
    hand: int


class Exposure(Strict):
    id: Identifier
    section: int
    acquisition: int
    angle_deg: float
    pre_exposure_e_A2: float = Field(ge=0, le=1e4)
    defocus_A: float = Field(gt=0, le=1e6)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    tracks_px: tuple[tuple[float, float], ...] = Field(min_length=8, max_length=8)
    exclusion: Text | None

    def row(self) -> Row:
        return Row(self.id, self.angle_deg, self.pre_exposure_e_A2, self.defocus_A)


class Bundle(Strict):
    schema_version: int
    series: Identifier
    pixel_A: float
    axis_deg: float
    frame: str
    history: tuple[str, ...]
    optics: Optics
    views: tuple[Exposure, ...] = Field(min_length=32, max_length=32)
    selection: tuple[Identifier, ...] = Field(min_length=31, max_length=31)
    landmarks_A: tuple[Point, ...] = Field(min_length=12, max_length=12)
    instrument: Text | None = None
    note: Text | None = None

    @classmethod
    def parse(cls, text: str) -> Self:
        parse_json(text)
        return cls.model_validate_json(text)

    def selected(self) -> tuple[Exposure, ...]:
        by_id = {v.id: v for v in self.views}
        return tuple(by_id[k] for k in self.selection)

    @model_validator(mode="after")
    def validate_contract(self) -> Self:
        require(self.schema_version == 1, "unsupported bundle version")
        require(
            self.pixel_A == 10
            and self.axis_deg == 0
            and self.frame == "right-handed-y-up",
            "expected 10 Å, vertical axis, right-handed-y-up",
        )
        require(
            self.history == ("motion_corrected",),
            "expected only motion_corrected, no prior alignment, CTF correction or dose weighting",
        )
        op = self.optics
        require(
            (op.voltage_kV, op.cs_mm, op.amplitude_contrast, op.hand)
            == (300, 2.7, 0.1, -1),
            "unsupported P1 calibration",
        )
        require(
            len({v.id.lower() for v in self.views}) == 32
            and all(
                v.id.lower() not in ("aligned", "volume")
                and not v.id.lower().startswith(
                    ("data_", "loop_", "save_", "stop_", "global_")
                )
                for v in self.views
            ),
            "duplicate or reserved exposure identity",
        )
        require(len({v.sha256 for v in self.views}) == 32, "duplicated image plane")
        require(
            sorted(v.section for v in self.views) == list(range(32)),
            "sections must cover 0..31 once",
        )
        chronology = sorted(self.views, key=lambda v: v.acquisition)
        require(
            [v.acquisition for v in chronology] == list(range(32)),
            "acquisition must cover 0..31 once",
        )
        require(
            all(
                a.pre_exposure_e_A2 < b.pre_exposure_e_A2
                for a, b in zip(chronology, chronology[1:], strict=False)
            ),
            "pre-exposure must increase with acquisition",
        )
        active = {v.id for v in self.views if v.exclusion is None}
        require(
            len(active) == 31 and active == set(self.selection),
            "selection must include each nonexcluded exposure exactly once",
        )
        require(
            [v.angle_deg for v in self.selected()] == list(range(-60, 61, 4)),
            "selected angles must be -60 to +60 in 4 degree steps",
        )
        require(
            all(v.angle_deg in range(-60, 61, 4) for v in self.views),
            "unsupported repeat angle",
        )
        points = np.array(self.landmarks_A)
        require(
            np.all(np.abs(points) <= [620, 700, 250]),
            "landmarks outside calibration region",
        )
        require(
            np.min(np.diff(np.sort(points[:, 1]))) >= 110,
            "landmarks must occupy distinct y bands",
        )
        require(
            np.max(np.abs(points[:8].mean(axis=0))) <= 1e-5,
            "fiducial centroid must define specimen origin",
        )
        require(
            abs(np.linalg.det(np.diff(points[-4:], axis=0))) > 1e6,
            "holdouts must be noncoplanar",
        )
        return self

    def expected_shift(self, view: Exposure) -> tuple[int, int]:
        """Control only. Never supplied to the solver."""
        ideal = np.array([project(p, view.angle_deg) for p in self.landmarks_A[:8]])
        shift = ideal - np.array(view.tracks_px)
        dx, dy = np.rint(shift[0])
        require(
            np.all(np.abs(shift - (dx, dy)) <= 1e-5) and max(abs(dx), abs(dy)) <= 5,
            f"{view.id}: tracks disagree with nominal angle or global translation",
        )
        return int(dx), int(dy)

    def verify(self, path: Path) -> Pixels:
        stack = read_mrc(path, (32, 160, 160))
        for v in self.views:
            plane = stack[v.section]
            require(
                fingerprint(plane) == v.sha256,
                f"{v.id}: image hash mismatch at section {v.section}",
            )
            dx, dy = self.expected_shift(v)
            for p in self.landmarks_A:
                u, w = project(p, v.angle_deg)
                spot(plane, (u - dx, w - dy), 0.6)
        return stack
