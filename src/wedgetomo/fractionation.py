"""Explicit EER time windows. A group count and a frame count have different units."""

import math
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from . import falcon
from .geometry import require
from .measured import Positive, Record
from .pixelio import MAX_PLANES


class Fixed(Record):
    """Retain the last, possibly short group or require exact divisibility."""

    method: Literal["fixed"] = "fixed"
    frames: falcon.Length
    tail: Literal["keep", "require-full"] = "keep"


class Balanced(Record):
    """Even groups, with longer groups last. See IMOD's groupLimitsRemainderAtEnd."""

    method: Literal["balanced"] = "balanced"
    groups: falcon.Length | None = None
    max_frames: falcon.Length | None = None

    @model_validator(mode="after")
    def one(self) -> Self:
        require(
            (self.groups is None) != (self.max_frames is None),
            "choose either a count of groups or a maximum number of frames",
        )
        return self


class Exposure(Record):
    """Close at the first complete frame reaching the specified exposure."""

    method: Literal["exposure"] = "exposure"
    target_e_A2: Positive


Grouping = Annotated[Fixed | Balanced | Exposure, Field(discriminator="method")]
Allocation = Literal["none", "uniform-header", "uniform-nominal", "explicit"]


class Interval(Record):
    start: falcon.Index
    stop: falcon.Length
    partial: bool
    exposure_e_A2: falcon.Dose | None
    prior_in_movie_e_A2: falcon.Dose | None


class Timeline(Record):
    allocation: Allocation
    frame_count: falcon.Length
    start: falcon.Index
    stop: falcon.Length
    header_e_A2: Positive
    nominal_e_A2: Positive | None
    frame_doses_e_A2: tuple[falcon.Dose, ...] | None
    selected_e_A2: falcon.Dose | None
    before_e_A2: falcon.Dose | None
    after_e_A2: falcon.Dose | None
    groups: tuple[Interval, ...] = Field(min_length=1, max_length=MAX_PLANES)


class Selection(Record):
    """Zero-based original frame addresses, including the start and excluding the stop."""

    start: falcon.Index = 0
    stop: falcon.Length | None = None
    factor: Literal[1, 2, 4] = 1
    grouping: Grouping
    allocation: Allocation = "none"
    nominal_e_A2: Positive | None = None
    frame_doses_e_A2: tuple[falcon.Dose, ...] | None = Field(
        default=None, min_length=1, max_length=MAX_PLANES
    )

    @field_validator("factor", mode="before")
    @classmethod
    def integer_factor(cls, value: object) -> object:
        require(type(value) is int, "render factor must be an integer")
        return value

    @model_validator(mode="after")
    def required_evidence(self) -> Self:
        require(self.stop is None or self.start < self.stop, "empty EER selection")
        require(
            (self.allocation == "explicit") == (self.frame_doses_e_A2 is not None),
            "explicit allocation needs one dose for each original frame",
        )
        require(
            self.allocation != "uniform-nominal" or self.nominal_e_A2 is not None,
            "missing nominal exposure",
        )
        require(
            self.allocation != "none" or not isinstance(self.grouping, Exposure),
            "exposure grouping needs a dose allocation",
        )
        return self

    def plan(self, header: falcon.Acquisition, pitch_A: float) -> Timeline:
        """Allocate only the declared dose and keep exposures outside the selection."""
        n = header.frame_count
        stop = n if self.stop is None else self.stop
        require(self.start < stop <= n, "frame selection outside EER movie")
        require(pitch_A > 0 and math.isfinite(pitch_A), "invalid specimen sampling")
        header_dose = header.total_e_pixel / pitch_A / pitch_A
        require(0 < header_dose < math.inf, "invalid header dose at this sampling")
        doses = self.frame_doses_e_A2
        if self.allocation == "uniform-header":
            doses = (header_dose / n,) * n
        if self.allocation == "uniform-nominal":
            assert self.nominal_e_A2 is not None
            doses = (self.nominal_e_A2 / n,) * n
        require(doses is None or len(doses) == n, "incomplete original dose ledger")

        def total(a: int, b: int) -> float | None:
            if doses is None:
                return None
            try:
                return math.fsum(doses[a:b])
            except OverflowError as exc:
                raise ValueError("frame exposure sum outside range") from exc

        method = self.grouping
        size = stop - self.start
        cuts: list[tuple[int, bool]] = []
        if isinstance(method, Fixed):
            require(
                method.tail == "keep" or size % method.frames == 0,
                f"would omit {size % method.frames} frames, keep the partial group",
            )
            for first in range(self.start, stop, method.frames):
                cuts.append(
                    (min(first + method.frames, stop), first + method.frames > stop)
                )
        elif isinstance(method, Balanced):
            count = method.groups
            if count is None:
                assert method.max_frames is not None
                count = (size + method.max_frames - 1) // method.max_frames
            require(count <= size, "more EER groups than selected frames")
            base, extra = divmod(size, count)
            for i in range(1, count + 1):
                cuts.append((self.start + i * base + max(0, i - count + extra), False))
        else:
            assert doses is not None
            begin = self.start
            pending = 0.0
            for end in range(begin + 1, stop + 1):
                pending += doses[end - 1]
                if pending >= method.target_e_A2 or math.isclose(
                    pending, method.target_e_A2, rel_tol=1e-12
                ):
                    cuts.append((end, False))
                    pending = 0.0
                    begin = end
            if begin < stop:
                cuts.append((stop, True))
        groups = []
        first = self.start
        prior = total(0, first)
        for end, partial in cuts:
            exposure = total(first, end)
            groups.append(
                Interval(
                    start=first,
                    stop=end,
                    partial=partial,
                    exposure_e_A2=exposure,
                    prior_in_movie_e_A2=prior,
                )
            )
            if prior is not None and exposure is not None:
                prior += exposure
            first = end
        return Timeline(
            allocation=self.allocation,
            frame_count=n,
            start=self.start,
            stop=stop,
            header_e_A2=header_dose,
            nominal_e_A2=self.nominal_e_A2,
            frame_doses_e_A2=doses,
            selected_e_A2=total(self.start, stop),
            before_e_A2=total(0, self.start),
            after_e_A2=total(stop, n),
            groups=tuple(groups),
        )
