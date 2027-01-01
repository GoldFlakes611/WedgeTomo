"""Bind IMOD operations to the immutable source geometry and dose ledger."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field

from . import native_results, profiles, science, storage
from .adapter_io import Step
from .geometry import require
from .measured import Record

if TYPE_CHECKING:
    from . import imod_beads, imod_optics


class Reconstruction(Record):
    thickness_px: int = Field(default=96, ge=32, le=512, multiple_of=2)


def _same(values: list[float], ledger: list[float | None]) -> bool:
    return len(values) == len(ledger) and all(
        b is not None and math.isclose(a, b, abs_tol=1e-8, rel_tol=1e-10)
        for a, b in zip(values, ledger, strict=True)
    )


def _exposure(p: imod_optics.Options, views: tuple[science.Exposure, ...]) -> None:
    if not p.weighted:
        return
    if p.operation == "alignframes":
        (v,) = views
        f = v.frames
        assert f is not None
        expected = (
            list(f.dose_e_A2) if f.dose_e_A2 is not None else [f.uniform_e_A2] * f.count
        )
        if p.frame_doses_e_A2 is not None:
            actual = p.frame_doses_e_A2
        elif p.fixed_total_dose_e_A2 is not None:
            actual = [p.fixed_total_dose_e_A2 / f.count] * f.count
        else:
            raise ValueError("missing frame exposure")
        require(
            _same(actual, list(expected))
            and _same([p.initial_dose_e_A2], [v.prior_e_A2]),
            "IMOD frame exposure or prior dose differs from acquisition",
        )
        return
    if p.fixed_image_dose_e_A2 is not None:
        dose = [p.fixed_image_dose_e_A2] * len(views)
        prior = [
            p.initial_dose_e_A2 + i * p.fixed_image_dose_e_A2 for i in range(len(views))
        ]
        require(
            p.bidirectional_views is None,
            "supply the recorded prior and exposure per view for bidirectional acquisition",
        )
    elif p.dose_e_A2 is not None and p.prior_e_A2 is not None:
        dose, prior = p.dose_e_A2, p.prior_e_A2
    else:
        raise ValueError("missing per-view dose history")
    require(
        _same(dose, [v.dose_e_A2 for v in views])
        and _same(prior, [v.prior_e_A2 for v in views]),
        "native exposure or prior dose differs from acquisition order",
    )


@dataclass(frozen=True)
class Plan:
    steps: tuple[Step, ...]
    controls: dict[str, str]
    sources: dict[str, science.Resource]
    xy: tuple[int, int]
    pitch: float
    angles: tuple[float, ...]
    axis: float
    excluded: tuple[int, ...]
    options: Record
    solution: imod_beads.Report | None = None

    def preflight(self, folder: Path) -> None:
        from . import imod_optics

        if isinstance(self.options, imod_optics.Options):
            imod_optics.preflight(
                folder, self.xy, self.pitch, self.angles, self.axis, self.options
            )

    def read(self, folder: Path) -> native_results.Report:
        from . import imod_beads, imod_optics

        p = self.options
        if isinstance(p, Reconstruction):
            assert self.solution is not None
            return imod_beads.read_apply(folder, self.solution, p.thickness_px)
        if isinstance(p, imod_beads.Options):
            return imod_beads.read(
                folder, self.xy, self.pitch, self.angles, self.axis, self.excluded, p
            )
        assert isinstance(p, imod_optics.Options)
        return imod_optics.read(folder, self.xy, self.pitch, self.angles, self.axis, p)


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    from . import imod_beads, imod_optics

    profile = profiles.get(key)
    p = profile.options.model_validate(params)
    files = m.resources()
    require(
        not set(profile.products).intersection(files),
        "this result already exists, select the preceding revision for another run",
    )
    if (
        m.axis_deg is None
        or not m.frame
        or not m.included
        or "intake.json" not in files
    ):
        raise ValueError("missing native detector geometry, acquisition or input views")
    axis = m.axis_deg
    pitch = m.frame.angpix
    xy = m.frame.xy
    views = tuple(sorted(m.views, key=lambda v: v.section))
    require(
        [v.section for v in views] == list(range(len(views))),
        "sections must be complete and ordered",
    )
    excluded = tuple(i for i, v in enumerate(views) if v.exclusion is not None)
    angles = tuple(v.effective_deg for v in views)
    sources: dict[str, science.Resource] = {}
    if key == "imod.alignframes":
        assert isinstance(p, imod_optics.Options)
        acq = m.acquisition
        if (
            not isinstance(acq, science.MovieAcquisition)
            or m.stage != "movies"
            or acq.encoding != "mrc2014-f32"
        ):
            raise ValueError("select an original float32 MRC movie series")
        selected = tuple(v for v in views if v.id == p.movie_id and v.id in m.included)
        if len(selected) != 1 or not (frames := selected[0].frames):
            raise ValueError("movie_id must name one included movie with known frames")
        views = selected
        angles = (views[0].effective_deg,) * frames.count
        excluded = ()
        require(
            xy == acq.detector_xy and acq.binning == 1 and pitch == acq.sampling.angpix,
            "expected raw detector sampling",
        )
        sources["source.mrc"] = files[frames.movie]
        require(
            bool(m.gain) == p.gain and not p.gain_rotation_flip,
            "select the declared oriented gain once",
        )
        if m.gain:
            gain = m.gain
            require(
                gain.operation == "multiply"
                and not (gain.flip_x or gain.flip_y or gain.transpose),
                "this profile requires an oriented multiplicative gain",
            )
            sources["gain.mrc"] = files[gain.asset]
    else:
        if m.stage != "unaligned" or not m.stack or m.fit or m.aligned:
            raise ValueError("select the unweighted unaligned input stack")
        require(
            tuple(v.id for v in views) == m.stack_ids
            and files[m.stack].branch == "unweighted",
            "expected every original section in native order",
        )
        sources["source.mrc"] = files[m.stack]
    require(
        2 <= len(angles) <= 512
        and max(xy) <= 4096
        and math.prod(xy) * len(angles) <= 2**27,
        "native input exceeds the verified single-worker grid or stack budget",
    )
    solution = None
    if isinstance(p, imod_beads.Options):
        steps, controls = imod_beads.plan(xy, pitch, angles, axis, excluded, p)
    elif isinstance(p, Reconstruction):
        model = native_results.read(root, m, "imod.beadtrack")
        if not isinstance(model.report, imod_beads.Report):
            raise ValueError("expected a saved IMOD bead solution")
        solution = model.report
        geom = solution.model
        require(
            tuple(geom.xy) == xy
            and geom.pitch_A == pitch
            and tuple(geom.angles) == angles
            and geom.axis_deg == axis
            and tuple(geom.excluded) == excluded
            and geom.source_sha256 == sources["source.mrc"].sha256
            and tuple(model.included) == m.included,
            "the saved bead model requires its original grid, signed angles and selection",
        )
        require(
            math.prod(xy) * p.thickness_px <= 2**27,
            "native reconstruction exceeds the single-worker volume budget",
        )
        steps, controls = imod_beads.plan_apply(solution, p.thickness_px)
    else:
        assert isinstance(p, imod_optics.Options)
        require(
            key == "imod." + p.operation,
            "choose the profile for the requested IMOD operation",
        )
        require(not excluded, "select the original complete stack for this profile")
        if p.operation in ("ctfplotter", "ctfphaseflip"):
            require(
                _same(
                    [p.voltage_kv, p.cs_mm, p.amplitude_contrast],
                    [m.optics.voltage_kV, m.optics.cs_mm, m.optics.amplitude_contrast],
                ),
                "IMOD optics differ from the source calibration",
            )
        elif p.weighted:
            require(
                _same([p.voltage_kv], [m.optics.voltage_kV]),
                "IMOD voltage differs from the source calibration",
            )
        _exposure(p, views)
        steps, controls = imod_optics.plan(xy, pitch, angles, axis, p)
    return Plan(
        steps, controls, sources, xy, pitch, angles, axis, excluded, p, solution
    )
