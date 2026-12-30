"""Selected project movie to a private, calibrated WarpTools film queue.

Project input roles always identify original bytes. Only this private copy is
gain calibrated. WarpTools gets neither a gain file nor a detector orientation
override. A re-export starts again from those same calibrated frames.
"""

from __future__ import annotations

import hashlib
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

from pydantic import Field, JsonValue, model_validator

from . import (
    image_steps,
    native_profiles,
    pixelio,
    science,
    snapshot,
    storage,
    warp_frames,
    warp_options,
    warp_plan,
    warp_products,
)
from .backend_settings import Settings
from .geometry import require
from .measured import Asset, Name, Positive, Record, Sha

if TYPE_CHECKING:
    from .execution import Execution

FILM: Literal["warp.film"] = "warp.film"
EXPORT: Literal["warp.export"] = "warp.export"
NAME = "v0000.mrc"
MOVIE = "movies/" + NAME
RESERVED: dict[str, JsonValue] = {
    "settings": "frame.settings",
    "device_list": [0],
    "perdevice": 1,
    "external_provisioner": True,
}
_MOTION_DEFAULTS: dict[str, Any] = dict(
    grid=[1, 1, 3],
    range_min=500.0,
    range_max=10.0,
    bfac=-500.0,
    averages=True,
    average_halves=True,
    skip_first=0,
    skip_last=0,
)
_CTF_DEFAULTS: dict[str, Any] = dict(
    c_grid=[1, 1, 1],
    c_window=512,
    c_range_min=30.0,
    c_range_max=10.0,
    c_defocus_min=0.5,
    c_defocus_max=5.0,
    c_fit_phase=False,
)


class Film(Record):
    """Flat request fields. Motion and CTF defaults apply to their own commands."""

    view_id: Name
    command: Literal["fs_motion", "fs_ctf", "fs_motion_and_ctf"] = "fs_motion"
    exposure: Literal["unweighted", "movie", "frame"] = "unweighted"
    grid: list[int] | None = Field(default=None, min_length=3, max_length=3)
    range_min: Positive | None = None
    range_max: Positive | None = None
    bfac: float | None = None
    averages: bool | None = None
    average_halves: bool | None = None
    skip_first: int | None = Field(default=None, ge=0)
    skip_last: int | None = Field(default=None, ge=0)
    c_grid: list[int] | None = Field(default=None, min_length=3, max_length=3)
    c_window: int | None = None
    c_range_min: Positive | None = None
    c_range_max: Positive | None = None
    c_defocus_min: Positive | None = None
    c_defocus_max: Positive | None = None
    c_fit_phase: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def _active_defaults(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        tool = value.get("command", "fs_motion")
        return {
            **(_MOTION_DEFAULTS if tool != "fs_ctf" else {}),
            **(_CTF_DEFAULTS if tool != "fs_motion" else {}),
            **value,
        }

    @model_validator(mode="after")
    def _active(self) -> Self:
        for defaults, active in (
            (_MOTION_DEFAULTS, self.command != "fs_ctf"),
            (_CTF_DEFAULTS, self.command != "fs_motion"),
        ):
            for key in defaults:
                require(
                    active == (getattr(self, key) is not None),
                    f"missing or inactive {key} for {self.command}",
                )
        if self.grid:
            require(
                all(n >= 1 for n in self.grid) and self.grid[2] > 1,
                "use a positive motion grid with more than one time knot",
            )
            require(
                self.range_min and self.range_max and self.range_min > self.range_max,
                "empty motion frequency band",
            )
        if self.c_grid:
            require(
                min(self.c_grid) > 0 and self.c_grid[2] == 1,
                "temporal CTF is experimental",
            )
            require(
                self.c_window in (256, 512)
                and self.c_range_min
                and self.c_range_max
                and self.c_range_min > self.c_range_max
                and self.c_defocus_min
                and self.c_defocus_max
                and self.c_defocus_min < self.c_defocus_max,
                "invalid CTF range or unsupported patch size",
            )
        require(
            self.averages
            or self.average_halves
            or not (self.skip_first or self.skip_last or self.exposure != "unweighted"),
            "skips and dose weighting require exported averages",
        )
        return self


class Export(Record):
    """Read the exact motion solution attached to this revision's selected film."""

    view_id: Name
    averages: bool = True
    average_halves: bool = True
    skip_first: int = Field(default=0, ge=0)
    skip_last: int = Field(default=0, ge=0)
    bin_angpix: Positive | None = None

    @model_validator(mode="after")
    def _enabled(self) -> Self:
        require(
            self.averages or self.average_halves, "request an average or both halves"
        )
        return self


class FilmResult(Record):
    format: Literal["wedge.warp-film-result/1"] = "wedge.warp-film-result/1"
    operation: Literal["warp.film", "warp.export"]
    view_id: Name
    report: warp_frames.Report
    calibrated_sha256: Sha
    definitions: tuple[Name, ...] = (
        "The selected MRC movie is multiplied by the verified intake calibration map in float64 and staged as float32. Warp receives no additional gain.",
        "The native exposure setting is zero for an unweighted job, positive for the movie total or negative per frame. Weighting starts at the movie origin. Prior tilt exposure stays in the ledger.",
        "Motion accuracy and CTF quality depend on the requested grid, frequency range and image. Inspect trajectories, phase, astigmatism and spectra before use.",
    )

    @model_validator(mode="after")
    def _source(self) -> Self:
        plan = self.report.plan
        require(
            plan.spec.name == NAME
            and plan.spec.gain is None
            and plan.spec.defects is None,
            "expected the gain-calibrated movie",
        )
        require(
            (self.operation == EXPORT)
            == (plan.settings.tool == "fs_export_micrographs")
            == bool(plan.prior_xml),
            "inconsistent Warp film operation",
        )
        return self


def _settings(tool: str, params: dict[str, JsonValue]) -> Settings:
    return Settings(
        format="wedge.native-settings/1",
        package="WarpTools",
        build="2.0.0dev41",
        tool=tool,
        parameters=params,
    )


def _setup(spec: warp_frames.FrameSpec) -> tuple[str, ...]:
    return warp_options.compile(
        _settings(
            "create_settings",
            dict(
                folder_data="movies",
                folder_processing="proc",
                extension="*.mrc",
                angpix=spec.pitch_A,
                bin=0.0,
                exposure=spec.dose_setting,
                output="frame.settings",
            ),
        )
    ).argv


def _manager(options: Film | Export, optics: science.Optics) -> Settings:
    params: dict[str, JsonValue] = {**RESERVED}
    if isinstance(options, Export):
        params.update(
            options.model_dump(mode="json", exclude_none=True, exclude={"view_id"})
        )
        return _settings("fs_export_micrographs", params)
    both = options.command == "fs_motion_and_ctf"
    if options.grid is not None:
        for key in _MOTION_DEFAULTS:
            prefix = (
                "m_" if key in ("grid", "range_min", "range_max", "bfac") else "out_"
            )
            params[(prefix if both else "") + key] = getattr(options, key)
    if options.c_grid is not None:
        voltage, cs, amp = optics.voltage_kV, optics.cs_mm, optics.amplitude_contrast
        if voltage is None or not voltage.is_integer() or cs is None or amp is None:
            raise ValueError(
                "missing physical CTF calibration in kV, mm or amplitude fraction"
            )
        for key in _CTF_DEFAULTS:
            params[key if both else key.removeprefix("c_")] = getattr(options, key)
        for key, value in (("voltage", int(voltage)), ("cs", cs), ("amplitude", amp)):
            params[("c_" if both else "") + key] = value
    return _settings(options.command, params)


def _select(m: science.Member, view_id: str) -> science.Exposure:
    rows = [
        v
        for v in m.views
        if v.id == view_id and v.exclusion is None and v.id in m.included
    ]
    if len(rows) != 1 or rows[0].frames is None:
        raise ValueError("view_id must select one included original movie")
    return rows[0]


def _frame(
    m: science.Member,
    view: science.Exposure,
    options: Film | Export,
    prior: FilmResult | None,
) -> warp_frames.FrameSpec:
    acq = m.acquisition
    f = view.frames
    if not (
        isinstance(acq, science.MovieAcquisition)
        and acq.encoding == "mrc2014-f32"
        and m.stage == "movies"
        and m.frame
        and acq.binning == 1
        and acq.detector_xy == m.frame.xy
        and acq.sampling.angpix == m.frame.angpix
        and m.gain
        and acq.oriented_gain_sha256
        and not m.applied("unweighted")
        and not m.applied("weighted")
        and f
        and f.group_size == 1
        and view.motion is None
    ):
        raise ValueError(
            "select original unbinned MRC2014 float movies with verified gain and no prior corrections"
        )
    require(
        all(512 <= n <= 4096 and n % 2 == 0 for n in acq.detector_xy)
        and 0.5 <= acq.sampling.angpix <= 4.5
        and 3 <= f.count <= 32
        and math.prod(acq.detector_xy) * f.count <= 150_000_000,
        "film outside the qualified Warp detector or worker memory bounds",
    )
    total = view.dose_e_A2
    if (
        total is None
        or view.prior_e_A2 is None
        or (f.uniform_e_A2 is None and f.dose_e_A2 is None)
    ):
        raise ValueError("missing original movie, frame or prior exposure history")
    if isinstance(options, Film):
        if options.exposure == "unweighted":
            exposure = 0.0
        else:
            require(total > 0, "dose weighting requires positive exposure")
            exposure = total if options.exposure == "movie" else -total / f.count
    else:
        if not prior:
            raise ValueError(
                "export requires the selected film's prior motion solution"
            )
        exposure = prior.report.plan.spec.dose_setting
        require(
            options.bin_angpix is None
            or options.bin_angpix in (m.frame.angpix, 2 * m.frame.angpix),
            "re-export supports native sampling or 2× binning",
        )
        if options.bin_angpix == 2 * m.frame.angpix:
            require(
                all(x % 4 == 0 for x in acq.detector_xy),
                "2× export requires even output dimensions",
            )
    return warp_frames.FrameSpec(
        name=NAME,
        xy=acq.detector_xy,
        frames=f.count,
        pitch_A=acq.sampling.angpix,
        exposure_e_A2=total,
        prior_e_A2=view.prior_e_A2,
        native_exposure=exposure,
        frame_doses_e_A2=f.dose_e_A2,
    )


@dataclass(frozen=True)
class Plan:
    member: science.Member
    view: science.Exposure
    request: warp_frames.Plan
    prior: FilmResult | None
    parent: science.Resource | None
    inputs: dict[str, str]

    @property
    def setup(self) -> tuple[tuple[str, ...], ...]:
        return (_setup(self.request.spec),)

    @property
    def manager(self) -> tuple[str, ...]:
        return self.request.argv

    def _prior_files(self) -> tuple[Asset, ...]:
        if not self.prior:
            return ()
        report = self.prior.report
        items = [report.xml]
        if report.motion and report.motion.samples:
            items.append(report.motion.samples)
        if report.optics:
            items.append(report.optics.spectrum.display)
        return tuple(items)

    def stage(self, ctx: Execution) -> set[str]:
        """Stage calibrated frames plus immutable copies of the prior documents."""
        spec = self.request.spec
        ctx.check()
        _, scale = image_steps.calibration(ctx.root, self.member)
        run = warp_plan.Run("motion", spec.xy, spec.pitch_A, (self.view,))
        source = warp_products.input_planes(
            ctx.root, self.member, run, self.view, scale
        )
        target = ctx.directory / MOVIE
        target.parent.mkdir()
        pixelio.write_stack(
            target, spec.xy, spec.frames, spec.pitch_A, source, bind=ctx.bind_stack
        )
        names = {MOVIE}
        if self.prior:
            assert self.parent is not None
            require(
                storage.digest(target) == self.prior.calibrated_sha256,
                "detector frames differ from the fitted film",
            )
            with (
                snapshot.open_asset(ctx.root, self.parent) as stream,
                zipfile.ZipFile(stream) as z,
            ):
                for item in self._prior_files():
                    ctx.check()
                    name = "prior/" + item.path
                    (ctx.directory / name).parent.mkdir(parents=True, exist_ok=True)
                    with z.open(item.path) as src:
                        raw = src.read(snapshot.MAX_DOCS + 1)
                    require(
                        len(raw) <= snapshot.MAX_DOCS
                        and hashlib.sha256(raw).hexdigest() == item.sha256,
                        "changed prior motion or optical file",
                    )
                    ctx.control(name, raw)
                    names.add(name)
        ctx.check()
        return names

    def read(self, folder: Path) -> FilmResult:
        prior = self.prior.report if self.prior else None
        report = warp_frames.read(folder, self.request, prior=prior)
        return FilmResult(
            operation=EXPORT if prior else FILM,
            view_id=self.view.id,
            report=report,
            calibrated_sha256=storage.digest(folder / MOVIE),
        )


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    """Bind the selected movie's acquisition and dose before launching Warp."""
    from . import native_results, warp_jobs

    require(key in (FILM, EXPORT), "unknown Warp film operation")
    assets = m.resources()
    require(
        not set(native_profiles.roles(key)).intersection(assets),
        "this film result already exists. Select its parent revision",
    )
    p = Film.model_validate(params) if key == FILM else Export.model_validate(params)
    view = _select(m, p.view_id)
    if (
        not isinstance(m.acquisition, science.MovieAcquisition)
        or not m.gain
        or not view.frames
    ):
        raise ValueError("missing calibrated movie source")
    roles = (m.acquisition.metadata, view.frames.movie, m.gain.asset)
    require(
        all(role in assets for role in roles), "missing detector or calibration input"
    )
    inputs = {role: assets[role].sha256 for role in roles}
    prior = None
    parent = None
    if key == EXPORT:
        saved = native_results.read(root, m, FILM)
        if not isinstance(saved.report, warp_jobs.Result) or not isinstance(
            saved.report.details, FilmResult
        ):
            raise ValueError("missing prior film solution")
        prior = saved.report.details
        require(
            saved.inputs == inputs
            and saved.included == list(m.included)
            and saved.processed == [view.id]
            and prior.view_id == view.id
            and prior.report.motion is not None
            and prior.operation == FILM,
            "select the exact prior motion solution for this view",
        )
        doc, archive = native_profiles.products(FILM)
        parent = assets[archive]
        inputs.update({r: assets[r].sha256 for r in (doc, archive)})
    spec = _frame(m, view, p, prior)
    image_steps._movie_source(root, m)
    request = warp_frames.plan(
        spec, _manager(p, m.optics), prior=prior.report if prior else None
    )
    if request.motion:
        require(
            request.motion.local_grid[:2] == request.motion.options[:2]
            and request.motion.global_grid[2] == request.motion.options[2],
            "requested displacement grid exceeds available sites or frames",
        )
    if request.fit:
        require(
            request.fit.effective == request.fit.options
            and min(spec.xy) >= 2 * request.fit.settings.window,
            "CTF grid or window exceeds detector support",
        )
    return Plan(m, view, request, prior, parent, inputs)


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    """Upper bounds for one selected movie. The GPU monitor supplies its own RAM floor."""
    view = _select(m, params["view_id"])
    if view.frames is None or not m.frame:
        raise ValueError("missing selected movie dimensions")
    pixels = math.prod(m.frame.xy)
    staged = 1024 + 4 * pixels * view.frames.count
    # Three mode-12 sums plus a display spectrum, worker descriptors/logs,
    # compressed device trace and one live raw trace per reserved worker.
    evidence = 1 << 30
    retained = 6 * pixels + 2 * 512**2 + (64 << 20) + evidence
    return retained, staged + retained + evidence
