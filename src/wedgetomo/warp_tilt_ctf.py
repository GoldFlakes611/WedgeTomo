"""Two managed WarpTools passes for calibrated single-image tilt series.

The seed job operates on individual, gain-calibrated frames. The tilt job
gets a private copy of those exact pixels and their per-frame fits. Prior
exposure is an optical interpolation coordinate, never a weighting request.
"""

from __future__ import annotations

import hashlib
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from . import (
    image_steps,
    native_profiles,
    pixelio,
    science,
    snapshot,
    storage,
    warp_film_job,
    warp_frames,
    warp_optics,
    warp_options,
    warp_plan,
    warp_products,
)
from .backend_settings import Settings
from .geometry import require
from .measured import Asset, Name, Positive, Record, Sha, Size

if TYPE_CHECKING:
    from .execution import Execution

KEY: Literal["warp.tilt-ctf"] = "warp.tilt-ctf"
Index = Annotated[int, Field(ge=0)]
Axis = Annotated[float, Field(ge=-180, le=180)]
Nonnegative = Annotated[float, Field(ge=0)]


class Options(Record):
    """Ordered per-view tilt axes in degrees, limits in Å and defocus in µm."""

    hand: Literal["positive"]
    view_ids: list[Name]
    axes_deg: list[Axis]
    window: Size = 512
    range_low: Positive = 30
    range_high: Positive = 10
    defocus_min: Positive = 0.5
    defocus_max: Positive = 5
    fit_phase: bool = True

    @model_validator(mode="after")
    def _profile(self) -> Self:
        require(
            len(self.view_ids) == len(self.axes_deg) == len(set(self.view_ids)) == 9,
            "supply nine distinct view IDs and their individual axes",
        )
        require(
            self.range_low == 30
            and self.range_high in (8, 10)
            and self.window == 512
            and self.defocus_min == 0.5
            and self.defocus_max == 5
            and self.fit_phase,
            "tilt CTF requires the 512-pixel phase fit, 30 to 8 or 10 Å and 0.5 to 5 µm",
        )
        return self


class Omitted(Record):
    id: Name
    section: Index
    acquisition: Size
    angle_deg: float
    prior_e_A2: Nonnegative
    dose_e_A2: Positive
    source_label: Name
    reason: Name


def _sources(
    seeds: tuple[warp_frames.Report, ...],
    tilt: warp_optics.TiltReport,
    seed_settings: Asset,
) -> tuple[Asset, ...]:
    by_path: dict[str, Asset] = {}
    for root, files in (
        ("seeds", (seed_settings, *(v for s in seeds for v in s.sources))),
        ("tilt", tilt.sources),
    ):
        for f in files:
            path = f"{root}/{f.path}"
            asset = Asset(path=path, sha256=f.sha256)
            require(
                by_path.setdefault(path, asset) == asset,
                "conflicting Warp product digests",
            )
    return tuple(by_path.values())


class TiltResult(Record):
    format: Literal["wedge.warp-tilt-ctf/1"] = "wedge.warp-tilt-ctf/1"
    operation: Literal["warp.tilt-ctf"] = KEY
    hand: Literal["positive"]
    view_ids: tuple[Name, ...]
    source_sections: tuple[Index, ...]
    source_labels: tuple[Name, ...]
    omitted: tuple[Omitted, ...]
    calibrated_sha256: tuple[Sha, ...]
    seeds: tuple[warp_frames.Report, ...]
    seed_settings: Asset
    report: warp_optics.TiltReport
    sources: tuple[Asset, ...]
    definitions: tuple[Name, ...] = (
        "The positive optical hand is a supplied choice. No hand search, inversion or specimen-hand determination was run.",
        "Angles and per-view axes are in degrees in the native tilt table. Acquisition is one-based. Source section numbering is zero-based.",
        "The selected frames were gain calibrated once. No motion fitting, averaging across frames or dose weighting was requested.",
        "The frame models initialize the tilt fit. The current tilt model contains the joint estimates and uses prior exposure including omitted views.",
    )

    @model_validator(mode="after")
    def _matches(self) -> Self:
        t = self.report
        spec = t.plan.spec
        require(
            t.current
            and t.plan.action == "fit"
            and t.plan.passes == 1
            and not t.inverted
            and not spec.inverted
            and t.hand is None
            and t.plan.prior_xml is None
            and t.plan.settings.tool == "ts_ctf",
            "expected one completed positive-hand tilt CTF fit",
        )
        n = len(self.view_ids)
        require(
            n
            == 9
            == len(self.seeds)
            == len(self.source_labels)
            == len(t.seeds)
            == len(self.calibrated_sha256)
            == len(self.source_sections)
            and tuple(r.id for r in spec.rows) == self.view_ids
            and all(r.active for r in spec.rows),
            "incomplete tilt CTF assignment",
        )
        all_ids = self.view_ids + tuple(v.id for v in self.omitted)
        sections = self.source_sections + tuple(v.section for v in self.omitted)
        require(
            len(set(all_ids)) == len(all_ids)
            and sorted(sections) == list(range(len(all_ids)))
            and tuple(sorted(self.source_sections)) == self.source_sections,
            "ambiguous original section or duplicate view",
        )
        timeline = [(r.acquisition, r.prior, r.dose) for r in spec.rows] + [
            (v.acquisition, v.prior_e_A2, v.dose_e_A2) for v in self.omitted
        ]
        _chronology(timeline)
        for row, seed, fit in zip(spec.rows, self.seeds, t.seeds, strict=True):
            frame = seed.plan.spec
            require(
                seed.plan.settings.tool == "fs_ctf"
                and frame.name == row.name
                and frame.frames == 1
                and frame.xy == spec.size[:2]
                and frame.pitch_A == spec.pitch_A
                and frame.dose_setting == 0
                and frame.exposure_e_A2 == row.dose
                and frame.prior_e_A2 == row.prior
                and row.id == fit.id
                and seed.xml.sha256 == fit.xml.sha256
                and fit.xml.path == f"data/{frame.stem}.xml"
                and seed.optics is not None
                and seed.optics.settings == t.plan.fit
                and seed.optics.defocus_um == fit.defocus_um
                and seed.optics.estimate.mean_um == fit.mean_um,
                "tilt fit and seed application disagree",
            )
        require(
            self.seed_settings.path == "proc/ctf_movies.settings"
            and self.sources == _sources(self.seeds, t, self.seed_settings),
            "incomplete native optical products",
        )
        return self


def _chronology(times: list[tuple[int, float, float]]) -> None:
    # Intake movie acquisitions are one-based, including every skipped view.
    ordered = sorted(times)
    require(
        [a for a, _, _ in ordered] == list(range(1, len(ordered) + 1)),
        "missing original acquisition",
    )
    for (_, prior, dose), (_, next_prior, _) in zip(ordered, ordered[1:], strict=False):
        require(prior + dose <= next_prior + 1e-6, "lost earlier exposure")


def _selection(m: science.Member, o: Options) -> tuple[science.Exposure, ...]:
    ids = tuple(o.view_ids)
    active = tuple(v for v in m.views if v.exclusion is None)
    require(
        ids == m.included == tuple(v.id for v in active),
        "the ordered axis IDs must match the included detector views",
    )
    return active


def _spec(
    m: science.Member, o: Options, views: tuple[science.Exposure, ...]
) -> warp_optics.TiltSpec:
    acq = m.acquisition
    if not (
        isinstance(acq, science.MovieAcquisition)
        and acq.oriented_gain_sha256
        and m.stage == "movies"
        and m.gain
        and m.frame
        and acq.encoding == "mrc2014-f32"
        and acq.binning == 1
        and acq.detector_xy == m.frame.xy
        and acq.sampling.angpix == m.frame.angpix
        and not m.applied("weighted")
        and not m.applied("unweighted")
    ):
        raise ValueError(
            "select original calibrated MRC movies without previous processing"
        )
    require(
        m.optics.defocus_hand != "negative",
        "requested hand conflicts with the recorded defocus hand",
    )
    x, y = m.frame.xy
    require(
        x == y == 2304 and m.frame.angpix == 2,
        "tilt CTF requires the calibrated 2304 square detector at 2 Å",
    )
    timeline = []
    for v in m.views:
        f = v.frames
        if (
            v.acquisition is None
            or v.prior_e_A2 is None
            or v.dose_e_A2 is None
            or not v.source_label
            or not f
            or f.count != 1
            or f.group_size != 1
            or v.motion
            or v.transform
        ):
            raise ValueError(
                "supply one original frame and dose history for each exposure"
            )
        dose = f.group_dose(0)
        require(
            dose is not None
            and dose > 0
            and math.isclose(dose, v.dose_e_A2, rel_tol=1e-8),
            "frame dose differs from its exposure",
        )
        timeline.append((v.acquisition, v.prior_e_A2, v.dose_e_A2))
    _chronology(timeline)
    rows = []
    for i, (v, axis) in enumerate(zip(views, o.axes_deg, strict=True)):
        assert (
            v.acquisition is not None
            and v.prior_e_A2 is not None
            and v.dose_e_A2 is not None
        )
        rows.append(
            warp_optics.TiltRow(
                id=v.id,
                name=f"v{i:04d}.mrc",
                axis=axis,
                angle=v.effective_deg,
                dose=v.dose_e_A2,
                prior=v.prior_e_A2,
                acquisition=v.acquisition,
            )
        )
    return warp_optics.TiltSpec(
        name="S4.tomostar", size=(x, y, 128), pitch_A=m.frame.angpix, rows=tuple(rows)
    )


def _omitted(m: science.Member) -> tuple[Omitted, ...]:
    out = []
    for v in m.views:
        if v.exclusion is not None:
            assert (
                v.acquisition is not None
                and v.prior_e_A2 is not None
                and v.dose_e_A2 is not None
                and v.source_label
            )
            out.append(
                Omitted(
                    id=v.id,
                    section=v.section,
                    angle_deg=v.effective_deg,
                    acquisition=v.acquisition,
                    prior_e_A2=v.prior_e_A2,
                    dose_e_A2=v.dose_e_A2,
                    source_label=v.source_label,
                    reason=v.exclusion,
                )
            )
    return tuple(out)


def _settings(o: Options, scope: science.Optics, *, tilt: bool) -> Settings:
    voltage, cs, amp = scope.voltage_kV, scope.cs_mm, scope.amplitude_contrast
    if voltage is None or not voltage.is_integer() or cs is None or amp is None:
        raise ValueError("missing microscope calibration for the tilt and seed fits")
    values: dict[str, JsonValue] = {
        **warp_film_job.RESERVED,
        "window": o.window,
        "defocus_min": o.defocus_min,
        "defocus_max": o.defocus_max,
        "voltage": int(voltage),
        "cs": cs,
        "amplitude": amp,
        "fit_phase": o.fit_phase,
    }
    if tilt:
        values.update(
            settings="tilt.settings", range_low=o.range_low, range_high=o.range_high
        )
    else:
        values.update(grid=[2, 2, 1], range_min=o.range_low, range_max=o.range_high)
    return warp_film_job._settings("ts_ctf" if tilt else "fs_ctf", values)


def _tomostar(spec: warp_optics.TiltSpec) -> bytes:
    header = "data_\n\nloop_\n_wrpMovieName #1\n_wrpAngleTilt #2\n_wrpAxisAngle #3\n_wrpDose #4\n"
    rows = "".join(
        f"{r.name} {r.angle:.12g} {r.axis:.12g} {r.prior:.12g}\n" for r in spec.rows
    )
    return (header + rows + "\n").encode("ascii")


def _stage_movie(
    ctx: Execution,
    run: warp_plan.Run,
    m: science.Member,
    v: science.Exposure,
    scale: pixelio.Scale,
    name: str,
) -> set[str]:
    files = (f"seeds/movies/{name}", f"tilt/data/{name}", f"tilt/data/average/{name}")
    first = ctx.directory / files[0]

    def bind(path: Path, stack: pixelio.GeneratedStack) -> None:
        ctx.bind_stack(path, stack)
        for dest in files[1:]:
            ctx.check()
            target = ctx.directory / dest
            with first.open("rb") as raw, target.open("xb") as out:
                shutil.copyfileobj(raw, out, length=1 << 20)
            ctx.bind_stack(target, stack)

    pixelio.write_stack(
        first,
        run.xy,
        1,
        run.pitch,
        warp_products.input_planes(ctx.root, m, run, v, scale),
        bind=bind,
    )
    return set(files)


@dataclass(frozen=True)
class Plan:
    member: science.Member
    views: tuple[science.Exposure, ...]
    seed_plans: tuple[warp_frames.Plan, ...]
    request: warp_optics.TiltPlan
    inputs: dict[str, str]

    @property
    def seed_setup(self) -> tuple[tuple[str, ...], ...]:
        return (warp_film_job._setup(self.seed_plans[0].spec),)

    @property
    def seed_manager(self) -> tuple[str, ...]:
        return self.seed_plans[0].argv

    @property
    def setup(self) -> tuple[tuple[str, ...], ...]:
        spec = self.request.spec
        settings = warp_film_job._settings(
            "create_settings",
            dict(
                folder_data="data",
                folder_processing="proc",
                extension="*.tomostar",
                angpix=spec.pitch_A,
                bin=0.0,
                exposure=0.0,
                tomo_dimensions=list(spec.size),
                output="tilt.settings",
            ),
        )
        return (warp_options.compile(settings).argv,)

    @property
    def manager(self) -> tuple[str, ...]:
        return self.request.argv

    def stage(self, ctx: Execution) -> set[str]:
        """Prepare two fresh queues with identical calibrated image content."""
        ctx.check()
        spec = self.request.spec
        _, scale = image_steps.calibration(ctx.root, self.member)
        run = warp_plan.Run("motion", spec.size[:2], spec.pitch_A, self.views)
        for folder in ("seeds/movies", "tilt/data/average"):
            (ctx.directory / folder).mkdir(parents=True)
        star = f"tilt/data/{spec.name}"
        ctx.control(star, _tomostar(spec))
        names = {star}
        for v, r in zip(self.views, spec.rows, strict=True):
            ctx.check()
            names.update(_stage_movie(ctx, run, self.member, v, scale, r.name))
        ctx.check()
        return names

    def _frames(self, folder: Path) -> tuple[warp_frames.Report, ...]:
        return tuple(
            warp_frames.read(folder / "seeds", request) for request in self.seed_plans
        )

    def between(self, ctx: Execution) -> set[str]:
        """Only a complete seed set may initialize the tilt estimator."""
        ctx.check()
        reports = self._frames(ctx.directory)
        copied = set()
        for report in reports:
            ctx.check()
            src = ctx.directory / "seeds" / report.xml.path
            with src.open("rb") as f:
                raw = f.read(snapshot.MAX_DOCS + 1)
            require(
                len(raw) <= snapshot.MAX_DOCS
                and hashlib.sha256(raw).hexdigest() == report.xml.sha256,
                "invalid or changed seed CTF XML",
            )
            name = f"tilt/data/{report.plan.spec.stem}.xml"
            ctx.control(name, raw)
            copied.add(name)
        ctx.check()
        return copied

    def read(self, folder: Path) -> TiltResult:
        """Read both registered datasets and their per-view optical estimates."""
        seeds = self._frames(folder)
        settings = warp_optics.asset(folder / "seeds", "proc/ctf_movies.settings")
        report = warp_optics.read_tilt(
            folder / "tilt", spec=self.request.spec, settings=self.request.settings
        )
        stamps = []
        for row in self.request.spec.rows:
            stamp = storage.digest(folder / "seeds/movies" / row.name)
            require(
                stamp
                == storage.digest(folder / "tilt/data" / row.name)
                == storage.digest(folder / "tilt/data/average" / row.name),
                "tilt input differs from the calibrated frame",
            )
            stamps.append(stamp)
        return TiltResult(
            hand="positive",
            view_ids=tuple(v.id for v in self.views),
            source_sections=tuple(v.section for v in self.views),
            source_labels=tuple(v.source_label or v.id for v in self.views),
            omitted=_omitted(self.member),
            calibrated_sha256=tuple(stamps),
            seeds=seeds,
            seed_settings=settings,
            report=report,
            sources=_sources(seeds, report, settings),
        )


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    """Bind the full acquisition ledger and the selected detector roles."""
    require(key == KEY, "unknown tilt optical operation")
    assets = m.resources()
    require(
        not set(native_profiles.roles(key)).intersection(assets),
        "tilt CTF result already exists. Select its parent revision",
    )
    options = Options.model_validate(params)
    views = _selection(m, options)
    spec = _spec(m, options, views)
    acq, gain, _ = image_steps._movie_source(root, m)
    roles = (acq.metadata, gain.asset, *(v.frames.movie for v in views if v.frames))
    require(all(r in assets for r in roles), "missing calibrated tilt source")
    seed_options = _settings(options, m.optics, tilt=False)
    seeds = []
    for row in spec.rows:
        seed = warp_frames.FrameSpec(
            name=row.name,
            xy=spec.size[:2],
            frames=1,
            pitch_A=spec.pitch_A,
            exposure_e_A2=row.dose,
            prior_e_A2=row.prior,
            frame_doses_e_A2=(row.dose,),
            native_exposure=0.0,
        )
        request = warp_frames.plan(seed, seed_options)
        require(
            request.fit and request.fit.effective == request.fit.options == (2, 2, 1),
            "insufficient detector support for the seed CTF grid",
        )
        seeds.append(request)
    tilt = warp_optics.plan_tilt(spec, _settings(options, m.optics, tilt=True))
    return Plan(m, views, tuple(seeds), tilt, {r: assets[r].sha256 for r in roles})


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    """Budget the three active image copies, native products and two device traces."""
    require(key == KEY, "unknown tilt optical operation")
    o = Options.model_validate(params)
    views = _selection(m, o)
    spec = _spec(m, o, views)
    n = len(views)
    staged = n * 3 * (1024 + 4 * math.prod(spec.size[:2]))
    displays = (2 * n + 1) * (1024 + 2 * o.window**2)
    traces = 2 << 30
    retained = traces + displays + (128 << 20)
    return retained, staged + retained + traces
