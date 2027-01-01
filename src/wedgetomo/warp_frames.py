"""WarpTools film planning and optical/motion readback in detector coordinates.

The caller stages immutable input copies and checks the worker and queue. This
service checks the recorded scientific options, independent native motion samples,
dose/selection ledger and files before returning a reusable, serializable fit.
"""

import math
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
from pydantic import Field, model_validator

from . import warp_native as native
from . import warp_optics as optical
from . import warp_options
from .backend_settings import Settings
from .bundle import parse_json
from .geometry import require
from .measured import XY, Asset, Name, Pair, Positive, Record, Sha, Size

Nonnegative = Annotated[float, Field(ge=0)]
CtfInput = Literal["individual", "frame_mean", "saved_average", "aligned_average"]
_FILM = {"fs_motion", "fs_motion_and_ctf", "fs_export_micrographs", "fs_ctf"}


def eer_grouping(frames: int, requested: int) -> tuple[tuple[int, int], ...]:
    """Safe complete EER groups for a signed --eer_ngroups argument.

    Positive values specify a group count, negative ones the group size.
    WarpWorker2/DataLoading.cs:80–93 truncates after two integer divisions.
    Check every movie independently, including any exposure-derived override.
    """
    require(
        type(frames) is int
        and frames > 0
        and type(requested) is int
        and requested != 0,
        "invalid raw EER frame count or grouping",
    )
    step = frames // requested if requested > 0 else -requested
    require(
        step > 0
        and frames % step == 0
        and (requested < 0 or frames // step == requested),
        "Warp would discard EER readouts or alter the requested group count",
    )
    return tuple((i, i + step) for i in range(0, frames, step))


class FrameSpec(Record):
    """One staged film. Exposure is physical dose. Set native_exposure=0 for an unweighted pass."""

    name: Name
    xy: XY
    frames: Size
    pitch_A: Positive
    exposure_e_A2: Nonnegative
    frame_doses_e_A2: tuple[Nonnegative, ...] | None = None
    native_exposure: float | None = None
    prior_e_A2: Nonnegative = 0.0
    bin_times: float = 0.0
    gain: Name | None = None
    gain_flip_x: bool = False
    gain_flip_y: bool = False
    gain_transpose: bool = False
    defects: Name | None = None
    eer_groups: int | None = None
    source_sha256: Sha | None = None

    @property
    def dose_setting(self) -> float:
        return (
            self.native_exposure
            if self.native_exposure is not None
            else self.exposure_e_A2
        )

    @property
    def stem(self) -> str:
        return Path(self.name).stem

    @model_validator(mode="after")
    def _detector(self) -> Self:
        for name in (self.name, self.gain, self.defects):
            if name is not None:
                require(
                    name == Path(name).name
                    and name not in (".", "..")
                    and "\\" not in name,
                    "expected staged basename",
                )
        require(
            self.gain
            or self.defects
            or not (self.gain_flip_x or self.gain_flip_y or self.gain_transpose),
            "gain orientation needs a calibration file",
        )
        if self.name.lower().endswith(".eer"):
            if self.eer_groups is None:
                raise ValueError("declare native EER readout grouping")
            eer_grouping(self.frames, self.eer_groups)
            raise ValueError(
                "direct EER worker is unqualified on this host. Supply a traceable CPU-rendered input"
            )
        require(
            self.eer_groups is None
            and self.name.lower().endswith((".mrc", ".mrcs", ".tif", ".tiff")),
            "expected an ungrouped staged movie",
        )
        d = self.dose_setting
        if self.frame_doses_e_A2 is not None:
            require(
                len(self.frame_doses_e_A2) == self.frames
                and math.isclose(
                    math.fsum(self.frame_doses_e_A2),
                    self.exposure_e_A2,
                    rel_tol=1.0e-8,
                    abs_tol=1.0e-9,
                ),
                "incomplete or inconsistent frame exposure record",
            )
            require(
                d == 0
                or all(
                    math.isclose(x, self.exposure_e_A2 / self.frames, rel_tol=1.0e-8)
                    for x in self.frame_doses_e_A2
                ),
                "a single Warp exposure setting cannot encode nonuniform frame doses",
            )
        require(
            d == 0
            or math.isclose(
                d if d > 0 else -d * self.frames, self.exposure_e_A2, rel_tol=1e-8
            ),
            "movie exposure differs from detector ledger",
        )
        return self


class Frame(Record):
    """Original zero-based index and independent retained ordinal after skips."""

    index: Annotated[int, Field(ge=0)]
    time: Annotated[float, Field(ge=0, le=1)]
    prior_e_A2: Nonnegative
    exposure_e_A2: Nonnegative
    retained: Annotated[int, Field(ge=0)] | None
    half: Literal["even", "odd"] | None
    bfactor_A2: float | None

    def transfer(self, q_inv_A: float) -> float:
        if self.bfactor_A2 is None:
            raise ValueError("frame not exported")
        require(math.isfinite(q_inv_A) and q_inv_A >= 0, "invalid spatial frequency")
        return math.exp(self.bfactor_A2 * q_inv_A * q_inv_A / 4)


class MotionPlan(Record):
    requested: optical.Dims | None
    options: optical.Dims
    global_grid: optical.Dims
    local_grid: optical.Dims
    range_min_A: Positive
    range_max_A: Positive
    bfactor_A2: float


class ExportPlan(Record):
    full: bool
    halves: bool
    skip_first: int
    skip_last: int
    thumbnails: Size | None
    highpass_A: Positive | None


class FitPlan(Record):
    settings: optical.Optics
    requested: optical.Dims | None
    options: optical.Dims
    effective: optical.Dims
    source: CtfInput
    loaded_frames: Size


class Plan(Record):
    format: Literal["wedge.warp-film-plan/1"] = "wedge.warp-film-plan/1"
    spec: FrameSpec
    settings: Settings
    argv: tuple[str, ...]
    output_xy: XY
    pitch_A: Positive
    motion: MotionPlan | None
    fit: FitPlan | None
    export: ExportPlan | None
    ledger: tuple[Frame, ...]
    products: tuple[Name, ...]
    prior_xml: Sha | None


class Motion(Record):
    """Knot values are Å corrections. Detector queries use unit-box coordinates."""

    global_x: optical.Grid
    global_y: optical.Grid
    local_x: optical.Grid
    local_y: optical.Grid
    frames: Size
    early_mean_A: Nonnegative
    max_sample_error_A: Nonnegative | None
    samples: Asset | None
    definitions: tuple[Name, ...] = (
        "Motion is the XY correction to add to observed coordinates in Å. Export samples a 16×16 lattice at the original frame time. Movie.ExportMovie.cs:139–172.",
        "MeanFrameMovement averages distances of the first max(1, floor((N−1)/3)) center steps in Å. Movie.ProcessShift.cs:433–444.",
        "The global knot mean is removed before scaling to Å. Local time depth is four for multiple spatial sites. Movie.ProcessShift.cs:63–75,414–427.",
    )

    @model_validator(mode="after")
    def _paired(self) -> Self:
        require(
            self.frames >= 2
            and self.global_x.xyz == self.global_y.xyz
            and self.global_x.xyz[:2] == (1, 1)
            and self.global_x.xyz[2] <= self.frames
            and self.local_x.xyz == self.local_y.xyz
            and self.local_x.xyz[2] == (1 if self.local_x.xyz[:2] == (1, 1) else 4),
            "Warp trajectory knot layouts differ",
        )
        require(
            (self.samples is not None)
            == (self.max_sample_error_A is not None)
            == (self.global_x.xyz[2] > 1),
            "motion sample file and model disagree",
        )
        return self

    def correction_A(self, x: float, y: float, t: float) -> Pair:
        return (
            self.global_x.at(x, y, t) + self.local_x.at(x, y, t),
            self.global_y.at(x, y, t) + self.local_y.at(x, y, t),
        )

    def track_A(self, x: float = 0.5, y: float = 0.5) -> tuple[Pair, ...]:
        return tuple(
            self.correction_A(x, y, k / (self.frames - 1)) for k in range(self.frames)
        )


class Exports(Record):
    full: Asset | None
    even: Asset | None
    odd: Asset | None
    thumbnail: Asset | None
    count: Size
    parity_peak: Nonnegative | None
    parity_rms: Nonnegative | None
    definitions: tuple[Name, ...] = (
        "Full pixels divided by retained count are the summed image. Halves are sums, with even first after skips. Movie.ExportMovie.cs:43–47,253–257,299–315,415–435.",
        "B = −3 × dose/frame × (original frame index + 0.5) in Å². Transfer exp(B q²/4), q in cycles/Å. Earlier tilt dose is retained as metadata. Movie.ExportMovie.cs:191–222.",
        "High-pass filtering applies only to the full average. In that case parity residuals are unavailable.",
    )


class Report(Record):
    format: Literal["wedge.warp-film/1"] = "wedge.warp-film/1"
    plan: Plan
    motion: Motion | None
    optics: optical.FrameModel | None
    exports: Exports | None
    sources: tuple[Asset, ...]

    @property
    def xml(self) -> Asset:
        return next(
            a for a in self.sources if a.path == f"proc/{self.plan.spec.stem}.xml"
        )

    @model_validator(mode="after")
    def _products(self) -> Self:
        plan = self.plan
        paths = {a.path for a in self.sources}
        require(
            set(plan.products) <= paths and len(paths) == len(self.sources),
            "missing or duplicate Warp product",
        )
        if plan.motion:
            require(
                self.motion is not None
                and self.motion.frames == plan.spec.frames
                and self.motion.global_x.xyz == plan.motion.global_grid
                and self.motion.local_x.xyz == plan.motion.local_grid,
                "motion report disagrees with plan",
            )
        if plan.export:
            require(
                self.motion is not None
                and self.exports is not None
                and self.exports.count
                == sum(f.retained is not None for f in plan.ledger),
                "missing frame export",
            )
        if plan.fit:
            require(
                self.optics is not None
                and self.optics.settings == plan.fit.settings
                and self.optics.defocus_um.xyz == plan.fit.effective
                and self.optics.input_kind == plan.fit.source,
                "optical report disagrees with plan",
            )
        return self


def _values(values: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {
        k.removeprefix(prefix): v for k, v in values.items() if k.startswith(prefix)
    }


def _dims(value: Any) -> optical.Dims | None:
    if value is None:
        return None
    x, y, z = value
    require(min(x, y, z) > 0, "nonpositive Warp grid size")
    return x, y, z


def _auto(xy: XY, pitch: float, dose: float, fit: bool) -> optical.Dims:
    # Movie.ProcessShift.cs:37–61 and Movie.ProcessCTF.cs:38–64.
    x, y = xy
    s = min(x, y)
    n = max(
        2 if fit else 1,
        round(
            float(
                np.float32(5)
                * min(np.float32(1), np.float32(dose) / np.float32(30))
                * (np.float32(s) * np.float32(pitch) / np.float32(4000))
            )
        ),
    )
    return (
        round(float(np.float32(n * x) / np.float32(s))),
        round(float(np.float32(n * y) / np.float32(s))),
        math.ceil(max(1.0, float(np.float32(dose)))),
    )


def _sites(length: int, stride: int) -> int:
    # Helper.GetEqualGridSpacing with 50% overlap.
    n = math.ceil((length - stride) / stride)
    require(n >= 1, "image too small for Warp extraction window")
    return n


def _ledger(spec: FrameSpec, export: ExportPlan | None) -> tuple[Frame, ...]:
    doses = spec.frame_doses_e_A2 or (spec.exposure_e_A2 / spec.frames,) * spec.frames
    applied = spec.dose_setting
    per = applied / spec.frames if applied >= 0 else -applied
    result = []
    prior = spec.prior_e_A2
    for i, dose in enumerate(doses):
        ordinal = None
        if export and export.skip_first <= i < spec.frames - export.skip_last:
            ordinal = i - export.skip_first
        half: Literal["even", "odd"] | None = None
        if ordinal is not None and export and export.halves:
            half = "odd" if ordinal % 2 else "even"
        result.append(
            Frame(
                index=i,
                time=i / max(1, spec.frames - 1),
                prior_e_A2=prior,
                exposure_e_A2=dose,
                retained=ordinal,
                half=half,
                bfactor_A2=None if ordinal is None else -3 * per * (i + 0.5),
            )
        )
        prior += dose
    return tuple(result)


def plan(spec: FrameSpec, settings: Settings, *, prior: Report | None = None) -> Plan:
    """Predict an explicit staged operation. A missing average may never stand in for a prior fit."""
    invocation = warp_options.compile(settings)
    values: dict[str, Any] = {**invocation.defaults, **invocation.canonical}
    tool = settings.tool
    require(
        tool in _FILM and values["settings"] == "frame.settings",
        "expected a staged frame operation",
    )
    require(
        not values.get("input_norawdata")
        and all(
            values.get(k) in (None, "proc")
            for k in ("input_processing", "output_processing")
        ),
        "this readback requires staged movies and proc",
    )
    if prior:
        require(spec == prior.plan.spec, "changed detector identity or sampling")
        require(
            prior.plan.prior_xml is None,
            "select a directly fitted prior movie solution",
        )
    if tool == "fs_export_micrographs":
        require(prior and prior.motion, "export needs a matching prior motion solution")
    coupled = tool == "fs_motion_and_ctf"
    motion = None
    fit = None
    export = None
    x, y = spec.xy
    pitch = values.get("bin_angpix") or spec.pitch_A * 2.0**spec.bin_times
    factor = spec.pitch_A / pitch
    xy = (
        (round(x * factor) // 2 * 2, round(y * factor) // 2 * 2)
        if factor != 1
        else spec.xy
    )
    require(
        min(xy) > 0 and min(xy) % 2 == 0 and max(xy) % 2 == 0,
        "expected positive even Warp dimensions",
    )
    dose = (
        spec.dose_setting
        if spec.dose_setting >= 0
        else -spec.dose_setting * spec.frames
    )
    stem = spec.stem
    outputs = ["frame.settings", "proc/processed_items.json", f"proc/{stem}.xml"]
    if coupled or tool == "fs_motion":
        require(
            spec.frames > 1 and prior is None,
            "motion requires a fresh multiframe input",
        )
        v = _values(values, "m_" if coupled else "")
        dims = _dims(v["grid"])
        gx, gy, gz = opts = dims or _auto(xy, pitch, dose, False)
        nx = min(gx, _sites(xy[0], 384))
        ny = min(gy, _sites(xy[1], 384))
        depth = min(gz, spec.frames)
        require(
            2 * pitch <= v["range_max"] < v["range_min"],
            "motion fit exceeds Nyquist or has empty band",
        )
        motion = MotionPlan(
            requested=dims,
            options=opts,
            global_grid=(1, 1, depth),
            local_grid=(nx, ny, 1 if nx * ny == 1 else 4),
            range_min_A=v["range_min"],
            range_max_A=v["range_max"],
            bfactor_A2=v["bfac"],
        )
        if depth > 1:
            outputs.append(f"proc/average/{stem}_motion.json")
    s = _values(values, "out_" if coupled else "")
    if s.get("averages") or s.get("average_halves"):
        export = ExportPlan(
            full=s["averages"],
            halves=s["average_halves"],
            skip_first=s["skip_first"],
            skip_last=s["skip_last"],
            thumbnails=s.get("thumbnails"),
            highpass_A=s.get("highpass"),
        )
        keep = spec.frames - export.skip_first - export.skip_last
        require(
            min(export.skip_first, export.skip_last) >= 0 and keep > int(export.halves),
            "incomplete frame selection or parity",
        )
        if export.full:
            outputs.append(f"proc/average/{stem}.mrc")
        if export.halves:
            outputs.extend(
                f"proc/average/{half}/{stem}.mrc" for half in ("odd", "even")
            )
        if export.thumbnails:
            outputs.append(f"proc/thumbnails/{stem}.png")
    if coupled or tool == "fs_ctf":
        require(
            not prior or not prior.optics,
            "explicitly stage a fresh film before optical refitting",
        )
        profile = optical.fitting(values, prefix="c_" if coupled else "")
        require(profile.range_high_A >= 2 * pitch, "CTF fit exceeds Nyquist")
        n = 1 if profile.use_sum else spec.frames
        dims = _dims(values["c_grid" if coupled else "grid"])
        effective_dose = dose if spec.dose_setting >= 0 else n * (-spec.dose_setting)
        gx, gy, gz = opts = dims or _auto(xy, pitch, effective_dose, True)
        require(
            min(n, gz) == 1,
            "automatic grid would use experimental temporal CTF fitting",
        )
        source: CtfInput = "individual"
        if profile.use_sum:
            if prior and prior.exports and prior.exports.full:
                require(
                    prior.plan.pitch_A == pitch and not spec.gain and not spec.defects,
                    "saved-average reload has different sampling or repeated detector corrections",
                )
                source = "saved_average"
            elif export and export.full:
                source = "aligned_average"
            else:
                source = "frame_mean"
        fit = FitPlan(
            settings=profile,
            requested=dims,
            options=opts,
            source=source,
            loaded_frames=1 if source == "saved_average" else spec.frames,
            effective=(
                min(gx, _sites(xy[0], profile.window)),
                min(gy, _sites(xy[1], profile.window)),
                1,
            ),
        )
        outputs.append(f"proc/powerspectrum/{stem}.mrc")
    return Plan(
        spec=spec,
        settings=settings,
        argv=invocation.argv,
        output_xy=xy,
        pitch_A=pitch,
        motion=motion,
        fit=fit,
        export=export,
        ledger=_ledger(spec, export),
        products=tuple(outputs),
        prior_xml=prior.xml.sha256 if prior else None,
    )


def _calibration(spec: FrameSpec) -> dict[str, Any]:
    return dict(
        PixelSize=spec.pitch_A,
        DosePerAngstromFrame=-spec.dose_setting,
        GainPath=spec.gain or "",
        GainFlipX=spec.gain_flip_x,
        GainFlipY=spec.gain_flip_y,
        GainTranspose=spec.gain_transpose,
        DefectsPath=spec.defects or "",
    )


def _input(folder: Path, spec: FrameSpec) -> None:
    doc = native.xml((folder / "frame.settings").read_bytes(), "Settings")
    native.expect(
        native.options(doc, "Import"),
        DataFolder="movies",
        ProcessingFolder="proc",
        Extension="*" + Path(spec.name).suffix,
        BinTimes=spec.bin_times,
        CorrectGain=bool(spec.gain),
        CorrectDefects=bool(spec.defects),
        **_calibration(spec),
    )
    if spec.source_sha256:
        require(
            optical.asset(folder, "movies/" + spec.name).sha256 == spec.source_sha256,
            "staged film digest changed",
        )


def _options(
    doc: ET.Element, request: Plan, name: str, *, frames: int = 0
) -> dict[str, str]:
    params = native.options(doc, name)
    native.expect(
        params,
        **_calibration(request.spec),
        BinTimes=math.log2(request.pitch_A / request.spec.pitch_A),
    )
    x, y = request.output_xy
    dims = (
        (x * request.pitch_A, y * request.pitch_A, frames) if frames else (0.0, 0.0, 0)
    )
    for observed, value in zip(params["Dimensions"].split(","), dims, strict=True):
        require(
            math.isclose(native.number(observed), value, rel_tol=2e-6),
            "incorrect physical motion or CTF dimensions",
        )
    return params


def _read_motion(folder: Path, doc: ET.Element, request: Plan) -> Motion:
    m = request.motion
    assert m is not None
    spec = request.spec
    n = spec.frames
    native.expect(
        _options(doc, request, "OptionsMovement", frames=n),
        RangeMin=2 * request.pitch_A / m.range_min_A,
        RangeMax=2 * request.pitch_A / m.range_max_A,
        Bfactor=m.bfactor_A2,
        GridDims=",".join(map(str, m.options)),
    )
    require(
        not doc.findall("PyramidShiftX") and not doc.findall("PyramidShiftY"),
        "unrepresented Warp displacement pyramid",
    )
    gx = optical.grid(doc, "MovementX", m.global_grid)
    gy = optical.grid(doc, "MovementY", m.global_grid)
    lx = optical.grid(doc, "LocalMovementX", m.local_grid)
    ly = optical.grid(doc, "LocalMovementY", m.local_grid)
    observed = native.number(doc.get("MeanFrameMovement"))
    samples = None
    path = f"proc/average/{spec.stem}_motion.json"
    if m.global_grid[2] > 1:
        samples = optical.asset(folder, path)
    motion = Motion(
        global_x=gx,
        global_y=gy,
        local_x=lx,
        local_y=ly,
        frames=n,
        early_mean_A=observed,
        samples=samples,
        max_sample_error_A=0.0 if samples else None,
    )
    count = max(1, (n - 1) // 3)
    center = motion.track_A()
    expected = (
        math.fsum(math.dist(center[i], center[i + 1]) for i in range(count)) / count
    )
    require(
        math.isclose(observed, expected, abs_tol=2e-5, rel_tol=3e-6),
        "Warp early movement differs from center trajectory",
    )
    if samples:
        nx, ny, _ = lx.xyz
        data = parse_json((folder / path).read_text(encoding="utf-8-sig"))
        sites = {
            f"{x}_{y}": (x / max(1, nx - 1), y / max(1, ny - 1))
            for x in range(nx)
            for y in range(ny)
        }
        if not isinstance(data, dict) or data.keys() != sites.keys():
            raise ValueError("motion cell identity differs")
        peak = 0.0
        for key, (u, v) in sites.items():
            cell = data[key]
            if not isinstance(cell, dict) or set(cell) != {"x", "y"}:
                raise ValueError("expected paired motion samples")
            expected_xy = motion.track_A(u, v)
            for k, axis in enumerate("xy"):
                track = cell[axis]
                require(
                    isinstance(track, list) and len(track) == n,
                    "wrong motion sample count",
                )
                for a, p in zip(track, expected_xy, strict=True):
                    require(
                        type(a) in (float, int)
                        and math.isclose(a, p[k], rel_tol=2e-6, abs_tol=2e-5),
                        "motion samples disagree with fitted grids",
                    )
                    peak = max(peak, abs(a - p[k]))
        motion = motion.model_copy(update={"max_sample_error_A": peak})
    return motion


def _read_exports(folder: Path, doc: ET.Element, request: Plan) -> Exports:
    e = request.export
    assert e is not None
    native.expect(
        _options(doc, request, "OptionsMovieExport"),
        DoAverage=e.full,
        DoDenoise=e.halves,
        DoStack=False,
        DoDeconv=False,
        DoDenoiseDeconv=False,
        StackGroupSize=1,
        HighpassAngstrom=e.highpass_A or 0.0,
        SkipFirstN=e.skip_first,
        SkipLastN=e.skip_last,
    )
    count = request.spec.frames - e.skip_first - e.skip_last
    outputs: dict[str, Asset] = {}
    arrays = {}
    for role, subdir, selected in (
        ("full", "", e.full),
        ("odd", "odd/", e.halves),
        ("even", "even/", e.halves),
    ):
        if selected:
            path = f"proc/average/{subdir}{request.spec.stem}.mrc"
            outputs[role] = optical.asset(folder, path)
            arrays[role] = native.raster(
                (folder / path).read_bytes(),
                request.output_xy,
                request.pitch_A,
                half=True,
            )
    peak = rms = None
    if e.full and e.halves and not e.highpass_A:
        _, peak, rms = native.average(
            arrays["full"], arrays["odd"], arrays["even"], count
        )
    thumbnail = None
    if e.thumbnails:
        path = f"proc/thumbnails/{request.spec.stem}.png"
        thumbnail = optical.asset(folder, path)
        scale = e.thumbnails / max(request.output_xy)
        with Image.open(folder / path) as thumb:
            require(
                thumb.format == "PNG"
                and thumb.size
                == tuple(int(axis * scale + 1) // 2 * 2 for axis in request.output_xy),
                "incorrect thumbnail dimensions",
            )
            thumb.verify()
    return Exports(
        full=outputs.get("full"),
        even=outputs.get("even"),
        odd=outputs.get("odd"),
        thumbnail=thumbnail,
        count=count,
        parity_peak=peak,
        parity_rms=rms,
    )


def _summary(
    folder: Path, spec: FrameSpec, motion: Motion | None, fit: optical.FrameModel | None
) -> None:
    data = parse_json(
        (folder / "proc/processed_items.json").read_text(encoding="utf-8-sig")
    )
    if not isinstance(data, list):
        raise ValueError("expected Warp film summary array")
    items = [s for s in data if isinstance(s, dict) and s.get("Path") == spec.name]
    require(len(items) == 1, "missing or duplicate Warp movie")
    row = items[0]
    native.fields(
        row,
        ProcessingStatus=1,
        Motion=motion.early_mean_A if motion else None,
        Resolution=fit.spectrum.resolution_A if fit else None,
    )
    if fit:
        f = fit.estimate
        angle = math.radians(2 * f.angle_deg)
        for key, target, places in (
            ("Defocus", f.mean_um, 4),
            ("Phase", f.phase_pi, 2),
            ("AstigX", f.delta_um * math.cos(angle), 4),
            ("AstigY", f.delta_um * math.sin(angle), 4),
        ):
            actual = native.number(row.get(key))
            require(
                abs(actual - target) <= 0.5 * 10**-places + 1.0e-6,
                "Warp optical summary differs",
            )


def read(folder: Path, plan: Plan, *, prior: Report | None = None) -> Report:
    """Read physical evidence only after the caller verifies native completion."""
    spec = plan.spec
    require(
        plan.prior_xml == (prior.xml.sha256 if prior else None)
        and (not prior or prior.plan.spec == spec),
        "missing or different prior movie solution",
    )
    _input(folder, spec)
    doc = native.xml((folder / f"proc/{spec.stem}.xml").read_bytes(), "Movie")
    native.expect(
        doc.attrib,
        UnselectFilter=False,
        UnselectManual="null",
        Bfactor=0,
        Weight=1,
        MagnificationCorrection="1, 0, 0, 1",
    )
    for key in (
        "DoseBfacs",
        "DoseWeights",
        "DoseBfacsDelta",
        "DoseBfacsAngle",
        "LocationWeights",
        "LocationBfacs",
    ):
        require(
            native.grid(doc, key) == (float(key.endswith("Weights")),),
            "unsupported dose or location override",
        )
    motion = None
    if plan.motion:
        motion = _read_motion(folder, doc, plan)
    elif prior and prior.motion:
        motion = _read_motion(folder, doc, prior.plan)
        require(motion == prior.motion, "reused Warp motion solution changed")
    else:
        require(doc.find("OptionsMovement") is None, "unexpected prior motion")
    output = None
    if plan.export:
        output = _read_exports(folder, doc, plan)
    elif prior and prior.exports:
        output = _read_exports(folder, doc, prior.plan)
        require(
            output == prior.exports, "saved averages differ from the prior solution"
        )
    else:
        require(doc.find("OptionsMovieExport") is None, "unexpected prior frame export")
    fit = None
    fit_plan = plan if plan.fit else prior.plan if prior and prior.optics else None
    if fit_plan and fit_plan.fit:
        fp = fit_plan.fit
        params = _options(doc, fit_plan, "OptionsCTF", frames=fp.loaded_frames)
        native.expect(params, GridDims=",".join(map(str, fp.options)))
        if fp.source == "frame_mean":
            require(
                not (folder / f"proc/average/{spec.stem}.mrc").exists(),
                "unbound average used for CTF",
            )
        fit = optical.read_frame(
            folder,
            stem=spec.stem,
            doc=doc,
            profile=fp.settings,
            pitch_A=fit_plan.pitch_A,
            effective_grid=fp.effective,
            input_kind=fp.source,
        )
        if not plan.fit:
            require(prior and fit == prior.optics, "prior CTF estimate changed")
    else:
        require(
            doc.find("OptionsCTF") is None
            and doc.find("PS1D") is None
            and native.number(doc.get("CTFResolutionEstimate")) == 0,
            "unexpected CTF estimate",
        )
    _summary(folder, spec, motion, fit)
    known = [optical.asset(folder, path) for path in plan.products]
    for item in (
        motion.samples if motion else None,
        fit.spectrum.display if fit else None,
        output.full if output else None,
        output.even if output else None,
        output.odd if output else None,
        output.thumbnail if output else None,
    ):
        if item and item not in known:
            known.append(item)
    return Report(
        plan=plan, motion=motion, optics=fit, exports=output, sources=tuple(known)
    )
