"""RELION 5.1.1 native CPU movie correction, with explicit detector-frame QC."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from . import relion_movie as film
from . import relion_options, relion_star, science, storage
from .geometry import require
from .measured import XY, Asset, Name, Pair, Positive, Record, Sha, Size

KEY: Literal["relion.motion"] = "relion.motion"
GLOBAL = "motion/corrected_tilt_series.star"


def spectrum_pitch(width: int, pitch_A: float) -> float:
    """Effective real-space sampling recorded for the CTFFIND spectrum.

    The pinned motion runner crops the square frequency grid to the next
    even width at a target of 1.4 Å before resizing the spectrum. The
    subsequent resize preserves the represented frequency interval.
    """
    if pitch_A >= 1.4:
        return pitch_A
    count = math.ceil(width * pitch_A / 1.4)
    return width * pitch_A / (count + count % 2)


class Options(Record):
    """One CPU thread. Exposure, optics and gain are bound by the intake ledger."""

    bfactor: science.Nonnegative = 150.0
    patch_x: Size = 1
    patch_y: Size = 1
    first_frame_sum: Size = 1
    last_frame_sum: int = -1
    group_frames: Size = 1
    bin_factor: int = Field(default=1, ge=1, le=2)
    no_early_binning: bool = False
    dose_weighting: bool = False
    save_noDW: bool = False
    even_odd_split: bool = False
    grouping_for_ps: Size | None = None
    ps_size: Size | None = None
    max_iter: Size = 5
    ccf_downsample: float = Field(default=0.0, ge=0, le=1)
    skip_defect: bool = False
    dose_motionstats_cutoff: science.Nonnegative = 4.0
    preexposure: science.Nonnegative = Field(
        default=0.0,
        description="Additional exposure in e⁻/Å² absent from the supplied ledger. Do not repeat an existing prior.",
    )

    @model_validator(mode="after")
    def _requirements(self) -> Self:
        require(
            self.bfactor > 0 or self.ccf_downsample > 0,
            "automatic CCF downsampling requires a positive B factor",
        )
        require(
            self.last_frame_sum <= 0 or self.last_frame_sum >= self.first_frame_sum,
            "last_frame_sum precedes first_frame_sum",
        )
        require(
            (self.patch_x, self.patch_y) == (1, 1)
            or min(self.patch_x, self.patch_y) >= 3,
            "choose global 1×1 or at least 3×3 local patches",
        )
        require(
            self.group_frames == 1 or self.local,
            "group_frames only affects local patch trajectories",
        )
        require(
            not self.save_noDW or self.dose_weighting,
            "save_noDW requires dose weighting",
        )
        require(
            not self.even_odd_split or self.unweighted,
            "dose-weighted half sums require save_noDW",
        )
        require(
            not self.no_early_binning or (self.bin_factor == 2 and not self.unweighted),
            "RELION 5.1.1 delayed binning corrupts unweighted pixels. Use early binning or a weighted-only 2× result",
        )
        require(
            self.ps_size is None or (self.grouping_for_ps and self.ps_size % 2 == 0),
            "ps_size requires grouped spectra and an even width",
        )
        return self

    @property
    def local(self) -> bool:
        return self.patch_x > 2 and self.patch_y > 2

    @property
    def unweighted(self) -> bool:
        return not self.dose_weighting or self.save_noDW

    @property
    def prescale(self) -> int:
        return 1 if self.no_early_binning else self.bin_factor

    def groups(self, count: int) -> tuple[tuple[int, ...], ...]:
        """One-based retained frame numbers. Distribute the remainder from the end."""
        last = self.last_frame_sum if self.last_frame_sum > 0 else count
        require(last <= count, "requested more frames than the recorded movie contains")
        groups, extra = divmod(last - self.first_frame_sum + 1, self.group_frames)
        require(groups >= 3, "RELION requires at least three frame groups")
        widths = [self.group_frames] * groups
        for i in range(extra):
            widths[-1 - i % (groups - 1)] += 1
        start = self.first_frame_sum
        result = []
        for width in widths:
            result.append(tuple(range(start, start + width)))
            start += width
        return tuple(result)


def orientation(gain: science.Gain) -> tuple[int, int]:
    """Express the intake transpose-then-flip in RELION rotation-then-flip order."""
    require(
        gain.operation == "multiply", "RELION MRC input requires a multiplicative gain"
    )
    if gain.transpose:
        # Rotation 1 is transpose followed by X reversal in stored row order.
        return {
            (False, False): (1, 2),
            (True, False): (1, 0),
            (False, True): (3, 0),
            (True, True): (1, 1),
        }[gain.flip_x, gain.flip_y]
    return {
        (False, False): (0, 0),
        (True, False): (0, 2),
        (False, True): (0, 1),
        (True, True): (2, 0),
    }[gain.flip_x, gain.flip_y]


class Patch(Record):
    """STAR truncates frame labels. Both positions and shifts use original pixels."""

    native_frame: Size
    centre_frame: Positive
    position_px: Pair
    observed_shift_px: Pair


class Model(Record):
    """Correction of a raw sample. +X advances columns and +Y advances file rows."""

    xy: XY
    first_frame: Size
    global_xy_px: tuple[Pair | None, ...]
    fitting_bin: Size
    coefficients: tuple[float, ...]
    patches: tuple[Patch, ...]
    fit_rmsd_px: tuple[science.Nonnegative, science.Nonnegative] | None
    hot_pixels: tuple[tuple[int, int], ...]
    global_iteration_rmsd_px: tuple[science.Nonnegative, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _shape(self) -> Self:
        require(
            len(self.coefficients) == (36 if self.patches else 0)
            and bool(self.patches) == (self.fit_rmsd_px is not None),
            "incomplete RELION local movie model",
        )
        require(
            self.first_frame <= len(self.global_xy_px)
            and self.global_xy_px[self.first_frame - 1] == (0.0, 0.0),
            "expected zero shift at first retained frame",
        )
        return self

    def correction_px(self, frame: int, x: float, y: float) -> Pair:
        """One-based original frame and zero-based original detector coordinates."""
        nx, ny = self.xy
        require(
            type(frame) is int
            and 1 <= frame <= len(self.global_xy_px)
            and 0 <= x < nx
            and 0 <= y < ny,
            "unknown frame or detector coordinate",
        )
        global_xy = self.global_xy_px[frame - 1]
        if global_xy is None:
            raise ValueError("no motion observation for this frame")
        if not self.coefficients:
            return global_xy
        u, v, t = x / nx - 0.5, y / ny - 0.5, frame - self.first_frame
        basis = tuple(
            f * q
            for f in (1.0, u, u * u, v, v * v, u * v)
            for q in (t, t * t, t * t * t)
        )

        def local(start: int) -> float:
            return self.fitting_bin * math.fsum(
                w * c
                for w, c in zip(
                    basis, self.coefficients[start : start + 18], strict=True
                )
            )

        return global_xy[0] + local(0), global_xy[1] + local(18)


class Distance(Record):
    total: science.Nonnegative
    early: science.Nonnegative
    late: science.Nonnegative


class Movie(Record):
    view_id: Name
    model: Model
    groups: tuple[tuple[Size, ...], ...]
    dose_after_e_A2: tuple[Positive, ...]
    native_accum_motion: Distance
    global_path_px: Distance
    global_path_A: Distance
    metadata: Asset
    log: Asset
    unweighted: Asset | None
    dose_weighted: Asset | None
    even: Asset | None
    odd: Asset | None
    amplitude_spectrum: Asset | None


class Result(Record):
    format: Literal["wedge.relion-motion/1"] = "wedge.relion-motion/1"
    operation: Literal["relion.motion"] = KEY
    engine: Literal["RELION 5.1.1 CPU/OpenMP"] = "RELION 5.1.1 CPU/OpenMP"
    options: Options
    calibration: film.Calibration
    dose_per_frame_e_A2: Positive
    gain: science.Gain
    oriented_gain_sha256: Sha
    transformed_gain: Asset | None
    output_xy: XY
    pitch_A: Positive
    series: Asset
    table: Asset
    pdf: Asset
    movies: tuple[Movie, ...]
    definitions: tuple[Name, ...] = (
        "MicrographShiftX/Y are add-to-raw displacements in original detector pixels relative to the first retained frame. Unobserved frames are null. Local model coefficients use the fitting grid.",
        "AccumMotionTotal/Early/Late are preserved as printed. This build labels them Å but sums pixels. Independent global distances use Euclidean step lengths and the original detector pitch.",
        "The early cutoff compares the original frame's end exposure with dose_motionstats_cutoff. Each dose includes the view prior, any additional preexposure and skipped frames.",
        "Split sums are unweighted. Even starts with the first retained frame and odd with the next. The optional CtfPowerSpectrum sums amplitudes of groups before alignment.",
        "Iteration RMSD is in fitting pixels. Patch locations, residual shifts and polynomial fit RMSD use original pixels. Patch times retain fractional centres separately from the truncated STAR labels.",
        "RELION 5.1.1 e7823d2 motioncorr_runner.cpp lines 946–984, 1182–1216, 1408–1503, 1644–1751, 1769–1857 and 2455–2534 define the native measurements.",
    )

    @property
    def view_ids(self) -> tuple[str, ...]:
        return tuple(movie.view_id for movie in self.movies)

    @property
    def assets(self) -> tuple[Asset, ...]:
        items = [self.series, self.table, self.pdf]
        if self.transformed_gain:
            items.append(self.transformed_gain)
        for m in self.movies:
            items.extend(
                a
                for a in (
                    m.log,
                    m.metadata,
                    m.unweighted,
                    m.dose_weighted,
                    m.even,
                    m.odd,
                    m.amplitude_spectrum,
                )
                if a
            )
        return tuple(items)

    @model_validator(mode="after")
    def _coverage(self) -> Self:
        require(
            self.view_ids == tuple(v.id for v in self.calibration.views),
            "missing or reordered movie results",
        )
        opt = self.options
        for view, movie in zip(self.calibration.views, self.movies, strict=True):
            frames = view.frames
            require(
                frames
                and len(movie.model.global_xy_px) == frames
                and movie.groups == opt.groups(frames)
                and bool(movie.model.coefficients) == opt.local
                and bool(movie.unweighted) == opt.unweighted
                and bool(movie.dose_weighted) == opt.dose_weighting
                and bool(movie.odd) == bool(movie.even) == opt.even_odd_split
                and bool(movie.amplitude_spectrum) == bool(opt.grouping_for_ps),
                "incomplete RELION movie products or frame identities",
            )
        return self


def _trajectory(
    data: relion_star.Tables,
    log: str,
    groups: tuple[tuple[int, ...], ...],
    xy: XY,
    count: int,
    options: Options,
) -> Model:
    rows = data.get("global_shift", [])
    require(len(rows) == count, "missing original frame in RELION trajectory")
    selected = tuple(i for group in groups for i in group)
    require(
        f"Frames to be used: {' '.join(map(str, selected))}\n" in log,
        "motion log differs from requested frame interval",
    )
    expected = "| " + " | ".join(" ".join(map(str, g)) for g in groups) + " |"
    require(expected in log, "motion log differs from recorded frame groups")
    shifts: list[Pair | None] = []
    for i, row in enumerate(rows, 1):
        film.check(row, MicrographFrameNumber=i)
        pair = (float(row["MicrographShiftX"]), float(row["MicrographShiftY"]))
        if i in selected:
            require(-9999 not in pair, "unobserved retained frame")
            shifts.append(pair)
        else:
            require(pair == (-9999.0, -9999.0), "shift attached to a discarded frame")
            shifts.append(None)
    coefficients = data.get("local_motion_model", [])
    require(
        len(coefficients) == (36 if options.local else 0),
        "requested RELION motion model unavailable. Check for a global-only fallback",
    )
    for i, row in enumerate(coefficients):
        film.check(row, MotionModelCoeffsIdx=i)
    patches = []
    centres = {int(g[0] + len(g) / 2): g[0] + len(g) / 2 for g in groups}
    for row in data.get("local_shift", []):
        frame = int(row["MicrographFrameNumber"])
        require(frame in centres, "unexpected local motion frame")
        patches.append(
            Patch(
                native_frame=frame,
                centre_frame=centres[frame],
                position_px=(float(row["CoordinateX"]), float(row["CoordinateY"])),
                observed_shift_px=(
                    float(row["MicrographShiftX"]),
                    float(row["MicrographShiftY"]),
                ),
            )
        )
    fit = re.search(r"Polynomial fit RMSD: X = (\S+) px Y = (\S+) px", log)
    if options.local:
        require(
            len(patches) > 18 and fit,
            "missing RELION patch measurements or fit residuals",
        )
        sites = {p.position_px for p in patches}
        require(
            len(sites) <= options.patch_x * options.patch_y
            and len(patches) == len(sites) * len(groups)
            and {(p.position_px, p.native_frame) for p in patches}
            == {(xy, i) for xy in sites for i in centres},
            "incomplete or duplicated patch trajectory",
        )
    hot = tuple(
        (int(float(row["CoordinateX"])), int(float(row["CoordinateY"])))
        for row in data.get("hot_pixels", [])
    )
    require(
        all(0 <= x < xy[0] and 0 <= y < xy[1] for x, y in hot)
        and (
            not hot and "Fixed hot pixels." not in log
            if options.skip_defect
            else f"Detected {len(hot)} hot pixels to be corrected." in log
            and "Fixed hot pixels." in log
        ),
        "hot pixel record differs from the performed correction",
    )
    iterations = re.findall(
        r"Iteration \d+: RMSD = (\S+) px", log.partition("Local alignments:")[0]
    )
    return Model(
        xy=xy,
        first_frame=selected[0],
        global_xy_px=tuple(shifts),
        fitting_bin=options.prescale,
        coefficients=tuple(float(r["MotionModelCoeff"]) for r in coefficients),
        patches=tuple(patches),
        fit_rmsd_px=(float(fit[1]), float(fit[2])) if fit else None,
        hot_pixels=hot,
        global_iteration_rmsd_px=tuple(map(float, iterations)),
    )


def _distances(
    model: Model, doses: tuple[float, ...], cutoff: float, pitch: float
) -> Distance:
    early = late = 0.0
    previous = None
    for current, dose in zip(model.global_xy_px, doses, strict=True):
        if current is None:
            continue
        if previous is not None:
            increment = math.dist(previous, current) * pitch
            if dose <= cutoff:
                early += increment
            else:
                late += increment
        previous = current
    return Distance(total=early + late, early=early, late=late)


@dataclass(frozen=True)
class Plan:
    command: science.Command
    inputs: dict[str, str]
    sources: dict[str, science.Resource]
    controls: dict[str, bytes]
    calibration: film.Calibration
    options: Options
    dose_per_frame_e_A2: float
    gain: science.Gain
    oriented_gain_sha256: str

    @property
    def output_xy(self) -> XY:
        x, y = self.calibration.xy
        return (x // self.options.bin_factor, y // self.options.bin_factor)

    @property
    def pitch_A(self) -> float:
        return self.calibration.pitch_A * self.options.bin_factor

    @property
    def gain_path(self) -> str:
        return "motion/gain.mrc" if any(orientation(self.gain)) else "gain.mrc"

    def _movie(self, folder: Path, view: film.View, row: dict[str, str]) -> Movie:
        c, p = self.calibration, self.options
        stem = "motion/movies/" + view.label
        path = stem + ".star"
        film.check(row, MicrographMetadata=path, MicrographName=stem + ".mrc")
        data = relion_star.read(folder / path)
        general = data.get("general", [])
        n = view.frames
        if not n or len(general) != 1:
            raise ValueError(f"missing movie metadata for {view.id}")
        prior = view.prior_e_A2 + p.preexposure
        film.check(
            general[0],
            ImageSizeX=c.xy[0],
            ImageSizeY=c.xy[1],
            ImageSizeZ=n,
            MicrographMovieName=view.path,
            MicrographGainName=self.gain_path,
            MicrographBinning=float(p.bin_factor),
            MicrographOriginalPixelSize=c.pitch_A,
            MicrographDoseRate=self.dose_per_frame_e_A2,
            MicrographPreExposure=prior,
            Voltage=c.voltage_kV,
            MicrographStartFrame=p.first_frame_sum,
            MotionModelVersion=int(p.local),
        )
        log = film.text(folder, stem + ".log")
        require(
            f"Working on {view.path} with 1 thread(s)." in log,
            "missing actual RELION movie or CPU thread count",
        )
        groups = p.groups(n)
        model = _trajectory(data, log, groups, c.xy, n, p)
        doses = tuple(prior + i * self.dose_per_frame_e_A2 for i in range(1, n + 1))

        def product(label: str, suffix: str, active: bool) -> Asset | None:
            name = stem + suffix + ".mrc"
            if not active:
                require(label not in row, f"unexpected {label} from RELION")
                return None
            film.check(row, **{label: name})
            if label == "CtfPowerSpectrum":
                width = p.ps_size or 512
                pitch = spectrum_pitch(min(c.xy) // p.prescale, c.pitch_A * p.prescale)
                return film.image(folder, name, (width, width), pitch)
            return film.image(folder, name, self.output_xy, self.pitch_A)

        full = film.image(folder, stem + ".mrc", self.output_xy, self.pitch_A)
        saved = product("MicrographNameNoDW", "_noDW", p.save_noDW)
        require(
            ("Written aligned and dose-weighted sum to " + stem + ".mrc" in log)
            == p.dose_weighting
            and ("Written aligned but non-dose weighted sum to " in log)
            == p.unweighted,
            "missing or unexpected RELION dose treatment",
        )
        return Movie(
            view_id=view.id,
            model=model,
            groups=groups,
            dose_after_e_A2=doses,
            native_accum_motion=Distance(
                total=float(row["AccumMotionTotal"]),
                early=float(row["AccumMotionEarly"]),
                late=float(row["AccumMotionLate"]),
            ),
            global_path_px=_distances(model, doses, p.dose_motionstats_cutoff, 1.0),
            global_path_A=_distances(
                model, doses, p.dose_motionstats_cutoff, c.pitch_A
            ),
            metadata=film.asset(folder, path),
            log=film.asset(folder, stem + ".log"),
            unweighted=saved if p.dose_weighting else full,
            dose_weighted=full if p.dose_weighting else None,
            even=product("MicrographNameEven", "_EVN", p.even_odd_split),
            odd=product("MicrographNameOdd", "_ODD", p.even_odd_split),
            amplitude_spectrum=product(
                "CtfPowerSpectrum", "_PS", bool(p.grouping_for_ps)
            ),
        )

    def read(self, directory: Path, log: str) -> Result:
        require(
            "Correcting beam-induced motions using our own implementation" in log
            and "Written: " + GLOBAL in log,
            "missing RELION CPU motion completion",
        )
        rows = self.calibration.output(directory, GLOBAL, self.options.bin_factor)
        gain = None
        if self.gain_path != "gain.mrc":
            gain = film.image(
                directory,
                self.gain_path,
                self.calibration.xy,
                None,
                expected_plane=self.oriented_gain_sha256,
            )
        try:
            movies = tuple(
                self._movie(directory, v, row)
                for v, row in zip(self.calibration.views, rows, strict=True)
            )
        except KeyError as exc:
            raise ValueError(f"missing movie field {exc}") from exc
        return Result(
            options=self.options,
            calibration=self.calibration,
            dose_per_frame_e_A2=self.dose_per_frame_e_A2,
            gain=self.gain,
            oriented_gain_sha256=self.oriented_gain_sha256,
            transformed_gain=gain,
            output_xy=self.output_xy,
            pitch_A=self.pitch_A,
            series=film.asset(directory, GLOBAL),
            table=film.asset(directory, "motion/views.star"),
            pdf=film.pdf(directory, "motion/logfile.pdf"),
            movies=movies,
        )


def _validate(
    m: science.Member, key: str, params: storage.Record
) -> tuple[film.Inputs, Options, float]:
    require(key == KEY, "unknown RELION motion operation")
    p = Options.model_validate(params)
    if not (
        m.stage == "movies"
        and not m.history
        and isinstance(m.acquisition, science.MovieAcquisition)
        and m.acquisition.encoding == "mrc2014-f32"
        and m.acquisition.binning == 1
        and m.gain
        and m.acquisition.oriented_gain_sha256
    ):
        raise ValueError(
            "select original unbinned float32 MRC movies with a calibrated gain"
        )
    job = film.prepare(m, True)
    c = job.calibration
    require(
        all(160 <= n <= 4096 and n % (2 * p.bin_factor) == 0 for n in c.xy)
        and 0.5 <= c.pitch_A <= 4.5,
        "RELION motion requires even output dimensions and calibrated sampling",
    )
    require(
        not p.local
        or min(
            n // p.prescale // patch
            for n, patch in zip(c.xy, (p.patch_x, p.patch_y), strict=True)
        )
        >= 64,
        "motion patches are too small for the working lattice",
    )
    require(
        not p.dose_weighting or c.voltage_kV in (100, 200, 300),
        "dose weighting requires 100, 200 or 300 kV",
    )
    doses: set[float | None] = set()
    for v in m.views:
        if v.id not in m.included:
            continue
        f = v.frames
        if not f or f.group_size != 1 or v.motion is not None:
            raise ValueError(
                "motion requires individual original frames without a prior fit"
            )
        require(
            f.count <= 64 and math.prod(c.xy) * f.count <= 64_000_000,
            "movie exceeds the bounded CPU motion worker profile",
        )
        groups = p.groups(f.count)
        if p.grouping_for_ps:
            require(
                p.grouping_for_ps <= sum(map(len, groups))
                and c.pitch_A * p.prescale >= 1.4
                and (p.ps_size or 512) <= min(c.xy) // p.prescale,
                "grouped spectrum exceeds the retained frames or calibrated Fourier grid",
            )
        doses.update(f.group_dose(i) for i in range(f.count))
    if len(doses) != 1 or None in doses:
        raise ValueError(
            "RELION uses a single dose per frame for all selected movies. Cannot average unknown or unequal exposures"
        )
    dose = doses.pop()
    if dose is None or dose <= 0:
        raise ValueError("RELION requires a positive dose per frame")
    return job, p, dose


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    from . import image_steps

    job, p, dose = _validate(m, key, params)
    _, gain, stamp = image_steps._movie_source(root, m)
    rot, flip = orientation(gain)
    args = p.model_dump(mode="json", exclude_none=True)
    command = film.command(
        relion_options.MOTION,
        o="motion/",
        use_own=True,
        dose_per_frame=dose,
        gainref="gain.mrc",
        gain_rot=rot,
        gain_flip=flip,
        **args,
    )
    return Plan(
        command,
        job.inputs,
        job.sources,
        job.calibration.controls(),
        job.calibration,
        p,
        dose,
        gain,
        stamp,
    )


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    job, p, _ = _validate(m, key, params)
    if any(not r.size for r in job.sources.values()):
        raise ValueError("missing movie or gain size")
    staged = sum(r.size or 0 for r in job.sources.values())
    images = 1 + int(p.save_noDW) + 2 * int(p.even_odd_split)
    pixels = math.prod(job.calibration.xy)
    per_view = images * (1024 + 4 * pixels // p.bin_factor**2)
    if p.grouping_for_ps:
        per_view += 1024 + 4 * (p.ps_size or 512) ** 2
    # Native per-view STAR, text and plots, plus transformed gain and shared PDF.
    retained = (
        (per_view + 4 * film.MIB) * len(job.calibration.views)
        + 16 * film.MIB
        + 4 * pixels
    )
    return retained, staged + retained
