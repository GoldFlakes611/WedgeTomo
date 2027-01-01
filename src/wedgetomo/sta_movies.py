"""Explicit SerialEM acquisition and the native RELION tomography movie jobs."""

from __future__ import annotations

import importlib
import struct
from pathlib import Path, PureWindowsPath
from typing import Literal

from pydantic import Field, JsonValue

from . import (
    mdoc,
    particles,
    relion_movie,
    relion_options,
    relion_star,
    sta_files,
    sta_jobs,
    sta_native,
    storage,
)
from . import science as s
from .capacity import MIB
from .geometry import require
from .measured import XY, Name, Positive, Record, Sha, Size
from .recipes import AnalysisRequest, Recipe


class Input(Record):
    path: Name
    sha256: Sha

    def source(self) -> Path:
        location = Path(self.path)
        require(
            location.is_absolute() and storage.regular(location),
            f"missing input {self.path}",
        )
        return location


class Calibration(Record):
    pitch_A: Positive
    axis_deg: float = Field(ge=-180, le=180)
    dose_e_A2: Positive
    voltage_kV: Positive
    spherical_aberration_mm: s.Nonnegative
    amplitude_contrast: s.Fraction
    defocus_hand: Literal[-1, 1] | None
    evidence: Name


class Acquisition(Record):
    mdoc: Input
    movies: tuple[Input, ...] = Field(min_length=1)
    gain: Input | None = None
    gain_flip_y: bool = False
    calibration: Calibration


class Exposure(Record):
    section: s.Index0
    name: Name
    frames: Size
    angle_deg: float
    acquired: Name
    prior_e_A2: s.Nonnegative
    defocus_um: float | None


class Series(Record):
    calibration: Calibration
    mdoc: Name
    grid_xy: XY
    exposures: tuple[Exposure, ...]
    reported_pitch_A: Positive
    reported_axis: Name | None
    gain: Name | None = None
    gain_flip_y: bool = False

    def by_movie(self) -> dict[str, Exposure]:
        return {e.name: e for e in self.exposures}


def _dimensions(path: Path) -> tuple[int, int, int]:
    if path.suffix == ".mrc":
        with path.open("rb") as stream:
            header = stream.read(1024)
        require(len(header) == 1024, "truncated MRC input")
        x, y, z, mode = struct.unpack_from("<4i", header)
        extension = struct.unpack_from("<i", header, 92)[0]
        require(
            mode in (0, 1, 2, 6) and min(x, y, z) > 0 and extension >= 0,
            "unsupported MRC movie",
        )
        require(
            path.stat().st_size
            == 1024 + extension + x * y * z * {0: 1, 1: 2, 2: 4, 6: 2}[mode],
            f"truncated or inconsistent MRC {path.name}",
        )
        return x, y, z
    require(path.suffix in (".tif", ".tiff"), "expected MRC or TIFF frames")
    try:
        tif = importlib.import_module("tifffile")
    except ImportError as exc:
        raise ValueError("install the detectors extra to inspect TIFF movies") from exc
    with tif.TiffFile(path) as stack:
        require(len(stack.pages) > 0, "empty TIFF movie")
        shape = stack.pages[0].shape
        require(
            len(shape) == 2 and all(page.shape == shape for page in stack.pages),
            "inconsistent TIFF frames",
        )
        size = path.stat().st_size
        require(
            all(
                o + n <= size
                for page in stack.pages
                for o, n in zip(page.dataoffsets, page.databytecounts, strict=True)
            ),
            f"incomplete TIFF movie {path.name}",
        )
        return int(shape[1]), int(shape[0]), len(stack.pages)


def read(data: Acquisition, series: str) -> Series:
    doc = data.mdoc.source()
    require(storage.digest(doc) == data.mdoc.sha256, "changed MDOC")
    header, titles, blocks = mdoc._blocks(doc)
    require(
        doc.name.split(".")[0] == series
        and PureWindowsPath(header["ImageFile"]).stem == series,
        "MDOC and series disagree",
    )
    paths = {m.source().name: m.source() for m in data.movies}
    require(len(paths) == len(data.movies) == len(blocks), "missing or duplicate movie")
    shape = None
    ordered = sorted(enumerate(blocks), key=lambda kv: mdoc._date(kv[1]["DateTime"]))
    exposures: list[Exposure] = []
    for k, (section, block) in enumerate(ordered):
        movie = PureWindowsPath(block["SubFramePath"]).name
        require(
            movie in paths, f"no unique selected movie for section {section} ({movie})"
        )
        size = _dimensions(paths.pop(movie))
        if shape is None:
            shape = size
        require(
            size == shape and int(block["NumSubFrames"]) == size[-1],
            f"frame mismatch at {movie}",
        )
        exposures.append(
            Exposure(
                name="frames/" + movie,
                section=section,
                frames=size[-1],
                angle_deg=float(block["TiltAngle"]),
                acquired=mdoc._date(block["DateTime"]),
                prior_e_A2=k * data.calibration.dose_e_A2,
                defocus_um=float(block["TargetDefocus"])
                if "TargetDefocus" in block
                else None,
            )
        )
    if not shape or len({e.acquired for e in exposures}) != len(exposures):
        raise ValueError("unknown or ambiguous acquisition order")
    if data.gain:
        require(
            _dimensions(data.gain.source()) == (*shape[:2], 1),
            "gain and movie dimensions disagree",
        )
    else:
        require(not data.gain_flip_y, "gain flip without a gain")
    return Series(
        calibration=data.calibration,
        mdoc="mdoc/" + doc.name,
        grid_xy=(shape[0], shape[1]),
        exposures=tuple(exposures),
        reported_pitch_A=float(header["PixelSpacing"]),
        reported_axis=next(
            (title for title in titles if "Tilt axis angle" in title), None
        ),
        gain="gain/" + data.gain.source().name if data.gain else None,
        gain_flip_y=data.gain_flip_y,
    )


def stage(work: sta_files.Work, data: Acquisition, series: Series) -> None:
    work.external(
        series.mdoc, data.mdoc.source(), "mdoc", data.mdoc.sha256, writable=True
    )
    for inp in data.movies:
        source = inp.source()
        work.external("frames/" + source.name, source, "movie", inp.sha256)
    if data.gain and series.gain:
        work.external(
            series.gain, data.gain.source(), "gain", data.gain.sha256, writable=True
        )


class State(Record):
    format: Literal["wedge.relion-series/1"] = "wedge.relion-series/1"
    series: Name
    acquisition: Series
    table: Name
    tree: sta_files.Tree
    history: tuple[Name, ...]
    pitch_A: Positive
    view_grid_xy: XY | None = None
    excluded: dict[Name, Name] = {}
    quality: dict[Name, dict[Name, JsonValue]] = {}
    parameters: dict[Name, JsonValue] = {}
    maps: dict[Name, JsonValue] = {}
    frame: particles.Frame | None = None
    next_operations: tuple[Name, ...]


def tables(
    folder: Path, table: str, series: str
) -> tuple[dict[str, str], str, list[dict[str, str]]]:
    cfg = relion_star.parse((folder / sta_files.relative(table)).read_bytes())
    require(
        "global" in cfg and len(cfg["global"]) == 1, "expected one global RELION series"
    )
    row = cfg["global"][0]
    relion_movie.check(row, TomoName=series)
    name = sta_files.relative(row["TomoTiltSeriesStarFile"])
    local = relion_star.parse((folder / name).read_bytes())
    require(series in local and local[series], "missing RELION views")
    return row, name, local[series]


def _import(c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    require(not c.pins, "start the movie series at an acquisition")
    data = Acquisition.model_validate_json(storage.encode(req.settings))
    series = read(data, req.series)
    cal = series.calibration
    require(
        data.gain is None
        and cal.defocus_hand is not None
        and all(e.name.endswith(".mrc") for e in series.exposures),
        "RELION acquisition requires corrected detector gain, explicit defocus hand and MRC movies",
    )
    cmd = sta_native.manager(
        relion_options.IMPORT,
        {
            "tilt-image-movie-pattern": "frames/*.mrc",
            "mdoc-file-pattern": series.mdoc,
            "output-directory": "Import",
            "nominal-tilt-axis-angle": cal.axis_deg,
            "nominal-pixel-size": cal.pitch_A,
            "voltage": cal.voltage_kV,
            "spherical-aberration": cal.spherical_aberration_mm,
            "amplitude-contrast": cal.amplitude_contrast,
            "optics-group-name": req.series,
            "invert-defocus-handedness": cal.defocus_hand == -1,
            "dose-per-tilt-image": cal.dose_e_A2,
        },
    )
    launch = sta_native.relion(cmd)

    def run(work: sta_files.Work) -> State:
        stage(work, data, series)
        launch.run(work)
        table = "Import/tilt_series.star"
        row, name, views = tables(work.path, table, req.series)
        relion_movie.check(
            row,
            Voltage=cal.voltage_kV,
            SphericalAberration=cal.spherical_aberration_mm,
            AmplitudeContrast=cal.amplitude_contrast,
            MicrographOriginalPixelSize=cal.pitch_A,
            TomoHand=int(cal.defocus_hand or 0),
            OpticsGroupName=req.series,
        )
        for e, view in zip(series.exposures, views, strict=True):
            relion_movie.check(
                view,
                MicrographMovieName=e.name,
                TomoTiltMovieFrameCount=e.frames,
                TomoNominalStageTiltAngle=e.angle_deg,
                TomoNominalTiltAxisAngle=cal.axis_deg,
                MicrographPreExposure=e.prior_e_A2,
            )
            if e.defocus_um is not None:
                relion_movie.check(view, TomoNominalDefocus=e.defocus_um)
        for field in (table, name):
            work.collect(field, "table")
        return State(
            series=req.series,
            acquisition=series,
            table=table,
            tree=work.tree,
            history=("import",),
            pitch_A=cal.pitch_A,
            next_operations=("relion-motion",),
        )

    return sta_native.step(
        {"acquisition": series.model_dump(mode="json"), "next": ["relion-motion"]},
        [launch],
        run,
        retained=4 * MIB,
        memory=600 * MIB,
        effective=(
            s.Setting(name="raw_pitch", value=cal.pitch_A, unit="A/px"),
            s.Setting(name="exposure", value=cal.dose_e_A2, unit="e-/A^2"),
        ),
    )


def parent(root: Path, c: Recipe, req: AnalysisRequest) -> State:
    require(c.pins.keys() == {"series"}, "pin one RELION series")
    item = sta_jobs.inspect(root, c.pins["series"], req.series)
    state = State.model_validate_json(storage.encode(item.result))
    require(
        req.operation in state.next_operations,
        f"{req.operation} is incompatible with applied steps {state.history}, choose {state.next_operations}",
    )
    return state


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    if req.operation == "relion-import":
        return _import(c, req)
    if req.operation == "relion-motion":
        return motion(root, parent(root, c, req), req)
    raise ValueError("unknown motion step")


def motion(root: Path, state: State, req: AnalysisRequest) -> sta_jobs.Step:
    import math

    from . import relion_motion

    cfg = relion_motion.Options.model_validate_json(storage.encode(req.settings))
    acq = state.acquisition
    frame_count = acq.exposures[0].frames
    groups = cfg.groups(frame_count)
    require(
        cfg.first_frame_sum == 1
        and (cfg.last_frame_sum <= 0 or cfg.last_frame_sum == frame_count)
        and cfg.preexposure == 0
        and not cfg.dose_weighting
        and cfg.even_odd_split,
        "use all frames with the original dose history, unweighted averages and disjoint halves",
    )
    require(
        cfg.grouping_for_ps is None or cfg.grouping_for_ps <= frame_count,
        "invalid spectrum grouping",
    )
    x, y = acq.grid_xy
    require(
        all(n % (2 * cfg.bin_factor) == 0 for n in (x, y)),
        "motion binning needs even output dimensions",
    )
    output = (x // cfg.bin_factor, y // cfg.bin_factor)
    pitch = state.pitch_A * cfg.bin_factor
    dose = acq.calibration.dose_e_A2 / frame_count
    cmd = relion_movie.command(
        relion_options.MOTION,
        i=state.table,
        o="Motion/",
        use_own=True,
        dose_per_frame=dose,
        **cfg.model_dump(mode="json", exclude_none=True),
    )
    launch = sta_native.relion(cmd, delegates=("gs",))
    stems = {
        "Motion/" + str(Path(e.name).with_suffix("")).replace(".", "_")
        for e in acq.exposures
    }
    require(len(stems) == len(acq.exposures), "movie names collide in RELION")
    size = (3 * 4 * math.prod(output) + 5 * MIB) * len(acq.exposures)
    ps = cfg.ps_size or 512
    if cfg.grouping_for_ps:
        size += 4 * ps * ps * len(acq.exposures)
    settings = cfg.model_dump(mode="json")
    spectrum_A = relion_motion.spectrum_pitch(
        min(x, y) // cfg.prescale, state.pitch_A * cfg.prescale
    )
    if cfg.grouping_for_ps:
        require(ps <= min(x, y) // cfg.prescale, "spectrum exceeds movie grid")
        settings["spectrum_A"] = spectrum_A

    def run(work: sta_files.Work) -> State:
        work.bind(
            state.tree,
            copies=[n for n, f in state.tree.files.items() if f.kind == "table"],
        )
        log = launch.run(work)
        table = "Motion/corrected_tilt_series.star"
        require(
            "Correcting beam-induced motions using our own implementation" in log
            and "Written: " + table in log,
            "missing native CPU motion completion",
        )
        row, name, views = tables(work.path, table, state.series)
        relion_movie.check(
            row,
            TomoTiltSeriesPixelSize=pitch,
            MicrographOriginalPixelSize=state.pitch_A,
        )
        quality: dict[str, dict[str, JsonValue]] = {}
        for e, view in zip(acq.exposures, views, strict=True):
            stem = "Motion/" + str(Path(e.name).with_suffix("")).replace(".", "_")
            relion_movie.check(
                view,
                MicrographName=stem + ".mrc",
                MicrographMetadata=stem + ".star",
                MicrographPreExposure=e.prior_e_A2,
                TomoNominalStageTiltAngle=e.angle_deg,
            )
            data = relion_star.read(work.path / (stem + ".star"))
            relion_movie.check(
                data["general"][0],
                ImageSizeX=x,
                ImageSizeY=y,
                ImageSizeZ=e.frames,
                MicrographMovieName=e.name,
                MicrographBinning=float(cfg.bin_factor),
                MicrographOriginalPixelSize=state.pitch_A,
                MicrographDoseRate=dose,
                MicrographPreExposure=e.prior_e_A2,
                Voltage=acq.calibration.voltage_kV,
                MotionModelVersion=int(cfg.local),
            )
            report = relion_movie.text(work.path, stem + ".log")
            require(
                f"Working on {e.name} with 1 thread(s)." in report
                and "Written aligned but non-dose weighted sum to " in report,
                "missing native unweighted movie evidence",
            )
            model = relion_motion._trajectory(
                data, report, groups, acq.grid_xy, e.frames, cfg
            )
            work.collect(stem + ".star", "motion")
            work.collect(stem + ".log", "diagnostic")
            quality[e.name] = {
                "global_xy_px": model.model_dump(mode="json")["global_xy_px"],
                "total_motion_A": float(view["AccumMotionTotal"]),
            }
            planes: list[tuple[str, str, sta_files.Kind]] = [
                ("MicrographName", "", "view"),
                ("MicrographNameEven", "_EVN", "even"),
                ("MicrographNameOdd", "_ODD", "odd"),
            ]
            if cfg.grouping_for_ps:
                planes.append(("CtfPowerSpectrum", "_PS", "power"))
            flat_products: list[JsonValue] = []
            for key, suffix, kind in planes:
                image = stem + suffix + ".mrc"
                relion_movie.check(view, **{key: image})
                _, flat = relion_movie.inspect_image(
                    work.path,
                    image,
                    (ps, ps) if kind == "power" else output,
                    spectrum_A if kind == "power" else pitch,
                )
                if flat:
                    flat_products.append(kind)
                work.collect(image, kind)
            if flat_products:
                # A grid bar can obscure a real exposure. Keep its dose and
                # diagnostics, but never use an empty split in reconstruction.
                quality[e.name]["flat_products"] = flat_products
                quality[e.name]["exclusion_required"] = True
        for text in (table, name):
            work.collect(text, "table")
        if (work.path / "Motion/logfile.pdf").is_file():
            work.collect("Motion/logfile.pdf", "diagnostic")
        return State(
            series=state.series,
            acquisition=acq,
            table=table,
            tree=work.tree,
            pitch_A=pitch,
            history=(*state.history, "motion"),
            quality=quality,
            parameters=settings,
            next_operations=("relion-ctf",),
        )

    # One movie at a time. Bound by the detector frame, the binned movie
    # and simultaneous alignment, half-sum and Fourier buffers.
    memory = 384 * MIB + 5 * 4 * x * y + (frame_count * 2 + 24) * 4 * math.prod(output)
    return sta_native.step(
        {
            "blocked": state.tree.preview(root),
            "movie_count": len(acq.exposures),
            "frame_groups": [list(g) for g in groups],
            "effective": settings,
            "output_xy": list(output),
            "pitch_A": pitch,
            "dose_per_frame_e_A2": dose,
            "applied": list(state.history),
            "next": ["relion-ctf"],
        },
        [launch],
        run,
        retained=size,
        scratch=512 * MIB,
        memory=memory,
        effective=(
            s.Setting(name="output_pitch", value=pitch, unit="A/px"),
            s.Setting(name="frame_exposure", value=dose, unit="e-/A^2"),
        ),
    )
