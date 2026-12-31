"""Check each Warp frame fit, keep chronological dose through angle selection."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Literal

from pydantic import Field, JsonValue

from . import (
    sta_devices,
    sta_files,
    sta_jobs,
    sta_native,
    storage,
    warp_frames,
    warp_management,
    warp_native,
)
from . import sta_warp as w
from .capacity import MIB
from .geometry import require
from .measured import Name, Positive, Record, Size
from .recipes import AnalysisRequest


class Frames(Record):
    devices: sta_devices.Request
    motion_grid: w.Field = (1, 1, 3)
    ctf_grid: w.Field = (2, 2, 1)
    motion_low_A: Positive = 500.0
    motion_high_A: Positive = 10.0
    motion_bfactor_A2: float = -500.0
    window: Size = 512
    low_A: Positive = 30.0
    high_A: Positive = 7.0
    min_defocus_um: Positive = 0.5
    max_defocus_um: Positive = 8.0
    fit_phase: bool = False
    use_sum: bool = True


class Quality(Record):
    histograms: Literal[True] = True


class Import(Record):
    reason: Name
    excluded: dict[Name, Name] = {}
    min_intensity: float = Field(default=0.3, ge=0, le=1)
    max_tilt_deg: float = Field(default=90, gt=0, le=90)
    dont_invert: bool = True
    axis_override_deg: float | None = Field(default=None, ge=-180, le=180)


def frames(root: Path, state: w.State, settings: Frames) -> sta_jobs.Step:
    acq = state.acquisition
    cal = acq.calibration
    require(cal.voltage_kV.is_integer(), "Warp frame fitting requires integral kV")
    params = w.settings(
        "fs_motion_and_ctf",
        settings=w.FRAME,
        **w.worker_arguments(),
        m_grid=list(settings.motion_grid),
        c_grid=list(settings.ctf_grid),
        m_range_min=settings.motion_low_A,
        m_range_max=settings.motion_high_A,
        m_bfac=settings.motion_bfactor_A2,
        c_window=settings.window,
        c_range_min=settings.low_A,
        c_range_max=settings.high_A,
        c_defocus_min=settings.min_defocus_um,
        c_defocus_max=settings.max_defocus_um,
        c_voltage=int(cal.voltage_kV),
        c_cs=cal.spherical_aberration_mm,
        c_amplitude=cal.amplitude_contrast,
        c_fit_phase=settings.fit_phase,
        c_use_sum=settings.use_sum,
        out_averages=True,
        out_average_halves=True,
    )
    names = [w.FRAME, *acq.by_movie()]
    if acq.gain:
        names.append(acq.gain)
    plans = {
        e.name: warp_frames.plan(
            warp_frames.FrameSpec(
                name=Path(e.name).name,
                xy=acq.grid_xy,
                frames=e.frames,
                pitch_A=cal.pitch_A,
                exposure_e_A2=cal.dose_e_A2,
                prior_e_A2=e.prior_e_A2,
                gain=acq.gain,
                gain_flip_y=acq.gain_flip_y,
            ),
            params,
        )
        for e in acq.exposures
    }
    require(
        len({p.spec.stem for p in plans.values()}) == len(plans),
        "repeated Warp movie stem",
    )
    launch = w.compile_call(params, settings.devices, len(plans))

    def run(work: sta_files.Work) -> w.State:
        w.bind(work, state, names)
        launch.run(work)
        w.finish(work)
        quality: dict[str, dict[str, JsonValue]] = {}
        for key, plan in plans.items():
            work.ctx.check()
            report = warp_frames.read(work.path, plan)
            if not report.motion or not report.optics or not report.exports:
                raise ValueError(f"incomplete frame motion or CTF for {key}")
            paths = w.frame_paths(key, image=True, halves=True)
            median = warp_management._median(
                work.path / paths[1], acq.grid_xy, cal.pitch_A
            )
            quality[key] = dict(
                motion_mean_A=report.motion.early_mean_A,
                center_track_A=[list(pair) for pair in report.motion.track_A()],
                fit=report.optics.estimate.model_dump(mode="json"),
                defocus_grid_um=report.optics.defocus_um.model_dump(mode="json"),
                resolution_A=report.optics.spectrum.resolution_A,
                ctf_source=report.optics.input_kind,
                split_peak=report.exports.parity_peak,
                split_rms=report.exports.parity_rms,
                median=median,
            )
            w.capture_xml(work, paths[0], "movies")
            work.collect(paths[1], "view")
            work.collect(paths[2], "odd")
            work.collect(paths[3], "even")
            work.collect(f"proc/powerspectrum/{plan.spec.stem}.mrc", "power")
            if report.motion.samples:
                work.collect(report.motion.samples.path, "motion")
        for name in [
            "proc/processed_items.json",
            "proc/align_and_ctf_frameseries.settings",
        ]:
            work.collect(name, "metadata")
        return state.advance(
            work, "frame-motion-ctf", ("warp-quality",), settings, quality=quality
        )

    size = math.prod(acq.grid_xy)
    memory = max(2304 * MIB, 768 * MIB + size * (32 + 8 * acq.exposures[0].frames))
    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, names),
            effective=params.parameters,
            movies=len(plans),
            applied=list(state.history),
            gain=acq.gain,
            flip_y=acq.gain_flip_y,
            exposure_e_A2=cal.dose_e_A2,
            next=["warp-quality"],
        ),
        [launch],
        run,
        retained=len(plans) * (6 * size + 6 * MIB),
        scratch=1024 * MIB,
        memory=memory,
    )


def histograms(root: Path, state: w.State, spec: Quality) -> sta_jobs.Step:
    names = [w.FRAME, *(w.frame_paths(x)[0] for x in state.quality)]
    action = w.compile_call(
        w.settings(
            "filter_quality", settings=w.FRAME, histograms=True, input_norawdata=True
        )
    )

    def run(work: sta_files.Work) -> w.State:
        w.bind(work, state, names)
        log = action.run(work)
        n = len(state.quality)
        for heading in ("Defocus (", "CTF resolution (", "Motion in first"):
            require(heading in log, f"missing Warp histogram {heading}")
            text = log.split(heading, 1)[1]
            counts = re.findall(
                r"(?m)^\s*-?[0-9.]+\s+-\s+-?[0-9.]+\s*:\s*[█ ]*\s(\d+)\s*$", text
            )
            require(
                len(counts) >= 17 and sum(map(int, counts[:17])) == n,
                "incomplete Warp quality histogram",
            )
        result = "Reports/" + work.revision + "/histograms.txt"
        out = work.path / result
        out.parent.mkdir(parents=True)
        out.write_text(log)
        work.collect(result, "diagnostic")
        return state.advance(work, "review-frame-fits", ("warp-import",), spec)

    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, names),
            quality=state.quality,
            next=["warp-import"],
        ),
        [action],
        run,
        retained=2 * MIB,
        memory=512 * MIB,
    )


def select(state: w.State, spec: Import) -> tuple[list[str], dict[str, str]]:
    """The native intensity rule expands from the brightest near-zero tilt."""
    source = state.acquisition.by_movie()
    excluded = spec.excluded.copy()
    require(
        excluded.keys() <= source.keys(), "unknown movie in the manual exclusion list"
    )
    for key, e in source.items():
        if abs(e.angle_deg) > spec.max_tilt_deg + 0.05:
            excluded.setdefault(key, "above the maximum absolute tilt")
    angles = sorted(source.keys() - excluded.keys(), key=lambda n: source[n].angle_deg)
    require(len(angles) >= 3, "need at least three tilts")

    def median(key: str) -> float:
        return warp_native.number(state.quality[key]["median"])

    near = sorted(angles, key=lambda key: abs(source[key].angle_deg))[:10]
    zero = max(near, key=median)
    centre = angles.index(zero)
    require(median(zero) > 0, "invalid zero-tilt intensity")
    for indices in (range(centre - 1, -1, -1), range(centre + 1, len(angles))):
        stop = False
        for i in indices:
            key = angles[i]
            floor = (
                spec.min_intensity
                * math.cos(math.radians(source[key].angle_deg))
                * median(zero)
                * 0.999
            )
            if stop:
                excluded[key] = "beyond intensity cutoff"
            elif median(key) < floor:
                excluded[key] = "below intensity cutoff"
                stop = True
    accepted = [key for key in angles if key not in excluded]
    require(len(accepted) >= 3, "intensity review left fewer than three tilts")
    return accepted, excluded


def import_tilts(root: Path, state: w.State, spec: Import) -> sta_jobs.Step:
    acq = state.acquisition
    names = [acq.mdoc]
    for key in state.quality:
        names.extend(w.frame_paths(key, image=True))
    accepted, excluded = select(state, spec)
    params: dict[str, JsonValue] = {}
    axis = spec.axis_override_deg
    if axis is None:
        match = re.search(
            r"Tilt axis angle\s*=\s*([+0-9.eE-]+)", acq.reported_axis or ""
        )
        if not match:
            raise ValueError("no reported MDOC axis, specify the override in degrees")
        axis = warp_native.number(match[1])
    else:
        params["override_axis"] = axis
    action = w.compile_call(
        w.settings(
            "ts_import",
            frameseries="proc",
            mdocs="mdoc",
            output="tomostar",
            tilt_exposure=acq.calibration.dose_e_A2,
            dont_invert=spec.dont_invert,
            min_intensity=spec.min_intensity,
            max_tilt=spec.max_tilt_deg,
            min_ntilts=3,
            **params,
        )
    )
    source = acq.by_movie()

    def run(work: sta_files.Work) -> w.State:
        w.bind(work, state, names)
        for key in spec.excluded:
            path = work.path / w.frame_paths(key)[0]
            data = path.read_bytes()
            require(
                data.count(b'UnselectManual="null"') == 1, "ambiguous Warp selection"
            )
            path.write_bytes(
                data.replace(b'UnselectManual="null"', b'UnselectManual="True"')
            )
        action.run(work)
        columns, rows = warp_management._table(work.path / state.tomostar)
        require(
            columns == warp_management._COLUMNS and len(rows) == len(accepted),
            "TOMOSTAR count or columns disagree with the reviewed series",
        )
        quality = {k: v.copy() for k, v in state.quality.items()}
        for key, row in zip(accepted, rows, strict=True):
            e = source[key]
            require(
                row[0] == "../proc/" + Path(key).name,
                "wrong TOMOSTAR movie identity or sorting",
            )
            expected = [
                e.angle_deg * (1 if spec.dont_invert else -1),
                axis,
                e.prior_e_A2,
                warp_native.number(quality[key]["median"]),
                0,
            ]
            for label, x, y, t in zip(
                columns[1:],
                expected,
                row[1:],
                (0.0051, 0.00051, 1.0e-5, 0.00051, 0.00051),
                strict=True,
            ):
                require(
                    abs(x - warp_native.number(y)) <= t, f"unexpected {label} for {key}"
                )
            quality[key]["tomostar"] = dict(zip(columns, row, strict=True))
        for key in spec.excluded:
            work.collect(w.frame_paths(key)[0], "metadata")
        work.collect(state.tomostar, "table")
        return state.advance(
            work,
            "tilt-import",
            ("warp-align",),
            spec,
            order=tuple(accepted),
            enabled=(True,) * len(accepted),
            quality=quality,
            excluded=excluded,
            decisions={"tilts": spec.model_dump(mode="json")},
        )

    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, names),
            accepted=accepted,
            excluded=excluded,
            axis_deg=axis,
            quality=state.quality,
            next=["warp-align"],
        ),
        [action],
        run,
        retained=8 * MIB,
        scratch=128 * MIB,
        memory=1024 * MIB,
    )


def prepare(root: Path, req: AnalysisRequest, state: w.State) -> sta_jobs.Step:
    data = storage.encode(req.settings)
    if req.operation == "warp-frames":
        return frames(root, state, Frames.model_validate_json(data))
    if req.operation == "warp-quality":
        return histograms(root, state, Quality.model_validate_json(data))
    return import_tilts(root, state, Import.model_validate_json(data))
