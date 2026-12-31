"""WarpTools patch alignment, CTF hand decision and tomogram reconstruction."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import replace
from pathlib import Path

import mrcfile
import numpy as np
from pydantic import Field, JsonValue

from . import (
    particles,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_native,
    storage,
    warp_etomo_env,
    warp_native,
    warp_optics,
)
from . import science as s
from . import sta_warp as w
from . import warp_geometry as geom
from .capacity import MIB
from .geometry import require
from .measured import Name, Positive, Record, Size
from .recipes import AnalysisRequest


class Align(Record):
    devices: sta_devices.Request
    pitch_A: Positive = 10.0
    patch_size_A: Positive = 500.0
    initial_axis_deg: float = Field(ge=-180, le=180)
    min_fov: float = Field(default=0.0, ge=0, le=1)


class CheckHand(Record):
    pass


class Hand(Record):
    flip: bool
    reason: Name


class Ctf(Record):
    devices: sta_devices.Request
    bin_times: int = Field(default=0, ge=0, le=3)
    low_A: Positive = 30.0
    high_A: Positive = 7.0
    min_defocus_um: Positive = 0.5
    max_defocus_um: Positive = 8.0
    window: Size = 512
    fit_phase: bool = False


class Reconstruct(Record):
    devices: sta_devices.Request
    pitch_A: Positive = 10.0
    subvolume_size: Size = 64
    subvolume_padding: Size = 3
    invert: bool = True
    normalize: bool = True
    keep_full_voxels: bool = False


def source(
    state: w.State,
    *,
    images: bool = False,
    aligned: bool = True,
    first_average: bool = False,
) -> list[str]:
    files = [w.TILT, state.tomostar]
    if images:
        # LoadMovieData opens the first raw header to scale the averages.
        files.append(state.order[0])
    elif first_average:
        # LoadMovieSizes reads the detector grid from the first TOMOSTAR
        # average, even when the matcher only uses pixels from the volume.
        files.append(w.frame_paths(state.order[0], image=True)[1])
    if aligned:
        files.append(state.xml)
    if state.acquisition.gain:
        files.append(state.acquisition.gain)
    for name in state.order:
        files.extend(w.frame_paths(name, image=images))
    return files


def read_geometry(
    work: sta_files.Work, state: w.State, *, optics: bool = False
) -> geom.Geometry:
    """Join the native geometry to actual input plane IDs, including disabled rows."""
    acq = state.acquisition
    known = acq.by_movie()
    exposures = list(known)
    sources = []
    for key in state.order:
        metadata = state.quality[key]["tomostar"]
        if not isinstance(metadata, dict):
            raise ValueError("missing tomostar association")
        sources.append(
            geom.Binding(
                id=key,
                name=str(metadata["wrpMovieName"]),
                source_section=known[key].section,
                acquisition=exposures.index(key),
                nominal_deg=warp_native.number(metadata["wrpAngleTilt"]),
                axis_deg=warp_native.number(metadata["wrpAxisAngle"]),
                prior_e_A2=known[key].prior_e_A2,
                dose_e_A2=acq.calibration.dose_e_A2,
                plane_sha256=state.tree.need(
                    w.frame_paths(key, image=True)[1], "view"
                ).sha256,
            )
        )
    return geom.read(
        (work.path / state.xml).read_bytes(),
        tuple(sources),
        acq.calibration.pitch_A,
        optics=optics,
    )


def same_geometry(
    before: geom.Geometry | None, after: geom.Geometry, *, hand: bool = True
) -> None:
    require(
        before
        and before.level_deg == after.level_deg
        and (not hand or before.inverted == after.inverted),
        "unexpected change of Warp specimen level or optical hand",
    )
    assert before
    for a, b in zip(before.rows, after.rows, strict=True):
        require(
            a.source == b.source
            and a.enabled == b.enabled
            and math.dist(a.offset_A, b.offset_A) <= 0.0005
            and abs(a.axis_deg - b.axis_deg) <= 0.00005
            and abs(a.tilt_deg - b.tilt_deg) <= 0.00005,
            "Warp geometry changed outside alignment",
        )


def align(root: Path, state: w.State, spec: Align) -> sta_jobs.Step:
    require(
        spec.pitch_A >= state.acquisition.calibration.pitch_A
        and spec.patch_size_A >= spec.pitch_A,
        "invalid tilt stack or patch sampling",
    )
    files = source(state, images=True, aligned=False)
    cmd = w.compile_call(
        w.settings(
            "ts_etomo_patches",
            settings=w.TILT,
            angpix=spec.pitch_A,
            initial_axis=spec.initial_axis_deg,
            patch_size=spec.patch_size_A,
            min_fov=spec.min_fov,
            **w.worker_arguments(),
        ),
        spec.devices,
    )
    runtime = warp_etomo_env.discover(
        {**os.environ, "WEDGE_ETOMO_IMOD": sta_native.variable("WEDGE_STA_IMOD")}
    )
    warp_etomo_env._required(runtime)
    dep = tuple(
        s.Build(
            name=k,
            version="5.1.12",
            sha256=storage.digest(Path(runtime.imod_dir) / "bin" / k),
        )
        for k in ("batchruntomo", "submfg", "etomo.jar")
    )
    cmd = replace(cmd, builds=(*cmd.builds, *dep))

    def run(work: sta_files.Work) -> w.State:
        w.bind(work, state, files)
        etomo = work.path / "etomo"
        env = warp_etomo_env.setup(
            etomo, work.path, runtime, cmd.env["PATH"], stem=state.series, sta=True
        )
        work.command({**cmd.env, **env})
        w.finish(work)
        calls = etomo / "calls"
        for i, name in enumerate(("batchruntomo", "submfg"), 1):
            folder = calls / f"{i:02}-{name}"
            report = json.loads((folder / "after.json").read_bytes())
            require(report["returncode"] == 0, f"IMOD {name} did not complete")
        adoc = (calls / "01-batchruntomo" / "directive.adoc").read_text()
        values = {
            k.strip(): v.strip()
            for line in adoc.splitlines()
            if "=" in line
            for k, v in [line.split("=", 1)]
        }
        side = int(spec.patch_size_A / spec.pitch_A)
        require(
            values["comparam.xcorr_pt.tiltxcorr.SizeOfPatchesXandY"] == f"{side},{side}"
            and abs(float(values["setupset.copyarg.rotation"]) - spec.initial_axis_deg)
            < 1e-5
            and abs(float(values["setupset.copyarg.pixel"]) - spec.pitch_A / 10) < 1e-5,
            "unexpected IMOD patch, axis or sampling",
        )
        folder = work.path / "tilt/tiltstack" / state.series
        stem = state.series
        log = (folder / "align.log").read_text(errors="replace")
        residuals = re.findall(
            r"Residual error mean and sd:\s+([.0-9Ee+-]+)\s+([.0-9Ee+-]+)\s+nm", log
        )
        require(residuals, "IMOD did not report a residual fit in nm")
        model = read_geometry(work, state)
        geom.check_import(
            model,
            (folder / (stem + ".xf")).read_bytes(),
            (folder / (stem + ".tlt")).read_bytes(),
            alignment_pitch_A=spec.pitch_A,
            min_fov=spec.min_fov,
        )
        require(
            len(model.active) >= 3, "too few active projections after Warp alignment"
        )
        for path in sorted(calls.rglob("*")):
            if path.is_file():
                work.collect(
                    f"Reports/{work.revision}/imod/" + str(path.relative_to(calls)),
                    "diagnostic",
                    path=path,
                )
        for ext in ("xf", "tlt", "rawtlt", "st"):
            name = str((folder / (stem + "." + ext)).relative_to(work.path))
            work.collect(name, "aligned" if ext != "st" else "intermediate")
        w.capture_xml(work, state.xml, "tomostar", "aligned")
        result: dict[str, JsonValue] = {
            **state.decisions,
            "alignment": dict(
                settings=spec.model_dump(mode="json"),
                mean_residual_nm=float(residuals[-1][0]),
                sd_residual_nm=float(residuals[-1][1]),
            ),
        }
        return state.advance(
            work,
            "IMOD patches",
            ("warp-check-hand",),
            spec,
            geometry=model,
            enabled=tuple(v.enabled for v in model.rows),
            decisions=result,
        )

    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, files),
            axis_deg=spec.initial_axis_deg,
            patch_px=int(spec.patch_size_A / spec.pitch_A),
            series_order=state.order,
            next=["warp-check-hand"],
        ),
        [cmd],
        run,
        retained=512 * MIB,
        scratch=2048 * MIB,
        memory=3072 * MIB,
    )


def gradient_correlation(
    state: w.State, model: geom.Geometry, *, native_y: bool
) -> float:
    """Compare local defocus change across X with the projected depth change."""
    x, y, _ = state.grid_xyz
    width = x * model.pitch_A
    height = y * model.pitch_A
    gradients = []
    depths = []
    left = right = None
    for row in model.rows:
        grid = warp_optics.Grid.model_validate_json(
            storage.encode(state.quality[row.source.id]["defocus_grid_um"])
        )
        require(
            math.prod(grid.xyz[:2]) > 1,
            "fit spatially resolved movie defocus before the hand check",
        )
        u, v, z = (
            geom.camera(row.tilt_deg, row.axis_deg, model.level_deg)[:, 0] * width / 2
        )
        dx, dy = row.offset_A
        a, b = 0.5 + (dy - v) / height, 0.5 + (dy + v) / height
        if not native_y or left is None:
            left, right = a, b
        assert right is not None

        def sample(px: float, py: float, grid: warp_optics.Grid = grid) -> float:
            return grid.at(max(0.0, min(1.0, px)), max(0.0, min(1.0, py)), 0.5)

        gradients.append(
            sample(0.5 + (dx + u) / width, right) - sample(0.5 + (dx - u) / width, left)
        )
        depths.append(2 * z)
    require(
        np.std(gradients) > 0 and np.std(depths) > 0,
        "no information to check defocus hand",
    )
    return float(np.corrcoef(gradients, depths)[0, 1])


def check_hand(root: Path, state: w.State, spec: CheckHand) -> sta_jobs.Step:
    model = state.geometry
    if not model:
        raise ValueError("check hand only after alignment")
    files = source(state)
    native = gradient_correlation(state, model, native_y=True)
    per_view = gradient_correlation(state, model, native_y=False)
    cmd = w.compile_call(w.settings("ts_defocus_hand", settings=w.TILT, check=True))

    def run(work: sta_files.Work) -> w.State:
        w.bind(work, state, files)
        log = cmd.run(work)
        match = re.search(r"Average correlation:\s*([-+.0-9]+)", log)
        if not match:
            raise ValueError("Warp did not report the defocus hand correlation")
        observed = warp_native.number(match[1])
        require(
            observed != 0 and "The average correlation is" in log,
            "indeterminate defocus hand",
        )
        result = dict(
            reported=observed,
            native_y=native,
            individual_y=per_view,
            consistent=observed * native > 0 and observed * per_view > 0,
            convention="positive means no flip. This is the defocus gradient, not specimen handedness.",
        )
        return state.advance(
            work,
            "defocus-hand check",
            ("warp-hand",),
            spec,
            decisions={**state.decisions, "hand_check": result},
        )

    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, files),
            native_y=native,
            individual_y=per_view,
            next=["warp-hand"],
        ),
        [cmd],
        run,
        retained=MIB,
        memory=768 * MIB,
    )


def hand(root: Path, state: w.State, spec: Hand) -> sta_jobs.Step:
    result = state.decisions["hand_check"]
    require(
        isinstance(result, dict)
        and result.get("consistent")
        and (warp_native.number(result.get("reported")) < 0) == spec.flip,
        "defocus hand disagrees with measured gradient signs, review the recorded evidence",
    )
    files = source(state)
    cmd = w.compile_call(
        w.settings(
            "ts_defocus_hand",
            settings=w.TILT,
            set_flip=spec.flip,
            set_noflip=not spec.flip,
        )
    )

    def run(work: sta_files.Work) -> w.State:
        w.bind(work, state, files)
        cmd.run(work)
        model = read_geometry(work, state)
        same_geometry(state.geometry, model, hand=False)
        require(model.inverted == spec.flip, "defocus hand update was not applied")
        w.capture_xml(work, state.xml, "tomostar", "aligned")
        return state.advance(
            work,
            "defocus-hand set",
            ("warp-ctf",),
            spec,
            geometry=model,
            decisions={**state.decisions, "hand": spec.model_dump(mode="json")},
        )

    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, files),
            hand_check=result,
            flip=spec.flip,
            next=["warp-ctf"],
        ),
        [cmd],
        run,
        retained=8 * MIB,
        memory=768 * MIB,
    )


def ctf(root: Path, state: w.State, spec: Ctf) -> sta_jobs.Step:
    acq = state.acquisition
    cal = acq.calibration
    files = source(state, images=True)
    fit = w.TILT
    calls = []
    scale = 2**spec.bin_times
    pitch = cal.pitch_A * scale
    require(
        spec.high_A >= 2 * pitch and cal.voltage_kV.is_integer(),
        "tilt fit beyond Nyquist or non-integral kV",
    )
    xy = [round(n / (2 * scale)) * 2 for n in acq.grid_xy]
    require(
        min(xy) >= 1536,
        "insufficient field for the pinned 1536 px tilt CTF patch, reduce pre-binning",
    )
    if spec.bin_times:
        # This profile applies to fitting only. The original unbinned
        # settings stay attached for downstream sampling and source creation.
        fit = "tilt-fit.settings"
        gain: dict[str, JsonValue] = {}
        if acq.gain:
            gain.update(gain_path=acq.gain, gain_flip_y=acq.gain_flip_y)
        calls.append(
            w.compile_call(
                w.settings(
                    "create_settings",
                    output=fit,
                    folder_data="tomostar",
                    folder_processing="tilt",
                    angpix=cal.pitch_A,
                    exposure=cal.dose_e_A2,
                    extension="*.tomostar",
                    bin=float(spec.bin_times),
                    tomo_dimensions=list(state.grid_xyz),
                    **gain,
                )
            )
        )
    profile = warp_optics.Optics(
        window=spec.window,
        range_low_A=spec.low_A,
        range_high_A=spec.high_A,
        defocus_min_um=spec.min_defocus_um,
        defocus_max_um=spec.max_defocus_um,
        voltage_kv=int(cal.voltage_kV),
        cs_mm=cal.spherical_aberration_mm,
        amplitude=cal.amplitude_contrast,
        fit_phase=spec.fit_phase,
        use_sum=False,
    )
    cmd = w.compile_call(
        w.settings(
            "ts_ctf",
            settings=fit,
            **w.worker_arguments(),
            window=spec.window,
            range_low=spec.low_A,
            range_high=spec.high_A,
            defocus_min=spec.min_defocus_um,
            defocus_max=spec.max_defocus_um,
            auto_hand=0,
            voltage=int(cal.voltage_kV),
            cs=cal.spherical_aberration_mm,
            amplitude=cal.amplitude_contrast,
            fit_phase=spec.fit_phase,
        ),
        spec.devices,
    )
    calls.append(cmd)

    def run(work: sta_files.Work) -> w.State:
        w.bind(work, state, files)
        for call in calls:
            call.run(work)
        w.finish(work)
        model = read_geometry(work, state, optics=True)
        same_geometry(state.geometry, model)
        doc = warp_native.xml((work.path / state.xml).read_bytes(), "TiltSeries")
        profile.check(doc, pitch)
        warp_native.expect(
            warp_native.options(doc, "OptionsCTF"),
            PixelSize=cal.pitch_A,
            BinTimes=spec.bin_times,
            DosePerAngstromFrame=-cal.dose_e_A2,
        )
        require(
            len(doc.findall("TiltPS1D")) == len(model.rows)
            and all(v.mean_um and v.mean_um > 0 for v in model.rows),
            "missing tilt spectrum or non-positive defocus",
        )
        w.capture_xml(work, state.xml, "tomostar", "ctf")
        work.collect("tilt/ctf_tiltseries.settings", "metadata")
        ps = f"tilt/powerspectrum/{state.series}.mrc"
        with mrcfile.mmap(work.path / ps, mode="r") as image:
            require(
                image.data.shape == (len(model.rows), spec.window // 2, spec.window)
                and np.isfinite(image.data).all(),
                "incomplete CTF spectra",
            )
        work.collect(ps, "power")
        if fit != w.TILT:
            work.collect(fit, "metadata")
        return state.advance(
            work,
            "tilt CTF estimate",
            ("warp-reconstruct",),
            spec,
            geometry=model,
            decisions={
                **state.decisions,
                "tilt_ctf": dict(
                    fit_pitch_A=pitch, settings=spec.model_dump(mode="json")
                ),
            },
        )

    # The worker allocates primary, odd and even host arrays even when
    # reconstruction does not request half-volumes.
    size = math.prod(xy) * len(state.order) * 12
    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, files),
            fit_pitch_A=pitch,
            grid_xy=xy,
            fitted_hand=state.decisions["hand"],
            host_image_bytes=size,
            next=["warp-reconstruct"],
        ),
        calls,
        run,
        retained=48 * MIB + len(state.order) * 2 * spec.window**2,
        scratch=512 * MIB,
        memory=size + 1450 * MIB,
    )


def dimensions(grid: w.Field, pitch: float, target: float) -> w.Field:
    def even(n: int) -> int:
        return 2 * round(float(np.float32(n * pitch) / np.float32(target)) / 2)

    return even(grid[0]), even(grid[1]), even(grid[2])


def reconstruct(root: Path, state: w.State, spec: Reconstruct) -> sta_jobs.Step:
    if not state.geometry or not all(
        row.mean_um is not None for row in state.geometry.rows
    ):
        raise ValueError("reconstruction requires the tilt CTF model")
    files = source(state, images=True)
    base = state.acquisition.calibration.pitch_A
    shape = dimensions(state.grid_xyz, base, spec.pitch_A)
    require(
        spec.pitch_A >= base
        and min(shape) > 0
        and spec.subvolume_size >= 16
        and spec.subvolume_size % 2 == 0,
        "invalid Warp reconstruction sampling or subvolume size",
    )
    name = f"tilt/reconstruction/{state.series}_{spec.pitch_A:.2f}Apx.mrc"
    launch = w.compile_call(
        w.settings(
            "ts_reconstruct",
            settings=w.TILT,
            **w.worker_arguments(),
            angpix=spec.pitch_A,
            subvolume_size=spec.subvolume_size,
            subvolume_padding=spec.subvolume_padding,
            dont_invert=not spec.invert,
            dont_normalize=not spec.normalize,
            keep_full_voxels=spec.keep_full_voxels,
        ),
        spec.devices,
    )

    def run(work: sta_files.Work) -> w.State:
        w.bind(work, state, files)
        launch.run(work)
        w.finish(work)
        model = read_geometry(work, state, optics=True)
        same_geometry(state.geometry, model)
        with mrcfile.mmap(work.path / name, mode="r") as image:
            require(
                image.data.shape == shape[::-1]
                and int(image.header.mode) == 12
                and tuple(int(image.header[k]) for k in ("mapc", "mapr", "maps"))
                == (1, 2, 3)
                and all(
                    math.isclose(float(image.voxel_size[k]), spec.pitch_A, rel_tol=1e-5)
                    for k in "xyz"
                ),
                "Warp reconstruction grid, precision or sampling differs",
            )
            lo, hi = math.inf, -math.inf
            for plane in image.data:
                require(np.isfinite(plane).all(), "non-finite reconstructed density")
                lo = min(lo, float(np.min(plane)))
                hi = max(hi, float(np.max(plane)))
            require(hi > lo, "empty Warp reconstruction")
        work.collect(name, "volume")
        w.capture_xml(work, state.xml, "tomostar", "ctf")
        frame = particles.Frame.relion(
            state.series,
            work.revision,
            state.series,
            state.grid_xyz,
            base,
            evidence="Warp tomogram in base pixels. ts_export_particles uses fractional coordinates times N−1 before changing sampling.",
        )
        reconstruction: dict[str, JsonValue] = dict(
            shape_xyz=list(shape),
            pitch_A=spec.pitch_A,
            range=[lo, hi],
            settings=spec.model_dump(mode="json"),
        )
        return state.advance(
            work,
            "CTF and dose weighted reconstruction",
            ("warp-match", "warp-threshold", "warp-extract", "warp-relion-views"),
            spec,
            geometry=model,
            frame=frame,
            map=name,
            pitch_A=spec.pitch_A,
            decisions={**state.decisions, "reconstruction": reconstruction},
        )

    size = 2 * math.prod(shape)
    side = spec.subvolume_size * spec.subvolume_padding * 2
    return sta_native.step(
        dict(
            blocked=state.tree.preview(root, files),
            map=name,
            shape_xyz=shape,
            order=state.order,
            enabled=state.enabled,
            subvolume_side_px=side,
            applied=list(state.history),
            next=["warp-match", "warp-threshold", "warp-extract", "warp-relion-views"],
        ),
        [launch],
        run,
        retained=size + 32 * MIB,
        scratch=512 * MIB,
        memory=1024 * MIB + size * 5 + 4 * side**3 * 6,
    )


def prepare(root: Path, req: AnalysisRequest, state: w.State) -> sta_jobs.Step:
    data = storage.encode(req.settings)
    match req.operation:
        case "warp-align":
            return align(root, state, Align.model_validate_json(data))
        case "warp-check-hand":
            return check_hand(root, state, CheckHand.model_validate_json(data))
        case "warp-hand":
            return hand(root, state, Hand.model_validate_json(data))
        case "warp-ctf":
            return ctf(root, state, Ctf.model_validate_json(data))
        case "warp-reconstruct":
            return reconstruct(root, state, Reconstruct.model_validate_json(data))
    raise ValueError(f"unknown Warp processing operation {req.operation}")
