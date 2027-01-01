"""Common Warp source ledger and native result readback for jobs and transfers."""

import hashlib
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import (
    image_steps,
    intake_pixels,
    pixelio,
    projections,
    snapshot,
    warp_queue,
    warp_replay,
)
from . import science as s
from . import warp_native as native
from .bundle import parse_json
from .geometry import require
from .storage import Record, encode
from .warp_plan import CTF, MOTION, Run


def input_planes(
    root: Path, m: s.Member, run: Run, v: s.Exposure, scale: pixelio.Scale | None
) -> Iterator[pixelio.Plane]:
    if run.profile == CTF:
        yield projections.image(root, m, v)
        return
    acq = m.acquisition
    if not isinstance(acq, s.MovieAcquisition) or not v.frames or scale is None:
        raise ValueError("missing detector frames or calibrated gain")
    with snapshot.open_asset(root, m.resources()[v.frames.movie]) as f:
        for raw in intake_pixels.frames(
            f, acq.encoding, run.xy, v.frames.count, run.pitch
        ):
            values = raw * scale
            require(
                np.isfinite(values).all()
                and np.abs(values).max() <= np.finfo(np.float32).max,
                "overflow in calibrated Warp input",
            )
            yield values.astype("<f4")


def stage(
    root: Path,
    m: s.Member,
    run: Run,
    directory: Path,
    check: Callable[[], None],
    *,
    bind: Callable[[Path, pixelio.GeneratedStack], None] | None = None,
) -> list[list[str]]:
    folder = directory / run.folder / "movies"
    folder.mkdir(parents=True)
    scale = image_steps.calibration(root, m)[1] if run.profile == MOTION else None
    hashes = []
    for i, (view, count) in enumerate(zip(run.views, run.frame_counts, strict=True)):
        check()
        target = folder / f"v{i:04}.mrc"
        hashes.append(
            list(
                pixelio.write_stack(
                    target,
                    run.xy,
                    count,
                    run.pitch,
                    input_planes(root, m, run, view, scale),
                    bind=bind,
                )
            )
        )
    return hashes


def binding(m: s.Member, run: Run, report: Record, hashes: list[list[str]]) -> Record:
    files = m.resources()
    rows = []
    for view, count, planes in zip(run.views, run.frame_counts, hashes, strict=True):
        source = (
            view.image
            if run.profile == CTF
            else view.frames.movie
            if view.frames
            else None
        )
        if not source or len(planes) != count:
            raise ValueError("missing calibrated projection source")
        rows.append(
            dict(
                id=view.id,
                source=source,
                sha256=files[source].sha256,
                frames=count,
                plane_sha256=planes,
                exposure=view.exposure,
                dose_e_A2=view.dose_e_A2,
            )
        )
    return {
        "format": "wedge.warp-input/1",
        "series": m.series,
        "mode": run.mode,
        "xy": list(run.xy),
        "pitch_A": run.pitch,
        "movie_dose": run.dose,
        "phase": run.phase,
        "views": rows,
        "gain_sha256": files[m.gain.asset].sha256
        if m.gain and run.profile == MOTION
        else None,
        "gpu_sha256": hashlib.sha256((encode(report) + "\n").encode()).hexdigest(),
    }


@dataclass(frozen=True)
class View:
    id: str
    pixels: pixelio.Float | None = None
    motion: native.Shift | None = None
    focus: s.Focus | None = None
    resolution_A: float | None = None
    peak: float | None = None
    rms: float | None = None


FrameSource = Callable[[int], Iterator[pixelio.Plane] | None]


def _checked(
    planes: Iterator[pixelio.Plane], hashes: list[str]
) -> Iterator[pixelio.Plane]:
    for pixels, expected in zip(planes, hashes, strict=True):
        require(
            pixelio.plane_sha256(pixels) == expected,
            "Warp input disagrees with original frames and calibration",
        )
        yield pixels


def read(
    z: zipfile.ZipFile,
    run: Run,
    report: Record,
    inputs: Record,
    frames: FrameSource,
    check: Callable[[], None] | None = None,
    *,
    control: zipfile.ZipFile | None = None,
) -> Iterator[View]:
    """Parse one exposure at a time to bound memory independently of series length."""
    require(
        (run.mode == "dose") == (control is not None),
        "missing or unexpected unweighted Warp control",
    )
    items = warp_queue.inspect(z, run, report, inputs)
    if control is not None:
        prior = parse_json(control.read("inputs.json").decode("utf8"))
        require(
            isinstance(prior, dict)
            and prior.get("mode") == "motion"
            and encode(prior.get("views")) == encode(inputs["views"]),
            "dose and motion passes used different calibrated frames",
        )
    for i, (v, count) in enumerate(zip(run.views, run.frame_counts, strict=True)):
        name = f"v{i:04}"
        doc = warp_queue.verify_task(z, run, i, report, items[name + ".mrc"])
        if run.profile == CTF:
            focus, resolution = native.optics(doc, run)
            native.raster(
                z.read(f"proc/powerspectrum/{name}.mrc"),
                (run.window, run.window // 2),
                1.0,
                half=False,
            )
            yield View(v.id, focus=focus, resolution_A=resolution)
        else:
            shift = native.movement(
                doc, z.read(f"proc/average/{name}_motion.json"), count
            )
            full, odd, even = (
                native.raster(
                    z.read(f"proc/average/{half}{name}.mrc"),
                    run.xy,
                    run.pitch,
                    half=True,
                )
                for half in ("", "odd/", "even/")
            )
            image, peak, rms = native.average(full, odd, even, count)
            source = frames(i)
            if source is not None:
                hashes = inputs["views"][i]["plane_sha256"]
                sums = warp_replay.predict(
                    _checked(source, hashes), shift.xy_A, run.pitch, run.dose, check
                )
                warp_replay.compare(odd, sums.odd)
                warp_replay.compare(even, sums.even)
                warp_replay.compare(image, sums.odd + sums.even)
                if control is not None:
                    # The unweighted pass has already had its trajectory, full
                    # image and parity sums checked against these same frames.
                    base = native.raster(
                        control.read(f"proc/average/{name}.mrc"),
                        run.xy,
                        run.pitch,
                        half=True,
                    )
                    base /= np.float32(count)
                    sums.check_dose(image, base)
                    del base
                del sums
            del full, odd, even
            yield View(v.id, pixels=image, motion=shift, peak=peak, rms=rms)


def measurement(v: View) -> Record:
    if v.focus:
        return {"id": v.id, "resolution_A": v.resolution_A}
    return {"id": v.id, "parity_peak": v.peak, "parity_rms": v.rms}
