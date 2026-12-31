"""Optional, explicit reduction of selected RELION detector images before alignment."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import mrcfile
import numpy as np

from . import (
    relion_movie,
    relion_star,
    sta_files,
    sta_io,
    sta_jobs,
    sta_movies,
    sta_native,
)
from . import sta_preparation as prep
from .capacity import MIB
from .geometry import require
from .measured import Name, Record
from .pixelio import Plane


class Sampling(Record):
    reason: Name
    factor: Literal[2] = 2
    filter: Literal["rectangular-strict-nyquist"] = "rectangular-strict-nyquist"


def lower_resolution(data: Plane) -> Plane:
    """Keep integer N/2 aligned. Exclude Nyquist lines before decimating.

    Both sides must be divisible by four after the symmetric crop. A full
    real-space inverse keeps the original DFT normalization for each pixel.
    """
    h, w = data.shape
    require(
        min(h, w) >= 8 and h % 2 == w % 2 == 0,
        "need an even motion grid of at least eight pixels per side",
    )
    y, x = h % 4 // 2, w % 4 // 2
    cropped = data[y : h - y, x : w - x]
    h, w = cropped.shape
    fourier = np.fft.rfft2(cropped)
    fourier[:, w // 4 :] = 0
    fourier[h // 4 : 3 * h // 4 + 1] = 0
    return np.ascontiguousarray(np.fft.irfft2(fourier)[::2, ::2], dtype=np.float32)


def reduce_plane(
    work: sta_files.Work,
    source: str,
    out: str,
    kind: sta_files.Kind,
    size: tuple[int, int],
    pitch_A: float,
    mode: int,
) -> None:
    w, h = size
    path = work.path / source
    target = work.path / out
    target.parent.mkdir(parents=True, exist_ok=True)
    work.ctx.check()
    with sta_io.plane_read(path, work.ctx.check), mrcfile.mmap(path, mode="r") as f:
        require(
            f.data.shape == (h, w)
            and int(f.header.mode) == mode
            and relion_movie.within(float(f.voxel_size.x), pitch_A)
            and relion_movie.within(float(f.voxel_size.y), pitch_A),
            "motion image and input geometry disagree",
        )
        sampled = lower_resolution(np.asarray(f.data, dtype=np.float32))
    with mrcfile.new(target) as reduced:
        reduced.set_data(sampled)
        reduced.voxel_size = pitch_A * 2
    relion_movie.image(work.path, out, (w // 4 * 2, h // 4 * 2), pitch_A * 2)
    work.collect(out, kind)


LABELS: tuple[tuple[str, str, sta_files.Kind], ...] = (
    ("MicrographName", ".mrc", "view"),
    ("MicrographNameEven", "_EVN.mrc", "even"),
    ("MicrographNameOdd", "_ODD.mrc", "odd"),
)


def names(state: sta_movies.State, *suffixes: str) -> set[str]:
    folder = "Sampled/" if "detector-bin2" in state.history else "Motion/"
    return {
        folder + str(Path(k).with_suffix("")).replace(".", "_") + suffix
        for k in state.acquisition.by_movie().keys() - state.excluded.keys()
        for suffix in suffixes
    }


def shape(state: sta_movies.State) -> tuple[int, int]:
    if state.view_grid_xy:
        return state.view_grid_xy
    cal = state.acquisition.calibration.pitch_A
    w, h = state.acquisition.grid_xy
    return round(w * cal / state.pitch_A), round(h * cal / state.pitch_A)


def prepare(root: Path, state: sta_movies.State, settings: Sampling) -> sta_jobs.Step:
    images = names(state, *(v for _, v, _ in LABELS))
    w, h = shape(state)
    require(min(h, w) >= 8 and h % 2 == w % 2 == 0, "need even input grid")
    size = (w // 4 * 2, h // 4 * 2)
    pitch = state.pitch_A * settings.factor
    table = "Sampled/tilt_series.star"
    local = f"Sampled/tilt_series/{state.series}.star"

    def run(work: sta_files.Work) -> sta_movies.State:
        prep._base(work, state, images)
        global_row, _, rows = sta_movies.tables(work.path, state.table, state.series)
        prep.check_views(rows, state)
        used = set()
        for row in rows:
            stem = row["MicrographName"].removesuffix(".mrc")
            for label, suffix, kind in LABELS:
                name = sta_files.relative(row[label])
                require(
                    name in images and name not in used and name == stem + suffix,
                    "unexpected motion split",
                )
                state.tree.need(name, kind)
                used.add(name)
                out = "Sampled/" + name.removeprefix("Motion/")
                reduce_plane(work, name, out, kind, (w, h), state.pitch_A, 2)
                row[label] = out
        require(used == images, "missing selected view or split")
        global_row.update(
            TomoTiltSeriesStarFile=local, TomoTiltSeriesPixelSize=format(pitch, ".15g")
        )
        (work.path / local).parent.mkdir(parents=True)
        (work.path / local).write_bytes(relion_star.encode(state.series, rows))
        (work.path / table).write_bytes(relion_star.encode("global", [global_row]))
        got, _, retained = sta_movies.tables(work.path, table, state.series)
        require(
            got == global_row and rows == retained, "resampled view association changed"
        )
        for entry in (table, local):
            work.collect(entry, "table")
        return prep.update(
            state,
            work,
            table,
            "detector-bin2",
            "relion-align",
            settings,
            pitch_A=pitch,
            view_grid_xy=size,
        )

    return sta_native.step(
        {
            "input_xy": [w, h],
            "output_xy": list(size),
            "output_pitch_A": pitch,
            "filter": settings.filter,
            "edge_crop_each_side": [w % 4 // 2, h % 4 // 2],
            "reason": settings.reason,
            "applied": list(state.history),
            "next": ["relion-align"],
            "blocked": state.tree.preview(root, [*prep.references(state), *images]),
        },
        [],
        run,
        retained=4 * MIB + len(images) * (size[0] * size[1] * 4 + 1024),
        scratch=8 * MIB,
        memory=256 * MIB + w * h * 48,
    )
