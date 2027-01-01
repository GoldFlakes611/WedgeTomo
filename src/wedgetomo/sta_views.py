"""Bounded contact sheets for tilt review, annotation and map inspection."""

from __future__ import annotations

import math
from pathlib import Path

import mrcfile
import numpy as np
from PIL import Image, ImageDraw

from . import sta_files
from .geometry import require
from .storage import Record


def render(
    root: Path,
    revision: str,
    destination: Path,
    *,
    names: list[str] | None = None,
    z: list[int] | None = None,
    thickness: int = 1,
    tile: int = 240,
    columns: int = 5,
) -> Record:
    """Use native column/row order. Return the exact layout for numerical inspection."""
    tree = sta_files.tree(root, revision)
    if names is None:
        names = sorted(n for n, f in tree.files.items() if f.kind == "view")
    require(names, "no tilt images, select one or more MRC files")
    require(
        1 <= thickness <= 512 and 48 <= tile <= 2048 and columns > 0,
        "invalid display size",
    )
    panels = len(names) * len(z or [0])
    cols = min(columns, panels)
    w, h = cols * tile, math.ceil(panels / cols) * (tile + 24)
    require(w * h <= 32_000_000, "choose fewer panels or smaller tiles")
    canvas = Image.new("RGB", (w, h), (15, 19, 23))
    draw = ImageDraw.Draw(canvas)
    data: list[Record] = []
    for name, path in tree.inputs(root, names, verify=True).items():
        with mrcfile.mmap(path, mode="r") as f:
            a = f.data
            require(
                a.ndim in (2, 3) and a.dtype.kind in "uif",
                "expected a real MRC image or stack",
            )
            if a.ndim == 2:
                a = a[None, ...]
            depth, ny, nx = a.shape
            require(nx * ny <= 64 * 1024**2, "too many pixels in one preview")
            for k in z or [depth // 2]:
                start = k - thickness // 2
                stop = start + thickness
                require(
                    0 <= k < depth and 0 <= start < stop <= depth,
                    f"{name} slice range outside 0..{depth - 1}",
                )
                plane = np.mean(a[start:stop], axis=0, dtype=np.float32)
                require(np.isfinite(plane).all(), f"nonfinite preview {name}")
                scale = tile / max(nx, ny)
                size = (max(round(nx * scale), 1), max(round(ny * scale), 1))
                small = Image.fromarray(plane).resize(size, Image.Resampling.BOX)
                px = np.asarray(small)
                lo, hi = map(float, np.percentile(px, [1, 99]))
                if hi == lo:
                    lo, hi = float(px.min()), float(px.max())
                frame = Image.fromarray(
                    np.clip(
                        (px - lo) * (255 / (hi - lo) if hi > lo else 0), 0, 255
                    ).astype(np.uint8)
                )
                index = len(data)
                left, top = (index % cols) * tile, (index // cols) * (tile + 24)
                x, y = (
                    left + (tile - frame.width) // 2,
                    top + (tile - frame.height) // 2,
                )
                canvas.paste(frame, (x, y))
                label = (
                    f"{index:02d}  Z={k}  "
                    + Path(name).stem[-max(1, (tile - 80) // 6) :]
                )
                draw.text((left + 4, top + tile + 4), label, fill="#e1e5ec")
                data.append(
                    dict(
                        index=index,
                        name=name,
                        sha256=tree.files[name].sha256,
                        shape_xyz=[nx, ny, depth],
                        pitch_A=[float(f.voxel_size[axis]) for axis in "xyz"],
                        map_crs=[
                            int(f.header[key]) for key in ("mapc", "mapr", "maps")
                        ],
                        z=k,
                        start=start,
                        stop=stop,
                        display_range=[lo, hi],
                        top_left=[x, y],
                        size=list(size),
                    )
                )
    with destination.open("xb") as out:
        try:
            canvas.save(out, format="PNG")
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    return dict(
        revision=revision,
        orientation="native columns right, rows down, zero-based slices, stop exclusive",
        contrast="per tile, 1% to 99%, full range for sparse data",
        panels=data,
    )
