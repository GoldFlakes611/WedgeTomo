"""Generate S4-native, independent of project code and installed backends."""

import hashlib
import json
import math
import sys
from pathlib import Path

import mrcfile
import numpy as np

SEED = 41911
ANGLES = list(range(-30, 31, 3))
PITCH = 4.0


def save(path, stack):
    with mrcfile.new(path) as m:
        m.set_data(np.ascontiguousarray(stack, dtype="<f4"))
        m.set_image_stack()
        m.voxel_size = PITCH
        m.header.label[:] = b""
        m.header.nlabl = 0


def scene(root: Path):
    root.mkdir()
    raw, movies = root / "raw", root / "movies"
    raw.mkdir()
    movies.mkdir()
    rng = np.random.default_rng(SEED)
    # A projected textured specimen plus conspicuous off-axis reference points.
    points = rng.uniform([-205, -215, -33], [205, 215, 33], size=(6000, 3))
    contrast = rng.uniform(-2, 1, len(points))
    beads = np.array(
        [
            [-132.5, -160.5, 25.5],
            [121.5, -85.5, -22.5],
            [-51.5, 83.5, -26.5],
            [141.5, 156.5, 28.5],
        ]
    )
    y, x = np.mgrid[:512, :512] - 255.5
    q2 = np.fft.fftfreq(512)[:, None] ** 2 + np.fft.rfftfreq(512)[None, :] ** 2
    smooth = np.exp(-2 * np.pi**2 * 2.0**2 * q2)
    order = [0] + [s * a for a in range(3, 31, 3) for s in (-1, 1)]
    increments = [1 + (i % 3) / 4 for i in range(len(order))]
    views, halves = [], []
    for sec, angle in enumerate(ANGLES):
        acquisition = order.index(angle)
        dx, dy = ((sec * 7 % 5) - 2, (sec * 3 % 7) - 3)
        t = math.radians(angle)
        axis = np.array([math.cos(t), 0, math.sin(t)])
        u, v = points @ axis + dx, points[:, 1] + dy
        bins = np.arange(513) - 256
        image = np.histogram2d(v, u, bins=(bins, bins), weights=contrast)[0]
        base = 100.0 + 80 * np.fft.irfft2(np.fft.rfft2(image) * smooth)
        for p in beads:
            base -= 30 * np.exp(-((x - p @ axis - dx) ** 2 + (y - p[1] - dy) ** 2) / 12)
        halves.append((0.5 * base + rng.normal(0, 0.08, (2, 512, 512))).astype("<f4"))
        views.append(
            dict(
                id=f"v{acquisition + 1:02}",
                section=sec,
                acquisition=acquisition + 1,
                tilt_deg=angle,
                dose_e_A2=increments[acquisition],
                pre_e_A2=sum(increments[:acquisition]),
                drift_xy_px=(dx, dy),
            )
        )
        if angle == 0:
            offsets = [(i - 3, 3 - i) for i in range(7)]
            save(
                movies / "frame.mrc",
                [np.roll(base, (b, a), (0, 1)) for a, b in offsets],
            )
    odd, even = np.array(halves).transpose(1, 0, 2, 3)
    for name, pixels in [
        ("scene", odd + even),
        ("scene_ODD", odd),
        ("scene_EVN", even),
    ]:
        save(raw / f"{name}.mrc", pixels)
    (raw / "scene_TLT.txt").write_text(
        "".join(f"{v['tilt_deg']} {v['acquisition']} {v['dose_e_A2']}\n" for v in views)
    )
    (raw / "angles.tlt").write_text("".join(f"{a}\n" for a in ANGLES))
    (root / "truth.json").write_text(
        json.dumps(
            dict(
                seed=SEED,
                pitch_A=PITCH,
                beads_xyz_px=beads.tolist(),
                views=views,
                movie_shifts_xy_px=offsets,
            ),
            indent=2,
        )
        + "\n"
    )
    for file in sorted(root.glob("**/*")):
        if file.is_file():
            print(hashlib.sha256(file.read_bytes()).hexdigest(), file.relative_to(root))


if __name__ == "__main__":
    scene(Path(sys.argv[1]))
