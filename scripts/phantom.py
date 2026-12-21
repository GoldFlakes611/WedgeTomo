"""Independent P1 synthetic calibration target. No imports from WedgeTomo."""

import hashlib
import json
import math
import sys
from pathlib import Path

import mrcfile
import numpy as np

# Sample offsets. First eight have zero joint centroid. Last four are holdouts.
TRACKS = [
    (-52.5, -66.5, 14.5),
    (24.5, -54.5, -17.5),
    (-12.5, -30.5, 9.5),
    (40.5, -6.5, -11.5),
    (13.5, 6.5, 19.5),
    (-39.5, 30.5, -13.5),
    (46.5, 54.5, 5.5),
    (-20.5, 66.5, -6.5),
]
HOLDOUT = [
    (35.5, -42.5, 18.5),
    (-49.5, -18.5, -15.5),
    (8.5, 18.5, -20.5),
    (-23.5, 42.5, 11.5),
]
SEED = 71821


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_stack(path, values):
    with mrcfile.new(path) as f:
        f.set_data(np.ascontiguousarray(values, dtype="<f4"))
        f.set_image_stack()
        f.voxel_size = 10.0
        f.header.label[:] = b""
        f.header.nlabl = 0
        # Round only once to header precision after double-precision reductions.
        f.header.dmean = np.mean(f.data, dtype=np.float64)
        f.header.rms = np.std(f.data, dtype=np.float64)


def generate(out: Path, oracle=False):
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    order = [0] + [sign * i for i in range(1, 16) for sign in (-1, 1)] + [3]
    yy, xx = np.mgrid[:160, :160]
    planes, views, ideal, drift = [], [], {}, {}
    for slot, k in enumerate(order):
        uid = f"e{slot:02d}"
        angle = k * 4
        radians = math.radians(angle)
        dx = [0, 3, -3, 2, -2][abs(k) % 5]
        dy = (1 if k > 0 else -1) * [0, 2, -1, -2, 1][abs(k) % 5]
        if slot == 31:
            dx, dy = 4, -3
        base = rng.integers(-5, 6, size=xx.shape) / 1000.0
        points = []
        for i, (x, y, z) in enumerate(TRACKS + HOLDOUT):
            u = 79.5 + x * math.cos(radians) + z * math.sin(radians)
            v = 79.5 + y
            base -= (1.0 + 0.04 * i) * np.exp(
                -((xx - u) ** 2 + (yy - v) ** 2) / (2 * 1.3**2)
            )
            if i < len(TRACKS):
                points.append([round(u + dx, 6), v + dy])
        # Quantize for reproducible digests. Drift is a permutation of pixels.
        aligned = (np.rint(base * 100000) / 100000).astype("<f4")
        raw = np.roll(aligned, (dy, dx), axis=(0, 1))
        planes.append(raw)
        drift[uid] = [dx, dy]
        if slot != 31:
            ideal[k] = (uid, aligned)
        views.append(
            dict(
                id=uid,
                section=slot,
                acquisition=slot,
                angle_deg=angle,
                pre_exposure_e_A2=slot * 1.5,
                defocus_A=25000 + slot * 10,
                sha256=digest(raw.tobytes()),
                tracks_px=points,
                exclusion="superseded repeat" if slot == 31 else None,
            )
        )
    selected = [ideal[k][0] for k in sorted(ideal)]
    write_stack(out / "raw.mrc", planes)
    manifest = dict(
        schema_version=1,
        series="P1",
        pixel_A=10,
        axis_deg=0,
        frame="right-handed-y-up",
        history=["motion_corrected"],
        optics=dict(voltage_kV=300, cs_mm=2.7, amplitude_contrast=0.1, hand=-1),
        views=views,
        selection=selected,
        landmarks_A=[[v * 10 for v in p] for p in TRACKS + HOLDOUT],
    )
    (out / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if oracle:
        write_stack(out / "oracle.mrc", [ideal[k][1] for k in sorted(ideal)])
        (out / "drift.json").write_text(json.dumps(drift, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    generate(Path(sys.argv[1]), "--oracle" in sys.argv)
