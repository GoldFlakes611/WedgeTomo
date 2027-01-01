"""Create a small, seeded bead example in a new directory.

Use --prepare-only to stop after exporting the request. Otherwise run the two
CPU recipes and reload their QC and native hashes. No registration by hand.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import mrcfile
import numpy as np
from numpy.typing import NDArray

from wedgetomo import (
    backend_recipe,
    entry,
    intake,
    native_results,
    projects,
    requests,
    storage,
)

Array = NDArray[np.float64]

W, H = 448, 416
N, TRAIN, PROBES = 31, 64, 8
PITCH_A, AXIS_DEG = 8.0, 3.5
DIAMETER_PX = 10.0  # Dark Gaussian diameter at 10% of maximum contrast.
SIGMA = DIAMETER_PX / (2 * math.sqrt(2 * math.log(10)))
CENTER = np.array([W / 2, H / 2])
EXCLUDED = 8  # 1-based view. Its image remains in the stack.
INCLUDED = tuple(k for k in range(N) if k != EXCLUDED - 1)
CENTRAL = (14, 15, 16)
SEED = 603011
STRETCH = 0.0135
SCALE_Y_PX = 65.0


def geometry() -> tuple[Array, Array, Array]:
    rng = np.random.default_rng(SEED)
    x = np.tile([-164.0, -119.0, -72.0, -24.0, 24.0, 72.0, 119.0, 164.0], 8)
    y = np.repeat([-150.0, -108.0, -63.0, -22.0, 22.0, 63.0, 108.0, 150.0], 8)
    z = np.repeat([-16.0, 16.0, 16.0, -16.0, 16.0, -16.0, -16.0, 16.0], 8)
    train = np.column_stack((x, y, z))
    train += rng.uniform([-3.5, -2.2, -1.7], [3.5, 2.2, 1.7], train.shape)
    train -= train.mean(axis=0)
    # Separate Y lanes prevent crossings at high tilt. Each quadrant contains
    # two probes at different heights, and each surface has training beads.
    held = np.array(
        [
            [-142.5, -129.7, 13.8],
            [-65.4, -84.9, -16.5],
            [48.2, -129.2, -17.1],
            [130.8, -85.8, 15.9],
            [-74.6, 84.5, 17.3],
            [-146.4, 128.7, -14.7],
            [117.9, 85.3, -12.4],
            [53.3, 129.6, 18.6],
        ]
    )
    angles = np.linspace(-54.0, 54.0, N)
    q = np.arange(N) - 15
    drift = np.column_stack(
        (
            0.62 * np.sin(0.77 * q) + 0.22 * np.sin(0.29 * q),
            0.42 * np.sin(0.59 * q) + 0.26 * np.sin(1.07 * q),
        )
    )
    return np.vstack((train, held)), angles, drift


def project(
    xyz: Array, angles: Array, drift: Array, *, local: bool = False
) -> tuple[Array, Array]:
    beta = np.deg2rad(angles)
    p = np.zeros((len(beta), 2, 3))
    p[:, 0, 0], p[:, 0, 2], p[:, 1, 1] = np.cos(beta), np.sin(beta), 1
    phi = np.deg2rad(AXIS_DEG)
    r = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    ideal = xyz @ p.swapaxes(1, 2)
    screen = ideal.copy()
    if local:
        screen[:, :, 0] *= 1 + STRETCH * np.sin(5 * beta[:, None]) * np.tanh(
            ideal[:, :, 1] / SCALE_Y_PX
        )
    return ideal + CENTER, screen @ r.T + CENTER + drift[:, None, :]


def aperture(x: float, y: float, r: int) -> tuple[slice, slice, Array, Array]:
    i, j = int(x), int(y)
    if i < r or i + r >= W or j < r or j + r >= H:
        raise ValueError("Truncated marker")
    rows, cols = slice(j - r, j + r + 1), slice(i - r, i + r + 1)
    return (
        rows,
        cols,
        np.arange(cols.start, cols.stop, dtype=np.float64)[None, :] + 0.5,
        np.arange(rows.start, rows.stop, dtype=np.float64)[:, None] + 0.5,
    )


def render(path: Path, raw: Array) -> None:
    rng = np.random.default_rng(SEED + 1)
    # Contrast varies across the grid and stays fixed for each bead.
    strength = rng.uniform(33, 48, len(raw[0]))
    stack = np.empty((N, H, W), dtype="<f4")
    for k, centers in enumerate(raw):
        image = rng.normal(100, 0.055, (H, W))
        for (x, y), amp in zip(centers, strength, strict=True):
            a, b, u, v = aperture(x, y, 11)
            image[a, b] -= amp * np.exp(-((u - x) ** 2 + (v - y) ** 2) / (2 * SIGMA**2))
        stack[k] = image
    with mrcfile.new(path) as m:
        m.set_data(stack)
        m.set_image_stack()
        m.voxel_size = PITCH_A
        m.header.label[:] = b""
        m.header.nlabl = 0


SERIES = "beads-local"


def write(folder: Path, name: str, value: object) -> Path:
    path = folder / (name + ".json")
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    return path


def prepare(folder: Path) -> tuple[Path, requests.Request]:
    folder.mkdir()
    xyz, angles, drift = geometry()
    _, raw = project(xyz, angles, drift, local=True)
    stack = folder / "beads.mrc"
    render(stack, raw)
    views = []
    planes = []
    with mrcfile.mmap(stack) as f:
        for k, angle in enumerate(angles):
            uid = f"v{k + 1:02}"
            views.append(
                dict(
                    id=uid,
                    acquisition=k + 1,
                    section=k,
                    tilt_deg=float(angle),
                    exclusion=None if k in INCLUDED else "controlled omission",
                    prior_e_A2=k * 1.5,
                    exposure_e_A2=1.5,
                )
            )
            planes.append(
                dict(view=uid, sha256=hashlib.sha256(f.data[k].tobytes()).hexdigest())
            )
    source = dict(
        kind="unaligned",
        xy=[W, H],
        pitch_A=PITCH_A,
        axis_deg=AXIS_DEG,
        encoding="mrc2014-f32",
        sampling_note="Synthetic fiducials on two surfaces",
        preparation="Known post-motion analytic projections",
        state="motion-corrected-unweighted-no-ctf",
        gain_applied=False,
        optics=dict(voltage_kV=300.0, cs_mm=2.7, amplitude_contrast=0.07),
        views=views,
        file=dict(path=stack.name, sha256=storage.digest(stack)),
        planes=planes,
    )
    path = write(
        folder, "intake", dict(format="wedge.intake/1", series=SERIES, source=source)
    )
    entry.Request.model_validate_json(path.read_bytes())
    root = folder / "project"
    projects.create(folder / "personal", root, "Local bead example")
    actual = intake.ingest(root, path, expected=intake.preview(root, path)["receipt"])
    write(folder, "imported", actual)
    req = requests.Request(
        format="wedge.science-request/1",
        profile="imod.beadtrack",
        inputs=[requests.Target(series=SERIES, pins={"series": actual["revision"]})],
        parameters={
            "seed_xy_px": [float(v) for v in raw[15, :TRAIN].flat],
            "seed_section": 15,
            "local": True,
        },
    )
    write(folder, "fit-request", req.model_dump(mode="json"))
    write(
        folder,
        "held-out",
        dict(xyz_A=(PITCH_A * xyz[TRAIN:]).tolist(), raw_xy_px=raw[:, TRAIN:].tolist()),
    )
    return root, req


def run(root: Path, name: str, request: requests.Request) -> str:
    path = write(
        root.parent,
        name + "-recipe",
        backend_recipe.prepare(root, request).model_dump(mode="json"),
    )
    result = backend_recipe.replay(root, requests.read(path, backend_recipe.Recipe))
    write(root.parent, name, result.model_dump(mode="json"))
    if result.state != "succeeded" or not result.publication:
        raise ValueError(result.summary)
    report = native_results.inspect(
        root, result.publication, SERIES, request.profile, audit=True
    )
    write(root.parent, name + "-report", report.model_dump(mode="json"))
    return result.publication


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    folder = args.directory.resolve()
    root, req = prepare(folder)
    if not args.prepare_only:
        parent = run(root, "fit", req)
        apply = requests.Request(
            format="wedge.science-request/1",
            profile="imod.bead-reconstruct",
            inputs=[requests.Target(series=SERIES, pins={"series": parent})],
            parameters={"thickness_px": 64},
        )
        write(folder, "apply-request", apply.model_dump(mode="json"))
        run(root, "apply", apply)
    print(folder)


if __name__ == "__main__":
    main()
