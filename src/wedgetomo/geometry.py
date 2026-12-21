"""P1 single-axis physical contract. No persistence or backend dependencies."""

import math
import struct
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
from numpy.typing import NDArray

Pixels = NDArray[np.float32]
Point = tuple[float, float, float]
AXES = (10.0, 10.0, 15.0)
DISTANCE = 20.0
PITCH = 10.0
N = 160
D = 64
CENTER = (79.5, 79.5, 31.5)


def require(valid: object, message: str) -> None:
    if not valid:
        raise ValueError(message)


def read_mrc(path: Path, shape: tuple[int, ...], *, native: str = "input") -> Pixels:
    """Read fixed little-endian MRCs after bounding the allocation."""
    require(path.is_file() and not path.is_symlink(), f"missing or unsafe {path.name}")
    count = math.prod(shape)
    require(
        path.stat().st_size == 1024 + 4 * count, f"{path.name}: unexpected byte count"
    )
    # The reviewed TS_1 Newstack resize retains the input sampling counts
    # and cell lengths. Tilt stores a negative half-depth Y origin in Å.
    grid = (
        (454, 324, 1)
        if native == "aligned" and shape == (41, 474, 348)
        else (shape[2], shape[1], shape[0] if native in ("imod", "relion") else 1)
    )
    depth_origin = -390.0 if shape == (474, 78, 348) else -320.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            with mrcfile.open(path, header_only=True) as f:
                h = f.header
                require(
                    (h.nz, h.ny, h.nx) == shape and h.mode == 2 and h.nsymbt == 0,
                    f"{path.name}: expected float32 {shape} without extended header",
                )
                # IMOD interprets flags 2/4/16/32 as sampling, origin,
                # packing and CTF history. Do not silently reinterpret an
                # unstamped or inverted legacy header as a P1 result.
                header = h.tobytes()
                if native in ("imod", "aligned"):
                    expected = (b"    ", 20140, b"IMOD", 1 | 4 | 8)
                elif native in ("input", "relion"):
                    expected = (
                        bytes(4),
                        20141 if native == "input" else 0,
                        bytes(4),
                        0,
                    )
                else:
                    raise ValueError("unsupported MRC profile")
                require(
                    struct.unpack_from("<4si40x4si", header, 104) == expected
                    and not any(header[96:104] + header[112:152] + header[160:184])
                    and header[208:212] == b"MAP ",
                    f"{path.name}: unsupported MRC version, flags or correction history",
                )
                require((h.mapc, h.mapr, h.maps) == (1, 2, 3), "unsupported MRC axes")
                require(
                    all(abs(float(v) - PITCH) <= 1e-4 for v in f.voxel_size.tolist()),
                    "unsupported sampling in Å",
                )
                require(
                    tuple(h.cellb.tolist()) == (90.0, 90.0, 90.0), "nonorthogonal cell"
                )
                require(
                    (h.nxstart, h.nystart, h.nzstart) == (0, 0, 0), "unexpected start"
                )
                require(
                    tuple(h.origin.tolist())
                    == (0.0, depth_origin if native == "imod" else 0.0, 0.0),
                    "unexpected origin",
                )
                require(
                    h.machst[0] == 68 and h.machst[1] in (65, 68),
                    "expected little-endian MRC",
                )
                require(
                    h.ispg == (1 if native in ("imod", "relion") else 0),
                    "unexpected image/volume type",
                )
                require(
                    (h.mx, h.my, h.mz) == grid,
                    "unexpected sampling grid",
                )
                require(
                    struct.unpack_from("<fff", header, 184)
                    == ((90.0, 0.0, 0.0) if native == "imod" else (0.0, 0.0, 0.0)),
                    "unexpected header rotation",
                )
            data = np.fromfile(path, dtype="<f4", offset=1024).reshape(shape)
        except RuntimeWarning as exc:
            raise ValueError(f"{path.name}: malformed MRC: {exc}") from exc
    require(np.isfinite(data).all(), f"nonfinite samples in {path.name}")
    return data


def project(xyz: Sequence[float], angle_deg: float) -> tuple[float, float]:
    """Specimen Å -> zero-based detector indices after global alignment."""
    x, y, z = xyz
    t = math.radians(angle_deg)
    return (
        CENTER[0] + (x * math.cos(t) + z * math.sin(t)) / PITCH,
        CENTER[1] + y / PITCH,
    )


def spot(image: Pixels, uv: Sequence[float], tolerance: float) -> float:
    u, v = uv
    x, y = round(u), round(v)
    require(4 <= x < N - 4 and 4 <= y < N - 4, "point outside detector")
    cut = image[y - 4 : y + 5, x - 4 : x + 5]
    row, col = np.unravel_index(np.argmin(cut), cut.shape)
    err = max(abs(float(col) + x - 4 - u), abs(float(row) + y - 4 - v))
    require(
        float(cut.mean() - np.min(cut)) > 2 * float(cut.std()) and err <= tolerance,
        f"missing or displaced spot at {u:g},{v:g}, error {err:g} px",
    )
    return err


def errors(
    expected: Sequence[Sequence[float]], measured: Sequence[Sequence[float]]
) -> dict[str, Any]:
    require(len(expected) == len(measured) == 12, "expected twelve distinct landmarks")
    delta = np.abs(np.array(expected, dtype=float) - np.array(measured, dtype=float))
    require(delta.shape == (12, 3) and np.isfinite(delta).all(), "invalid comparison")
    spatial = np.linalg.norm(delta, axis=1)
    require(
        np.all(delta <= AXES) and spatial.max() <= DISTANCE,
        f"landmark discrepancy {delta.max(axis=0)} Å, spatial {spatial.max():g} Å",
    )
    return dict(
        max_axes_A=delta.max(axis=0).tolist(),
        worst_axes=delta.argmax(axis=0).tolist(),
        max_distance_A=float(spatial.max()),
        worst=int(spatial.argmax()),
    )


def measure(
    path: Path, engine: str, landmarks: Sequence[Sequence[float]]
) -> dict[str, Any]:
    require(engine in ("imod", "relion"), "unknown engine")
    shape = (N, D, N) if engine == "imod" else (D, N, N)
    data = read_mrc(path, shape, native=engine)
    volume = data.transpose(1, 0, 2)[::-1] if engine == "imod" else data
    found = []
    contrast = []
    for xyz in landmarks:
        x, y, z = np.rint(np.array(xyz) / PITCH + CENTER).astype(int)
        cut = volume[z - 5 : z + 6, y - 5 : y + 6, x - 5 : x + 6]
        require(cut.shape == (11, 11, 11), "landmark outside volume")
        sigma = float(cut.std(dtype=np.float64))
        require(sigma > 0, "no volume contrast")
        snr = (float(cut.mean(dtype=np.float64)) - float(np.min(cut))) / sigma
        require(snr >= 3.0, f"weak or missing landmark {xyz}, contrast {snr:g}")
        contrast.append(snr)
        dz, dy, dx = np.unravel_index(np.argmin(cut), cut.shape)
        found.append(
            ((np.array([x + dx - 5, y + dy - 5, z + dz - 5]) - CENTER) * PITCH).tolist()
        )
    result = errors(landmarks, found)

    def orientation(points: Sequence[Sequence[float]]) -> float:
        return float(np.linalg.det(np.diff(np.array(points[-4:]), axis=0)))

    require(orientation(found) * orientation(landmarks) > 0, "handedness mismatch")
    return dict(engine=engine, positions_A=found, min_contrast=min(contrast), **result)
