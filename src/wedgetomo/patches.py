"""Validation of one IMOD fixed-tilt global patch solution, in physical units."""

import math
import re
import struct
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import patch_metrics, patch_report
from .geometry import Pixels, require
from .measured import Transform
from .storage import Record

Floats = NDArray[np.float64]
PATCHES = 24
VIEWS = 41


def _table(
    folder: Path, name: str, count: int, cols: int, *, header: bool = False
) -> Floats:
    path = folder / name
    require(path.stat().st_size < 2_000_000, f"oversized {name}")
    rows = path.read_text().splitlines()
    if header:
        require(
            rows and rows[0].split() == ["984", "residuals"], "wrong residual count"
        )
        rows = rows[1:]
    require(len(rows) == count, f"incomplete {name}")
    values = []
    for i, text in enumerate(rows):
        fields = text.split()
        if name == "fit.xyz" and i == 0:
            require(
                fields[6:] == ["Pix:", "10.00000", "Dim:", "324", "454"],
                "wrong fit XYZ scale or dimensions",
            )
            fields = fields[:6]
        require(len(fields) == cols, f"wrong fields in {name}")
        values.append([float(v) for v in fields])
    data = np.array(values, dtype=np.float64)
    require(np.isfinite(data).all(), f"nonfinite {name}")
    return data


def _transforms(folder: Path, name: str) -> tuple[tuple[Transform, ...], Floats]:
    data = _table(folder, name, VIEWS, 6)
    xf = tuple(
        Transform(matrix=(a, b, c, d), shift_px=(x, y))
        for a, b, c, d, x, y in data.tolist()
    )
    result = np.broadcast_to(np.eye(3), (VIEWS, 3, 3)).copy()
    result[:, :2, :2] = data[:, :4].reshape(-1, 2, 2)
    result[:, :2, 2] = data[:, 4:]
    return xf, result


def _model(path: Path, points: int) -> Floats:
    """Read only the single-object IMOD V1.2 layouts emitted by this recipe."""
    size = 420 + PATCHES * (20 + 12 * points) + 108
    require(
        points in (1, VIEWS) and path.stat().st_size == size,
        f"wrong model size {path.name}",
    )
    b = path.read_bytes()
    require(
        len(b) == size
        and b.startswith(b"IMODV1.2")
        and b.endswith(b"IEOF")
        and struct.unpack_from(">4iI", b, 136) == (454, 324, 41, 1, 0xFE00)
        and struct.unpack_from(">5f", b, 172) == (0.0, 0.0, 0.0, 1.0, 1.0)
        and math.isclose(
            struct.unpack_from(">f", b, 192)[0],
            1.0 if points == 1 else 0.3 * (454 + 324) / VIEWS,
            rel_tol=1e-6,
        )
        and struct.unpack_from(">fi", b, 216) == (1.0, 0)
        and struct.unpack_from(">3f", b, 228) == (0.0, 0.0, 0.0)
        and b[240:244] == b"OBJT"
        and struct.unpack_from(">4I", b, 372)
        == (PATCHES, 0x18100200 if points == 1 else 0x18100008, 0, 1)
        and struct.unpack_from(">ii", b, 412) == (0, 0)
        and struct.unpack_from(">4si", b, -108) == (b"IMAT", 16)
        and struct.unpack_from(">4si", b, -84) == (b"MINX", 72)
        and struct.unpack_from(">18f", b, -76)
        == (*([0.0] * 9), 10.0, 10.0, 10.0, *([0.0] * 6)),
        f"wrong IMOD model axes, calibration or object layout {path.name}",
    )
    coordinates = np.empty((PATCHES, points, 3), dtype=np.float64)
    for i in range(PATCHES):
        pos = 420 + i * (20 + points * 12)
        require(
            struct.unpack_from(">4s4i", b, pos) == (b"CONT", points, 0, 0, 0),
            "wrong IMOD patch contour",
        )
        coordinates[i] = np.frombuffer(
            b, offset=pos + 20, count=points * 3, dtype=">f4"
        ).reshape(-1, 3)
    require(np.isfinite(coordinates).all(), "nonfinite IMOD model coordinates")
    return coordinates


def correlation(folder: Path, tilt: Floats, text: str) -> Record:
    """Recover the relative .prexf shifts from the printed absolute displacements.

    TilTXCorr 5.1.12 subtracts the mean displacement along the tilt axis and
    scales the perpendicular component by cos(tilt) before taking differences.
    The fixed acquisition has an unambiguous single centering pass.
    """
    rows = re.findall(
        r"(?m)^View +(\d+), shifts +(-?\d+\.\d\d) +(-?\d+\.\d\d) +peak +([-+0-9.Ee]+) *$",
        text,
    )
    order = [*range(22, 42), *range(20, 0, -1)]
    require(
        tilt.shape == (41,)
        and np.isfinite(tilt).all()
        and list(map(int, (r[0] for r in rows))) == order
        and all(math.isfinite(float(r[3])) and float(r[3]) > 0 for r in rows)
        and text.count("PROGRAM EXECUTED TO END.") == 1
        and text.strip().endswith("PROGRAM EXECUTED TO END."),
        "incomplete or invalid inter-image shift report",
    )
    absolute = np.zeros((VIEWS, 2), dtype=np.float64)
    absolute[np.array(order) - 1] = [[float(r[1]), float(r[2])] for r in rows]
    shift = -absolute.mean(axis=0)
    require(np.max(shift) + 0.0051 < 0.1, "unsupported additional recentering pass")
    phi = math.radians(-93.5)
    cross_axis = np.array([math.cos(phi), math.sin(phi)])
    absolute += shift + np.outer(
        (np.cos(np.deg2rad(tilt)) - 1) * (cross_axis @ shift), cross_axis
    )
    _, steps = _transforms(folder, "coarse.prexf")
    errors = abs(np.diff(absolute, axis=0) - steps[1:, :2, 2])
    worst = float(np.max(errors))
    require(
        np.all(steps[:, :2, :2] == np.eye(2))
        and np.all(steps[0] == np.eye(3))
        and worst <= 0.011,
        "inter-image shifts contradict the correlation log",
    )
    return {
        "max_abs_px": worst,
        "screen_px": 0.011,
        "section": int(np.argmax(errors) // 2) + 1,
        "component": "xy"[int(np.argmax(errors) % 2)],
    }


def coarse_transforms(folder: Path) -> tuple[tuple[Transform, ...], Floats]:
    """The zero-order Xftoxg path centers a chain of inter-image shifts."""
    _, steps = _transforms(folder, "coarse.prexf")
    transforms, coarse = _transforms(folder, "coarse.xg")
    require(
        np.all(steps[:, :2, :2] == np.eye(2))
        and np.all(steps[0] == np.eye(3))
        and np.allclose(coarse[:, :2, :2], np.eye(2), atol=2e-6, rtol=0)
        and np.max(abs(np.diff(coarse[:, :2, 2], axis=0) - steps[1:, :2, 2])) <= 0.0011
        and np.max(abs(coarse[:, :2, 2].mean(axis=0))) <= 0.00055,
        "coarse solution disagrees with the inter-image shifts",
    )
    return transforms, coarse


def geometry(
    folder: Path, tilt: Floats, log: str
) -> tuple[tuple[Transform, ...], Record]:
    """IMOD's track positions are in edge coordinates. Residuals are signed."""
    require(
        tilt.shape == (VIEWS,)
        and np.array_equal(_table(folder, "angles.tlt", VIEWS, 1).ravel(), tilt)
        and np.max(np.abs(_table(folder, "fit.tlt", VIEWS, 1).ravel() - tilt))
        <= 0.0050001
        and not _table(folder, "fit.xtilt", VIEWS, 1).any(),
        "unexpected tilt geometry",
    )
    _, coarse = coarse_transforms(folder)
    _, fine = _transforms(folder, "fit.xf")
    transforms, total = _transforms(folder, "total.xf")
    discrepancy = np.abs(fine @ coarse - total)
    matrix_error = float(discrepancy[:, :2, :2].max())
    shift_error = float(discrepancy[:, :2, 2].max())
    require(
        matrix_error <= 2e-6 and shift_error <= 0.0011, "wrong transform composition"
    )
    axes = np.rad2deg(np.arctan2(-total[:, 1, 0], total[:, 0, 0]))
    require(np.ptp(axes) < 0.0001, "varying tilt axis")
    axis = float(axes.mean())
    tracks = _table(folder, "tracks.txt", PATCHES * VIEWS, 5).reshape(PATCHES, VIEWS, 5)
    residuals = _table(folder, "fit.resid", PATCHES * VIEWS, 5, header=True).reshape(
        PATCHES, VIEWS, 5
    )
    xyz = _table(folder, "fit.xyz", PATCHES, 6)
    binary = _model(folder / "tracks.fid", VIEWS)
    fitted = _model(folder / "fit.3dmod", 1)
    require(
        np.array_equal(binary, _model(folder / "patches.fid", VIEWS))
        and np.array_equal(binary[:, :, 2], tracks[:, :, 4])
        and np.max(abs(binary[:, :, :2] - tracks[:, :, 2:4])) <= 0.00501
        and np.max(abs(fitted[:, 0, :] - xyz[:, 1:4])) <= 0.00501,
        "native model disagrees with printed coordinates",
    )
    patches = np.arange(1, PATCHES + 1)
    require(
        np.all(tracks[:, :, 0] == 1)
        and np.all(tracks[:, :, 1] == patches[:, None])
        and np.all(tracks[:, :, 4] == np.arange(VIEWS))
        and np.all(residuals[:, :, 2] == np.arange(VIEWS))
        and np.max(abs(residuals[:, :, :2] - tracks[:, :, 2:4])) <= 0.010001
        and np.array_equal(xyz[:, 0], patches)
        and np.all(xyz[:, 4] == 1)
        and np.array_equal(xyz[:, 5], patches),
        "incomplete patch coverage or identity",
    )
    observed = tracks[:, :, 2:4]
    require(
        np.all(observed >= 0)
        and np.all(observed < [454, 324])
        and all(
            np.unique(view, axis=0).shape[0] == PATCHES
            for view in observed.swapaxes(0, 1)
        ),
        "off-image or repeated track",
    )
    points = xyz[:, 1:4] - [162.0, 227.0, 0.0]
    signed = np.empty_like(observed)
    for k, t in enumerate(np.deg2rad(tilt)):
        projected = np.column_stack(
            (points[:, 0] * math.cos(t) + points[:, 2] * math.sin(t), points[:, 1])
        )
        # Undo the fine alignment to test the observations in the prealigned image.
        predicted = (projected - fine[k, :2, 2]) @ np.linalg.inv(fine[k, :2, :2]).T
        signed[:, k] = predicted + [227.0, 162.0] - observed[:, k]
    agreement = float(np.max(abs(signed - residuals[:, :, 3:])))
    require(agreement <= 0.020, "signed residuals disagree with measured tracks")
    errors: Floats = np.linalg.norm(signed, axis=2)  # 1 px = 10 Å = 1 nm in this fit.
    model = patch_metrics.binary_check(
        fitted[:, 0], binary[:, :, :2], fine[:, :2, :2], tilt, residuals
    )
    return transforms, {
        "patches": PATCHES,
        "views": VIEWS,
        "observations": PATCHES * VIEWS,
        "axis_deg": axis,
        "header_axis_deg": -93.5,
        **patch_report.validate(
            log, errors, axis, tilt, fitted[:, 0], residuals, model
        ),
        "independent_mean_nm": float(errors.mean()),
        "max_residual_nm": float(np.max(errors)),
        "worst_patch_and_z_zero_based": [
            int(i) for i in np.unravel_index(np.argmax(errors), errors.shape)
        ],
        "max_discrepancy_px": agreement,
        "max_matrix_error": matrix_error,
        "max_composition_error_px": shift_error,
    }


def _basis(d: Floats) -> tuple[Floats, ...]:
    return (
        -d * (1 - d) ** 2,
        1 + d * d * (d - 2),
        d * (1 + d * (1 - d)),
        -d * d * (1 - d),
    )


def sample_check(
    source: Pixels,
    aligned: Pixels,
    transforms: tuple[Transform, ...],
    *,
    coarse: bool = False,
) -> Record:
    """Check every interior pixel and the unambiguous exterior fill, one plane at a time."""
    h, w = (324, 454) if coarse else (474, 348)
    require(
        source.shape == (41, 324, 454)
        and aligned.shape == (41, h, w)
        and len(transforms) == 41,
        "wrong stack geometry",
    )
    v, u = np.mgrid[0:h, 0:w].reshape(2, -1)
    report = []
    for k, t in enumerate(transforms):
        uv = np.stack(
            (u - (w - 1) / 2 - t.shift_px[0], v - (h - 1) / 2 - t.shift_px[1])
        )
        x, y = np.linalg.solve(np.array(t.matrix).reshape((2, 2)), uv)
        x += 226.5
        y += 161.5
        valid = (x >= 14) & (x < 454 - 14) & (y >= 14) & (y < 324 - 14)
        exterior = (x < -1) | (x >= 454) | (y < -1) | (y >= 324)
        require(
            not aligned[k].ravel()[exterior].any(),
            f"unexpected reslicing fill at section {k}",
        )
        require(valid.sum() >= 3000, "insufficient interior sampling")
        xo, yo = x[valid], y[valid]
        ix, iy = xo.astype(int), yo.astype(int)
        samples = np.zeros(len(ix))
        for dy, wy in enumerate(_basis(yo - iy), -1):
            for dx, wx in enumerate(_basis(xo - ix), -1):
                samples += source[k, iy + dy, ix + dx] * wy * wx
        err = np.abs(samples - aligned[k, v[valid], u[valid]])
        require(
            float(err.max()) <= 0.004,
            f"unexpected reslicing at section {k}, max absolute difference {err.max()}",
        )
        report.append(
            {
                "section": k,
                "samples": len(ix),
                "exterior": int(exterior.sum()),
                "max_abs": float(err.max()),
                "rms": float(np.sqrt(np.mean(err * err))),
            }
        )
    return {
        "stride": 1,
        "input_border": 14,
        "screen": 0.004,
        "sections": report,
        "max_abs": max(row["max_abs"] for row in report),
        "exterior": sum(int(row["exterior"]) for row in report),
        "samples": sum(int(row["samples"]) for row in report),
    }
