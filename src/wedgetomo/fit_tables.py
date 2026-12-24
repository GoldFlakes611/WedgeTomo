"""Read the fixed IMOD and AreTomo3 global tables without the native programs."""

import math
import re
import struct
from collections.abc import Mapping

import numpy as np

from . import science as s
from .geometry import require
from .markerless import Series, Solution, Vector, center, rotation, translations

Files = Mapping[str, bytes]
TRACKS = 16


def _table(content: bytes, n: int, m: int, *, skip: int = 0) -> Vector:
    lines = content.decode("ascii").splitlines()[skip:]
    require(
        len(lines) == n and all(len(line.split()) == m for line in lines),
        "missing or extra native alignment rows or columns",
    )
    result = np.array([line.split() for line in lines], dtype=np.float64)
    require(np.isfinite(result).all(), "nonfinite native fit")
    return result


def _xf(content: bytes, n: int) -> tuple[Vector, Vector]:
    table = _table(content, n, 6)
    return table[:, :4].reshape(n, 2, 2), table[:, 4:]


def _models(data: bytes, series: Series, *, fit: bool = False) -> Vector:
    n = len(series.views)
    count = 1 if fit else n
    step = 20 + count * 12
    # IMOD V1.2, one object with one contour per patch. IMOD stores XY
    # in edge coordinates (the first detector pixel is centered on 0.5).
    require(
        len(data) == 420 + TRACKS * step + 108
        and data.startswith(b"IMODV1.2")
        and data.endswith(b"IEOF")
        and struct.unpack_from(">4iI", data, 136) == (512, 512, n, 1, 0xFE00)
        and data[240:244] == b"OBJT"
        and struct.unpack_from(">4I", data, 372)
        == (TRACKS, 0x18100200 if fit else 0x18100008, 0, 1)
        and struct.unpack_from(">4si", data, -84) == (b"MINX", 72)
        and all(
            math.isclose(x, series.frame.angpix, rel_tol=1e-6)
            for x in struct.unpack_from(">3f", data, -40)
        ),
        "unexpected patch model layout, calibration or coverage",
    )
    coords = np.empty((TRACKS, count, 3), dtype=np.float64)
    for i in range(TRACKS):
        off = 420 + i * step
        require(
            struct.unpack_from(">4s4i", data, off) == (b"CONT", count, 0, 0, 0),
            "incomplete patch contour",
        )
        coords[i] = np.frombuffer(
            data, offset=off + 20, count=3 * count, dtype=">f4"
        ).reshape(count, 3)
    require(np.isfinite(coords).all(), "nonfinite patch coordinates")
    return coords


def _sections(count: int, pitch: float) -> Vector:
    """Exact binary Z of each patch section written by IMOD 5.1.12.

    tiltxcorr.f90 sets Z to iz-1. scaleModelToImage then converts to
    physical units, and imodel_fwrap.c multiplies by a rounded reciprocal
    before saving. The symmetric staged stack has zero origin. Do both
    multiplies in native precision, retaining the exact integer text IDs.
    """
    scaled = np.arange(count, dtype=np.float32) * np.float32(pitch)
    return (scaled * np.float32(1.0 / pitch)).astype(np.float64)


def _observed(series: Series, files: Files) -> tuple[Vector, Vector, Vector]:
    n = len(series.ids)
    count = TRACKS * n
    xyz = files["fit.xyz"].decode("ascii").splitlines()
    require(len(xyz) == TRACKS, "incomplete fitted patch locations")
    header = xyz[0].split()
    require(
        len(header) == 11
        and header[6] == "Pix:"
        and abs(float(header[7]) - series.frame.angpix) <= 0.0000051
        and header[8:] == ["Dim:", "512", "512"],
        "invalid fitted patch grid",
    )
    xyz[0] = " ".join(header[:6])
    table = _table("\n".join(xyz).encode(), TRACKS, 6)
    points = _models(files["fit.3dmod"], series, fit=True)[:, 0]
    traces = _models(files["tracks.fid"], series)
    text = _table(files["tracks.txt"], count, 5).reshape(TRACKS, n, 5)
    obs = traces[:, :, :2]
    require(
        np.array_equal(traces, _models(files["patches.fid"], series))
        and np.array_equal(table[:, 0], np.arange(1, TRACKS + 1))
        and np.all(table[:, 4] == 1)
        and np.array_equal(table[:, 5], table[:, 0])
        and np.max(abs(table[:, 1:4] - points)) <= 0.00501
        and np.all(text[:, :, 0] == 1)
        and np.all(text[:, :, 1] == table[:, 0, None])
        and np.all(text[:, :, 4] == np.arange(n))
        and np.all(
            traces[:, :, 2]
            == _sections(n, struct.unpack_from(">f", files["tracks.fid"], -32)[0])
        )
        and np.max(abs(text[:, :, 2:4] - obs)) <= 0.00501
        and np.all((obs >= 0) & (obs < 512))
        and all(len(np.unique(row, axis=0)) == TRACKS for row in obs.swapaxes(0, 1)),
        "patch identities, sections or coordinates disagree",
    )
    raw = files["fit.resid"]
    require(
        raw.partition(b"\n")[0].split() == [str(count).encode(), b"residuals"],
        "missing native patch residuals",
    )
    residuals = _table(raw, count, 5, skip=1).reshape(TRACKS, n, 5)
    require(
        np.all(residuals[:, :, 2] == np.arange(n))
        and np.max(abs(residuals[:, :, :2] - obs)) <= 0.0051,
        "wrong patch residual identities",
    )
    return points - [256.0, 256.0, 0.0], obs, residuals[:, :, 3:]


def patch(series: Series, files: Files) -> Solution:
    series.check("imod.patch")
    n = len(series.ids)
    angles = np.array(series.angles)
    require(
        np.max(abs(_table(files["fit.tlt"], n, 1)[:, 0] - angles)) <= 0.005001
        and not _table(files["fit.xtilt"], n, 1).any(),
        "IMOD modified fixed tilts",
    )
    initial, steps = _xf(files["coarse.prexf"], n)
    coarse, offset = _xf(files["coarse.xg"], n)
    fine, addition = _xf(files["fit.xf"], n)
    matrix, shift = _xf(files["total.xf"], n)
    dm = float(np.max(abs(matrix - fine @ coarse)))
    dt = float(np.max(abs(shift - np.einsum("nij,nj->ni", fine, offset) - addition)))
    require(
        np.all(initial == np.eye(2))
        and not steps[0].any()
        and np.max(abs(coarse - np.eye(2))) <= 2e-6
        and np.max(abs(np.diff(offset, axis=0) - steps[1:])) <= 0.0011
        and np.max(abs(offset.mean(0))) <= 0.00055
        and dm <= 3e-6
        and dt <= 0.003
        and np.max(abs(matrix - np.array(rotation(series.axis)).reshape(2, 2))) <= 3e-6
        and np.max(abs(np.linalg.det(matrix) - 1)) <= 3e-6,
        "IMOD rigid transform or composition differs from fixed geometry",
    )
    points, obs, reported = _observed(series, files)
    signed = np.empty_like(obs)
    raw = np.empty((TRACKS, n, 4), dtype="<f8")
    for k, a in enumerate(np.deg2rad(angles)):
        projected = np.column_stack(
            [points[:, 0] * math.cos(a) + points[:, 2] * math.sin(a), points[:, 1]]
        )
        pre = obs[:, k] - 256.0
        signed[:, k] = np.linalg.solve(fine[k], (projected - addition[k]).T).T - pre
        # Convert the observed prealigned point back to a pixel index on the original.
        raw[:, k, 0] = np.arange(TRACKS)
        raw[:, k, 1] = k
        raw[:, k, 2:] = np.linalg.solve(coarse[k], (pre - offset[k]).T).T + 255.5
    delta = float(np.max(abs(signed - reported)))
    errors = np.linalg.norm(signed, axis=2) * series.frame.angpix / 10
    mean = float(errors.mean())
    sd = float(errors.std(ddof=1))
    log = files["fit.log"].decode("utf8")
    stats = re.findall(r"Residual error mean and sd:\s+([.0-9]+)\s+([.0-9]+) nm", log)
    require(
        len(stats) == 1
        and abs(float(stats[0][0]) - mean) <= 0.008
        and abs(float(stats[0][1]) - sd) <= 0.008
        and delta <= 0.020
        and np.all((raw[:, :, 2:] >= -0.5) & (raw[:, :, 2:] <= 511.5)),
        "IMOD signed residuals, scale or patch support disagree",
    )
    metrics = tuple(
        s.Metric(
            name=name,
            value=value,
            unit="nm",
            population="tracked patch observations",
            count=TRACKS * n,
            method="Euclidean error in prealigned detector",
        )
        for name, value in [
            ("mean residual", mean),
            ("residual SD", sd),
            ("median residual", float(np.median(errors))),
            ("peak residual", float(np.max(errors))),
        ]
    )
    return Solution(
        "imod.patch",
        center(series.angles, translations(shift)),
        metrics,
        {
            "matrix_error": dm,
            "composition_error_px": dt,
            "signed_residual_error_px": delta,
            "signed_residuals_px": signed.tolist(),
            "native_xyz_px": points.tolist(),
            "per_view_median_nm": np.median(errors, axis=0).tolist(),
            "per_view_max_nm": errors.max(axis=0).tolist(),
        },
        raw.reshape(-1, 4),
    )


def aretomo(series: Series, files: Files) -> Solution:
    series.check("aretomo3.global")
    n = len(series.views)
    raw = files["scene.aln"]
    header = raw.decode("ascii").splitlines()[:7]
    require(
        len(header) == 7
        and header[1:3] == [f"# RawSize = 512 512 {n}", "# NumPatches = 0"]
        and header[3].split() == ["#", "AlphaOffset", "=", "0.00"]
        and header[4].split() == ["#", "BetaOffset", "=", "0.00"]
        and header[5].startswith("# Thickness = ")
        and int(header[5].split()[-1]) > 0
        and header[6].split()
        == "# SEC ROT GMAG TX TY SMEAN SFIT SCALE BASE TILT".split(),
        "unsupported native size, dark views, offsets or local patches",
    )
    rows = _table(raw, n, 10, skip=7)
    require(
        np.array_equal(rows[:, 0], np.arange(1, n + 1))
        and np.max(abs(rows[:, 1] - series.axis)) <= 0.000051
        and np.all(rows[:, 2] == 1)
        and np.all(rows[:, 5:9] == [1, 1, 1, 0])
        and np.max(abs(rows[:, 9] - series.angles)) <= 0.005001,
        "AreTomo3 changed sections, axis, magnification or tilt",
    )
    matrix = np.array(rotation(series.axis)).reshape(2, 2)
    shift = -rows[:, 3:5] @ matrix.T
    out = "scene_Imod/scene_"
    xf, t = _xf(files[out + "st.xf"], n)
    dm = float(np.max(abs(xf - matrix)))
    dt = float(np.max(abs(t - shift)))
    require(
        dm <= 0.0006
        and dt <= 0.007
        and not _table(files[out + "st.xtilt"], n, 1).any()
        and np.all(_table(files[out + "st.tlt"], n, 1)[:, 0] == rows[:, 9]),
        "mode 1 transformations or angle table disagree with ALN",
    )
    ranks = series.ranks
    order = files[out + "order_list.csv"]
    require(
        order.partition(b"\n")[0].strip() == b"ImageNumber, TiltAngle",
        "missing native acquisition list",
    )
    ledger = _table(order.replace(b",", b" "), n, 2, skip=1)
    require(
        np.array_equal(ledger[:, 0], np.arange(1, n + 1))
        and all(
            abs(ledger[ranks[v.id] - 1, 1] - v.effective_deg) <= 0.005001
            for v in series.views
        ),
        "AreTomo3 order or exposure count disagrees with selected views",
    )
    info = files["TiltSeries_Metrics.csv"].decode("ascii").splitlines()
    require(
        len(info) == 2 and info[1].split(",")[0] == "scene.mrc",
        "expected one native metrics row",
    )
    metric = np.array([float(x) for x in info[1].split(",")[1:]])
    maximum = float(np.max(np.linalg.norm(shift, axis=1)))
    require(
        metric.shape == (15,)
        and np.isfinite(metric).all()
        and metric[0] == int(header[5].split()[-1])
        and abs(metric[1] - series.axis) <= 0.005001
        and abs(metric[2] - maximum) <= 0.006
        and not metric[3:9].any()
        and abs(metric[10] - series.frame.angpix) <= 0.005001
        and metric[11] == 2.7
        and not metric[12:].any(),
        "AreTomo3 reported different dimensions, optics, axis or motion",
    )
    log = files["aretomo.log"].decode("utf8")
    require(
        all(
            text in log
            for text in (
                "Skip CTF estimation.",
                "High tension: 0",
                "Projection matching measurements",
                "start WBP reconstruction",
                "Flip volume from xzy view to xyz view.",
                "MRC file saved:",
                "Processed (GPU 0): scene",
                "All threads have finished, program exits.",
            )
        ),
        "incomplete AreTomo3 projection matching or WBP",
    )
    metric_row = s.Metric(
        name="maximum native shift",
        value=maximum,
        unit="px",
        population="selected views",
        count=n,
        method="Euclidean distance in raw ALN coordinates",
    )
    return Solution(
        "aretomo3.global",
        center(series.angles, translations(shift)),
        (metric_row,),
        {
            "matrix_error": dm,
            "composition_error_px": dt,
            "estimated_thickness_px": int(metric[0]),
            "native_shifts_px": rows[:, 3:5].tolist(),
        },
    )
