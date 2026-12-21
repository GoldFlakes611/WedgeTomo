"""Offline measured-record checks. Never launch programs or register projects."""

from pathlib import Path

import mrcfile
import numpy as np

from . import acquisition, maps
from .geometry import require
from .measured import Series, read_series
from .readers import fingerprint
from .storage import digest


def _grid(
    path: Path,
    xyz: tuple[int, int, int],
    pitch: float,
    planes: tuple[str, ...],
) -> None:
    """v1 admits only standard, unextended little-endian float32 MRCs."""
    x, y, z = xyz
    require(
        path.stat().st_size == 1024 + 4 * x * y * z, f"unexpected MRC size: {path.name}"
    )
    with mrcfile.mmap(path, mode="r") as file:
        h = file.header
        raw = h.tobytes()
        require(
            raw[208:212] == b"MAP "
            and raw[212:214] in (b"DA", b"DD")
            and int(h.nversion) in (20140, 20141)
            and not any(raw[96:108] + raw[112:196]),
            f"unsupported MRC2014 stack version or extra metadata: {path.name}",
        )
        require(
            (h.nx, h.ny, h.nz) == xyz
            and h.mode == 2
            and h.nsymbt == 0
            and file.data.dtype == np.dtype("<f4")
            and h.ispg == 0,
            f"wrong MRC grid or mode: {path.name}",
        )
        require(
            (h.mx, h.my, h.mz) == (x, y, 1)
            and (h.mapc, h.mapr, h.maps) == (1, 2, 3)
            and h.cellb.tolist() == (90, 90, 90),
            f"wrong axes: {path.name}",
        )
        require(
            (h.nxstart, h.nystart, h.nzstart) == (0, 0, 0)
            and h.origin.tolist() == (0, 0, 0),
            f"unexpected origin: {path.name}",
        )
        spacing = file.voxel_size.tolist()
        require(
            np.isclose(min(spacing), max(spacing), atol=0, rtol=1e-6)
            and np.allclose(spacing, pitch, atol=0, rtol=1e-6),
            f"wrong sampling: {path.name}",
        )
        for i, plane in enumerate(file.data.reshape(z, y, x)):
            require(np.isfinite(plane).all(), f"nonfinite {path.name} section {i}")
            require(
                fingerprint(plane) == planes[i],
                f"plane digest mismatch at section {i}",
            )


def audit(series: Series, root: Path) -> int:
    """Check external evidence against a validated record on a stable local disk."""
    root = root.resolve(strict=True)
    assets = series.assets()
    for asset in assets:
        path = root / asset.path
        require(
            path.resolve() == path and path.is_file(),
            f"missing or unsafe asset: {asset.path}",
        )
        require(digest(path) == asset.sha256, f"changed asset: {asset.path}")
    acquisition.check_sidecar(series, root)
    _grid(
        root / series.stack.path,
        (*series.stack_xy, len(series.views)),
        series.sampling.angpix,
        tuple(v.plane_sha256 for v in series.views),
    )
    for volume in series.volumes:
        density = maps.inspect(root / volume.file.path, mask=False)
        maps.compatible(
            density.grid, maps.Grid(shape_xyz=volume.shape_xyz, angpix=volume.angpix)
        )
    return len(assets)


def inspect(
    path: Path, root: Path | None = None, expected_sha256: str | None = None
) -> dict[str, object]:
    series = read_series(path, expected_sha256)
    return dict(
        profile=series.profile,
        series=series.series_id,
        views=len(series.views),
        included=series.included,
        excluded={v.id: v.exclusion for v in series.views if v.exclusion},
        angpix=series.sampling.angpix,
        stack_xy=series.stack_xy,
        applied=series.applied,
        alignment_estimated=series.fit is not None,
        volumes=[v.file.path for v in series.volumes],
        record_pinned=expected_sha256 is not None,
        assets_checked=audit(series, root) if root is not None else 0,
        scope="Inspection only. No project revision or job created.",
    )
