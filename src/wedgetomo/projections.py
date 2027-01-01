"""Bounded projection reads, physical resampling and deterministic image products."""

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import pixelio, snapshot
from . import science as s
from .fields import Detector, Mapping
from .geometry import require
from .storage import digest


def rigid_plane(plane: pixelio.Plane, transform: Mapping) -> pixelio.Float:
    """Pull a forward rigid mapping onto the target grid. Off-grid pixels are zero."""
    require(transform.local is None, "an inverse for this field is not defined")
    w, h = transform.source.xy
    width, height = transform.target.xy
    pixelio.bounds((width, height), 1)
    require(plane.shape == (h, w) and np.isfinite(plane).all(), "invalid rigid source")
    dx, dy = transform.rigid.shift_px
    a, b, c, d = transform.rigid.matrix
    scale = transform.target.angpix / transform.source.angpix / (a * d - b * c)
    require(
        math.isfinite(scale) and 0 < scale <= 1e4 and max(abs(dx), abs(dy)) < 1e7,
        "unsupported rigid scale or shift",
    )
    result = np.empty((height, width), dtype="<f4")
    x = np.arange(width, dtype=np.float64)[None, :] - (width - 1) / 2 - dx
    for first in range(0, height, 32):
        stop = min(height, first + 32)
        y = np.arange(first, stop, dtype=np.float64)[:, None] - (height - 1) / 2 - dy
        u = (d * x - b * y) * scale + (w - 1) / 2
        v = (a * y - c * x) * scale + (h - 1) / 2
        ix = np.floor(u).astype(np.int64)
        iy = np.floor(v).astype(np.int64)
        fx, fy = u - ix, v - iy
        values = np.zeros_like(u)
        for j, wy in ((iy, 1 - fy), (iy + 1, fy)):
            for i, wx in ((ix, 1 - fx), (ix + 1, fx)):
                valid = (i >= 0) & (i < w) & (j >= 0) & (j < h)
                values[valid] += plane[j[valid], i[valid]] * wx[valid] * wy[valid]
        result[first:stop] = values
    require(np.isfinite(result).all(), "nonfinite resampled image")
    return result


def _window(edge: int) -> pixelio.Scale:
    i = np.arange(512, dtype=np.float64)
    distance = np.minimum(np.minimum(i, 511 - i), edge)
    taper = np.sin(distance * (math.pi / (2 * edge))) ** 2
    window: pixelio.Scale = taper[:, None] * taper[None, :]
    return window


def _windowed_pull(plane: pixelio.Plane, transform: Mapping) -> pixelio.Float:
    """Remove the pedestal and taper the original detector before a single pull."""
    require(
        plane.shape == transform.source.xy == transform.target.xy == (512, 512)
        and transform.source.angpix == transform.target.angpix,
        "apodization requires equal 512-square grids",
    )
    work = plane.astype(np.float64)
    work -= work.mean()
    prepared = np.asarray(work * _window(32), dtype="<f4")
    return rigid_plane(prepared, transform)


def apodized_plane(plane: pixelio.Plane, transform: Mapping) -> pixelio.Float:
    """Taper both rectangles without changing pixel centers or orientation."""
    return np.asarray(_windowed_pull(plane, transform) * _window(32), dtype="<f4")


def _binomial(plane: pixelio.Float) -> pixelio.Scale:
    """Centered order-16 convolution with zero exterior and fixed summation order."""
    data = plane.astype(np.float64)
    for axis in (1, 0):
        padded = np.pad(data, ((0, 0), (8, 8)) if axis else ((8, 8), (0, 0)))
        result = np.zeros_like(data)
        for i in range(17):
            region = slice(i, i + data.shape[axis])
            shifted = padded[:, region] if axis else padded[region, :]
            result += shifted * (math.comb(16, i) / 65536)
        data = result
    return data


def lowpass_plane(plane: pixelio.Plane, transform: Mapping) -> pixelio.Float:
    """Explicit reduced-bandwidth structural control. Keep all pixels and views."""
    smooth = _binomial(_windowed_pull(plane, transform))
    return np.asarray(smooth * _window(64), dtype="<f4")


def view_order(member: s.Member) -> tuple[s.Exposure, ...]:
    by_id = {v.id: v for v in member.views}
    return tuple(by_id[uid] for uid in member.included)


def image(root: Path, member: s.Member, view: s.Exposure) -> pixelio.Plane:
    if not member.frame or not view.image:
        raise ValueError("expected a corrected image for each included exposure")
    asset = member.resources()[view.image]
    require(asset.branch == "unweighted", "only unweighted views can be stacked")
    with snapshot.open_asset(root, asset) as stream:
        pixels = next(
            pixelio.mrc_planes(stream, member.frame.xy, 1, member.frame.angpix)
        )
    require(
        pixelio.plane_sha256(pixels) == view.plane_sha256, "view or pixel order changed"
    )
    return pixels


def verify_sum(plane: pixelio.Plane, frame: Detector, asset: s.Resource) -> None:
    """A generated sum has a fixed single-section header as well as pixels."""
    expected, _ = pixelio.replay_stack(frame.xy, 1, frame.angpix, lambda: (plane,))
    require(
        expected == asset.sha256,
        "integrated image digest disagrees with recovered pixels",
    )


@dataclass(frozen=True)
class Stack:
    asset: s.Resource
    frame: Detector
    ids: tuple[str, ...]
    views: tuple[s.Exposure, ...]
    original_digests: bool

    @classmethod
    def from_member(cls, member: s.Member, *, aligned: bool) -> "Stack":
        role = member.aligned if aligned else member.stack
        ids = member.aligned_ids if aligned else member.stack_ids
        frame = member.frame
        if not role or not frame:
            raise ValueError("missing projection stack or physical frame")
        files = member.resources()
        require(files[role].branch == "unweighted", "expected an unweighted stack")
        rows = view_order(member)
        require(
            bool(rows)
            and len(ids) == len(set(ids))
            and set(member.included) <= set(ids),
            "incomplete projection identities",
        )
        if aligned and (member.stack or rows[0].transform):
            tr = rows[0].transform
            if not tr:
                raise ValueError("missing target frame")
            frame = tr.target
        return cls(files[role], frame, ids, rows, not aligned or not member.stack)

    def planes(
        self, root: Path, check: Callable[[], None] = lambda: None
    ) -> Iterator[pixelio.Plane]:
        positions = {uid: i for i, uid in enumerate(self.ids)}
        size = 4 * math.prod(self.frame.xy)
        with snapshot.open_asset(root, self.asset) as stream:
            pixelio.mrc_header(stream, self.frame.xy, len(self.ids), self.frame.angpix)
            for row in self.views:
                check()
                k = positions[row.id]
                values = pixelio.read_at(stream, 1024 + k * size, size)
                plane = np.frombuffer(values, dtype="<f4").reshape(self.frame.xy[::-1])
                require(np.isfinite(plane).all(), "nonfinite projection")
                if self.original_digests:
                    require(
                        pixelio.plane_sha256(plane) == row.plane_sha256,
                        "projection section and original digest disagree",
                    )
                yield plane


@dataclass
class Writer:
    """Use the same expected plane stream for writing and pre-publication replay."""

    directory: Path
    check: Callable[[], None]
    verify: bool = False
    files: dict[str, Path] = field(default_factory=dict)
    hashes: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def stack(
        self,
        role: str,
        kind: str,
        frame: Detector,
        n: int,
        values: Iterable[pixelio.Plane],
        *,
        branch: str = "unweighted",
        volume: bool = False,
        origin_A: tuple[float, float, float] | None = None,
    ) -> s.Resource:
        require(role not in self.files, "duplicate image output")
        target = self.directory / role
        self.check()
        self.hashes[role] = pixelio.write_stack(
            target,
            frame.xy,
            n,
            frame.angpix,
            values,
            volume=volume,
            origin_A=origin_A,
            verify=self.verify,
        )
        self.files[role] = target
        return s.Resource.model_validate(
            dict(
                role=role,
                path=f"staged/{role}",
                kind=kind,
                branch=branch,
                sha256=digest(target),
                size=target.stat().st_size,
            )
        )
