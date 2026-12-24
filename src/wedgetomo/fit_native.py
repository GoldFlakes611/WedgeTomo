"""Portable readback of the two fixed-angle native fit recipes."""

import hashlib
import math
import struct
import zipfile
from collections.abc import Callable, Iterator

import numpy as np

from . import fields, fit_tables, pixelio, profiles, snapshot
from . import fit_plan as plan
from . import science as s
from .geometry import require
from .markerless import ARETOMO, ORIGIN, PATCH, Series, Solution
from .storage import Record, encode

SECTIONS = "sections.json"


def inventory(cfg: Series, key: str) -> tuple[str, ...]:
    inputs = (plan.STAGED, *plan.HALVES.values()) if key == ARETOMO else ("raw.mrc",)
    return (
        *inputs,
        *plan.controls(cfg, key),
        *(name for step in plan.recipe(cfg, key) for name in (*step.outputs, step.log)),
    )


def manifest(cfg: Series, key: str, halves: dict[str, list[str]]) -> bytes:
    """Keep original exposure identities separate from dense command 1 indices."""
    ranks = cfg.ranks if key == ARETOMO else {}
    rows = [
        dict(
            id=v.id,
            exposure=v.exposure,
            source_section=v.section,
            acquisition=v.acquisition,
            native_section=i,
            native_rank=ranks.get(v.id),
            angle_deg=v.effective_deg,
            dose_e_A2=v.dose_e_A2,
            sha256=v.plane_sha256,
            partners={k: values[i] for k, values in halves.items()},
        )
        for i, v in enumerate(cfg.views)
    ]
    return (
        encode(
            dict(frame=cfg.frame.model_dump(mode="json"), axis_deg=cfg.axis, views=rows)
        )
        + "\n"
    ).encode()


def _stack(
    z: zipfile.ZipFile, name: str, cfg: Series, check: Callable[[], None]
) -> list[str]:
    size = math.prod(cfg.frame.xy) * 4
    n = len(cfg.ids)
    require(
        z.getinfo(name).file_size == 1024 + size * n,
        "incorrect native input stack size",
    )
    result = []
    with z.open(name) as f:
        pixelio.generated_layout(f.read(1024), cfg.frame.xy, n, cfg.frame.angpix)
        for _ in cfg.views:
            check()
            data = f.read(size)
            plane = np.frombuffer(data, dtype="<f4")
            require(
                len(data) == size
                and np.isfinite(plane).all()
                and np.max(plane) > np.min(plane),
                "blank or invalid fitted input",
            )
            result.append(hashlib.sha256(data).hexdigest())
    return result


def read(
    z: zipfile.ZipFile,
    cfg: Series,
    key: str,
    check: Callable[[], None],
    partners: dict[str, list[str]],
) -> tuple[Solution, bytes]:
    names = inventory(cfg, key)
    require(
        sorted(z.namelist()) == sorted((*names, SECTIONS)),
        "unexpected or missing native fit evidence",
    )
    docs = [n for n in names if not n.endswith(".mrc")]
    require(
        sum(z.getinfo(n).file_size for n in (*docs, SECTIONS)) <= snapshot.MAX_DOCS,
        "oversized native fit tables",
    )
    require(
        z.read(SECTIONS) == manifest(cfg, key, partners),
        "changed native section bindings",
    )
    for name, text in plan.controls(cfg, key).items():
        require(
            z.read(name) == text.encode("ascii"),
            "fit controls differ from selected views",
        )
    full = plan.STAGED if key == ARETOMO else "raw.mrc"
    require(
        _stack(z, full, cfg, check) == [v.plane_sha256 for v in cfg.views],
        "fit input differs from selected sections",
    )
    files = {name.removeprefix("out/"): z.read(name) for name in docs}
    if key == ARETOMO:
        for tag, path in plan.HALVES.items():
            require(
                _stack(z, path, cfg, check) == partners[tag],
                "parity section differs from Warp",
            )
        return fit_tables.aretomo(cfg, files), files["scene.aln"]
    require(
        z.getinfo("pre.mrc").file_size
        >= 1024 + len(cfg.views) * 4 * math.prod(cfg.frame.xy),
        "truncated prealigned image",
    )
    return fit_tables.patch(cfg, files), files["total.xf"]


def planes(
    z: zipfile.ZipFile, cfg: Series, check: Callable[[], None]
) -> Iterator[pixelio.Float]:
    """Explicit pinned AreTomo3 mode-2 dialect. Preserve every voxel exactly."""
    shape = (*cfg.frame.xy, plan.DEPTH)
    size = 4 * math.prod(shape[:2])
    require(
        z.getinfo(plan.RAW).file_size == 1024 + size * shape[2],
        "unexpected native WBP size",
    )
    low = math.inf
    high = -math.inf
    with z.open(plan.RAW) as f:
        h = f.read(1024)
        require(
            len(h) == 1024
            and struct.unpack_from("<10i", h) == (*shape, 2, 0, 0, 0, *shape)
            and all(
                math.isclose(length / n, cfg.frame.angpix, rel_tol=1e-6)
                for length, n in zip(
                    struct.unpack_from("<3f", h, 40), shape, strict=True
                )
            )
            and struct.unpack_from("<3f3i", h, 52) == (90, 90, 90, 1, 2, 3)
            and struct.unpack_from("<ii", h, 88) == (0, 0)
            and h[196:216] == bytes(12) + b"MAP\0DD\0\0",
            "incorrect native WBP scale, origin or orientation",
        )
        for _ in range(shape[2]):
            check()
            plane = np.frombuffer(f.read(size), dtype="<f4").reshape(shape[:2][::-1])
            require(np.isfinite(plane).all(), "nonfinite native WBP density")
            low = min(low, float(np.min(plane)))
            high = max(high, float(np.max(plane)))
            yield plane
    require(low < high, "empty WBP density")


def report(cfg: Series, solution: Solution) -> bytes:
    doc = dict(
        engine=solution.engine,
        orientation="raw centered pixels to aligned pixels, R(-axis) then shift",
        origin_rule=ORIGIN,
        native_center_px=solution.fit.native_center_px,
        views=[
            dict(id=v.id, angle_deg=v.effective_deg, shift_px=t)
            for v, t in zip(cfg.views, solution.fit.shifts, strict=True)
        ],
        metrics=[m.model_dump(mode="json") for m in solution.metrics],
        diagnostics=solution.diagnostics,
    )
    return (encode(doc) + "\n").encode()


def fit(cfg: Series, key: str) -> s.Fit:
    return s.Fit(
        model="global-rigid-fixed-tilts",
        axis_deg=cfg.axis,
        method=(plan.LOW_DOSE if cfg.low_dose else "4 by 4 patch tracking")
        if key == PATCH
        else "command 1 global projection matching",
        producer=profiles.get(key).producer,
        tracks=plan.ARCHIVE if key == PATCH else None,
        transforms=plan.XF if key == PATCH else plan.ALN,
        diagnostics=plan.DIAGNOSTICS,
    )


def tracks(
    cfg: Series, solution: Solution
) -> tuple[tuple[s.Tracks, ...], dict[str, fields.Block]]:
    if solution.observations is None:
        return (), {}
    block = fields.Block.pack(
        solution.observations, ("observation", "column"), "index,index,px,px"
    )
    path = s.Tracks(
        block=block.spec.id,
        kind="patch",
        track_ids=tuple(f"patch-{i:02}" for i in range(1, fit_tables.TRACKS + 1)),
        view_ids=cfg.ids,
        frame=cfg.frame.name,
        residual=plan.DIAGNOSTICS,
    )
    path.check(block)
    return (path,), {path.block: block}


def volume(cfg: Series, sol: Solution, parents: tuple[str, ...]) -> s.Volume:
    shape = (*cfg.frame.xy, plan.DEPTH)
    return s.Volume(
        asset=plan.VOLUME,
        shape_xyz=shape,
        voxel_A=(cfg.frame.angpix,) * 3,
        origin_A=sol.fit.first(shape, cfg.frame.angpix),
        producer="AreTomo3",
        algorithm="command 1 weighted backprojection",
        filter="AreTomo3 WBP",
        weighting="unweighted",
        included=cfg.ids,
        parents=parents,
    )


def summary(m: s.Member) -> Record:
    return dict(
        view_ids=[
            v.id for v in sorted(m.views, key=lambda v: v.tilt_order) if v.transform
        ],
        metrics=[metric.model_dump(mode="json") for metric in m.metrics],
        native_sha256=m.resources()[plan.ARCHIVE].sha256,
    )
