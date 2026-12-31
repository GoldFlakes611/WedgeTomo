"""Researcher choices for two specific public tilt series. No backend calls."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import mrcfile
import numpy as np
from numpy.typing import NDArray
from recipe_steps import report

from wedgetomo import (
    sta_assets,
    sta_jobs,
    sta_particles,
    sta_pixels,
    sta_relion,
    storage,
)
from wedgetomo.geometry import Point, require
from wedgetomo.recipes import Recipe


def sample(
    root: Path, reconstruction: str, revision: str, settings: storage.Record
) -> list[str]:
    """Take 32 well-spaced visible centres on each shell, keeping each in one half."""
    spec = sta_pixels.Extract.model_validate_json(storage.encode(settings))
    series: storage.Record = sta_jobs.inspect(root, reconstruction).result
    nx, ny = series["view_grid_xy"]
    g = sta_relion.series_source(root, reconstruction).geometry["TS_01"]
    shapes = [(nx, ny)] * len(g.views)
    data = sta_particles.load(root, revision)
    groups = defaultdict[str, list[str]](list)
    counts = {}
    for uid, row in data.rows.items():
        src = data.sources[row.centre_from].observation
        counts[uid] = sum(
            sta_pixels.expected_visibility(g, row.position(), shapes, spec)
        )
        if counts[uid] >= spec.min_frames:
            groups[str(src.native["sphere"])].append(uid)
    require(len(groups) == 4, "review coverage of all four shells")
    selected = []
    for shell, group in sorted(groups.items()):
        pts = np.asarray([data.rows[k].position() for k in group])
        halves = {data.rows[k].half for k in group}
        require(
            len(halves) == 1 and len(group) >= 32, f"review {shell} half and coverage"
        )
        i = max(range(len(group)), key=lambda j: (counts[group[j]], pts[j, 2]))
        gaps = np.full(len(group), np.inf)
        for _ in range(32):
            selected.append(group[i])
            gaps = np.minimum(gaps, np.linalg.norm(pts - pts[i], axis=1))
            i = int(np.argmax(gaps))
    require(
        Counter(data.rows[k].half for k in selected) == {1: 64, 2: 64},
        "expected 64 particles per half",
    )
    return selected


def balanced(root: Path, revision: str) -> list[str]:
    data = sta_particles.load(root, revision)
    halves = [sorted(k for k, r in data.rows.items() if r.half == i) for i in (1, 2)]
    require(all(len(h) >= 16 for h in halves), "need 16 particles per half")
    return halves[0][:16] + halves[1][:16]


def split(root: Path, revision: str) -> dict[str, int]:
    rows = sta_particles.load(root, revision).rows
    positions = {k: r.position() for k, r in rows.items()}
    require(
        len(set(positions.values())) == len(rows),
        "review coincident matches before splitting",
    )
    order = sorted(rows, key=positions.__getitem__)
    indices = np.random.default_rng(70491).permutation(len(order))
    return {order[j]: i % 2 + 1 for i, j in enumerate(indices)}


def sources(root: Path, revision: str) -> list[str]:
    data = sta_particles.load(root, revision)
    names = {data.sources[r.centre_from].observation.source for r in data.rows.values()}
    require(len(names) == 1, "review precedence for multiple sources")
    return sorted(names)


def shell_profile(
    volume: NDArray[np.float32], center: Point, radius: float
) -> tuple[float, float]:
    """Compare five-slice equatorial medians at the inner contour and inside it."""
    x, y, z = center
    section = round(z)
    slab = volume[section - 2 : section + 3].mean(axis=0)
    yy, xx = np.ogrid[: slab.shape[0], : slab.shape[1]]
    distance = np.hypot(xx - x, yy - y) - radius
    shell = slab[np.abs(distance) <= 2]
    inside = slab[(distance >= -10) & (distance <= -5)]
    return float(np.median(shell)), float(np.median(inside))


def shells(
    root: Path, revision: str, s: storage.Record
) -> dict[str, tuple[float, float]]:
    asset = sta_assets.load(root, revision, "volume", name=s["display"])
    h = asset.header
    require(
        h.axes_crs == (1, 2, 3)
        and h.dimensions_crs == (540, 540, 270)
        and h.sampling_A is not None
        and all(abs(p - 10) < 0.001 for p in h.sampling_A),
        "review the four spheres on this display grid",
    )
    path = asset.file.locate(root, s["display"], verify=True)
    with mrcfile.mmap(path, mode="r") as volume:
        return {
            x["id"]: shell_profile(volume.data, x["center_xyz"], x["radius_px"])
            for x in s["spheres"]
        }


def review(root: Path, label: str, recipe: Recipe) -> None:
    """Present and check evidence before replaying the next decision."""
    settings = recipe.parameters["settings"]
    if not isinstance(settings, dict):
        raise ValueError("expected an STA settings record")
    s: storage.Record = settings
    pins = recipe.pins

    def series() -> storage.Record:
        return sta_jobs.inspect(root, pins["series"]).result

    def show(**fields: object) -> None:
        report(event="review", step=label, pins=pins, reason=s.get("reason"), **fields)

    if label == "review":
        q = series()["quality"]
        blocked = {
            k: v["flat_products"] for k, v in q.items() if v.get("exclusion_required")
        }
        show(
            blocked=blocked,
            views=len(q),
            motion_A={k: v["total_motion_A"] for k, v in q.items()},
        )
        require(
            len(q) == 41 and blocked == {k: ["even"] for k in s["excluded"]},
            "review blocked views",
        )
    elif label == "spheres":
        bands = shells(root, pins["series"], s)
        show(display=s["display"], sha256=s["sha256"], shell_inside=bands)
        require(
            all(a < b for a, b in bands.values()),
            "review shell centres on this display",
        )
    elif label in ("subset", "model-selection"):
        show(selected=len(s["ids"]))
    elif s.get("distance_A"):
        data = sta_particles.load(root, pins["particles"])
        points = np.asarray([r.position() for r in data.rows.values()])
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        np.fill_diagonal(distances, np.inf)
        show(
            nearest_A=float(distances.min()),
            cutoff_A=s["distance_A"],
            particles=len(points),
        )
    elif label == "choose":
        rows = sta_particles.load(root, pins["particles"]).rows
        counts = Counter((r.class_id, r.half) for r in rows.values())
        show(class_halves={str(k): v for k, v in counts.items()}, classes=s["classes"])
        chosen = [counts[(1, 1)], counts[(1, 2)]]
        require(
            min(chosen) > 0 and sum(chosen) <= 64,
            "review class 1 half sets and extraction budget",
        )
    elif label in ("alignment-mask", "fsc-mask", "binary"):
        asset = sta_assets.load(root, pins["map"], "reference", name=s["name"])
        h, reg = asset.header, asset.registration
        n, pitch, sym = (64, 4.0, "O") if label == "binary" else (128, 2.7, "C6")
        show(
            dimensions=h.dimensions_xyz,
            sampling_A=h.sampling_A,
            symmetry=reg.applied_symmetry,
            density=[h.minimum, h.maximum],
            mask=s["values"],
        )
        require(
            h.dimensions_xyz == (n, n, n)
            and h.sampling_A is not None
            and all(abs(p - pitch) < 0.001 for p in h.sampling_A)
            and reg.origin == "centered"
            and reg.applied_symmetry == sym,
            "review mask grid and symmetry",
        )
        if label == "binary":
            require(
                h.minimum < s["values"]["ini_threshold"] < h.maximum,
                "review binary threshold on this map",
            )
    elif recipe.parameters["operation"] == "warp-import":
        q = series()["quality"]
        medians = [v["median"] for v in q.values()]
        motion = max(v["motion_mean_A"] for v in q.values())
        fit = max(v["resolution_A"] for v in q.values())
        show(
            views=len(q),
            signal=[min(medians), max(medians)],
            max_motion_A=motion,
            worst_fit_A=fit,
        )
        require(
            len(q) == 41
            and min(medians) > s["min_intensity"] * np.median(medians)
            and motion < 10
            and fit < 20,
            "review frame quality",
        )
    elif label == "hand":
        check = series()["decisions"]["hand_check"]
        show(defocus=check, flip=s["flip"])
        require(
            check["consistent"]
            and min(check[k] for k in ("native_y", "individual_y", "reported")) > 0,
            "review defocus sign",
        )
    elif label == "threshold":
        pair = {
            key: sta_jobs.inspect(root, pins[key]).result
            for key in ("original", "flipped")
        }
        show(
            searches={
                k: {name: d[name] for name in ("top_mean", "count", "score_range")}
                for k, d in pair.items()
            },
            minimum=s["minimum"],
        )
    elif label == "halves":
        sizes = Counter(s["halves"].values())
        show(counts=sizes, seed=70491)
        require(
            set(sizes) == {1, 2} and sum(sizes.values()) <= 326,
            "review TS_1 halves and extraction budget",
        )
