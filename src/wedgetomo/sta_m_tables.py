"""Physical RELION to M coordinates and the native Warp particle dialect."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from . import (
    benchmark,
    relion_movie,
    relion_star,
    selections,
    sta_assets,
    sta_average,
    sta_warp_export,
    warp_geometry,
)
from . import particles as p
from . import sta_relion as r
from .geometry import Point, require
from .measured import Record


class Sample(Record):
    """M uses absolute XYZ in Å from grid corner zero, and ZYZ angles in degrees."""

    xyz_A: Point
    angles_deg: Point


def check_tilts(
    path: Path, series: str, geometry: warp_geometry.Geometry, pitch_A: float
) -> None:
    """M reopens all source tilts. Require that same set and depth convention."""
    doc = relion_star.read(path)
    name = series + ".tomostar"
    require(
        doc.keys() == {"global", name}
        and len(doc["global"]) == 1
        and len(doc[name]) == len(geometry.rows),
        "M requires the full matched RELION tilt series",
    )
    relion_movie.check(
        doc["global"][0],
        TomoHand=-1.0 if geometry.inverted else 1.0,
        TomoName=name,
        TomoFrameCount=len(geometry.rows),
        TomoTiltSeriesPixelSize=pitch_A,
    )
    for record, view in zip(doc[name], geometry.rows, strict=True):
        sta_warp_export.check_view(record, view, geometry.level_deg)


def _inside(frame: p.Frame, xyz: Point) -> None:
    require(
        all(0 <= x <= n - 1 for x, n in zip(xyz, frame.grid_crs, strict=True)),
        "M particle outside the registered Warp volume",
    )


def bridge(frame: p.Frame, data: selections.Resolved) -> bytes:
    """MTools reads the legacy coordinate triplet, with shifts in a second pass.

    Collapse the local subtomogram axes and the refined origin into the
    physical point and matrix exactly once. No second shift is supplied.
    """
    require(
        frame.axes_crs == (1, 2, 3) and len(set(frame.pitch_crs_A)) == 1,
        "M needs the original isotropic Warp XYZ grid",
    )
    require(re.fullmatch(r"[A-Za-z0-9_.-]+", frame.series), "ambiguous M series name")
    sta_average.halves(data)
    columns = ["rln" + k for k in ("TomoName", *r.POSITION, *r.ANGLES, "RandomSubset")]
    columns.append("wedgeParticleId")
    lines = [
        "data_",
        "",
        "loop_",
        *(f"_{key} #{i}" for i, key in enumerate(columns, 1)),
    ]
    for uid, particle in data.rows.items():
        require(
            uid == particle.id
            and particle.series == frame.series
            and particle.specimen == frame.specimen
            and not particle.operator
            and data.sources[particle.centre_from].frame == frame,
            "M needs unique physical particles from the registered source frame",
        )
        if not particle.pose:
            raise ValueError(f"{uid}: missing RELION orientation")
        xyz = frame.voxel(particle.position())
        _inside(frame, xyz)
        angles = p.eulers(particle.pose.matrix())
        lines.append(
            " ".join(
                [
                    frame.series + ".tomostar",
                    *(f"{x:.10f}" for x in (*xyz, *angles)),
                    str(particle.half),
                    uid,
                ]
            )
        )
    return ("\n".join(lines) + "\n\n").encode()


def table(path: Path) -> list[r.Row]:
    """Read the single unquoted scalar loop written by M, including hash tokens starting with _."""
    lines = iter(
        x.strip()
        for x in path.read_text(encoding="utf-8-sig").splitlines()
        if x.strip()
    )
    require(
        next(lines, None) == "data_" and next(lines, None) == "loop_",
        f"invalid M STAR {path.name}",
    )
    fields: list[str] = []
    rows: list[r.Row] = []
    for line in lines:
        words = line.split()
        if (
            not rows
            and line.startswith("_")
            and len(words) == 2
            and words[1].startswith("#")
        ):
            key = words[0][1:]
            require(
                key and key not in fields and words[1] == f"#{len(fields) + 1}",
                "invalid M STAR column",
            )
            fields.append(key)
        else:
            require(
                fields and len(fields) == len(words), f"incomplete M STAR {path.name}"
            )
            rows.append(dict(zip(fields, words, strict=True)))
    require(rows, f"empty M STAR {path.name}")
    return rows


def read_particles(
    path: Path,
    source_hash: str,
    frame: p.Frame,
    selected: selections.Resolved,
    samples: int,
    *,
    stationary: bool,
) -> dict[str, tuple[Sample, ...]]:
    result: dict[str, tuple[Sample, ...]] = {}
    expected = {
        f"wrp{k}{i}" for k in (*r.POSITION, *r.ANGLES) for i in range(1, samples + 1)
    }
    expected.update(
        ["wrpSourceName", "wrpSourceHash", "wrpRandomSubset", "wedgeParticleId"]
    )
    for rec in table(path):
        require(rec.keys() == expected, "unexpected M trajectory fields")
        uid = rec["wedgeParticleId"]
        require(
            uid in selected.rows and uid not in result,
            f"unknown or repeated M particle {uid}",
        )
        row = selected.rows[uid]
        require(
            rec["wrpSourceHash"] == source_hash
            and rec["wrpSourceName"] == frame.series + ".tomostar"
            and row.half is not None
            and rec["wrpRandomSubset"] == str(row.half),
            f"{uid}: M source or half-set changed",
        )
        track = []
        for i in range(1, samples + 1):
            obs = Sample(
                xyz_A=p.point(np.array([float(rec[f"wrp{k}{i}"]) for k in r.POSITION])),
                angles_deg=p.point(
                    np.array([float(rec[f"wrp{k}{i}"]) for k in r.ANGLES])
                ),
            )
            vox = p.point(np.asarray(obs.xyz_A) / frame.pitch_crs_A)
            _inside(frame, vox)
            if stationary:
                expected_xyz = (
                    np.asarray(frame.voxel(row.position())) * frame.pitch_crs_A
                )
                require(
                    row.pose is not None
                    and np.allclose(expected_xyz, obs.xyz_A, atol=0.002, rtol=0)
                    and np.allclose(
                        row.pose.matrix(), p.rotation(obs.angles_deg), atol=1e-5, rtol=0
                    ),
                    f"{uid}: M import changed the physical centre or orientation",
                )
            track.append(obs)
        result[uid] = tuple(track)
    require(result.keys() == selected.rows.keys(), "M particle set incomplete")
    return result


def delta(frame: p.Frame, sample: Sample) -> p.Delta:
    """Absorb the refined origin into the new extraction centre."""
    xyz = p.point(np.asarray(sample.xyz_A) + frame.origin_A)
    return p.Delta(
        xyz_A=xyz, pose=p.Pose(angles_deg=sample.angles_deg), image="invalidated"
    )


def curves(
    path: Path, maps: dict[str, sta_assets.Asset], resolution_A: float
) -> tuple[benchmark.HalfMaps, ...]:
    first, second = sta_average.pair(maps)
    (mask,) = (m for m in maps.values() if m.registration.role == "mask")
    grid = first.grid()
    rows = table(path)
    require(len(rows) == grid.shape_xyz[0] // 2, "incomplete native M FSC")
    frequencies = []
    for i, row in enumerate(rows):
        spacing = float(row["wrpResolution"])
        expected = i / (grid.shape_xyz[0] * grid.angpix)
        require(
            (i == 0 and spacing == math.inf)
            or (
                i > 0
                and spacing > 0
                and math.isclose(expected, 1 / spacing, rel_tol=1e-6)
            ),
            "M FSC and map frequency grids disagree",
        )
        frequencies.append(expected)
    return tuple(
        benchmark.HalfMaps(
            group=str(first.registration.half_group),
            half1=first.file.sha256,
            half2=second.file.sha256,
            frequency_per_A=tuple(frequencies),
            fsc=tuple(float(row["wrpFSC" + key]) for row in rows),
            criterion="M "
            + key
            + (
                " 0.143, native GlobalResolution"
                if key == "Corrected"
                else " diagnostic"
            ),
            resolution_A=resolution_A if key == "Corrected" else None,
            mask=mask.file.sha256 if key != "Unmasked" else None,
        )
        for key in ("Corrected", "Unmasked", "Masked", "Randomized")
    )
