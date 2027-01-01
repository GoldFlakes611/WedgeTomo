"""Pixel dependencies and native layout validation for RELION tomography."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import Field, JsonValue, model_validator

from . import particles as p
from . import relion_geometry, relion_star, sta_builds, sta_files, sta_options
from . import sta_relion as r
from .geometry import Point, require
from .measured import Positive, Record, Size


class Extract(Record):
    representation: Literal["relion-stack2d", "relion-pseudo3d"]
    box: Size
    crop: Size
    binning: Positive
    min_frames: Size = 1
    max_dose: float = -1.0
    options: dict[str, JsonValue] = {}
    threads: int = Field(default=1, ge=1)
    ranks: int = Field(default=1, ge=1)

    @property
    def flat(self) -> bool:
        return self.representation == "relion-stack2d"

    @property
    def applied(self) -> bool:
        return bool(self.options.get("apply_orientations")) or not self.options.get(
            "dont_apply_offsets"
        )

    def transformed(self, row: p.Particle) -> tuple[Point, p.Pose | None]:
        """The exact project state after absorbing requested origins and angles.

        Preserve absent priors. The zeros required in a rectangular native
        table do not constitute a new orientation measurement.
        """
        pose = row.pose
        if not pose or not self.applied:
            return row.xyz_A, pose
        zero = (0.0, 0.0, 0.0)
        if pose.origin_A and pose.origin_A != zero:
            pose = pose.model_copy(update={"origin_A": zero})
        if (
            self.options.get("apply_orientations")
            and pose.angles_deg
            and pose.angles_deg != zero
        ):
            pose = pose.model_copy(
                update={
                    "subtomogram_deg": p.eulers(pose.matrix()),
                    "angles_deg": zero,
                }
            )
        return row.position(), pose

    def arguments(self) -> dict[str, JsonValue]:
        return dict(
            b=self.box,
            crop=self.crop,
            bin=self.binning,
            min_frames=self.min_frames,
            max_dose=self.max_dose,
            stack2d=self.flat,
            j=self.threads,
            **self.options,
        )

    @model_validator(mode="after")
    def supported(self) -> Self:
        require(
            self.box >= self.crop >= 4
            and not self.box % 2
            and not self.crop % 2
            and self.binning >= 1.0,
            "box and crop must be even, crop must fit and binning must be at least one",
        )
        require(
            self.max_dose < 0 or self.max_dose > 0,
            "choose a dose limit or -1 for all tilts",
        )
        allowed = {
            "no_ctf",
            "no_ic",
            "no_center",
            "grid_precorr",
            "no_circle_crop",
            "circle_precrop",
            "whiten",
            "env",
            "taper",
            "cutoff_fract",
            "float16",
            "dont_apply_offsets",
            "apply_orientations",
            "cone_weight",
            "cone_sig0",
            "cone_angle",
        }
        require(
            self.options.keys() <= allowed,
            "choose options for primary 2D stacks or paired pseudo-volumes",
        )
        require(
            not (self.flat and self.options.get("cone_weight")),
            "cone weights require 3D reconstruction",
        )
        sta_options.Options(
            tool="tomo_subtomo", mpi=self.ranks > 1, values=self.arguments()
        )
        return self

    def effective(self) -> dict[str, JsonValue]:
        catalog = sta_options._rows("tomo_subtomo", "new", self.ranks > 1)
        params = self.arguments()
        # Compare effective values only. No MPI rank, scheduler, directory,
        # output annotation or particle order contributes to the pixel identity.
        out = {
            k: params.get(k, v[1])
            for k, v in catalog.items()
            if k
            in (
                "b",
                "bin",
                "crop",
                "max_dose",
                "no_ctf",
                "no_ic",
                "no_center",
                "grid_precorr",
                "no_circle_crop",
                "circle_precrop",
                "whiten",
                "env",
                "taper",
                "float16",
                "stack2d",
                "cone_weight",
                "cone_sig0",
                "cone_angle",
                "cutoff_fract",
            )
        }
        if self.flat:
            out.pop("cutoff_fract", None)
        if not out.get("cone_weight"):
            for k in ("cone_angle", "cone_sig0", "cone_weight"):
                out.pop(k, None)
        if self.max_dose < 0:
            out["max_dose"] = -1.0
        return out


def signature(values: dict[str, str]) -> str:
    return r.key(values)


def tracks(path: Path) -> dict[str, list[r.Row]]:
    tables = relion_star.read(path)
    general = tables.pop("general", [])
    require(
        len(general) == 1
        and int(general[0]["ParticleNumber"]) == len(tables)
        and "0" not in tables,
        "need named trajectories, relink the matching motion table",
    )
    return tables


def shift(row: r.Row) -> Point:
    position = r.triplet(row, r.ORIGIN)
    if position is None:
        raise ValueError("trajectory needs XYZ shifts in Angstroms")
    return position


def basis(source: r.Source, series: str, spec: Extract) -> dict[str, str]:
    geom = source.geometry[series]
    row = geom.global_row
    require(
        all(
            k in row
            for k in ("Voltage", "SphericalAberration", "AmplitudeContrast", "TomoHand")
        ),
        f"missing microscope or defocus hand for {series}",
    )
    if not spec.options.get("no_ctf"):
        require(
            all(
                all(k in v for k in ("DefocusU", "DefocusV", "DefocusAngle"))
                for v in geom.views
            ),
            "CTF-weighted extraction requires per-view defocus",
        )
    # Original tilt image revisions are the inputs. Rewriting a STAR for a
    # compatible consumer or changing the display reconstruction is immaterial.
    images = []
    for v in geom.views:
        i, name = r.index(v["MicrographName"])
        ref = source.tree.need(name)
        images.append((ref.revision, ref.sha256, i))
    omit = {
        "TomoName",
        "TomoTiltSeriesStarFile",
        "OpticsGroupName",
        "OpticsGroup",
        "TomoTomogramBinning",
    }
    skip = {
        "MicrographName",
        "MicrographMetadata",
        "MicrographNameEven",
        "MicrographNameOdd",
        "CtfImage",
        "CtfPowerSpectrum",
        "MicrographMovieName",
    }
    geometry = [
        {
            k: v
            for k, v in row.items()
            if k not in omit and not k.startswith("TomoReconstructed")
        }
    ]
    geometry += [
        {k: v for k, v in view.items() if k not in skip} for view in geom.views
    ]
    return dict(
        build=sta_builds.PINNED[sta_options.executable("tomo_subtomo", spec.ranks > 1)],
        settings=r.key(spec.effective()),
        views=r.key(images),
        geometry=r.key(geometry),
    )


def dependencies(
    common: dict[str, str],
    spec: Extract,
    row: p.Particle,
    trajectory: list[r.Row] | None,
    optics: r.Row,
) -> dict[str, str]:
    center, transformed = spec.transformed(row)
    result = dict(
        common,
        particle=r.key((row.id, row.series)),
        center=r.key(center),
        trajectory=r.key(trajectory),
        optics=r.key(
            {
                k: v
                for k, v in optics.items()
                if k
                not in (
                    "OpticsGroup",
                    "OpticsGroupName",
                    "ImagePixelSize",
                    "TomoSubtomogramBinning",
                    "ImageSize",
                    "ImageDimensionality",
                    "CtfDataAreCtfPremultiplied",
                )
            }
        ),
    )
    if not spec.flat:
        result["orientation"] = r.key((transformed or p.Pose()).local().tolist())
    return result


@dataclass(frozen=True)
class Header:
    shape: tuple[int, int, int]
    pitch: tuple[float, float]
    mode: int


def header(path: Path) -> Header:
    with path.open("rb") as f:
        raw = f.read(1024)
    require(len(raw) == 1024, "truncated MRC header")
    nx, ny, nz, mode = struct.unpack_from("<4i", raw)
    mx, my = struct.unpack_from("<2i", raw, 28)
    cx, cy = struct.unpack_from("<2f", raw, 40)
    extension = struct.unpack_from("<i", raw, 92)[0]
    require(
        min(nx, ny, nz, mx, my) > 0
        and extension >= 0
        and mode in (0, 1, 2, 6, 12)
        and struct.unpack_from("<3i", raw, 64) == (1, 2, 3),
        "incompatible MRC axes, sampling or mode",
    )
    require(
        path.stat().st_size
        == 1024 + extension + nx * ny * nz * {0: 1, 1: 2, 2: 4, 6: 2, 12: 2}[mode],
        f"incomplete MRC data for {path.name}",
    )
    return Header((nx, ny, nz), (cx / mx, cy / my), mode)


def expected_visibility(
    g: r.Geometry,
    point: Point,
    shapes: list[tuple[int, int]],
    spec: Extract,
    trajectory: list[r.Row] | None = None,
) -> tuple[bool, ...]:
    require(
        not trajectory or len(trajectory) == len(g.views),
        "trajectory length and tilt series differ",
    )
    radius = spec.binning * spec.crop / 2
    pitch = g.frame.pitch_crs_A[0]
    keep = []
    for k, (view, (nx, ny)) in enumerate(zip(g.views, shapes, strict=True)):
        xyz = (
            point
            if trajectory is None
            else p.point(np.asarray(point) + np.asarray(shift(trajectory[k])))
        )
        x, y = relion_geometry.project(
            xyz,
            float(view.get("TomoXTilt", 0)),
            float(view["TomoYTilt"]),
            float(view.get("TomoZRot", 0)),
            (float(view["TomoXShiftAngst"]), float(view["TomoYShiftAngst"])),
        )
        allowed = (
            spec.max_dose < 0 or float(view["MicrographPreExposure"]) <= spec.max_dose
        )
        keep.append(
            allowed
            and radius < nx // 2 + x / pitch < nx - radius
            and radius < ny // 2 + y / pitch < ny - radius
        )
    return tuple(keep)


def detector_shapes(g: r.Geometry, paths: dict[str, Path]) -> list[tuple[int, int]]:
    """Validate each linked plane against the calibrated physical detector."""
    names = g.images()
    pitch = g.frame.pitch_crs_A[:2]
    headers = {name: header(paths[name]) for name in set(names)}
    for name, image in headers.items():
        require(
            all(
                math.isclose(x, p, rel_tol=1e-6)
                for x, p in zip(image.pitch, pitch, strict=True)
            ),
            f"{name}: detector sampling {image.pitch} disagrees with {pitch} Å/px, "
            "relink a projection on the calibrated grid",
        )
    shapes = [headers[n].shape[:2] for n in names]
    require(len(set(shapes)) == 1, "detector grid changed within tilt series")
    return shapes


def inspect(
    entry: r.Entry,
    paths: dict[str, Path],
    optics: r.Row,
    representation: p.Representation,
    *,
    frames: int | None = None,
) -> None:
    image = header(paths[entry.image])
    size = int(optics["ImageSize"])
    pitch = float(optics["ImagePixelSize"])
    require(
        image.shape[:2] == (size, size)
        and all(math.isclose(x, pitch, rel_tol=1e-5) for x in image.pitch),
        f"{entry.image}: native image grid and optics sampling disagree",
    )
    if representation in ("relion-stack2d", "warp-stack2d"):
        require(
            entry.visible and (frames is None or len(entry.visible) == frames),
            "missing or inconsistent tilt visibility",
        )
        start = (entry.index or 1) - 1
        count = sum(entry.visible or ())
        require(
            count > 0
            and start + count <= image.shape[2]
            and (entry.index is not None or count == image.shape[2]),
            f"{entry.image}: visible count and compact image stack disagree",
        )
        require(
            not entry.weights and int(optics["ImageDimensionality"]) == 2,
            "unexpected 3D weights",
        )
    else:
        require(
            image.shape[2] == size
            and entry.weights
            and int(optics["ImageDimensionality"]) == 3,
            "incomplete 3D observation",
        )
        if entry.weights:
            companion = header(paths[entry.weights])
            if representation == "relion-pseudo3d":
                require(
                    companion.shape == (size // 2 + 1, size, 2 * size),
                    "incomplete Fourier weights or multiplicity slab",
                )
            else:
                require(
                    companion.shape
                    in ((size, size, size), (size // 2 + 1, size, size)),
                    "incomplete Warp CTF volume",
                )


def entry(
    row: r.Row,
    uid: str,
    dependencies: dict[str, str] | None = None,
    visible: tuple[bool, ...] | None = None,
) -> r.Entry:
    i, name = r.index(row["ImageName"])
    if "TomoVisibleFrames" in row:
        actual = r.visibility(row["TomoVisibleFrames"])
        require(
            visible is None or visible == actual,
            "native tilt visibility disagrees with geometry",
        )
        visible = actual
    return r.Entry(
        particle=uid,
        fingerprint=signature(dependencies) if dependencies else None,
        dependencies=dependencies or {},
        native_id=row["TomoParticleName"],
        row=row,
        image=name,
        weights=sta_files.relative(row["CtfImage"]) if "CtfImage" in row else None,
        index=i,
        visible=visible,
    )
