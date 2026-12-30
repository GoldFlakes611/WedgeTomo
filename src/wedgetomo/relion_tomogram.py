"""Backproject measured RELION 5 projection tables without refitting the series."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import AliasChoices, Field, JsonValue, model_validator

from . import (
    backend_settings,
    pixelio,
    relion_geometry,
    relion_options,
    relion_star,
    science,
    storage,
    tilt_statistics,
)
from .geometry import require
from .measured import Asset, Name, Positive, Record, Sha, Size

KEY: Literal["relion.tomogram"] = "relion.tomogram"
_OPTIMISATION = b"data_optimisation_set\n\n_rlnTomoTomogramsFile global.star\n\n"
Dimensions = tuple[Size, Size, Size]
Offset = tuple[float, float, float]


class Options(Record):
    """Dimensions and origins in unbinned pixels. Slab indices in output pixels."""

    d: int = Field(default=64, ge=8, le=512)
    x0: float = 0.0
    y0: float = 0.0
    z0: float = 0.0
    bin: int | None = Field(default=None, ge=1, le=2)
    binned_angpix: Positive | None = None
    tiltangle_offset: float = 0.0
    generate_split_tomograms: bool = False
    optimisation_set: bool = False
    no_weight: bool = False
    pre_weight: bool = False
    keep_mean: bool = False
    SNR: Positive | None = None
    Fc: bool = False
    ctf: bool = False
    skip_wiener: bool = False
    td: science.Nonnegative = 0.0
    tf: science.Nonnegative = 0.0
    do_proj: bool = False
    centre_proj: int = 0
    thickness_proj: Size = 10
    fourier: bool = False
    skip_fourier_wiener: bool = False
    regularisation: science.Nonnegative | None = Field(
        default=None,
        validation_alias=AliasChoices("regularisation", "lambda"),
        serialization_alias="lambda",
        description="RELION Fourier Wiener SNR regularisation (--lambda, native default 10). The solver's objective and gradient disagree.",
    )
    ctf_intact_first_peak: bool = False

    @property
    def origin_px(self) -> Offset:
        return self.x0, self.y0, self.z0

    @property
    def applies_ctf(self) -> bool:
        return self.fourier or self.ctf or self.skip_wiener

    @property
    def divides(self) -> bool:
        if self.fourier:
            return not self.skip_fourier_wiener
        return (
            not (self.no_weight or self.pre_weight) or self.ctf
        ) and not self.skip_wiener

    @property
    def needs_halves(self) -> bool:
        return self.generate_split_tomograms or (self.fourier and self.divides)

    @property
    def weighting(self) -> Weighting:
        if self.applies_ctf:
            return "ctf-wiener" if self.divides else "ctf-premultiply"
        if self.pre_weight:
            return "2d-preweight"
        return "3d-wiener" if self.divides else "none"

    @model_validator(mode="after")
    def _choices(self) -> Self:
        require(
            self.bin is None or self.binned_angpix is None,
            "choose bin or binned_angpix",
        )
        require(
            not (self.no_weight and self.pre_weight),
            "choose unweighted or preweighted real-space slices",
        )
        require(self.SNR is None or self.divides, "SNR requires Wiener division")
        require(
            self.regularisation is None or (self.fourier and self.divides),
            "lambda requires Fourier Wiener division",
        )
        require(not self.td or self.tf, "tapering distance requires a positive falloff")
        require(
            self.do_proj or (self.centre_proj == 0 and self.thickness_proj == 10),
            "set do_proj for a summed slab",
        )
        if self.fourier:
            require(self.binned_angpix, "Fourier inversion requires binned_angpix")
            require(
                not self.generate_split_tomograms
                and not any(
                    (
                        self.no_weight,
                        self.pre_weight,
                        self.keep_mean,
                        self.ctf,
                        self.skip_wiener,
                        self.Fc,
                        self.td,
                        self.tf,
                        self.SNR,
                        *self.origin_px,
                    )
                ),
                "Fourier inversion cannot apply real-space options, origins or split output",
            )
        else:
            require(
                not (self.skip_fourier_wiener or self.ctf_intact_first_peak),
                "Fourier-only parameters",
            )
        return self

    def scale(self, pitch: float) -> int:
        result = self.binned_angpix / pitch if self.binned_angpix else (self.bin or 1)
        require(result in (1, 2), "use input pitch or exactly 2× sampling")
        require(not self.Fc or result == 2, "Fourier cropping requires 2× sampling")
        return int(result)

    def slab(self, depth: int) -> tuple[int, int] | None:
        if not self.do_proj:
            return None
        middle = depth // 2 + self.centre_proj
        radius = self.thickness_proj // 2
        require(
            0 <= middle - radius <= middle + radius < depth,
            "summed slab would be clipped",
        )
        return middle - radius, middle + radius

    def shape(self, xy: tuple[int, int], pitch: float, count: int) -> Dimensions:
        factor = self.scale(pitch)
        dimensions = (*xy, self.d)
        require(
            min(xy) >= 8
            and all(n % (2 * factor) == 0 for n in dimensions)
            and all(
                abs(delta) < n / 2
                for n, delta in zip(dimensions, self.origin_px, strict=True)
            )
            and self.td + self.tf < min(xy) / (2 * factor),
            "use an even output grid and keep origins and taper inside the field of view",
        )
        nx, ny, nz = (n // factor for n in dimensions)
        require(
            nx * ny * nz <= 24 * 2**20 and math.prod(xy) * count <= 32 * 2**20,
            "tomogram or input series exceeds the bounded CPU profile",
        )
        if self.fourier:
            padded = int(1.2 * max(xy))
            padded += padded % 2
            require(
                xy[0] == xy[1]
                and padded % (2 * factor) == 0
                and self.d <= max(xy)
                and padded // factor <= 224,
                "Fourier requires a square field and an even padded box of at most 224 output pixels with exact sampling",
            )
        self.slab(nz)
        return nx, ny, nz

    def command(self, s: relion_geometry.Series) -> science.Command:
        x, y = s.detector_xy
        params: dict[str, JsonValue] = self.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=True,
            exclude_defaults=True,
            exclude={"optimisation_set"},
        )
        params.update(w=x, h=y, d=self.d, j=1, o="out/")
        if self.optimisation_set:
            params.update(i="optimisation.star")
        else:
            params.update(t=relion_geometry.GLOBAL, tn=s.name)
        invocation = relion_options.compile(
            backend_settings.Settings(
                format="wedge.native-settings/1",
                package="RELION",
                build="5.1.1 e7823d2",
                tool=relion_options.RECON,
                parameters=params,
            )
        )
        return science.Command(program=invocation.program, arguments=invocation.argv)


class Product(Record):
    image: Asset
    source: Literal["full", "even", "odd", "both"]
    shape_xyz: Dimensions
    pitch_A: Positive
    kind: Literal["density", "slab-sum"]
    pixel_sha256: Sha
    minimum: float
    maximum: float
    mean: float
    stddev: Positive

    @model_validator(mode="after")
    def _range(self) -> Self:
        require(
            self.minimum < self.mean < self.maximum, "empty or invalid RELION image"
        )
        return self


Weighting = Literal[
    "none", "2d-preweight", "3d-wiener", "ctf-wiener", "ctf-premultiply"
]


class Result(Record):
    format: Literal["wedge.relion-tomogram/1"] = "wedge.relion-tomogram/1"
    operation: Literal["relion.tomogram"] = KEY
    options: Options
    calibration: relion_geometry.Series
    view_ids: tuple[Name, ...]
    input_origin_px: Offset
    pitch_A: Positive
    shape_xyz: Dimensions
    algorithm: Literal["real-space", "fourier"]
    weighting: Weighting
    ctf_scale: tuple[Annotated[float, Field(ge=0, le=1)], ...] | None
    dose_weighting: Literal[False] = False
    dc_removed: bool
    slab_z_inclusive: tuple[science.Index0, science.Index0] | None
    products: tuple[Product, ...]
    tables: tuple[Asset, ...]

    @property
    def assets(self) -> tuple[Asset, ...]:
        return tuple(p.image for p in self.products) + self.tables

    @model_validator(mode="after")
    def _validate(self) -> Self:
        o = self.options
        s = self.calibration
        require(
            self.view_ids == tuple(v.view_id for v in s.views)
            and self.shape_xyz == o.shape(s.detector_xy, s.pitch_A, len(s.views))
            and self.pitch_A == s.pitch_A * o.scale(s.pitch_A)
            and self.slab_z_inclusive == o.slab(self.shape_xyz[2])
            and self.input_origin_px == o.origin_px,
            "RELION metadata differs from chosen projection geometry",
        )
        require(
            self.algorithm == ("fourier" if o.fourier else "real-space")
            and self.weighting == o.weighting
            and self.dc_removed == (not (o.keep_mean or o.fourier))
            and self.ctf_scale
            == (tuple(_scale(v, o) for v in s.views) if o.applies_ctf else None),
            "RELION weighting differs from the selected algorithm and optics",
        )
        expected = _targets(s, o)
        require(
            len(self.products) == len(expected), "missing RELION volume or projection"
        )
        for product, (path, source, slab) in zip(self.products, expected, strict=True):
            require(
                product.image.path == path
                and product.source == source
                and product.pitch_A == self.pitch_A
                and product.kind == ("slab-sum" if slab else "density")
                and product.shape_xyz
                == ((*self.shape_xyz[:2], 1) if slab else self.shape_xyz),
                "RELION product differs from reconstruction grid or split selection",
            )
        return self


Source = Literal["full", "even", "odd", "both"]
Target = tuple[str, Source, bool]


def _targets(s: relion_geometry.Series, o: Options) -> list[Target]:
    images: tuple[tuple[str, Source], ...]
    if o.generate_split_tomograms:
        images = (("_half1", "even"), ("_half2", "odd"))
    else:
        images = (("", "both" if o.needs_halves else "full"),)
    return [
        (f"out/{sub}/rec_{s.name}{suffix}.mrc", source, sub == "projections")
        for suffix, source in images
        for sub in (("tomograms", "projections") if o.do_proj else ("tomograms",))
    ]


class _Slab:
    """Reproduce the stepwise accumulation in reconstruct_tomogram.cpp.

    Real-space voxels are floats. Fourier inversion adds each double to
    the float sum before rounding the volume for MRC. Propagate the possible
    sums from each stored sample's two half-ulp bounds in that case.
    """

    def __init__(self, shape: Dimensions, fourier: bool) -> None:
        self.low = np.zeros((shape[1], shape[0]), dtype=np.float32)
        self.high = np.zeros_like(self.low) if fourier else None

    def add(self, image: pixelio.Float) -> None:
        if self.high is None:
            np.add(self.low, image, out=self.low)
        else:
            for total, side in ((self.low, -np.inf), (self.high, np.inf)):
                neighbour = np.nextafter(image, np.float32(side))
                bound = (image.astype(np.float64) + neighbour) * 0.5
                np.add(total, bound, out=total)

    def matches(self, image: pixelio.Float) -> bool:
        if self.high is None:
            return bool(np.array_equal(image, self.low))
        return bool(((self.low <= image) & (image <= self.high)).all())


def _measure(
    root: Path,
    target: Target,
    shape: Dimensions,
    pitch: float,
    slab: tuple[int, int] | None,
    summed: _Slab | None,
) -> Product:
    name, source, projected = target
    x, y, depth = shape
    z = 1 if projected else depth
    xyz = (x, y, z)
    data = hashlib.sha256()
    sha = hashlib.sha256()
    with (root / name).open("rb") as stream:
        header = pixelio.read_at(stream, 0, 1024)
        require(
            struct.unpack_from("<10i", header) == (*xyz, 2, 0, 0, 0, *xyz)
            and struct.unpack_from("<3f3i", header, 52) == (90, 90, 90, 1, 2, 3)
            and struct.unpack_from("<ii", header, 88) == (int(not projected), 0)
            and not any(header[96:208])
            and header[208:216] in (b"MAP DA\0\0", b"MAP DD\0\0"),
            f"unexpected RELION axes, origin or shape in {name}",
        )
        step = (pitch, pitch, 1.0 if projected else pitch)
        require(
            all(
                abs(cell / n - a) <= 1e-4
                for cell, n, a in zip(
                    struct.unpack_from("<3f", header, 40), xyz, step, strict=True
                )
            ),
            f"RELION sampling changed in {name}",
        )
        sha.update(header)

        def planes() -> Iterator[pixelio.Float]:
            for i in range(z):
                raw = stream.read(x * y * 4)
                require(len(raw) == x * y * 4, f"incomplete RELION image {name}")
                data.update(raw)
                sha.update(raw)
                image = np.frombuffer(raw, "<f4").reshape(y, x)
                if summed is not None and slab:
                    if projected:
                        require(
                            summed.matches(image),
                            "native slab disagrees with inclusive Z sum",
                        )
                    elif slab[0] <= i <= slab[1]:
                        summed.add(image)
                yield image

        stats, rms = tilt_statistics.summarize(planes(), xyz)
        require(not stream.read(1), f"unexpected trailing data in {name}")
    require(
        all(
            math.isclose(stored, computed, abs_tol=1e-5, rel_tol=1e-6)
            for stored, computed in zip(
                (
                    *struct.unpack_from("<3f", header, 76),
                    struct.unpack_from("<f", header, 216)[0],
                ),
                (*stats, rms),
                strict=True,
            )
        ),
        f"header statistics disagree with density in {name}",
    )
    return Product(
        image=Asset(path=name, sha256=sha.hexdigest()),
        source=source,
        shape_xyz=xyz,
        pitch_A=pitch,
        kind="slab-sum" if projected else "density",
        pixel_sha256=data.hexdigest(),
        minimum=stats[0],
        maximum=stats[1],
        mean=stats[2],
        stddev=rms,
    )


def _scale(v: relion_geometry.Projection, p: Options) -> float:
    if p.fourier:
        return 1.0
    return (
        v.ctf_scale
        if v.ctf_scale is not None
        else math.cos(math.radians(v.y_deg + p.tiltangle_offset))
    )


def _log(s: relion_geometry.Series, o: Options, log: str) -> None:
    lines = [line.strip() for line in log.splitlines()]
    require(
        lines.count("+ Reconstructing 1 tomograms:") == 1
        and lines.count("- " + s.name) == 1
        and "yum!" in log
        and "ERROR" not in log,
        "RELION did not finish the requested series",
    )
    if o.fourier:
        mode = (
            "with a Wiener-filter correction"
            if o.divides
            else "with only CTF-premultiplication"
        )
        require(
            "Using a Fourier-inversion reconstruction algorithm" in log and mode in log,
            "RELION Fourier weighting differs",
        )
    else:
        flags = {
            "applyWeight": not (o.pre_weight or o.no_weight),
            "applyPreWeight": o.pre_weight,
            "FourierCrop": o.Fc,
            "applyCtf": o.applies_ctf,
        }
        snr = re.findall(r"doWiener= (\d) with SNR= (\S+)", log)
        require(
            "Using a real-space back-projection algorithm" in log
            and all(f"- {key}= {int(flag)}" in lines for key, flag in flags.items())
            and len(snr) == 1
            and snr[0][0] == str(int(not o.skip_wiener))
            and math.isclose(float(snr[0][1]), o.SNR or 10, rel_tol=1e-5),
            "RELION real-space weighting or SNR differs",
        )
    require(
        ("Also making 2D projections" in log) == o.do_proj,
        "RELION projection selection differs",
    )


def _tables(root: Path, s: relion_geometry.Series, o: Options) -> tuple[Asset, ...]:
    names = []
    if o.optimisation_set or o.tiltangle_offset:
        table = "out/views.star"
        names.append(table)
        rows = relion_star.read(root / table)[s.name]
        before = relion_star.read(root / relion_geometry.TABLE)[s.name]
        require(len(rows) == len(before) == len(s.views), "RELION lost a projection")
        for v, orig, actual in zip(s.views, before, rows, strict=True):
            expected = {k: str(value) for k, value in orig.items()}
            expected["TomoYTilt"] = str(v.y_deg + o.tiltangle_offset)
            if not o.fourier:
                expected["CtfScalefactor"] = str(_scale(v, o))
            require(
                expected.keys() == actual.keys()
                and all(
                    actual[key] == value
                    if key.startswith("MicrographName")
                    else math.isclose(
                        float(actual[key]), float(value), abs_tol=1e-5, rel_tol=1e-6
                    )
                    for key, value in expected.items()
                ),
                "RELION changed the projection or optical parameters",
            )
    if o.optimisation_set:
        names.append("out/tomograms.star")
        records = relion_star.read(root / names[-1])["global"]
        require(len(records) == 1, "expected one RELION tomogram record")
        row = records[0]
        original = relion_star.read(root / relion_geometry.GLOBAL)["global"][0]
        require(
            all(
                key == "TomoTiltSeriesStarFile"
                or (
                    row[key] == value
                    if key in ("TomoName", "OpticsGroupName")
                    else math.isclose(
                        float(row[key]), float(value), abs_tol=1e-5, rel_tol=1e-6
                    )
                )
                for key, value in original.items()
            )
            and row["TomoTiltSeriesStarFile"] == "out/views.star"
            and tuple(int(row["TomoSize" + axis]) for axis in "XYZ")
            == (*s.detector_xy, o.d)
            and math.isclose(
                float(row.get("TomoTomogramBinning", "1")), o.scale(s.pitch_A)
            ),
            "RELION global STAR changed optics or grid",
        )
        for path, source, slab in _targets(s, o):
            half = {"even": "Half1", "odd": "Half2"}.get(source, "")
            # Pinned metadata_label.h:1376-1378 spells the last label differently.
            label = "TomoReconstructedTomogram" + half
            if slab:
                label = (
                    "TomogramHProjectionalf2"
                    if source == "odd"
                    else "TomogramProjection" + half
                )
            require(row.get(label) == path, "RELION global product differs from output")
    return tuple(Asset(path=name, sha256=storage.digest(root / name)) for name in names)


@dataclass(frozen=True)
class Plan:
    command: science.Command
    inputs: dict[str, str]
    sources: dict[str, science.Resource]
    controls: dict[str, bytes]
    options: Options
    calibration: relion_geometry.Series

    def read(self, directory: Path, log: str) -> Result:
        s = self.calibration
        o = self.options
        _log(s, o, log)
        shape = o.shape(s.detector_xy, s.pitch_A, len(s.views))
        pitch = s.pitch_A * o.scale(s.pitch_A)
        slab = o.slab(shape[2])
        summed = None
        products = []
        for target in _targets(s, o):
            if slab and not target[2]:
                summed = _Slab(shape, o.fourier)
            products.append(_measure(directory, target, shape, pitch, slab, summed))
        return Result(
            options=o,
            calibration=s,
            view_ids=tuple(v.view_id for v in s.views),
            input_origin_px=o.origin_px,
            shape_xyz=shape,
            pitch_A=pitch,
            algorithm="fourier" if o.fourier else "real-space",
            weighting=o.weighting,
            ctf_scale=tuple(_scale(v, o) for v in s.views) if o.applies_ctf else None,
            dc_removed=not (o.keep_mean or o.fourier),
            slab_z_inclusive=slab,
            products=tuple(products),
            tables=_tables(directory, s, o),
        )


def _options(m: science.Member, key: str, params: storage.Record) -> Options:
    if (
        key != KEY
        or not m.frame
        or m.stage != "views"
        or not any(
            t.model == relion_geometry.PROFILE and t.state == "estimated"
            for t in m.history
        )
    ):
        raise ValueError("supply an unresampled RELION projection intake")
    o = Options.model_validate(params)
    o.shape(m.frame.xy, m.frame.angpix, len(m.included))
    return o


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    o = _options(m, key, params)
    supplied = relion_geometry.attached(root, m)
    s = supplied.series
    require(
        not o.needs_halves or s.halves, "supply complete per-view even and odd images"
    )
    require(
        all(abs(v.y_deg + o.tiltangle_offset) < 90 for v in s.views),
        "tilt offset would cross the calibrated tilt range",
    )
    require(
        not o.applies_ctf or all(_scale(v, o) > 0 for v in s.views),
        "CTF correction would suppress an entire view",
    )
    require(
        not o.applies_ctf or all(v.phase_deg is not None for v in s.views),
        "CTF processing requires an explicit phase shift in degrees, including zero",
    )
    require(
        not o.fourier or all(min(v.u_A, v.v_A) >= 100 for v in s.views),
        "Fourier inversion skips defocus below 100 Å",
    )
    sources = {
        name: item
        for name, item in supplied.sources.items()
        if name.endswith(".star")
        or name.startswith(("even/", "odd/") if o.needs_halves else "full/")
    }
    inputs = {a.role: a.sha256 for a in supplied.sources.values()}
    controls = {"optimisation.star": _OPTIMISATION} if o.optimisation_set else {}
    return Plan(o.command(s), inputs, sources, controls, o, s)


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    o = _options(m, key, params)
    assert m.frame
    width, height, depth = o.shape(m.frame.xy, m.frame.angpix, len(m.included))
    counts = 1 + int(o.generate_split_tomograms)
    retained = (
        counts
        * (
            (1024 + 4 * width * height * depth)
            + int(o.do_proj) * (1024 + 4 * width * height)
        )
        + 8 * 2**20
    )
    staged = (
        (1 + int(o.needs_halves)) * len(m.included) * (1024 + 4 * math.prod(m.frame.xy))
    )
    return retained, retained + staged + 4 * 2**20
