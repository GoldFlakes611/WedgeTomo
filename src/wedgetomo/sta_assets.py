"""Versioned map and mask roles with explicit registration and preparation history."""

from __future__ import annotations

import base64
import math
import re
import struct
from pathlib import Path
from typing import Literal, Self

import numpy as np
from pydantic import Field, JsonValue, model_validator

from . import maps, particles, sta_files, sta_jobs, sta_native, storage
from . import science as s
from .capacity import MIB
from .geometry import Point, require
from .measured import Name, Positive, Record, Sha, Size
from .recipes import AnalysisRequest, Recipe

Role = Literal["volume", "half", "reference", "template", "mask", "soft-mask"]
Origin = Literal["centered", "first-voxel-center", "unknown"]
Pitch = tuple[Positive, Positive, Positive]


class Registration(Record):
    role: Role
    source: Name
    frame: Name | None = None
    hand: s.Hand = "unknown"
    origin: Origin = "unknown"
    sampling_A: Pitch | None = None
    declared_symmetry: Name | None = None
    applied_symmetry: Name | None = None
    half_group: Name | None = None
    half: particles.Half | None = None
    evidence: Name

    @model_validator(mode="after")
    def required(self) -> Self:
        require(
            (self.role == "half")
            == (self.half_group is not None)
            == (self.half is not None),
            "identify both group and half for a half-map only",
        )
        symmetry(self.declared_symmetry, self.applied_symmetry, None)
        return self


def symmetry(declared: str | None, applied: str | None, requested: str | None) -> None:
    values = {x.upper() for x in (declared, applied, requested) if x}
    require(
        all(re.fullmatch(r"(?:[CD][1-9][0-9]*|T|O|I[1-4]?)", x) for x in values),
        "unknown point group, supply a RELION symmetry name",
    )
    if declared and applied and applied.upper() != "C1":
        require(
            declared.upper() == applied.upper(),
            "conflicting declared and applied symmetry",
        )
    require(len(values - {"C1"}) <= 1, "conflicting requested symmetry")


class Import(Record):
    path: Name
    sha256: Sha
    registration: Registration
    retain: bool = False


class Header(Record):
    mrc_base64: str
    extended_bytes: s.Index0
    dimensions_crs: particles.Triple
    axes_crs: tuple[int, int, int]
    starts_crs: tuple[int, int, int]
    origin_A: Point
    angles_deg: Point
    sampling_A: Pitch | None
    grid_xyz: particles.Triple
    minimum: float
    maximum: float
    values: Literal["density", "soft", "binary"]

    @property
    def dimensions_xyz(self) -> particles.Triple:
        d = self.dimensions_crs
        a = self.axes_crs
        return d[a.index(1)], d[a.index(2)], d[a.index(3)]


def _statistics(path: Path, start: int, mask: bool) -> tuple[float, float, bool]:
    low, high = math.inf, -math.inf
    binary = mask
    with path.open("rb") as stream:
        stream.seek(start)
        while raw := stream.read(4 * MIB):
            pixels = np.frombuffer(raw, dtype="<f4")
            require(np.isfinite(pixels).all(), "nonfinite native map")
            low = min(low, float(pixels.min()))
            high = max(high, float(pixels.max()))
            binary &= bool(not mask or np.all((pixels == 0) | (pixels == 1)))
    require(low < high, "empty or constant native map")
    require(not mask or (0 <= low and high <= 1), "mask values must be in [0,1]")
    return low, high, binary


def inspect(path: Path, reg: Registration) -> Header:
    with path.open("rb") as stream:
        raw = stream.read(1024)
    require(
        len(raw) == 1024 and raw[208:212] == b"MAP " and raw[212:214] in (b"DA", b"DD"),
        "expected little endian MRC volume header",
    )
    nx, ny, nz, mode = struct.unpack_from("<4i", raw)
    starts = struct.unpack_from("<3i", raw, 16)
    samples = struct.unpack_from("<3i", raw, 28)
    cell = struct.unpack_from("<3f", raw, 40)
    angles = struct.unpack_from("<3f", raw, 52)
    axes = struct.unpack_from("<3i", raw, 64)
    ispg, ext = struct.unpack_from("<ii", raw, 88)
    offset = struct.unpack_from("<3f", raw, 196)
    require(
        mode == 2
        and min(nx, ny, nz) > 1
        and min(samples) > 0
        and set(axes) == {1, 2, 3}
        and ispg in (0, 1)
        and ext >= 0
        and path.stat().st_size == 1024 + ext + nx * ny * nz * 4,
        "truncated or unsupported float32 MRC density",
    )
    spacing: Pitch | None = None
    if any(cell):
        spacing = cell[0] / samples[0], cell[1] / samples[1], cell[2] / samples[2]
        require(
            all(v > 0 and math.isfinite(v) for v in spacing), "invalid header pitch"
        )
        if reg.sampling_A:
            require(
                all(
                    math.isclose(a, b, rel_tol=1e-6)
                    for a, b in zip(spacing, reg.sampling_A, strict=True)
                ),
                "conflicting supplied and header sampling, register the original before correcting it",
            )
    mask = reg.role in ("mask", "soft-mask")
    # Older EMDB and native RELION headers can predate the MRC2014 version
    # field. Preserve their evidence and check the common grid separately.
    if (
        struct.unpack_from("<i", raw, 108)[0] in (20140, 20141)
        and (ispg, ext) == (1, 0)
        and axes == (1, 2, 3)
        and starts == (0, 0, 0)
        and samples == (nx, ny, nz)
        and angles == (90.0,) * 3
        and not any(raw[96:108] + raw[112:196])
        and spacing
        and math.isclose(max(spacing), min(spacing), rel_tol=1e-6)
    ):
        with path.open("rb") as stream:
            values = maps.inspect_stream(stream, mask=mask, origin_A=offset)
        low, high, binary = values.minimum, values.maximum, values.values == "binary"
    else:
        low, high, binary = _statistics(path, 1024 + ext, mask)
    require(reg.role != "mask" or binary, "expected a binary mask")
    require(
        reg.role != "soft-mask" or not binary, "soft mask has no intermediate values"
    )
    return Header(
        mrc_base64=base64.b64encode(raw).decode(),
        extended_bytes=ext,
        dimensions_crs=(nx, ny, nz),
        axes_crs=axes,
        starts_crs=starts,
        origin_A=offset,
        angles_deg=angles,
        sampling_A=spacing,
        grid_xyz=samples,
        minimum=low,
        maximum=high,
        values=("binary" if binary else "soft") if mask else "density",
    )


class Transform(Record):
    revision: s.Identity
    parent: s.Identity
    source_sha256: Sha
    tool: Name
    settings: dict[Name, JsonValue]
    reason: Name
    requested_symmetry: Name | None
    sampling_A: Positive
    shape_xyz: particles.Triple
    command: s.Command
    build: s.Build


class Asset(Record):
    format: Literal["wedge.map/1"] = "wedge.map/1"
    id: s.Identity
    revision: s.Identity
    name: Name
    tree: sta_files.Tree
    registration: Registration
    header: Header
    volume: s.Volume | None
    transforms: tuple[Transform, ...] = ()
    producer: Name

    @property
    def file(self) -> sta_files.File:
        return self.tree.need(self.name, self.registration.role)

    def grid(self, requested_symmetry: str | None = None) -> maps.Grid:
        reg, h = self.registration, self.header
        symmetry(reg.declared_symmetry, reg.applied_symmetry, requested_symmetry)
        require(
            reg.frame and reg.origin == "centered" and reg.hand == "positive",
            "provide the centered right-handed registration before native use",
        )
        require(
            h.starts_crs == (0, 0, 0) and h.origin_A == (0.0, 0.0, 0.0),
            "shifted origin or start, register a centered derivative",
        )
        require(
            h.axes_crs == (1, 2, 3)
            and h.angles_deg == (90.0,) * 3
            and h.grid_xyz == h.dimensions_xyz,
            "swapped axes or unsupported sampling grid, reorient explicitly",
        )
        if not self.volume:
            raise ValueError("unknown pixel pitch, supply calibrated sampling")
        spacing = self.volume.voxel_A
        require(
            math.isclose(min(spacing), max(spacing), rel_tol=1e-6),
            "anisotropic map needs explicit preparation",
        )
        return maps.Grid(shape_xyz=h.dimensions_xyz, angpix=spacing[0])


def describe(
    revision: str,
    name: str,
    tree: sta_files.Tree,
    reg: Registration,
    header: Header,
    producer: str,
    history: tuple[Transform, ...] = (),
) -> Asset:
    ref = tree.need(name, reg.role)
    shape = header.dimensions_xyz
    spacing = reg.sampling_A or header.sampling_A
    volume = None
    if spacing:
        origin: Point | None = None
        if reg.origin == "first-voxel-center" and not any(header.starts_crs):
            origin = header.origin_A
        if (
            reg.origin == "centered"
            and not any(header.starts_crs)
            and not any(header.origin_A)
        ):
            origin = particles.point(-(np.asarray(shape) // 2) * np.asarray(spacing))
        volume = s.Volume(
            asset=ref.role,
            shape_xyz=shape,
            voxel_A=spacing,
            origin_A=origin,
            axes_crs=header.axes_crs,
            algorithm=history[-1].tool if history else None,
            producer=producer,
            filter=None,
            included=(),
            parents=(history[-1].source_sha256,) if history else (),
        )
    return Asset(
        id=particles.identity("asset", revision, name),
        revision=revision,
        name=name,
        tree=tree,
        registration=reg,
        header=header,
        volume=volume,
        transforms=history,
        producer=producer,
    )


def load(
    root: Path, rev: str, role: Role | None = None, *, name: str | None = None
) -> Asset:
    result = sta_jobs.inspect(root, rev).result
    if result.get("format") != "wedge.map/1":
        entries = result.get("maps")
        if not isinstance(entries, dict):
            raise ValueError(f"{rev} has no registered maps")
        options = []
        for k, v in entries.items():
            if name is not None and name != k:
                continue
            if isinstance(v, dict):
                reg = v.get("registration")
                if isinstance(reg, dict) and (role is None or reg.get("role") == role):
                    options.append(v)
        require(len(options) == 1, "select one named map and role")
        value: object = options[0]
    else:
        value = result
    asset = Asset.model_validate_json(storage.encode(value))
    require(
        asset.revision == rev
        and (not role or asset.registration.role == role)
        and (not name or name == asset.name),
        "unexpected map revision, name or role",
    )
    return asset


def compatible(a: Asset, b: Asset, *, halves: bool = False) -> None:
    maps.compatible(a.grid(), b.grid())
    require(
        a.registration.frame == b.registration.frame, "map coordinate frames differ"
    )
    groups = {
        x.upper()
        for r in (a.registration, b.registration)
        for x in (r.declared_symmetry, r.applied_symmetry)
        if x and x.upper() != "C1"
    }
    require(len(groups) <= 1, "conflicting map symmetry")
    if halves:
        require(
            {a.registration.half, b.registration.half} == {1, 2}
            and a.registration.half_group == b.registration.half_group
            and a.file.sha256 != b.file.sha256,
            "missing, identical or unrelated independent half-maps",
        )


class Prepare(Record):
    """One ordered operation per linked derivative. Masks may include a pre-filter."""

    reason: Name
    name: Name | None = None
    tool: Literal["image_handler", "mask_create"]
    values: dict[Name, JsonValue] = Field(min_length=1)
    requested_symmetry: Name | None = None

    @model_validator(mode="after")
    def supported(self) -> Self:
        from . import sta_options

        sta_options.Options(tool=self.tool, values=self.values)
        if self.tool == "image_handler":
            choices = {
                "lowpass",
                "highpass",
                "rescale_angpix",
                "new_box",
                "force_header_angpix",
                "sym",
                "bfactor",
                "multiply_constant",
                "divide_constant",
                "add_constant",
                "subtract_constant",
                "threshold_above",
                "threshold_below",
                "LoG",
            }
            require(
                len(choices.intersection(self.values)) == 1
                and self.values.keys() <= choices | {"filter_edge_width"},
                "choose a single density operation per revision",
            )
            if "filter_edge_width" in self.values:
                require(
                    {"lowpass", "highpass"}.intersection(self.values),
                    "edge width needs a Fourier filter",
                )
        elif self.values.get("denovo"):
            require(
                self.values.keys()
                <= {
                    "denovo",
                    "outer_radius",
                    "inner_radius",
                    "width_soft_edge",
                    "center_x",
                    "center_y",
                    "center_z",
                    "invert",
                }
                and 0
                <= float(str(self.values.get("inner_radius", 0)))
                < float(str(self.values.get("outer_radius", 0))),
                "supply ordered radii in pixels for a geometric mask on this grid",
            )
        else:
            require(
                "ini_threshold" in self.values
                and self.values.keys()
                <= {
                    "ini_threshold",
                    "extend_inimask",
                    "width_soft_edge",
                    "lowpass",
                    "invert",
                },
                "supply threshold, extension and soft edge for a density mask",
            )
        for key in (
            "lowpass",
            "highpass",
            "rescale_angpix",
            "new_box",
            "force_header_angpix",
            "LoG",
        ):
            if key in self.values:
                require(float(str(self.values[key])) > 0, f"invalid --{key}")
        for key in ("width_soft_edge", "extend_inimask", "filter_edge_width"):
            if key in self.values:
                require(float(str(self.values[key])) >= 0, f"invalid --{key}")
        require(self.values.get("divide_constant") != 0, "cannot divide a map by zero")
        return self


class Sphere(Record):
    """Unfiltered reference density for a neutral starting model."""

    frame: Name
    box: Size
    pixel_A: Positive
    diameter_A: Positive

    @model_validator(mode="after")
    def fits(self) -> Self:
        require(self.box >= 4 and self.box % 2 == 0, "use an even reference box")
        require(
            self.diameter_A < self.box * self.pixel_A,
            "reference sphere clipped at box edge",
        )
        return self


def _sphere(c: Recipe, spec: Sphere) -> sta_jobs.Step:
    require(not c.pins, "the starting sphere is independent of measured observations")
    radius = spec.diameter_A / (2 * spec.pixel_A)
    n = spec.box
    reg = Registration(
        role="reference",
        source=f"Uniform {spec.diameter_A:g} Å sphere",
        frame=spec.frame,
        origin="centered",
        hand="positive",
        sampling_A=(spec.pixel_A,) * 3,
        evidence="Right-handed XYZ grid, origin at N/2. Unit density at sample centres inside or on the radius. No point group applied.",
    )

    def run(work: sta_files.Work) -> Asset:
        import mrcfile

        name = "sphere.mrc"
        path = work.path / name
        square = (np.arange(n, dtype=float) - n // 2) ** 2
        xy = square[None, :] + square[:, None]
        with mrcfile.new_mmap(path, shape=(n,) * 3, mrc_mode=2) as m:
            m.header.label[0] = b"WedgeTomo uniform sphere"
            m.voxel_size = spec.pixel_A
            for z, zz in enumerate(square):
                work.ctx.check()
                m.data[z] = xy <= radius**2 - zz
            m.update_header_stats()
        header = inspect(path, reg)
        work.collect(name, "reference")
        return describe(work.revision, name, work.tree, reg, header, "wedgetomo")

    size = n**3 * 4 + 1024
    return sta_native.step(
        dict(settings=spec.model_dump(mode="json"), radius_px=radius),
        [],
        run,
        retained=size,
        scratch=size,
        memory=128 * MIB + 4 * size + 24 * n * n,
    )


def _import(c: Recipe, spec: Import) -> sta_jobs.Step:
    require(not c.pins, "register the original without processing parents")
    source = Path(spec.path)
    require(source.is_absolute() and storage.regular(source), "missing original map")
    reg = spec.registration
    name = "map.mrc"
    retain = spec.retain
    size = source.stat().st_size
    with source.open("rb") as stream:
        dims = struct.unpack("<3i", stream.read(12)) if size >= 12 else ()
    require(len(dims) == 3 and min(dims) > 1, "invalid map dimensions")

    def run(work: sta_files.Work) -> Asset:
        if retain:
            target = work.stage(name, source, writable=True)
            require(
                storage.digest(target) == spec.sha256, "map content differs from import"
            )
            header = inspect(target, reg)
            work.collect(name, reg.role)
        else:
            work.external(name, source, reg.role, spec.sha256, stage=False)
            header = inspect(source, reg)
        return describe(work.revision, name, work.tree, reg, header, "external import")

    return sta_native.step(
        {
            "dimensions_crs": list(dims),
            "registration": reg.model_dump(mode="json"),
            "external": not retain,
            "bytes": size,
        },
        [],
        run,
        retained=size if retain else 0,
    )


def _prepare(root: Path, c: Recipe, spec: Prepare) -> sta_jobs.Step:
    require(c.pins.keys() == {"map"}, "select one map revision")
    parent = load(root, c.pins["map"], name=spec.name)
    grid = parent.grid(spec.requested_symmetry)
    reg = parent.registration
    mask = spec.tool == "mask_create"
    values = dict(spec.values)
    geometric = bool(values.get("denovo"))
    if reg.role in ("mask", "soft-mask"):
        require(
            values.keys() <= {"new_box", "force_header_angpix"},
            "prepare a fresh mask from the source density",
        )
    if geometric:
        require(len(set(grid.shape_xyz)) == 1, "geometric masking needs a cubic grid")
        values = {
            "box_size": grid.shape_xyz[0],
            "width_soft_edge": 0.0,
            "j": 1,
            **values,
        }
    elif mask:
        values = {"extend_inimask": 0.0, "width_soft_edge": 0.0, "j": 1, **values}
    if "sym" in values:
        symmetry(reg.declared_symmetry, str(values["sym"]), spec.requested_symmetry)
        symmetry(reg.applied_symmetry, str(values["sym"]), spec.requested_symmetry)
    algorithm = spec.tool
    source = "input.mrc"
    output = "map.mrc"
    parameters: dict[str, JsonValue] = {"i": source, "o": output, **values}
    if geometric:
        # The parent supplies the physical frame and grid. Its intensities
        # and any imposed point group do not determine this mask.
        del parameters["i"]
    if "force_header_angpix" not in values:
        parameters["angpix"] = grid.angpix
    from . import sta_options

    native = sta_options.Options(tool=algorithm, values=parameters)
    command = s.Command(
        program=sta_options.executable(algorithm, False), arguments=native.arguments()
    )
    launch = sta_native.relion(command)
    shape = grid.shape_xyz
    step = grid.angpix
    if "rescale_angpix" in values:
        require(len(set(shape)) == 1, "resampling needs a cubic density, rebox first")
        requested = float(str(values["rescale_angpix"]))
        n = math.floor(
            shape[0] * (float(np.float32(step)) / float(np.float32(requested))) + 0.5
        )
        n -= n % 2
        require(n >= 2, "resampled field is empty")
        step = shape[0] * step / n
        shape = (n, n, n)
    if "new_box" in values:
        n = int(str(values["new_box"]))
        require(n >= 2, "empty rebox")
        shape = (n, n, n)
    if "force_header_angpix" in values:
        step = float(str(values["force_header_angpix"]))
    size = 1024 + 4 * math.prod(shape)
    target = reg.role
    if mask:
        target = "soft-mask" if float(str(values["width_soft_edge"])) > 0 else "mask"
    missing = parent.tree.preview(root, [parent.name])

    def run(work: sta_files.Work) -> Asset:
        work.bind(parent.tree, [parent.name], aliases={parent.name: source})
        launch.run(work)
        del work.files[source]
        changes = reg.model_dump()
        changes.update(
            role=target,
            source=parent.id,
            sampling_A=None,
            evidence=spec.reason,
            applied_symmetry=values.get("sym", reg.applied_symmetry),
        )
        if mask:
            changes.update(half=None, half_group=None)
        if geometric:
            changes.update(applied_symmetry=None, declared_symmetry=None)
        updated = Registration.model_validate(changes)
        header = inspect(work.path / output, updated)
        require(
            header.dimensions_xyz == shape
            and header.sampling_A
            and all(math.isclose(v, step, rel_tol=1e-5) for v in header.sampling_A),
            "unexpected native prepared map grid",
        )
        work.collect(output, target)
        transform = Transform(
            revision=work.revision,
            parent=parent.revision,
            source_sha256=parent.file.sha256,
            tool=algorithm,
            settings=parameters,
            reason=spec.reason,
            requested_symmetry=spec.requested_symmetry,
            sampling_A=step,
            shape_xyz=shape,
            command=command,
            build=launch.builds[0],
        )
        result = describe(
            work.revision,
            output,
            work.tree,
            updated,
            header,
            command.program,
            (*parent.transforms, transform),
        )
        result.grid(spec.requested_symmetry)
        return result

    return sta_native.step(
        {
            "blocked": missing,
            "source": parent.id,
            "settings": parameters,
            "effective_pitch_A": step,
            "dimensions_xyz": list(shape),
            "role": target,
            "sampling_correction": "force_header_angpix" in values,
            "resampled": "rescale_angpix" in values,
        },
        [launch],
        run,
        retained=size,
        memory=128 * MIB + 12 * max(parent.file.size, size),
        effective=(s.Setting(name="output_pitch", value=step, unit="A/px"),),
    )


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    raw = storage.encode(req.settings)
    if req.operation == "map-sphere":
        return _sphere(c, Sphere.model_validate_json(raw))
    if req.operation == "map-import":
        return _import(c, Import.model_validate_json(raw))
    return _prepare(root, c, Prepare.model_validate_json(raw))
