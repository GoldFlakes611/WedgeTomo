"""WarpTools local tomograms on the immutable positive-hand Warp import.

The preview and the reader use the same calibrated series. ReconstructFull
takes unweighted averages on the original detector. The optional frame halves
come from the same native warp.motion export, indexed before view exclusion.
"""

from __future__ import annotations

import hashlib
import math
import shutil
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
from pydantic import Field, JsonValue, model_validator

from . import (
    native_profiles,
    pixelio,
    projections,
    science,
    snapshot,
    storage,
    ts_archive,
    ts_plan,
    ts_xml,
    warp_device,
    warp_options,
    warp_queue,
)
from . import warp_native as native
from .backend_settings import Settings
from .bundle import parse_json
from .geometry import require
from .measured import Asset, Name, Pair, Positive, Record, Sha, Size

if TYPE_CHECKING:
    from .execution import Execution

KEY: Literal["warp.tomogram"] = "warp.tomogram"
_SOURCE = (512, 512, 128)
_CTF = (129, 256, 256)
_MOTION = "warp-motion.zip"
_ROLE = Literal["full", "odd", "even", "deconv", "ctf"]
_Shape = tuple[Size, Size, Size]
_Origin = tuple[float, float, float]
_DECONV_DEFAULTS = dict(deconv_strength=1.0, deconv_falloff=1.0, deconv_highpass=300.0)


class Options(Record):
    """Angstroms per output voxel, local Fourier grid and optional products."""

    angpix: Positive | None = None
    halfmap: Literal["none", "frames", "tilts"] = "none"
    deconv: bool = False
    deconv_strength: float | None = Field(default=None, ge=0.75, le=1.0)
    deconv_falloff: float | None = Field(default=None, ge=1.0, le=1.25)
    deconv_highpass: float | None = Field(default=None, ge=200.0, le=300.0)
    keep_full_voxels: bool = False
    invert: bool = False
    normalize: bool = True
    subvolume_size: int = 64
    subvolume_padding: int = 1

    @model_validator(mode="before")
    @classmethod
    def _defaults(cls, value: object) -> object:
        if isinstance(value, dict) and value.get("deconv") is True:
            return {**_DECONV_DEFAULTS, **value}
        return value

    @model_validator(mode="after")
    def _compatible(self) -> Self:
        require(
            all(
                (getattr(self, key) is not None) == self.deconv
                for key in _DECONV_DEFAULTS
            ),
            "deconvolution controls require deconv and all effective filter settings",
        )
        require(
            (self.subvolume_size, self.subvolume_padding) in ((64, 1), (32, 2)),
            "use side/padding 64/1 or 32/2 for a 128-sample working lattice",
        )
        return self

    def sampling(self, pitch: float, count: int) -> float:
        target = self.angpix or pitch
        require(
            pitch in (2.0, 4.0) and target in (pitch, 2 * pitch),
            "select the native Warp pitch or a 2× binned tomogram",
        )
        require(
            not self.keep_full_voxels or (target == 8.0 and count <= 31),
            "the full-visibility crop requires 8 Å voxels (2× binning) and at most 31 tilts to bound per-slice memory",
        )
        return target

    @property
    def roles(self) -> tuple[_ROLE, ...]:
        items: list[_ROLE] = ["full"]
        if self.deconv:
            items.append("deconv")
        if self.halfmap != "none":
            items.extend(("odd", "even", "ctf"))
        return tuple(items)


def _shape(pitch: float, target: float) -> _Shape:
    scale = 2 if pitch != target else 1
    return 512 // scale, 512 // scale, 128 // scale


def _filename(role: _ROLE, target: float) -> str:
    sub = "" if role == "full" else role + "/"
    return f"proc/reconstruction/{sub}S4_{target:.2f}Apx.mrc"


def _manager(options: Options, target: float) -> tuple[str, ...]:
    params: dict[str, JsonValue] = dict(
        settings=ts_plan.SETTINGS,
        angpix=target,
        dont_invert=not options.invert,
        dont_normalize=not options.normalize,
        # This release ignores the switch. The private stage contains no masks.
        dont_mask=True,
        keep_full_voxels=options.keep_full_voxels,
        subvolume_size=options.subvolume_size,
        subvolume_padding=options.subvolume_padding,
        halfmap_frames=options.halfmap == "frames",
        halfmap_tilts=options.halfmap == "tilts",
        deconv=options.deconv,
        device_list=[0],
        perdevice=1,
        external_provisioner=True,
    )
    if options.deconv:
        for key in _DECONV_DEFAULTS:
            params[key] = getattr(options, key)
    return warp_options.compile(
        Settings(
            format="wedge.native-settings/1",
            package="WarpTools",
            build="2.0.0dev41",
            tool="ts_reconstruct",
            parameters=params,
        )
    ).argv


class Volume(Record):
    role: _ROLE
    asset: Asset
    domain: Literal["density", "native Fourier CTF"]
    mode: Literal[12] = 12
    shape_xyz: _Shape
    header_pitch_A: Positive
    origin_A: _Origin | None
    deconvolved: bool
    promoted_sha256: Sha
    minimum: float
    maximum: float
    mean: float
    sd: Positive
    zero_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _finite(self) -> Self:
        require(
            self.minimum < self.maximum
            and self.minimum <= self.mean <= self.maximum
            and self.zero_count < math.prod(self.shape_xyz),
            "invalid Warp volume statistics",
        )
        require(
            (self.role == "ctf")
            == (self.domain == "native Fourier CTF")
            == (self.origin_A is None),
            "inconsistent Warp density or CTF coordinates",
        )
        return self


class Projection(Record):
    view_id: Name
    source_section: int = Field(ge=0)
    acquisition: int | None
    movie: Name
    frame_count: Size
    average_sha256: Sha
    tilt_deg: float
    axis_deg: float
    offset_A: Pair
    prior_e_A2: float = Field(ge=0)
    dose_e_A2: Positive
    defocus_at_warp_center_um: Positive
    delta_um: float = Field(ge=0)
    raw_azimuth_deg: float
    phase_rad: float
    tilt_half: Literal["odd", "even"] | None


class Metadata(Record):
    projections: tuple[Projection, ...]
    source_pitch_A: Positive
    target_pitch_A: Positive
    origin_A: _Origin
    shape_xyz: _Shape
    max_offset_error_A: float = Field(ge=0, le=0.0005)
    xml: Asset
    settings: Asset
    import_sha256: Sha
    motion_sha256: Sha
    optics_sha256: Sha
    ctf_hand: Literal["positive"] = "positive"
    voltage_kV: Literal[300] = 300
    cs_mm: float = 2.7
    amplitude_contrast: float = 0.07


class Worker(Record):
    task: Asset
    log: Asset
    tool: Literal["ts_reconstruct"] = "ts_reconstruct"
    action: Literal["TomoReconstruct"] = "TomoReconstruct"
    tile_grid_xyz: _Shape
    padded_side_px: Size
    highpass_nyquist_fraction: Positive | None
    deconv_reference_view: Name | None
    mask_count: Literal[0] = 0
    full_denominator: Literal["unweighted absolute CTF"] = "unweighted absolute CTF"
    half_denominator: Literal["unweighted absolute CTF", "weighted absolute CTF"] | None
    ctf_floor: Positive = 0.01


class TomogramResult(Record):
    format: Literal["wedge.warp-tomogram/1"] = "wedge.warp-tomogram/1"
    operation: Literal["warp.tomogram"] = KEY
    view_ids: tuple[Name, ...]
    volumes: tuple[Volume, ...]
    metadata: Metadata
    worker: Worker
    controls: Options
    definitions: tuple[Name, ...] = (
        "Input tilts are unweighted. The XML stores the negative of the canonical tilt. Positive specimen Z increases underfocus at zero tilt. The native origin uses half dimensions. The reported physical origin refers to the center of voxel (0,0,0).",
        "At normalization Warp subtracts a one-cell mean grid, applies a 16 px edge taper and bandpass, then normalizes each projection. Optional contrast inversion follows. The private inputs contain no dirt masks. The pinned manager ignores dont_mask.",
        "Local Fourier backprojection multiplies signed CTF by cos(tilt) and exp(−prior dose × squared spatial frequency). The sampling corrector is capped at 1. Visibility trimming zeros voxels outside any selected tilt after any deconvolution.",
        "Odd and even tilt files use one-based parity in the selected order. Frame halves are the unweighted sums over odd and even zero-based frame indices. Only the native full sum is divided by total frame count before staging. The 129×256×256 CTF is a native Fourier accessory with a 0.02 denominator floor.",
        "Deconvolution uses the middle selected view's center defocus. It adds a separate full deconvolved map. When enabled, only the deconvolved halves survive. Deconvolution is a native filter, without a calibrated restoration or resolution claim.",
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        p = self.controls
        m = self.metadata
        target = p.sampling(m.source_pitch_A, len(self.view_ids))
        shape = _shape(m.source_pitch_A, target)
        require(
            self.view_ids == tuple(r.view_id for r in m.projections)
            and len(set(self.view_ids)) == len(self.view_ids)
            and 11 <= len(self.view_ids) <= 61
            and m.target_pitch_A == target
            and m.shape_xyz == shape
            and m.origin_A == tuple(-0.5 * (n - 1) * m.source_pitch_A for n in _SOURCE),
            "inconsistent reconstructed view selection or physical origin",
        )
        require(
            tuple(v.role for v in self.volumes) == p.roles
            and all(
                v.asset.path == _filename(v.role, target)
                and v.header_pitch_A == target
                and v.deconvolved
                == (v.role == "deconv" or p.deconv and v.role in ("odd", "even"))
                and v.shape_xyz == (_CTF if v.role == "ctf" else shape)
                and v.origin_A == (None if v.role == "ctf" else m.origin_A)
                for v in self.volumes
            ),
            "incomplete, mislabeled or incorrectly sampled Warp products",
        )
        for i, r in enumerate(m.projections):
            require(
                r.tilt_half == _tilt_half(p, i),
                "tilt half assignment disagrees with selected order",
            )
        require(
            self.worker
            == _worker_summary(
                self.worker.task, self.worker.log, p, shape, self.view_ids
            ),
            "inconsistent applied Warp worker settings",
        )
        return self


def _tilt_half(p: Options, index: int) -> Literal["odd", "even"] | None:
    if p.halfmap != "tilts":
        return None
    return "odd" if index % 2 == 0 else "even"


def _grid(shape: _Shape, size: int) -> _Shape:
    x, y, z = shape
    return x // size, y // size, z // size


def _worker_summary(
    task: Asset, log: Asset, p: Options, shape: _Shape, views: tuple[str, ...]
) -> Worker:
    side = p.subvolume_size * p.subvolume_padding
    return Worker(
        task=task,
        log=log,
        tile_grid_xyz=_grid(shape, p.subvolume_size),
        padded_side_px=2 * side,
        highpass_nyquist_fraction=2 / side if p.normalize else None,
        deconv_reference_view=views[len(views) // 2] if p.deconv else None,
        half_denominator="weighted absolute CTF"
        if p.halfmap == "frames"
        else "unweighted absolute CTF"
        if p.halfmap == "tilts"
        else None,
    )


def _volume(
    folder: Path, role: _ROLE, p: Options, shape: _Shape, target: float, origin: _Origin
) -> Volume:
    """Read one plane at a time. The native Fourier accessory has no XYZ density origin."""
    name = _filename(role, target)
    path = folder / name
    dims = _CTF if role == "ctf" else shape
    samples = math.prod(dims)
    require(
        storage.regular(path) and path.stat().st_size == 1024 + 2 * samples,
        f"missing or truncated Warp {role} volume",
    )
    promoted = hashlib.sha256()
    low, high = math.inf, -math.inf
    total = squares = 0.0
    zeros = 0
    with path.open("rb") as f:
        header = f.read(1024)
        digest = hashlib.sha256(header)
        require(
            len(header) == 1024
            and struct.unpack_from("<10i", header) == (*dims, 12, 0, 0, 0, *dims)
            and struct.unpack_from("<6f3i", header, 40)
            == (*(n * target for n in dims), 90, 90, 90, 1, 2, 3)
            and header[84:208] == bytes(124)
            and header[208:216] == b"MAP DA\0\0"
            and header[216:] == bytes(808),
            "unexpected Warp MRC mode, shape, pitch, origin or axes",
        )
        for _ in range(dims[2]):
            raw = f.read(2 * dims[0] * dims[1])
            require(len(raw) == 2 * dims[0] * dims[1], "truncated Warp volume")
            digest.update(raw)
            # Binary32 represents every finite binary16 value exactly.
            values = np.frombuffer(raw, dtype="<f2").astype("<f4")
            require(np.isfinite(values).all(), "nonfinite Warp volume")
            promoted.update(values)
            low = min(low, float(values.min()))
            high = max(high, float(values.max()))
            total += float(values.sum(dtype=np.float64))
            squares += float((values * values).sum(dtype=np.float64))
            zeros += int((values == 0).sum())
        start, stop = struct.unpack_from("<2f", header, 76)
        require(
            not f.read(1)
            and low < high
            and math.isfinite(start)
            and math.isfinite(stop)
            and np.array_equal(np.asarray([start, stop], dtype="<f2"), [low, high]),
            "empty volume or incorrect Warp intensity bounds",
        )
    mean = total / samples
    return Volume(
        role=role,
        asset=Asset(path=name, sha256=digest.hexdigest()),
        domain="native Fourier CTF" if role == "ctf" else "density",
        shape_xyz=dims,
        header_pitch_A=target,
        origin_A=None if role == "ctf" else origin,
        deconvolved=role == "deconv" or p.deconv and role in ("odd", "even"),
        promoted_sha256=promoted.hexdigest(),
        minimum=low,
        maximum=high,
        mean=mean,
        sd=math.sqrt(max(0.0, squares / samples - mean * mean)),
        zero_count=zeros,
    )


def _asset(name: str, raw: bytes) -> Asset:
    return Asset(path=name, sha256=hashlib.sha256(raw).hexdigest())


def _doc(folder: Path, name: str) -> bytes:
    path = folder / name
    require(
        storage.regular(path) and path.stat().st_size <= warp_queue.MAX_TEXT,
        f"missing or oversized Warp file {name}",
    )
    return path.read_bytes()


def _applied(cfg: ts_plan.Series, p: Options, target: float) -> storage.Record:
    return dict(
        OverwriteFiles=True,
        Invert=p.invert,
        Normalize=p.normalize,
        DoDeconv=p.deconv,
        DeconvStrength=p.deconv_strength or 1.0,
        DeconvFalloff=p.deconv_falloff or 1.0,
        DeconvHighpass=p.deconv_highpass or 300.0,
        SubVolumeSize=p.subvolume_size,
        SubVolumePadding=p.subvolume_padding,
        PrepareDenoising=p.halfmap != "none",
        PrepareDenoisingFrames=p.halfmap == "frames",
        PrepareDenoisingTilts=p.halfmap == "tilts",
        KeepOnlyFullVoxels=p.keep_full_voxels,
        DimensionsPhysical=dict(
            X=int(512 * cfg.pitch), Y=int(512 * cfg.pitch), Z=int(128 * cfg.pitch)
        ),
        PixelSize=cfg.pitch,
        BinTimes=math.log2(target / cfg.pitch),
        EERGroupFrames=0,
        GainPath="",
        GainHash="",
        GainFlipX=False,
        GainFlipY=False,
        GainTranspose=False,
        DefectsPath="",
        DefectsHash="",
        Dimensions=dict(X=512, Y=512, Z=128),
        PixelSizeMean=cfg.pitch,
        DownsampleFactor=target / cfg.pitch,
        BinnedPixelSizeMean=target,
    )


def _worker(folder: Path, cfg: ts_plan.Series, p: Options, target: float) -> Worker:
    """Require the native action and completed phases, in addition to the caller's GPU verification."""
    raw = _doc(folder, ts_archive.DONE)
    job = parse_json(raw.decode("utf-8-sig"))
    if not isinstance(job, dict):
        raise ValueError("invalid Warp reconstruction task")
    native.fields(
        job,
        TaskId="0000000-reconstruct-S4",
        Stage="preprocess",
        RequiresGpu=True,
        Init=[],
        RetryCount=0,
        Error=None,
        FailedOnHost=None,
    )
    task, _ = warp_queue._actions(job.get("Main"), ["TomoReconstruct", "GcCollect"])
    path, options = task
    if (
        not isinstance(path, str)
        or not path.endswith("/proc/S4.tomostar")
        or not isinstance(options, dict)
    ):
        raise ValueError("unexpected Warp reconstruction input or task")
    expected = _applied(cfg, p, target)
    require(options.keys() == expected.keys(), "unexpected Warp reconstruction options")
    native.fields(options, **expected)
    log = _doc(folder, ts_archive.LOG)
    lines = log.decode("utf-8-sig").splitlines()
    actions = ["Loading...", "Reconstructing..."]
    if p.deconv:
        actions.append("Deconvolving...")
    if p.keep_full_voxels:
        actions.append("Trimming...")
    actions.extend(("Writing...", "Done."))
    require(
        parse_json(_doc(folder, warp_queue.STATE).decode("utf-8-sig"))
        == {"host_failures": {}, "task_failures": {}}
        and [line.split()[-1] for line in lines if line.endswith(("...", "Done."))]
        == actions
        and any(
            line.endswith("Reconstructed full tomogram for " + path) for line in lines
        ),
        "incomplete Warp reconstruction or missing requested phases",
    )
    return _worker_summary(
        _asset(ts_archive.DONE, raw),
        _asset(ts_archive.LOG, log),
        p,
        _shape(cfg.pitch, target),
        cfg.ids,
    )


def _rows(
    raw: bytes, cfg: ts_plan.Series, p: Options, inputs: dict[str, str]
) -> tuple[Projection, ...]:
    doc = native.xml(raw, "TiltSeries")
    vectors = [
        tuple(native.number(t) for t in ts_xml.lines(doc, name))
        for name in ("Angles", "AxisAngle", "AxisOffsetX", "AxisOffsetY", "Dose")
    ]
    grids = [native.grid(doc, key, len(cfg.rows)) for key in ts_xml.OPTICS]
    result = []
    for i, v in enumerate(cfg.rows):
        if not v.frames or not v.image or not v.dose_e_A2:
            raise ValueError("missing corrected projection identity")
        tilt, axis, x, y, prior = (a[i] for a in vectors)
        mean, delta, angle, phase = (a[i] for a in grids)
        result.append(
            Projection(
                view_id=v.id,
                source_section=v.section,
                acquisition=v.acquisition,
                movie=cfg.movies[i],
                frame_count=v.frames.count,
                average_sha256=inputs[v.image],
                tilt_deg=-tilt,
                axis_deg=axis,
                offset_A=(x, y),
                prior_e_A2=prior,
                dose_e_A2=v.dose_e_A2,
                defocus_at_warp_center_um=mean,
                delta_um=delta,
                raw_azimuth_deg=angle,
                phase_rad=math.pi * phase,
                tilt_half=_tilt_half(p, i),
            )
        )
    return tuple(result)


def _halves(ctx: Execution, m: science.Member, cfg: ts_plan.Series) -> set[str]:
    """Check pre-exclusion archive indices against source identities and full averages."""
    files = m.resources()
    indices = {v.id: i for i, v in enumerate(m.views)}
    names = set()
    with (
        snapshot.open_asset(ctx.root, files[_MOTION]) as stream,
        zipfile.ZipFile(stream) as z,
    ):
        members = set(z.namelist())
        require(
            "inputs.json" in members
            and z.getinfo("inputs.json").file_size <= snapshot.MAX_DOCS,
            "missing or excessive original Warp motion input ledger",
        )
        binding = parse_json(z.read("inputs.json").decode("utf-8-sig"))
        if not isinstance(binding, dict):
            raise ValueError("missing original Warp motion input ledger")
        native.fields(
            binding, mode="motion", series=m.series, movie_dose=0.0, pitch_A=cfg.pitch
        )
        views = binding.get("views")
        if not isinstance(views, list) or len(views) != len(m.views):
            raise ValueError("incomplete original Warp motion input ledger")
        for v in cfg.rows:
            ctx.check()
            index = indices[v.id]
            row = views[index]
            if not isinstance(row, dict) or not v.frames or not v.image:
                raise ValueError("missing movie or full average for Warp halves")
            native.fields(
                row,
                id=v.id,
                source=v.frames.movie,
                sha256=files[v.frames.movie].sha256,
                frames=v.frames.count,
                exposure=v.exposure,
            )
            images = []
            for branch in ("", "odd/", "even/"):
                alias = f"proc/average/{branch}v{index:04d}.mrc"
                if alias not in members or z.getinfo(
                    alias
                ).file_size != 1024 + 2 * math.prod(cfg.frame.xy):
                    raise ValueError("missing or truncated native frame sum")
                raw = z.read(alias)
                images.append(native.raster(raw, cfg.frame.xy, cfg.pitch, half=True))
                if branch:
                    name = f"data/average/{branch}" + ts_plan.alias(v)
                    (ctx.directory / name).parent.mkdir(parents=True, exist_ok=True)
                    ctx.control(name, raw)
                    names.add(name)
            average, _, _ = native.average(
                images[0], images[1], images[2], v.frames.count
            )
            require(
                pixelio.plane_sha256(average) == v.plane_sha256,
                "frame halves belong to a different original Warp average",
            )
    return names


@dataclass(frozen=True)
class Plan:
    member: science.Member
    series: ts_plan.Series
    controls: Options
    imported: ts_archive.Imported
    target: float
    inputs: dict[str, str]
    manager: tuple[str, ...]
    setup: tuple[tuple[str, ...], ...] = ()

    @property
    def operation(self) -> warp_device.Operation:
        p = self.controls
        shape = _shape(self.series.pitch, self.target)
        return warp_device.Operation(
            verb="ts_reconstruct",
            tiles=math.prod(_grid(shape, p.subvolume_size)),
            split=p.halfmap,
            normalize=p.normalize,
            invert=p.invert,
            deconvolve=p.deconv,
            resampled=self.target != self.series.pitch,
        )

    def stage(self, ctx: Execution) -> set[str]:
        """The actor copies prior/ into the work root for the manager's mutable files."""
        cfg = self.series
        root = ctx.directory
        data = root / "data"
        ctx.check()
        require(
            not (root / "proc").exists() and not (root / "tilt.settings").exists(),
            "expected a new reconstruction directory without earlier outputs or masks",
        )
        data.mkdir()
        (data / "average").mkdir()
        (root / "prior/proc").mkdir(parents=True)
        imported = self.imported
        transferred = ts_xml.transfer(imported.xml, cfg, str(data.resolve()))
        ts_xml.geometry(transferred, cfg, corrected=True)
        controls = {
            ts_plan.STAR: cfg.controls()[ts_plan.STAR],
            "prior/" + ts_plan.XML: transferred,
            "prior/" + ts_plan.SETTINGS: imported.settings,
        }
        for name, raw in controls.items():
            ctx.control(name, raw)
        names = set(controls)
        assets = self.member.resources()
        stack = projections.Stack.from_member(self.member, aligned=False)
        for alias, v, plane in zip(
            cfg.movies, cfg.rows, stack.planes(ctx.root, ctx.check), strict=True
        ):
            if not v.frames or not v.image:
                raise ValueError("missing original Warp movie or average")
            require(
                np.array_equal(plane, projections.image(ctx.root, self.member, v)),
                "stack and tilt average pixels disagree",
            )
            for role, name in (
                (v.frames.movie, "data/" + alias),
                (v.image, "data/average/" + ts_plan.alias(v)),
            ):
                with (
                    snapshot.open_asset(ctx.root, assets[role]) as src,
                    (root / name).open("xb") as dst,
                ):
                    shutil.copyfileobj(src, dst)
                ctx.expected[name] = self.inputs[role]
                names.add(name)
        if self.controls.halfmap == "frames":
            try:
                names.update(_halves(ctx, self.member, cfg))
            except (zipfile.BadZipFile, EOFError) as exc:
                raise ValueError(
                    "invalid native motion archive for frame halves"
                ) from exc
        ctx.check()
        return names

    def read(self, folder: Path) -> TomogramResult:
        """Check actual worker options, projection identities and every requested MRC plane."""
        cfg = self.series
        p = self.controls
        worker = _worker(folder, cfg, p, self.target)
        settings = _doc(folder, ts_plan.SETTINGS)
        require(
            settings == self.imported.settings,
            "Warp settings changed since alignment import",
        )
        xml = _doc(folder, ts_plan.XML)
        geometry = ts_xml.geometry(xml, cfg, corrected=True)
        require(
            geometry == self.imported.geometry,
            "reconstruction changed the imported global fit",
        )
        ts_xml.summary(_doc(folder, warp_queue.ITEMS), cfg, xml)
        doc = native.xml(xml, "TiltSeries")
        if p.deconv:
            native.expect(native.options(doc, "CTF"), DefocusDelta=0.0, PhaseShift=0.0)
        require(
            not any((folder / name).exists() for name in ("data/mask", "proc/mask")),
            "Warp applies available tilt masks despite dont_mask",
        )
        expected = {_filename(role, self.target) for role in p.roles}
        outputs = {
            (path.relative_to(folder).as_posix())
            for path in (folder / "proc/reconstruction").rglob("*.mrc")
        }
        require(outputs == expected, "missing or unexpected Warp tomogram products")
        shape = _shape(cfg.pitch, self.target)
        metadata = Metadata(
            projections=_rows(xml, cfg, p, self.inputs),
            source_pitch_A=cfg.pitch,
            target_pitch_A=self.target,
            origin_A=cfg.origin,
            shape_xyz=shape,
            max_offset_error_A=geometry["max_offset_error_A"],
            xml=_asset(ts_plan.XML, xml),
            settings=_asset(ts_plan.SETTINGS, settings),
            import_sha256=self.inputs[ts_plan.ALIGNMENT],
            motion_sha256=self.inputs[_MOTION],
            optics_sha256=self.inputs["warp-ctf.zip"],
        )
        volumes = tuple(
            _volume(folder, role, p, shape, self.target, cfg.origin) for role in p.roles
        )
        return TomogramResult(
            view_ids=cfg.ids,
            controls=p,
            metadata=metadata,
            worker=worker,
            volumes=volumes,
        )


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    require(
        key == KEY
        and m.stage == "fitted"
        and not m.aligned
        and not m.volume
        and not set(native_profiles.roles(key)).intersection(m.resources()),
        "select an unapplied fitted revision with Warp import and no prior tomogram",
    )
    p = Options.model_validate(params)
    cfg = ts_plan.series(m, correct=True)
    target = p.sampling(cfg.pitch, len(cfg.rows))
    if (
        not m.stack
        or not m.fit
        or not m.fit.transforms
        or not isinstance(m.acquisition, science.MovieAcquisition)
    ):
        raise ValueError("missing Warp movie stack or global alignment")
    roles = {
        m.stack,
        ts_plan.ALIGNMENT,
        _MOTION,
        "warp-ctf.zip",
        m.fit.transforms,
        m.acquisition.metadata,
    }
    assets = m.resources()
    for v in cfg.rows:
        if not v.frames or not v.image or not v.plane_sha256:
            raise ValueError("missing unweighted Warp projection source")
        require(
            v.image in assets
            and assets[v.image].branch == "unweighted"
            and v.frames.group_size == 1
            and 3 <= v.frames.count <= 32,
            "expected unweighted Warp motion exports of original movie frames",
        )
        roles.update((v.frames.movie, v.image))
    require(roles <= assets.keys(), "incomplete Warp tomogram source ledger")
    imported = ts_archive.read_import(root, m, strict=True)
    ts_xml.geometry(ts_xml.transfer(imported.xml, cfg, "data"), cfg, corrected=True)
    return Plan(
        m,
        cfg,
        p,
        imported,
        target,
        {k: assets[k].sha256 for k in sorted(roles)},
        _manager(p, target),
    )


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    """Return retained and live disk bytes for maps, private inputs and GPU evidence."""
    require(key == KEY, "unknown Warp reconstruction profile")
    cfg = ts_plan.series(m, correct=True)
    p = Options.model_validate(params)
    target = p.sampling(cfg.pitch, len(cfg.rows))
    shape = _shape(cfg.pitch, target)
    assets = m.resources()
    staged = 0
    for v in cfg.rows:
        if not v.frames or not v.image:
            raise ValueError("missing movie or tilt image")
        movie = assets[v.frames.movie]
        staged += movie.size or 1024 + v.frames.count * 512**2 * 4
        staged += assets[v.image].size or 1024 + 512**2 * 4
        if p.halfmap == "frames":
            staged += 2 * (1024 + 512**2 * 2)
    images = sum(1024 + 2 * math.prod(_CTF if k == "ctf" else shape) for k in p.roles)
    trace = 1 << 30
    retained = images + (64 << 20) + trace
    return retained, staged + retained + trace
