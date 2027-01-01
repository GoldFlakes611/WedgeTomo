"""Prepare and read WarpTools stacks, inclinations and delegated alignment.

The original section order, projection order and acquisition order need not
agree. Only selected views enter TOMOSTAR. Work on private files and return
the actual native products without replacing the input geometry.
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

import mrcfile
import numpy as np
from pydantic import Field, JsonValue, model_validator

from . import (
    aretomo_fit,
    native_profiles,
    pixelio,
    projections,
    science,
    snapshot,
    storage,
    warp_device,
    warp_etomo,
    warp_etomo_env,
    warp_geometry,
    warp_options,
)
from .backend_settings import Settings
from .geometry import require
from .measured import XY, Positive, Record, Sha, Size

if TYPE_CHECKING:
    from .execution import Execution

PITCH = 4.0
SIZE = (512, 512)
STAGE = "proc/tiltstack/S4"
TOMOSTAR = "data/S4.tomostar"
XML = "proc/S4.xml"
STATUS = "proc/processed_items.json"
AT_NOTE = (
    "WarpTools 2.0.0dev41 calls AreTomo3 2.2.2 for alignment only. "
    "Forced -CorrCTF 0 0 and -DarkTol 0. Voltage and pitch omitted "
    "(session defaults 0 kV and 1 Å). No CTF estimation or correction. "
    "Stack retains 4 Å. Use WedgeTomo chronology. Ignore incomplete order CSV. "
    "XML holds the global transform only. ALN retains local fits. "
    "OutImod 2 is unaligned after spike removal and linear mass normalization."
)


class Stack(Record):
    angpix: Positive = Field(
        default=4.0, description="Output or alignment sampling in Å per pixel"
    )

    @model_validator(mode="after")
    def _pitch(self) -> Self:
        require(self.angpix in (4.0, 8.0), "choose 4 or 8 Å per pixel")
        return self


class Level(Stack):
    patch_size: Size = Field(
        default=500, le=2048, description="Requested region width in Å"
    )


class _Delegate(Stack):
    min_fov: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Minimum fraction visible in Warp after alignment",
    )


class Patches(_Delegate):
    patch_size: Positive = Field(default=500.0, le=2048, description="Patch width in Å")


class Fiducials(_Delegate):
    fiducial_size: Positive = Field(description="Marker diameter in nm")
    n_beads_target: Size = Field(
        default=50, description="Desired number of tracked markers"
    )


class AreTomo(_Delegate):
    alignz: Size = Field(default=512, description="Alignment depth in Å")
    patches: list[int] = Field(
        default_factory=lambda: [0, 0],
        min_length=2,
        max_length=2,
        description="Global [0, 0] or local [2, 2]. Local shifts remain in the ALN.",
    )

    @model_validator(mode="after")
    def _grid(self) -> Self:
        require(
            self.angpix == PITCH
            and self.alignz == 512
            and self.patches in ([0, 0], [2, 2]),
            "delegated AreTomo3 requires 4 Å, 512 Å alignment depth and a global or 2 × 2 fit",
        )
        return self


class Materialized(Record):
    xy: XY
    pitch_A: Positive
    sha256: Sha
    rawtlt_sha256: Sha
    hashes: tuple[Sha, ...]
    angles_deg: tuple[float, ...]


class Child(Record):
    """Command 1 alignment. Ranks in the model come from the project only."""

    model: aretomo_fit.Model
    rank_source: Literal["WedgeTomo"] = "WedgeTomo"
    order_rows: int = Field(ge=0)
    session_pitch_A: Literal[1] = 1
    loaded_pitch_A: Positive
    session_kV: Literal[0] = 0
    ctf: Literal["skipped"] = "skipped"
    peak_shift_px: float = Field(ge=0)
    bad_low: float = Field(ge=0, le=1)
    bad_all: float = Field(ge=0, le=1)
    imported: Literal["global only"] = "global only"
    unaligned_stack_sha256: Sha
    note: str = AT_NOTE


class Result(Record):
    format: Literal["wedge.warp-series/1"] = "wedge.warp-series/1"
    operation: Literal[
        "warp.stack",
        "warp.level",
        "warp.etomo-patches",
        "warp.etomo-fiducials",
        "warp.aretomo3",
    ]
    geometry: warp_geometry.Geometry
    stack: Materialized | None
    region_px: int | None = Field(default=None, ge=16)
    etomo: warp_etomo.Report | None = None
    imported: warp_etomo.ImportCheck | None = None
    child: Child | None = None

    @property
    def view_ids(self) -> tuple[str, ...]:
        return tuple(r.source.id for r in self.geometry.rows)

    @model_validator(mode="after")
    def _complete(self) -> Self:
        combo = self.operation in native_profiles.ETOMO
        require(
            (self.stack is None) == (self.operation == "warp.level")
            and (self.region_px is not None) == (self.operation == "warp.level")
            and (self.etomo is not None) == combo
            and (self.imported is not None) == combo
            and (self.child is not None) == (self.operation == warp_device.DELEGATED)
            and (
                self.stack is None
                or len(self.stack.hashes)
                == len(self.stack.angles_deg)
                == len(self.view_ids)
            ),
            "incomplete Warp series products",
        )
        if self.child:
            require(
                tuple(x.id for x in self.child.model.inputs.sections) == self.view_ids
                and self.stack
                and self.stack.rawtlt_sha256 == self.child.model.tlt_sha256,
                "wrong AreTomo3 stack partner",
            )
        if self.etomo:
            require(
                self.stack
                and self.etomo.stack_hashes == self.stack.hashes
                and self.etomo.plan.patches == (self.operation == "warp.etomo-patches")
                and tuple(r.id for r in self.etomo.model.rows) == self.view_ids,
                "wrong Etomo stack partner",
            )
        return self


def _compile(tool: str, params: dict[str, JsonValue]) -> warp_options.Invocation:
    return warp_options.compile(
        Settings(
            format="wedge.native-settings/1",
            package="WarpTools",
            build="2.0.0dev41",
            tool=tool,
            parameters=params,
        )
    )


def _binding(view: science.Exposure, angle: float) -> warp_geometry.Binding:
    if (
        view.acquisition is None
        or view.plane_sha256 is None
        or view.prior_e_A2 is None
        or view.dose_e_A2 is None
    ):
        raise ValueError("missing Warp stack identity, chronology or measured exposure")
    require(
        view.effective_deg == view.nominal_deg
        and abs(view.nominal_deg - round(view.nominal_deg, 2)) < 1e-6,
        "unmodified two-decimal signed angles required for the rawtlt partner",
    )
    return warp_geometry.Binding(
        id=view.id,
        name=f"v{view.section:04d}.mrc",
        source_section=view.section,
        acquisition=view.acquisition,
        nominal_deg=view.nominal_deg,
        axis_deg=angle,
        prior_e_A2=view.prior_e_A2,
        dose_e_A2=view.dose_e_A2,
        plane_sha256=view.plane_sha256,
    )


def _directive(
    sources: tuple[warp_geometry.Binding, ...], params: Patches | Fiducials
) -> warp_etomo.Plan:
    items = tuple(
        warp_etomo.View(
            id=s.id,
            source_section=s.source_section,
            acquisition=s.acquisition,
            angle_deg=s.nominal_deg,
            prior_e_A2=s.prior_e_A2,
            dose_e_A2=s.dose_e_A2,
            plane_sha256=s.plane_sha256,
        )
        for s in sources
    )
    options = warp_etomo.Options.model_validate(
        {
            "method": "patches" if isinstance(params, Patches) else "fiducials",
            "initial_axis": sources[0].axis_deg,
            **params.model_dump(),
        }
    )
    return warp_etomo.plan(
        warp_etomo.Inputs(
            xy=SIZE, pitch_A=PITCH, axis_deg=sources[0].axis_deg, views=items
        ),
        options,
    )


def _child(args: AreTomo, axis: float, folder: str) -> tuple[str, ...]:
    return (
        "AreTomo3",
        "-InPrefix",
        "S4",
        "-InSuffix",
        ".st",
        "-OutDir",
        folder,
        "-TiltAxis",
        f"{axis:g}",
        "-1",
        "-AlignZ",
        str(round(args.alignz / args.angpix)),
        "-AtPatch",
        str(args.patches[0]),
        str(args.patches[1]),
        "-VolZ",
        "0",
        "-ExtZ",
        "0",
        "-OutImod",
        "2",
        "-TiltCor",
        "1",
        "-Cmd",
        "1",
        "-Serial",
        "1",
        "-CorrCTF",
        "0",
        "0",
        "-DarkTol",
        "0",
        "-Gpu",
        "0",
    )


@dataclass(frozen=True)
class Plan:
    key: str
    params: Stack
    sources: tuple[warp_geometry.Binding, ...]
    original: projections.Stack
    movies: tuple[science.Resource | None, ...]
    inputs: dict[str, str]
    setup: tuple[tuple[str, ...], ...]
    invocation: warp_options.Invocation
    etomo: warp_etomo.Plan | None

    @property
    def manager(self) -> tuple[str, ...]:
        return self.invocation.argv

    @property
    def view_ids(self) -> tuple[str, ...]:
        return tuple(s.id for s in self.sources)

    @property
    def operation(self) -> warp_device.Operation:
        return warp_device.Operation(
            verb=self.manager[0], resampled=self.params.angpix != PITCH
        )

    @property
    def star(self) -> str:
        text = [
            "data_",
            "",
            "loop_",
            "_wrpMovieName #1",
            "_wrpAngleTilt #2",
            "_wrpAxisAngle #3",
            "_wrpDose #4",
        ]
        for row in self.sources:
            text.append(
                f"{row.name} {row.nominal_deg:.12g} {row.axis_deg:.12g} {row.prior_e_A2:.12g}"
            )
        return "\n".join(text) + "\n\n"

    def delegates(self) -> tuple[tuple[str, ...], ...]:
        if isinstance(self.params, AreTomo):
            return (_child(self.params, self.sources[0].axis_deg, STAGE),)
        if self.etomo:
            return (
                (
                    "batchruntomo",
                    "-DirectiveFile",
                    "etomo/calls/01-batchruntomo/directive.adoc",
                    "-CurrentLocation",
                    STAGE,
                    "-RootName",
                    "S4",
                    "-EndingStep",
                    "5",
                ),
                ("submfg", "align.com"),
            )
        return ()

    def stage(self, ctx: Execution) -> set[str]:
        (ctx.directory / "data/average").mkdir(parents=True)
        ctx.control(TOMOSTAR, self.star.encode("ascii"))
        names = {TOMOSTAR}
        for row, asset, plane in zip(
            self.sources,
            self.movies,
            self.original.planes(ctx.root, ctx.check),
            strict=True,
        ):
            avg = "data/average/" + row.name
            raw = "data/" + row.name
            pixelio.write_stack(
                ctx.directory / avg, SIZE, 1, PITCH, (plane,), bind=ctx.bind_stack
            )
            if asset is None:
                # A calibrated stack-only source is a sequence of single images.
                pixelio.write_stack(
                    ctx.directory / raw, SIZE, 1, PITCH, (plane,), bind=ctx.bind_stack
                )
            else:
                with (
                    snapshot.open_asset(ctx.root, asset) as stream,
                    (ctx.directory / raw).open("xb") as target,
                ):
                    while part := stream.read(4 << 20):
                        ctx.check()
                        target.write(part)
                ctx.expected[raw] = asset.sha256
            names.update((avg, raw))
        return names

    def read(self, folder: Path) -> Result:
        model = warp_geometry.read((folder / XML).read_bytes(), self.sources, PITCH)
        items = json.loads((folder / STATUS).read_text(encoding="utf-8-sig"))
        require(
            len(items) == 1
            and items[0]["Path"] == "S4.tomostar"
            and items[0]["ProcessingStatus"] == 1
            and items[0]["Tilts"] == [s.source.name for s in model.active]
            and model.active
            and not model.inverted,
            "Warp completion, selected views or orientation differ from the requested series",
        )
        stage = folder / STAGE
        stack = (
            None
            if self.key == "warp.level"
            else _stack(stage, self.sources, self.params.angpix)
        )
        region = None
        report = None
        checked = None
        child = None
        if isinstance(self.params, Level):
            region = int(str(self.invocation.derived["region_px"]))
        else:
            require(
                model.level_deg == (0.0, 0.0), "unexpected leveling of the input series"
            )
        if self.etomo:
            assert stack
            calls = warp_etomo_env.read_calls(folder / "etomo", (self.etomo,))
            report = warp_etomo.read(
                stage,
                self.etomo,
                directive=calls[0].directive,
                stack_hashes=stack.hashes,
            )
            check_coverage(
                model, self.etomo.pitch_A, self.etomo.params.min_fov, stage / "S4"
            )
            checked = warp_etomo.compare_import(
                report,
                tuple(
                    warp_etomo.Imported(
                        id=r.source.id,
                        angle_deg=r.tilt_deg,
                        axis_deg=r.axis_deg,
                        offset_A=r.offset_A,
                        prior_e_A2=r.source.prior_e_A2,
                        enabled=r.enabled,
                        fov=r.fov if r.fov is not None else -1.0,
                    )
                    for r in model.rows
                ),
            )
        elif isinstance(self.params, AreTomo):
            assert stack
            check_coverage(
                model, stack.pitch_A, self.params.min_fov, stage / "S4_Imod/S4_st"
            )
            child = _read_child(folder, self.params, self.sources, stack)
        else:
            require(
                all(
                    r.enabled
                    and abs(r.tilt_deg - r.source.nominal_deg) <= 5e-5
                    and abs(r.axis_deg - r.source.axis_deg) <= 5e-5
                    and r.offset_A == (0.0, 0.0)
                    for r in model.rows
                ),
                "unexpected Warp fit, omission or offset",
            )
        return Result.model_validate(
            dict(
                operation=self.key,
                geometry=model,
                stack=stack,
                region_px=region,
                etomo=report,
                imported=checked,
                child=child,
            )
        )


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    require(
        m.stage == "unaligned"
        and not m.fit
        and not m.aligned
        and not set(m.applied("unweighted"))
        & {"ctf", "filter", "dose", "resample", "alignment"},
        "select original unweighted, unaligned projections",
    )
    stack = projections.Stack.from_member(m, aligned=False)
    if m.axis_deg is None:
        raise ValueError("a signed nominal tilt axis is required")
    require(
        stack.frame.xy == SIZE
        and stack.frame.angpix == PITCH
        and 3 <= len(stack.views) <= 64,
        "this Warp series profile requires 3–64 selected 512² projections at 4 Å",
    )
    sources = tuple(_binding(v, m.axis_deg) for v in stack.views)
    require(
        len({v.acquisition for v in sources}) == len(sources),
        "ambiguous acquisition ledger",
    )
    table = m.resources()
    movies: list[science.Resource | None] = []
    inputs = {stack.asset.role: stack.asset.sha256}
    for v in stack.views:
        if v.frames:
            require(
                isinstance(m.acquisition, science.MovieAcquisition)
                and m.acquisition.encoding == "mrc2014-f32"
                and m.acquisition.detector_xy == SIZE
                and m.acquisition.binning == 1
                and m.acquisition.sampling.angpix == PITCH,
                "the Warp stack loader needs original matching MRC movie headers",
            )
            asset = table[v.frames.movie]
            inputs[asset.role] = asset.sha256
            movies.append(asset)
        else:
            movies.append(None)
    cfg: Stack
    etomo = None
    if key == "warp.stack":
        cfg = Stack.model_validate(params)
    elif key == "warp.level":
        cfg = Level.model_validate(params)
        require(
            sum(abs(s.nominal_deg) < 30.0 for s in sources) >= 3,
            "insufficient low-tilt views",
        )
    elif key in native_profiles.ETOMO:
        ep = (
            Patches.model_validate(params)
            if key == "warp.etomo-patches"
            else Fiducials.model_validate(params)
        )
        etomo = _directive(sources, ep)
        cfg = ep
    elif key == warp_device.DELEGATED:
        cfg = AreTomo.model_validate(params)
        require(
            0 < abs(m.axis_deg) <= 180
            and float(f"{m.axis_deg:g}") == m.axis_deg
            and all(
                a.nominal_deg < b.nominal_deg
                for a, b in zip(sources, sources[1:], strict=False)
            ),
            "fixed nonzero axis and strictly increasing angles required for this delegated stack",
        )
    else:
        raise ValueError("unknown Warp series operation")
    create = _compile(
        "create_settings",
        dict(
            folder_data="data",
            folder_processing="proc",
            extension="*.tomostar",
            angpix=PITCH,
            bin=0,
            exposure=0.0,
            tomo_dimensions=[512, 512, 128],
            output="tilt.settings",
        ),
    )
    options: dict[str, JsonValue] = dict(
        settings="tilt.settings",
        device_list=[0],
        perdevice=1,
        external_provisioner=True,
    )
    options.update(cfg.model_dump(mode="json"))
    if etomo:
        options["initial_axis"] = m.axis_deg
    if isinstance(cfg, AreTomo):
        options.update(axis=m.axis_deg, exe="AreTomo3")
    verb = warp_device.STEPS[key, 1][0]
    return Plan(
        key,
        cfg,
        sources,
        stack,
        tuple(movies),
        inputs,
        (create.argv,),
        _compile(verb, options),
        etomo,
    )


def check_coverage(
    model: warp_geometry.Geometry, pitch: float, minimum: float, base: Path
) -> None:
    warp_geometry.check_import(
        model,
        base.with_suffix(".xf").read_bytes(),
        base.with_suffix(".tlt").read_bytes(),
        alignment_pitch_A=pitch,
        min_fov=minimum,
    )
    # The loader estimates visible area on a 100² lattice at z = −0.5 Å.
    # Its single-precision projection can move an edge point by a few ulps.
    side = SIZE[0] * PITCH
    x, y = np.meshgrid(
        np.linspace(-side / 2, side / 2, 100), np.linspace(-side / 2, side / 2, 100)
    )
    probes = np.array([x.ravel(), y.ravel(), np.full(x.size, -0.5)])
    for row in model.rows:
        mat = warp_geometry.camera(row.tilt_deg, row.axis_deg, model.level_deg)
        uv = mat[:2] @ probes + np.array(row.offset_A)[:, None] + side / 2
        edge = np.minimum(uv, side - 1 - uv).min(axis=0)
        require(
            row.fov is not None
            and np.mean(edge >= 0.004) - 5e-7
            <= row.fov
            <= np.mean(edge >= -0.004) + 5e-7,
            "reported Warp field of view differs from the loaded projection",
        )


def _stack(
    folder: Path, rows: tuple[warp_geometry.Binding, ...], pitch: float
) -> Materialized:
    a = folder / "S4.rawtlt"
    f = folder / "S4.st"
    tilts = tuple(map(float, a.read_text(encoding="ascii").splitlines()))
    require(
        len(tilts) == len(rows)
        and all(
            abs(t - s.nominal_deg) <= 5e-5 for t, s in zip(tilts, rows, strict=True)
        ),
        "changed section order or angle in the rawtlt partner",
    )
    hashes = []
    side = round(SIZE[0] * PITCH / pitch)
    with mrcfile.mmap(f, mode="r") as image:
        warp_etomo._header(image, (side, side), pitch)
        require(image.data.shape == (len(rows), side, side), "incomplete Warp stack")
        for plane, row in zip(image.data, rows, strict=True):
            h = warp_etomo._fingerprint(plane)
            if pitch == PITCH:
                require(
                    row.plane_sha256 == h,
                    "unbinned Warp plane or section identity changed",
                )
            else:
                # Check resampled images against the original plane at this
                # exact index. Matching dimensions cannot detect a permutation.
                original = folder.parents[2] / "data/average" / row.name
                with original.open("rb") as stream:
                    raw = next(pixelio.mrc_planes(stream, SIZE, 1, PITCH))
                    require(
                        pixelio.plane_sha256(raw) == row.plane_sha256,
                        "incorrect original plane",
                    )
                    ref = warp_etomo._rescale(
                        np.asarray(raw, dtype=np.float32), (side, side)
                    )
                    require(
                        np.allclose(
                            ref,
                            plane,
                            rtol=2e-5,
                            atol=5e-5 * max(1.0, float(np.std(ref))),
                        ),
                        "resampled Warp plane differs from Fourier crop or section identity",
                    )
            hashes.append(h)
    return Materialized(
        xy=(side, side),
        pitch_A=pitch,
        sha256=storage.digest(f),
        rawtlt_sha256=storage.digest(a),
        hashes=tuple(hashes),
        angles_deg=tilts,
    )


def _read_child(
    folder: Path,
    params: AreTomo,
    sources: tuple[warp_geometry.Binding, ...],
    stack: Materialized,
) -> Child:
    stage = folder / STAGE
    axis = sources[0].axis_deg
    expected = _child(params, axis, str(stage))
    call = json.loads((folder / "aretomo/call.json").read_bytes())
    require(
        call["cwd"] == str(stage) and tuple(call["argv"]) == expected,
        "unexpected delegated AreTomo3 invocation",
    )
    proc = json.loads((stage / "AreTomo3_Session.json").read_bytes())
    request = proc["parameters"]
    settings: dict[str, object] = dict(
        PixSize=1.0,
        kV=0,
        TotalDose=0.0,
        Cmd=1,
        Serial=1,
        Align=1,
        OutImod=2,
        VolZ=0,
        ExtZ=0,
        AlignZ=round(params.alignz / params.angpix),
        TiltCor=[1, 0],
        TiltAxis=[axis, -1],
        DarkTol=0,
        CorrCTF=[0, 0],
        Gpu=[0],
        AtPatch=params.patches,
    )
    require(
        proc["software"]["version"].startswith("version 2.2.2,")
        and all(request.get(k) == v for k, v in settings.items()),
        "unexpected delegated alignment or correction settings",
    )
    log = (folder / "proc/logs/0000000-aretomo3-S4.log").read_text(errors="replace")
    require(
        "Skip CTF estimation" in log
        and "linear mass normalization done." in log
        and "Processed (GPU 0): S4" in log
        and "All threads have finished" in log
        and not list(stage.glob("S4_CTF*")),
        "missing AreTomo3 completion or unexpected CTF processing",
    )
    inputs = aretomo_fit.Inputs(
        xy=stack.xy,
        pitch_A=stack.pitch_A,
        axis_deg=axis,
        sections=tuple(
            aretomo_fit.Section(
                id=v.id,
                source_section=v.source_section,
                acquisition=v.acquisition,
                angle_deg=v.nominal_deg,
                dose_e_A2=v.dose_e_A2,
            )
            for v in sources
        ),
    )
    model = aretomo_fit._model(stage / "S4.aln", inputs, 1, stack.rawtlt_sha256)
    require(
        model.secs == tuple(range(1, len(sources) + 1))
        and not model.dark
        and model.num_patches == math.prod(params.patches),
        "delegated alignment changed views, order or local patch coverage",
    )
    im = stage / "S4_Imod"
    # OutImod 2 terminates its XF with an extra blank line. Keep the
    # original bytes, and count actual rows just as the XML importer does.
    tilts = (im / "S4_st.tlt").read_text(encoding="ascii").strip().splitlines()
    xf = (im / "S4_st.xf").read_text(encoding="ascii").strip().splitlines()
    for i, (row, t, line) in enumerate(zip(model.rows, tilts, xf, strict=True)):
        a, b, c, d, u, v = map(float, line.split())
        # OutImod 2 writes global transforms to fewer decimal places than
        # the ALN and does not encode the local field.
        require(
            abs(row.angle_deg - float(t)) <= 0.0051
            and max(
                abs(x - y)
                for x, y in zip((a, b, c, d), row.transform.matrix, strict=True)
            )
            <= 0.00051
            and max(
                abs(x - y) for x, y in zip((u, v), row.transform.shift_px, strict=True)
            )
            <= 0.011,
            f"XF/TLT disagree with the corresponding ALN row {i + 1}",
        )
    mrc = im / "S4_st.mrc"
    with mrcfile.mmap(mrc, mode="r", permissive=True) as out:
        require(
            out.data.shape == (len(sources), *stack.xy[::-1])
            and int(out.header.mode) == 2
            and all(
                abs(v - stack.pitch_A) < 0.0001
                for v in (out.voxel_size.x, out.voxel_size.y)
            )
            and all(np.isfinite(p).all() and p.min() < p.max() for p in out.data),
            "delegated IMOD stack is incomplete or has different sampling",
        )
    with (stage / "TiltSeries_Metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream, skipinitialspace=True))
    require(
        len(rows) == 1 and rows[0]["Tilt_Series"] == "S4.mrc",
        "ambiguous alignment metrics",
    )
    metrics = rows[0]
    require(
        float(metrics["Pix_Size(A)"]) == stack.pitch_A
        and int(metrics["Kv"]) == 0
        and int(metrics["Thickness(Pix)"]) == model.thickness_px
        and all(
            float(metrics[k]) == 0.0 for k in ("Defocus(A)", "CTF_Res(A)", "CTF_Score")
        ),
        "alignment sampling, thickness or CTF metrics changed",
    )
    count = sum(
        bool(re.fullmatch(rb"\s*\d+,\s*[-+]?\d+(\.\d+)?\s*", line))
        for line in (im / "S4_st_order_list.csv").read_bytes().splitlines()
    )
    return Child(
        model=model,
        order_rows=count,
        loaded_pitch_A=stack.pitch_A,
        peak_shift_px=float(metrics["Global_Shift(Pix)"]),
        bad_low=float(metrics["Bad_Patch_Low"]),
        bad_all=float(metrics["Bad_Patch_All"]),
        unaligned_stack_sha256=storage.digest(mrc),
    )


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    n = len(m.included)
    inputs = sum(
        v.size or 0 for v in m.assets if v.kind == "movie" or v.role == m.stack
    )
    copies = 16 if key in native_profiles.ETOMO else 6
    # Bound native stacks and images, queue/log history and CUDA traces.
    retained = (256 << 20) + n * copies * (1024 + 512**2 * 4)
    if key == warp_device.DELEGATED:
        retained += 1 << 30
    return retained, inputs + retained + (1024 << 20)
