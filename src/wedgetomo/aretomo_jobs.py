"""Generate one private, single-device AreTomo3 job from the project ledger."""

from __future__ import annotations

import hashlib
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from pydantic import Field, JsonValue, model_validator

from . import (
    aretomo_fit,
    aretomo_optics,
    aretomo_options,
    backend_settings,
    fit_job,
    fit_plan,
    markerless,
    native_profiles,
    profiles,
    science,
    snapshot,
    storage,
)
from .adapter_io import Step
from .geometry import require
from .measured import Record

if TYPE_CHECKING:
    from . import aretomo_products
    from .execution import Execution

FIT = native_profiles.AT_FIT
RECONSTRUCT = native_profiles.AT_RECONSTRUCT
MOVIES = native_profiles.AT_MOVIES
BASE = "scene"
MOVIE = "movie"
CORRECTION_NOTE = (
    "AreTomo3 2.2.2 CTF correction includes a built-in low-pass filter "
    "(undocumented setting 15) that attenuates fine detail."
)


def _depth(thickness_px: int, binning: int) -> int:
    """AreTomo3 2.2.2 rounds down to even and imposes a binned minimum."""
    return max(100, thickness_px // binning // 2 * 2)


def explanation(key: str, params: storage.Record) -> str:
    notes = [
        "Cmd 2 reuses the saved ALN and CTF sidecars. Rounding in the saved fit can change voxel values."
        if key == RECONSTRUCT
        else "CTF estimation uses the recorded voltage. Check fit quality and rejected views."
    ]
    if key == MOVIES:
        notes.append("Motion gives relative shifts. Absolute origin unverified.")
    if params["algorithm"] == "SART" and params.get("recon_range_deg") is not None:
        notes.append(
            "SART starts with retained views. Range limits iterative updates only."
        )
    if params["binning"] == 2:
        depth = _depth(int(params["thickness_px"]), 2)
        notes.append(f"Depth after 2× binning is {depth} slices (even, minimum 100).")
    notes.append(CORRECTION_NOTE if params["correct_ctf"] else "CTF correction is off.")
    return " ".join(notes)


class Outputs(Record):
    """All lengths and ranges refer to the original, unbinned series."""

    thickness_px: int = Field(default=128, ge=100, le=256, multiple_of=2)
    binning: Literal[1, 2] = 1
    algorithm: Literal["WBP", "SART"] = "WBP"
    iterations: int | None = Field(default=None, ge=1, le=20)
    projections_per_update: int | None = Field(default=None, ge=1, le=10)
    recon_range_deg: list[float] | None = Field(
        default=None, min_length=2, max_length=2
    )
    split_volumes: bool = False
    correct_ctf: bool = Field(
        default=False,
        description="Optional. " + CORRECTION_NOTE,
    )

    @property
    def depth_px(self) -> int:
        return _depth(self.thickness_px, self.binning)

    @model_validator(mode="after")
    def compatible(self) -> Self:
        iterative = self.algorithm == "SART"
        require(
            iterative
            or (
                self.iterations is None
                and self.projections_per_update is None
                and self.recon_range_deg is None
            ),
            "WBP uses every retained view. A reconstruction range requires SART.",
        )
        if self.recon_range_deg:
            lo, hi = self.recon_range_deg
            require(
                -90 <= lo < hi <= 90,
                "expected increasing reconstruction angles within ±90 degrees",
            )
        return self


class Reconstruct(Outputs):
    """Cmd 2 takes the exact previous inputs and both native sidecars."""


class Fit(Outputs):
    """Cmd 1 keeps the original signed axis fixed. A zero grid requests global fitting."""

    patches: list[int] = Field(
        default_factory=lambda: [0, 0], min_length=2, max_length=2
    )
    align_depth_px: int = Field(default=128, ge=64, le=256, multiple_of=2)
    dark_tolerance: float = Field(default=0.3, gt=0, lt=1)
    export_imod: Literal[0, 1, 2, 3] = 1

    @model_validator(mode="after")
    def local_grid(self) -> Self:
        require(
            self.patches == [0, 0] or all(2 <= n <= 4 for n in self.patches),
            "use a global [0,0] grid or 2–4 patches per dimension on 512-pixel views",
        )
        return self


class Movies(Fit):
    """Cmd 0. One TIFF per tilt with known dose, gain and frame identities."""

    split_volumes: bool = True
    frame_reference: int = Field(default=6, ge=1)
    motion_iterations: int = Field(default=15, ge=1, le=30)
    motion_tolerance_px: float = Field(default=0.1, gt=0, le=1)

    @model_validator(mode="after")
    def keep_stacks(self) -> Self:
        require(
            self.split_volumes,
            "Cmd 0 requires SplitSum 1 to save the full, EVN and ODD tilt series",
        )
        return self


@dataclass(frozen=True)
class Plan:
    profile: str
    options: Outputs
    series: markerless.Series
    geometry: aretomo_fit.Inputs
    voltage: int
    cs_mm: float
    amplitude: float
    steps: tuple[Step, ...]
    controls: dict[str, str]
    sources: dict[str, science.Resource]
    inputs: dict[str, str]
    movies: tuple[aretomo_optics.Movie, ...]
    prior: aretomo_products.Report | None
    parent: science.Resource | None

    @property
    def stem(self) -> str:
        return MOVIE if self.profile == MOVIES else BASE

    @property
    def cmd(self) -> Literal[0, 1, 2]:
        return 0 if self.profile == MOVIES else 1 if self.profile == FIT else 2

    def working(self) -> set[str]:
        from . import aretomo_products, job_workspace

        return (
            job_workspace.ARETOMO_AUXILIARY
            | aretomo_products.inventory(self.stem)
            | {
                fit_plan.STAGED,
                *fit_plan.HALVES.values(),
                "input/scene.aln",
                "input/scene_CTF.txt",
            }
        )

    def stage(self, ctx: Execution, member: science.Member) -> None:
        if self.movies:
            for name in ("input", "tmp", "out"):
                (ctx.directory / name).mkdir()
            for name, text in self.controls.items():
                ctx.control(name, text.encode("ascii"))
            return
        fit_job._stage(ctx, member, self.series, markerless.ARETOMO)
        if self.prior:
            assert self.parent is not None
            expected = self.prior.geometry.model.aln_sha256
            ctf = self.prior.optics.model.table
            if ctf is None:
                raise ValueError("missing fitted CTF sidecar")
            with (
                snapshot.open_asset(ctx.root, self.parent) as stream,
                zipfile.ZipFile(stream) as z,
            ):
                for name, sha in (
                    ("scene.aln", expected),
                    ("scene_CTF.txt", ctf.sha256),
                ):
                    with z.open("out/" + name) as src:
                        raw = src.read(snapshot.MAX_DOCS + 1)
                    require(
                        len(raw) <= snapshot.MAX_DOCS
                        and hashlib.sha256(raw).hexdigest() == sha,
                        "missing or changed fitted ALN or CTF table",
                    )
                    ctx.control("input/" + name, raw)

    def check_staged(self, ctx: Execution) -> dict[str, str]:
        names = [*self.controls, *self.sources]
        if not self.movies:
            names.extend([fit_plan.STAGED, *fit_plan.HALVES.values()])
        digests = {name: ctx.receipts[name][-1] for name in names}
        if self.prior:
            require(
                digests == self.prior.staged,
                "original detector stack partners or angles changed",
            )
        return digests


def _geometry(series: markerless.Series) -> aretomo_fit.Inputs:
    sections = []
    for view in series.views:
        if view.acquisition is None or view.dose_e_A2 is None:
            raise ValueError("missing acquisition number or exposure for AreTomo3")
        sections.append(
            aretomo_fit.Section(
                id=view.id,
                source_section=view.section,
                acquisition=view.acquisition,
                angle_deg=view.effective_deg,
                dose_e_A2=view.dose_e_A2,
            )
        )
    return aretomo_fit.Inputs(
        xy=series.frame.xy,
        pitch_A=series.frame.angpix,
        axis_deg=series.axis,
        sections=tuple(sections),
    )


def _detector(
    m: science.Member, p: Movies, sources: dict[str, science.Resource]
) -> tuple[markerless.Series, tuple[aretomo_optics.Movie, ...], dict[str, str]]:
    acq = m.acquisition
    if not (
        isinstance(acq, science.MovieAcquisition)
        and acq.encoding == "tiff-lzw-u16"
        and m.stage == "movies"
        and m.axis_deg is not None
        and m.frame
        and acq.detector_xy == m.frame.xy
        and acq.binning == 1
        and acq.sampling.angpix == m.frame.angpix
        and len(m.views) == len(m.included)
        and not m.applied("unweighted")
    ):
        raise ValueError(
            "expected all native unprocessed 512-square TIFF movies with known sampling and axis"
        )
    gain = m.gain
    if (
        not gain
        or gain.operation != "multiply"
        or gain.flip_y
        or gain.flip_x
        or gain.transpose
    ):
        raise ValueError("expected an oriented multiplicative gain reference")
    files = m.resources()
    sources["input/gain.mrc"] = files[gain.asset]
    series = markerless.Series(
        m.frame, m.axis_deg, tuple(sorted(m.views, key=lambda v: v.effective_deg))
    )
    series.check(markerless.ARETOMO)
    order = sorted(m.views, key=lambda v: v.acquisition or 0)
    names: dict[str, aretomo_optics.Movie] = {}
    pitch = m.frame.angpix
    lines = [
        f"PixelSpacing = {pitch}\nImageFile = movie.mrc\nImageSize = 512 512\nDataMode = 6\nVoltage = {m.optics.voltage_kV:g}\nTiltAxisAngle = {m.axis_deg}\n"
    ]
    dose = 0.0
    for i, v in enumerate(order):
        f = v.frames
        if not (
            v.acquisition == i + 1
            and v.dose_e_A2
            and f
            and f.group_size == 1
            and f.uniform_e_A2
            and v.prior_e_A2 is not None
            and math.isclose(v.prior_e_A2, dose, abs_tol=1e-6)
            and 3 <= f.count <= 32
            and p.frame_reference <= f.count
        ):
            raise ValueError(
                "expected consecutive movies, uniform frames and a complete exposure ledger"
            )
        name = f"m{i + 1:02}.tif"
        sources["input/" + name] = files[f.movie]
        names[v.id] = aretomo_optics.Movie(
            name=name,
            acquisition=i + 1,
            mdoc_z=i,
            frames=f.count,
            dose_per_frame=f.uniform_e_A2,
            prior_e_A2=v.prior_e_A2,
        )
        lines.append(
            f"\n[ZValue = {i}]\nTiltAngle = {v.nominal_deg}\nExposureDose = {v.dose_e_A2}\nPriorRecordDose = {v.prior_e_A2:g}\nNumSubFrames = {f.count}\nFrameDosesAndNumber = {f.uniform_e_A2} {f.count}\nSubFramePath = ./{name}\n"
        )
        dose += v.dose_e_A2
    require(
        len({(u.frames, u.dose_per_frame) for u in names.values()}) == 1,
        "Cmd 0 requires a common frame count and dose",
    )
    return (
        series,
        tuple(names[v.id] for v in series.views),
        {"input/movie.mdoc": "".join(lines) + "\n"},
    )


def private_tiff(
    ctx: Execution, name: str, asset: science.Resource, count: int
) -> None:
    """Reverse detector rows exactly once before native TIFF reading reverses them back."""
    import numpy as np

    from . import pixelio

    tf = pixelio.library("tifffile")
    dest = ctx.directory / name
    with snapshot.open_asset(ctx.root, asset) as stream:
        frames = pixelio.tiff_planes(stream, (512, 512), count)

        def staged() -> object:
            for plane in frames:
                ctx.check()
                yield np.ascontiguousarray(plane[::-1], dtype="<u2")

        tf.imwrite(
            dest,
            staged(),
            shape=(count, 512, 512),
            dtype="<u2",
            photometric="minisblack",
            metadata=None,
            compression=None,
            rowsperstrip=512,
            byteorder="<",
            maxworkers=1,
        )
    ctx.expected[name] = storage.digest(dest)


def space(m: science.Member, key: str, params: storage.Record) -> tuple[int, int]:
    mib = 1 << 20
    n = len(m.included)
    # Each native 512² float plane occupies one MiB. Reserve the full
    # spectrum and export, original parity stacks, joint archive, logs and
    # a bounded CUPTI stream. Descriptors of unchanged parents are shared.
    stacks = (5 if key == MOVIES else 2) * n
    depth = int(params["thickness_px"])
    volumes = depth * (3 if params["split_volumes"] else 1)
    retained = (stacks + volumes + 64) * mib + (1 << 30)
    inputs = (
        (sum((v.frames.count if v.frames else 0) for v in m.views) * mib // 2 + 2 * mib)
        if key == MOVIES
        else (3 * n + 1) * mib
    )
    return retained, inputs + retained + (1 << 30)


def plan(root: Path, m: science.Member, key: str, params: storage.Record) -> Plan:
    from . import aretomo_products, native_results

    profile = profiles.get(key)
    p = profile.options.model_validate(params)
    if not isinstance(p, Outputs):
        raise ValueError("unknown AreTomo3 operation")
    assets = m.resources()
    require(
        "intake.json" in assets and not set(profile.products).intersection(assets),
        "select the original series or preceding native result, without an existing copy of this operation",
    )
    optics = m.optics
    voltage, cs, amp = optics.voltage_kV, optics.cs_mm, optics.amplitude_contrast
    if not (voltage and voltage.is_integer() and cs and amp is not None and amp < 1):
        raise ValueError("missing physical kV, Cs in mm or amplitude contrast")
    sources: dict[str, science.Resource] = {}
    movies: tuple[aretomo_optics.Movie, ...] = ()
    if isinstance(p, Movies):
        series, movies, controls = _detector(m, p, sources)
        inputs = {v.role: v.sha256 for v in sources.values()}
    else:
        series = fit_plan.series(m, markerless.ARETOMO)
        controls = fit_plan.controls(series, markerless.ARETOMO)
        assert m.stack is not None
        inputs = {name: assets[name].sha256 for name in (m.stack, fit_plan.MOTION)}
    inputs["intake.json"] = assets["intake.json"].sha256
    geom = _geometry(series)
    cmd = {FIT: 1, MOVIES: 0, RECONSTRUCT: 2}[key]
    prior = None
    parent = None
    if isinstance(p, Reconstruct):
        previous = native_results.read(root, m, FIT)
        role, archive = native_profiles.products(FIT)
        if not isinstance(previous.report, aretomo_products.Report):
            raise ValueError("missing prior AreTomo3 analysis")
        prior = previous.report
        parent = assets[archive]
        require(
            prior.geometry.model.inputs == geom
            and previous.included == list(m.included)
            and previous.inputs == inputs
            and prior.optics.model.table is not None
            and (
                prior.optics.model.voltage_kv,
                prior.optics.model.cs_mm,
                prior.optics.model.amplitude,
            )
            == (voltage, cs, amp),
            "the original full detector series and fitted optics are required",
        )
        inputs.update({n: assets[n].sha256 for n in (role, archive)})
    stem = MOVIE if movies else BASE
    export = p.export_imod if isinstance(p, Fit) else 0
    values: dict[str, JsonValue] = {
        "Cmd": cmd,
        "Serial": 0,
        "Resume": 0,
        "Gpu": [0],
        "InPrefix": "input/movie.mdoc" if movies else fit_plan.STAGED,
        "OutDir": "out/",
        "TmpDir": "tmp/",
        "PixSize": geom.pitch_A,
        "kV": int(voltage),
        "Cs": cs,
        "AmpContrast": amp,
        "ExtPhase": [0, 0],
        "FmDose": movies[0].dose_per_frame if movies else 0,
        "McPatch": [1, 1],
        "SplitSum": int(p.split_volumes),
        "Align": 1,
        "TiltAxis": [geom.axis_deg, -1],
        "TiltCor": [0, 0],
        "AlignZ": p.align_depth_px if isinstance(p, Fit) else 128,
        "VolZ": p.thickness_px,
        "AtPatch": list(p.patches) if isinstance(p, Fit) else [0, 0],
        "DarkTol": p.dark_tolerance if isinstance(p, Fit) else 0.3,
        "OutImod": export,
        "AtBin": [p.binning],
        "CorrCTF": int(p.correct_ctf),
        "Wbp": int(p.algorithm == "WBP"),
        "FlipVol": 1,
    }
    if p.algorithm == "SART":
        values["Sart"] = [p.iterations or 20, p.projections_per_update or 5]
        if p.recon_range_deg is not None:
            lo, hi = p.recon_range_deg
            require(
                sum(lo <= v.effective_deg <= hi for v in series.views) >= 2,
                "insufficient tilts in SART range",
            )
            values["ReconRange"] = [lo, hi]
        values["FlipInt"] = 0
    if isinstance(p, Movies):
        values.update(
            Gain="input/gain.mrc",
            RotGain=0,
            FlipGain=0,
            InvGain=0,
            FmRef=p.frame_reference,
            FmInt=1,
            McBin=1,
            Group=[1, 3],
            McIter=p.motion_iterations,
            McTol=p.motion_tolerance_px,
        )
    settings = backend_settings.Settings(
        format="wedge.native-settings/1",
        package="AreTomo3",
        tool="AreTomo3",
        build=profile.build,
        parameters=values,
    )
    argv = aretomo_options.compile(settings)
    names = aretomo_products.required(stem, cmd, p.split_volumes, export)
    return Plan(
        key,
        p,
        series,
        geom,
        int(voltage),
        cs,
        amp,
        (Step((argv.program, *argv.argv), names, "aretomo.log"),),
        controls,
        sources,
        inputs,
        movies,
        prior,
        parent,
    )
