"""Fixed global IMOD reconstruction at the G3 projection boundary."""

import hashlib
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import (
    cuda_events,
    image_products,
    image_steps,
    maps,
    profiles,
    readers,
    snapshot,
    tilt_control,
    tilt_statistics,
)
from . import science as s
from .execution import Execution, Product
from .fields import Detector
from .geometry import require
from .projections import Stack, Writer, view_order
from .recipes import Recipe
from .requests import Process
from .storage import Record, digest, encode
from .tilt_layout import Layout

if TYPE_CHECKING:
    from .checks import Conversion

INPUT = "tilt-input.mrc"
RAW = "tilt-raw.mrc"
VOLUME = "reconstruction.mrc"
TILT = "tilt.in"
ANGLES = "angles.tlt"
LOG = "tilt.log"


@dataclass(frozen=True)
class Parameters:
    frame: Detector
    angles: tuple[float, ...]
    depth: int

    def controls(self, *, gpu: bool = False) -> dict[str, str]:
        w, h = self.frame.xy
        config = (
            readers.TILT.replace("aligned.mrc", INPUT)
            .replace("volume.mrc", RAW)
            .replace("160 160", f"{w} {h}")
            .replace("THICKNESS 64", f"THICKNESS {self.depth}")
        )
        return {
            TILT: config
            + "COSINTERP 0\n"
            + ("UseGPU 1\nActionIfGPUFails 2,2\n" if gpu else ""),
            ANGLES: "".join(f"{a:.12f}\n" for a in self.angles),
        }

    @property
    def origin(self) -> tuple[float, float, float]:
        w, h = self.frame.xy
        u = -self.frame.angpix / 2
        return (w - 1) * u, (h - 1) * u, (self.depth - 1) * u


def command(key: str = "imod.tilt") -> list[str]:
    profile = profiles.get(key)
    require(profile.key in profiles.TILT_KEYS, "not a fixed IMOD reconstruction")
    target = profiles.resolve(profile.binaries[0])
    status = profiles.runtime(profile)
    if status.device == "busy":
        from .gpu_lease import Busy

        raise Busy(status.device_detail or "physical GPU busy")
    if target is None or not status.ready:
        raise ValueError(
            status.device_detail
            or "configure the verified IMOD CPU tilt build and IMOD_DIR"
        )
    return [str(target), "-StandardInput"]


def parameters(m: s.Member, p: Record) -> Parameters:
    params = profiles.Reconstruction.model_validate(p)
    require(m.stage in ("fitted", "resampled") and m.frame, "expected an alignment")
    require(
        not (params.ctf or params.dose_weight),
        "linear tilt does not apply CTF or dose corrections",
    )
    applied = m.applied("unweighted")
    # Only the explicit structural profile can supply prefiltered pixels.
    # The later native volume filter has a separate branch and purpose.
    require(
        not {"ctf", "dose"}.intersection(applied)
        and ("filter" not in applied or image_steps.lowpass_applied(m)),
        "expected unweighted projections without CTF correction or an unsupported prefilter",
    )
    require(
        not {
            INPUT,
            RAW,
            VOLUME,
            TILT,
            ANGLES,
            LOG,
            cuda_events.REPORT,
            cuda_events.TRACE,
        }.intersection(m.resources()),
        "reserved reconstruction output role already exists",
    )
    rows = view_order(m)
    angles = tuple(v.effective_deg for v in rows)
    require(
        all(v.projection_A and not (v.transform and v.transform.local) for v in rows),
        "expected fixed single-axis projections without local deformation",
    )
    stack = Stack.from_member(m, aligned=m.aligned is not None)
    frame = stack.frame
    if not m.aligned:
        first = rows[0].transform
        if not first:
            raise ValueError("no target projection frame")
        frame = first.target
        require(
            all(
                v.transform
                and v.transform.target == frame
                and v.transform.source == stack.frame
                and v.transform.source.angpix == frame.angpix
                for v in rows
            ),
            "expected common equal-pitch source and target grids",
        )
    cfg = Parameters(frame, angles, params.thickness_px)
    check_geometry(cfg)
    return cfg


def check_geometry(cfg: Parameters) -> None:
    """Apply the native projection bounds before launch and on portable replay."""
    frame, angles, depth = cfg.frame, cfg.angles, cfg.depth
    profiles.Reconstruction(thickness_px=depth)
    # Compare the exact fixed-point increments written into angles.tlt.
    ticks = tuple(int(f"{a:.12f}".replace(".", "")) for a in angles)
    require(
        3 <= len(angles) <= 511
        and max(abs(a) for a in angles) <= 85
        and (
            all(b - a >= 10**9 for a, b in zip(ticks, ticks[1:], strict=False))
            or all(a - b >= 10**9 for a, b in zip(ticks, ticks[1:], strict=False))
        ),
        "expected 3 to 511 monotone tilt angles within ±85 degrees, spaced at least 0.001 degree",
    )
    require(
        all(n % 2 == 0 and 32 <= n <= 2048 for n in frame.xy)
        and math.prod(frame.xy) * max(depth, len(angles)) <= 2**27
        and 0.01 <= frame.angpix <= 10000,
        "expected even 32–2048 pixel sides, 0.01–10000 Å pitch and at most 512 MiB each for selected stack and volume",
    )


def assess(test: "Conversion", root: Path, p: Record, ready: bool) -> None:
    m = test.member
    try:
        cfg = parameters(m, p)
        if not ready:
            return
        if m.aligned:
            # Confirm exact section order, mode and sampling before launching.
            stack = Stack.from_member(m, aligned=True)
            for plane in stack.planes(root):
                require(plane.size > 0, "empty projection")
        else:
            image_steps.available(root, m, image_steps.RESAMPLE, {})
    except (OSError, ValueError) as error:
        test.add(
            "TILT_REQUIREMENTS",
            "unsupported",
            "projections",
            str(error)[:500],
            "Supply an unweighted global alignment or the exact previously resampled stack.",
        )
        return
    test.add(
        "FIXED_PROJECTIONS",
        "fully-supported",
        "aligned",
        "Uses the included projections once, in the specified order.",
        "Keep the linked projection ledger and command files.",
        values={
            "xy": list(cfg.frame.xy),
            "pitch_A": cfg.frame.angpix,
            "tilt_deg": list(cfg.angles),
            "origin_A": list(cfg.origin),
            "resampling_count": 0 if m.aligned else 1,
            "requested_cutoff": 0.35,
            "index_cutoff": tilt_control.cutoff(cfg.frame.xy[0]),
        },
        change="Use the stored aligned pixels directly."
        if m.aligned
        else "Apply the fixed global transforms once with bilinear sampling and zero extension.",
    )


def prepare(root: Path, m: s.Member, out: Writer) -> s.Member:
    if not m.aligned:
        return image_steps.resample(root, m, out, role=INPUT)
    stack = Stack.from_member(m, aligned=True)
    aligned = out.stack(
        INPUT, "aligned", stack.frame, len(m.included), stack.planes(root, out.check)
    )
    return image_steps._member(m, assets=(*m.assets, aligned))


def _native(directory: Path, role: str) -> s.Resource:
    file = directory / role
    return s.Resource(
        role=role,
        path=f"staged/{role}",
        kind="native",
        sha256=digest(file),
        size=file.stat().st_size,
    )


def _trace(execution: s.Execution, cfg: Parameters, applied: bool) -> s.Execution:
    gpu = execution.operation == "imod.tilt-gpu"
    build = s.Build(
        name="tilt-gpu" if gpu else "tilt",
        version=profiles.IMOD_RELEASE,
        sha256=profiles.TILT_GPU[1].sha256 if gpu else profiles.TILT[0].sha256,
        launcher_sha256=profiles.TILT_GPU[0].sha256 if gpu else None,
    )
    additions: tuple[s.Build, ...] = (build,)
    control: tuple[s.Setting, ...] = ()
    if gpu:
        additions += (
            s.Build(name="wedge-trace", version="1", sha256=profiles.PROFILER),
            s.Build(name="cupti", version="12", sha256=profiles.CUPTI),
        )
        control = (
            s.Setting(name="UseGPU", value=1),
            s.Setting(name="ActionIfGPUFails", value=(2, 2)),
            s.Setting(name="logical_device", value=0),
        )
    traced = image_products.replace_execution(
        execution, (*execution.builds, *additions)
    )
    return s.Execution.model_validate(
        {
            **traced.model_dump(),
            "producer": build.name,
            "commands": (
                s.Command(
                    program=build.name, arguments=("-StandardInput",), stdin=TILT
                ),
            ),
            "effective": (
                *traced.effective,
                *control,
                s.Setting(name="projection_resamplings", value=int(applied)),
                s.Setting(name="COSINTERP", value=0),
                s.Setting(name="PERPENDICULAR", value=True),
                s.Setting(name="density_increment_weights", value=(2.0, 2 / 3)),
                s.Setting(
                    name="cutoff_bin_fraction",
                    value=tilt_control.cutoff(cfg.frame.xy[0]),
                    unit="cycles/px",
                ),
                s.Setting(name="native_axes", value=(1, -3, 2)),
            ),
        }
    )


def execute(
    ctx: Execution,
    c: Recipe,
    p: Process,
    m: s.Member,
    data: snapshot.Snapshot,
    execution: s.Execution,
) -> Product:
    cfg = parameters(m, p.effective)
    gpu = p.profile == "imod.tilt-gpu"
    require(gpu == (ctx.gpu is not None), "local device reservation required")
    work = ctx.directory
    out = Writer(work, ctx.check)
    check = Writer(work, ctx.check, verify=True)
    prepared = prepare(ctx.root, m, out)
    require(
        prepare(ctx.root, m, check) == prepared and out.hashes == check.hashes,
        "projection input changed during replay",
    )
    for name, content in cfg.controls(gpu=gpu).items():
        with (work / name).open("x", encoding="ascii") as f:
            f.write(content)
    require(ctx.plan["commands"] == [command(p.profile)], "IMOD launch plan changed")
    for name, content in cfg.controls(gpu=gpu).items():
        require(
            (work / name).read_bytes() == content.encode("ascii"),
            "staged control differs",
        )
    require(
        digest(work / INPUT) == prepared.resources()[INPUT].sha256,
        "staged projection pixels changed",
    )
    # Bind source pixels and controls before crossing the worker boundary.
    # Execution.run must see these exact bytes even on its first call.
    staged = {name: ctx.seal(name) for name in (INPUT, TILT, ANGLES)}
    require(
        staged[INPUT][-1] == prepared.resources()[INPUT].sha256
        and all(
            staged[k][-1] == hashlib.sha256(content.encode("ascii")).hexdigest()
            for k, content in cfg.controls(gpu=gpu).items()
        ),
        "tilt input or control changed at launch",
    )
    ctx.receipts.update(staged)
    with (work / INPUT).open("rb") as inputs:
        tilt_statistics.verify(
            inputs, (*cfg.frame.xy, len(cfg.angles)), check=ctx.check
        )
    started_ns = time.time_ns()
    text = ctx.run(work / TILT)
    ended_ns = time.time_ns()
    if gpu:
        from . import gpu_record

        require(len(ctx.device_evidence) == 1, "missing device observation")
        started_ns, ended_ns = gpu_record.Report.model_validate(
            ctx.device_evidence[0]
        ).timing()
    require(
        all(ctx.seal(name) == seal for name, seal in staged.items())
        and all(
            (work / name).read_bytes() == content.encode("ascii")
            for name, content in cfg.controls(gpu=gpu).items()
        )
        and digest(work / INPUT) == prepared.resources()[INPUT].sha256,
        "staged output changed: tilt input or controls",
    )
    with (work / LOG).open("x", encoding="utf8") as f:
        f.write(text)
    with (work / INPUT).open("rb") as inputs, (work / RAW).open("rb") as native:
        # Diagnose a malformed native volume before comparing the log to it.
        header = native.read(1024)
        tilt_control.layout(
            header, os.fstat(native.fileno()).st_size, cfg.frame, cfg.depth
        )
        tilt_control.check_log(
            text,
            *cfg.frame.xy,
            cfg.depth,
            gpu=gpu,
            angles=cfg.angles,
            pitch=cfg.frame.angpix,
            headers=(inputs.read(1024), header),
            interval=(started_ns, ended_ns),
        )
        details = tilt_control.sample_stream(
            inputs, native, cfg.frame, cfg.depth, cfg.angles, check=ctx.check
        )

    def store(target: Writer) -> s.Resource:
        return target.stack(
            VOLUME,
            "volume",
            cfg.frame,
            cfg.depth,
            tilt_control.planes(work / RAW),
            volume=True,
            origin_A=cfg.origin,
        )

    result = store(out)
    require(
        result == store(check) and out.hashes == check.hashes,
        "incorrect perpendicular axis conversion",
    )
    w, h = cfg.frame.xy
    pitch = cfg.frame.angpix
    ids = prepared.resources()
    assert prepared.aligned
    vol = s.Volume(
        asset=result.role,
        shape_xyz=(w, h, cfg.depth),
        voxel_A=(pitch,) * 3,
        origin_A=cfg.origin,
        producer="tilt-gpu" if gpu else "tilt",
        algorithm="linear filtered backprojection",
        filter=s.RAMP,
        weighting="unweighted",
        included=prepared.included,
        parents=tuple(dict.fromkeys([ids[prepared.aligned].sha256, ids[INPUT].sha256])),
    )
    roles: tuple[str, ...] = (RAW, LOG, TILT, ANGLES)
    if gpu:
        report = ctx.device_evidence[0]
        require(
            digest(work / cuda_events.TRACE) == report["trace_sha256"],
            "GPU trace changed",
        )
        cuda_events.tilt(report["cuda"], h)
        with (work / cuda_events.TRACE).open("rb") as trace:
            gpu_record.verify_tilt(
                report,
                trace,
                Layout(w, h, cfg.depth, cfg.angles),
                ctx.attempt,
                timeout_s=ctx.plan["resources"]["timeout_s"],
            )
        with (work / cuda_events.REPORT).open("x", encoding="utf8") as f:
            f.write(encode(report) + "\n")
        details["gpu"] = gpu_record.summary(report)
        ctx.append((encode(details["gpu"]) + "\n").encode())
        roles += (cuda_events.REPORT, cuda_events.TRACE)
    density = maps.Density(
        mrc_version=20141,
        grid=maps.Grid(shape_xyz=vol.shape_xyz, angpix=pitch, origin_A=cfg.origin),
        values="density",
        sampling_source="header",
        minimum=details["minimum"],
        maximum=details["maximum"],
    )
    member = image_steps._member(
        prepared,
        stage="volume",
        volume=vol,
        density=density,
        assets=(*prepared.assets, result, *(_native(work, n) for n in roles)),
        history=(*prepared.history, s.radial_filter()),
    )
    details.update(plane_sha256=out.hashes, resampling_count=0 if m.aligned else 1)
    return image_products.finish(
        ctx,
        c,
        member,
        data,
        _trace(execution, cfg, not m.aligned),
        {**out.files, **{role: work / role for role in roles}},
        details,
    )
