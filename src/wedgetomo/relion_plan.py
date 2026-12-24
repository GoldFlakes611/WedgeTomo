"""Signed real-space backprojection from the exact selected detector stack."""

import hashlib
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import profiles, readers, tilt_job
from . import science as s
from .geometry import require
from .projections import Stack, view_order
from .storage import Record, encode

if TYPE_CHECKING:
    from .checks import Conversion

KEY = "relion.cpu"
RAW = "relion-raw.mrc"
NATIVE = "tomograms/rec_S4.mrc"
LEDGER = "relion-sections.json"
LOG = "relion.log"
GLOBAL = "global.star"
VIEWS = "views.star"
PRODUCTS = (RAW, LEDGER, LOG, GLOBAL, VIEWS)
ALGORITHM = "linear real-space backprojection"
INACTIVE = "Inactive STAR hand and defocus columns are zero sentinels. CTF and dose weighting are off."


def name(i: int) -> str:
    return f"view{i:04}.mrc"


@dataclass(frozen=True)
class Run:
    layout: tilt_job.Parameters
    views: tuple[s.Exposure, ...]
    optics: s.Optics

    @property
    def argv(self) -> tuple[str, ...]:
        w, h = self.layout.frame.xy
        return (
            "--t",
            GLOBAL,
            "--tn",
            "S4",
            "--o",
            "./",
            "--w",
            str(w),
            "--h",
            str(h),
            "--d",
            str(self.layout.depth),
            "--x0",
            "0.5",
            "--y0",
            "0.5",
            "--z0",
            "0.5",
            "--j",
            "1",
            "--no_weight",
        )

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(v.id for v in self.views)

    def check(self) -> None:
        cfg = self.layout
        tilt_job.check_geometry(cfg)
        require(
            11 <= len(self.ids) <= 61
            and cfg.frame.xy == (512, 512)
            and cfg.depth == 128
            and 1 <= cfg.frame.angpix <= 4.5
            and all(abs(t) <= 70 for t in cfg.angles)
            and all(
                b - a >= 0.1 for a, b in zip(cfg.angles, cfg.angles[1:], strict=False)
            )
            and cfg.angles[0] < 0 < cfg.angles[-1],
            "RELION needs 11–61 increasing signed tilts and a 512 by 512 by 128 grid at 1–4.5 Å",
        )
        require(
            self.optics.voltage_kV == 300
            and self.optics.cs_mm == 2.7
            and self.optics.amplitude_contrast in (0.07, 0.10)
            and all(v.acquisition and v.prior_e_A2 is not None for v in self.views),
            "RELION requires known 300 kV, Cs 2.7 mm, amplitude contrast 0.07 or 0.10 and pre-exposure",
        )
        # Avoid rounding ambiguities at half-open ray bounds in the native projection.
        require(
            all(abs(a - round(a, 5)) < 1e-10 for a in cfg.angles),
            "tilt angle precision exceeds the calibrated RELION profile",
        )

    def controls(self) -> dict[str, str]:
        pitch = self.layout.frame.angpix
        global_header = readers.GLOBAL.partition("P1 views.star")[0]
        optics = self.optics
        glob = (
            global_header
            + f"S4 views.star {pitch:.15g} 0 {optics.voltage_kV} {optics.cs_mm} {optics.amplitude_contrast}\n\n"
        )
        lines = [readers.VIEWS.replace("data_P1", "data_S4")]
        offset = format(-pitch / 2, ".15g")
        for i, v in enumerate(self.views):
            assert v.prior_e_A2 is not None
            lines.append(
                f"{name(i)} {v.prior_e_A2:.15g} 0 0 0 0 {v.effective_deg:.15g} 0 {offset} {offset}\n"
            )
        return {GLOBAL: glob, VIEWS: "".join(lines) + "\n"}

    def ledger(self, hashes: tuple[str, ...]) -> str:
        rows = [
            dict(
                file=name(i),
                id=v.id,
                exposure=v.exposure,
                movie=v.frames.movie if v.frames else None,
                acquisition=v.acquisition,
                original_section=v.section,
                angle_deg=v.effective_deg,
                prior_e_A2=v.prior_e_A2,
                aligned_plane_sha256=sha,
            )
            for i, (v, sha) in enumerate(zip(self.views, hashes, strict=True))
        ]
        return encode(dict(views=rows, optics=INACTIVE)) + "\n"

    def volume(self, m: s.Member) -> s.Volume:
        cfg = self.layout
        files = m.resources()
        assert m.aligned
        return s.Volume(
            asset=tilt_job.VOLUME,
            shape_xyz=(*cfg.frame.xy, cfg.depth),
            voxel_A=(cfg.frame.angpix,) * 3,
            origin_A=cfg.origin,
            producer=profiles.get(KEY).producer,
            algorithm=ALGORITHM,
            filter=s.DC,
            weighting="unweighted",
            included=self.ids,
            parents=tuple(
                dict.fromkeys((files[m.aligned].sha256, files[tilt_job.INPUT].sha256))
            ),
        )

    def execution(self, base: s.Execution, applied: bool) -> s.Execution:
        profile = profiles.get(KEY)
        binary = profile.binaries[0]
        build = s.Build(name=binary.name, version=profile.build, sha256=binary.sha256)
        additions = (
            s.Setting(name="projection_resamplings", value=int(applied)),
            s.Setting(name="native_view_ids", value=self.ids),
            s.Setting(name="STAR_inactive_columns", value=INACTIVE),
            s.Setting(
                name="detector_shift", value=-self.layout.frame.angpix / 2, unit="Å"
            ),
            s.Setting(name="zero_DC", value=True),
            *(
                s.Setting(
                    name=k + "_sha256",
                    value=hashlib.sha256(text.encode("ascii")).hexdigest(),
                )
                for k, text in self.controls().items()
            ),
        )
        return s.Execution.model_validate(
            {
                **base.model_dump(),
                "producer": profile.producer,
                "builds": (base.builds[0], build),
                "commands": (s.Command(program=binary.name, arguments=self.argv),),
                "effective": (*base.effective, *additions),
            }
        )


def run(m: s.Member, p: Record) -> Run:
    require(
        "intake.json" in m.resources()
        and not set(PRODUCTS).intersection(m.resources()),
        "expected the original versioned series intake and no prior reconstruction",
    )
    result = Run(tilt_job.parameters(m, p), view_order(m), m.optics)
    result.check()
    return result


def retained(m: s.Member) -> Run:
    if not m.volume or not m.aligned or not m.density:
        raise ValueError("missing RELION product")
    stack = Stack.from_member(m, aligned=True)
    cfg = tilt_job.Parameters(
        stack.frame, tuple(v.effective_deg for v in stack.views), m.volume.shape_xyz[2]
    )
    result = Run(cfg, stack.views, m.optics)
    result.check()
    files = m.resources()
    require(
        set(PRODUCTS).union((tilt_job.INPUT,)) <= files.keys()
        and m.volume == result.volume(m)
        and m.history
        and m.history[-1] == s.dc_filter()
        and all(
            files[k].sha256 == hashlib.sha256(text.encode("ascii")).hexdigest()
            for k, text in result.controls().items()
        ),
        "inconsistent RELION projection, STAR or volume record",
    )
    return result


def command(m: s.Member, params: Record) -> list[str]:
    target = profiles.resolve(profiles.RELION[0])
    if target is None:
        raise ValueError("missing RELION CPU reconstruction program")
    return [str(target), *run(m, params).argv]


def assess(test: "Conversion", root: Path, p: Record, ready: bool) -> None:
    m = test.member
    if "intake.json" not in m.resources():
        test.add(
            "RELION_SOURCE",
            "unverified",
            "alignment",
            "This external alignment lacks the calibrated intake contract used by this reader.",
            "Retain the external source or import the corresponding calibrated stack and exposure ledger.",
        )
        return
    try:
        task = run(m, p)
        if not ready:
            return
        require(
            shutil.disk_usage(root).free >= 3 * 2**30,
            "RELION requires 3 GiB of scratch space",
        )
        for plane in Stack.from_member(m, aligned=bool(m.aligned)).planes(root):
            require(plane.size, "missing RELION input projection")
    except (OSError, ValueError) as exc:
        test.add(
            "RELION_INPUT",
            "unsupported",
            "alignment",
            str(exc)[:500],
            "Supply an unweighted fixed 512-square alignment with optics and chronological exposure metadata.",
        )
        return
    test.add(
        "RELION_INPUT",
        "fully-supported",
        "alignment",
        INACTIVE,
        "Keep the per-view identities and the original calibrated optics with this volume.",
        ids=list(task.ids),
        values={
            "center_offset_px": 0.5,
            "detector_shift_A": -task.layout.frame.angpix / 2,
            "projection_resamplings": int(not m.aligned),
            "threads": 1,
        },
        change="Apply per-image DC subtraction and average the valid linear rays exactly once.",
    )


def measurements(m: s.Member, values: Record) -> None:
    cfg = retained(m).layout
    assert m.volume and m.density
    keys = ("minimum", "maximum", "signal_bound", "peak_error", "rms_error")
    require(
        values.keys()
        == {"plane_sha256", "samples", "resampling_count", "min_views_per_ray", *keys}
        and type(values["samples"]) is int
        and values["samples"] == math.prod(m.volume.shape_xyz)
        and type(values["resampling_count"]) is int
        and values["resampling_count"] == int(m.aligned == tilt_job.INPUT)
        and type(values["min_views_per_ray"]) is int
        and 1 <= values["min_views_per_ray"] <= len(cfg.angles)
        and all(type(values[k]) is float and math.isfinite(values[k]) for k in keys)
        and (values["minimum"], values["maximum"])
        == (m.density.minimum, m.density.maximum)
        and values["minimum"] < values["maximum"]
        and values["signal_bound"] > 0,
        "invalid RELION projection coverage, output extrema or resampling count",
    )
    limit = max(2e-5, 5e-7 * values["signal_bound"])
    require(
        0 <= values["rms_error"] <= min(values["peak_error"] + 1e-15, limit / 2)
        and values["peak_error"] <= limit,
        "RELION density outside the independent ray bounds",
    )
