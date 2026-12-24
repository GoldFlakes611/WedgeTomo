"""Transfer a fixed fit, with original movie identities, to one Warp tilt series."""

import hashlib
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import cuda_events, fit_plan, profiles, projections, warp_driver, warp_plan
from . import science as s
from .fields import Detector
from .geometry import require
from .storage import Record, encode

if TYPE_CHECKING:
    from .checks import Conversion

IMPORT = "warp.import"
RECONSTRUCT = "warp.reconstruct"
ALIGNMENT = "ts-alignment.zip"
NATIVE = "ts-native.zip"
VOLUME = "reconstruction.mrc"
REPORT, TRACE = cuda_events.artifacts(RECONSTRUCT, 1)
DEPTH = 128
FILTER = "Warp normalized local CTF phase correction"
WEIGHT = "cosine of tilt and B = -4 times prior exposure"
STAR = "data/S4.tomostar"
XML = "proc/S4.xml"
SETTINGS = "tilt.settings"
TABLE = "align/S4/S4.xf"
TILTS = "align/S4/S4.tlt"


def roles(key: str) -> tuple[str, ...]:
    return (ALIGNMENT,) if key == IMPORT else (NATIVE, REPORT, TRACE)


def corrected(m: s.Member) -> bool:
    return bool(m.volume and m.volume.producer == "WarpWorker2")


def alias(v: s.Exposure, extension: str = "mrc") -> str:
    return f"v{v.section:04}.{extension}"


def detector_shift(v: s.Exposure) -> tuple[float, float]:
    """Convert centers from (N-1)/2 to N/2 in both specimen and detector."""
    if not v.transform:
        raise ValueError("missing global alignment")
    a, b, c, d = v.transform.rigid.matrix
    x, y = v.transform.rigid.shift_px
    t = math.radians(v.effective_deg)
    return x + (a + b - math.cos(t) - math.sin(t)) / 2, y + (c + d - 1) / 2


@dataclass(frozen=True)
class Series:
    frame: Detector
    axis: float
    extension: str
    rows: tuple[s.Exposure, ...]

    @property
    def pitch(self) -> float:
        return self.frame.angpix

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(v.id for v in self.rows)

    @property
    def movies(self) -> tuple[str, ...]:
        return tuple(alias(v, self.extension) for v in self.rows)

    @property
    def origin(self) -> tuple[float, float, float]:
        return -255.5 * self.pitch, -255.5 * self.pitch, -63.5 * self.pitch

    @property
    def raw(self) -> str:
        return f"proc/reconstruction/S4_{self.pitch:.2f}Apx.mrc"

    def controls(self) -> dict[str, bytes]:
        lines = [
            "data_",
            "",
            "loop_",
            "_wrpMovieName #1",
            "_wrpAngleTilt #2",
            "_wrpAxisAngle #3",
            "_wrpDose #4",
        ]
        tilt = []
        table = []
        for name, v in zip(self.movies, self.rows, strict=True):
            if not v.transform or v.prior_e_A2 is None:
                raise ValueError("missing transform or pre-exposure")
            angle = f"{-v.effective_deg:.12g}"
            lines.append(f"{name} {angle} {self.axis:.12g} {v.prior_e_A2:.12g}")
            tilt.append(angle)
            table.append(
                " ".join(
                    f"{x:.12g}" for x in (*v.transform.rigid.matrix, *detector_shift(v))
                )
            )
        return {
            name: ("\n".join(values) + "\n").encode("ascii")
            for name, values in ((STAR, [*lines, ""]), (TILTS, tilt), (TABLE, table))
        }

    def binding(self, m: s.Member) -> bytes:
        """Never use an XML path to resolve the real chronological exposure."""
        files = m.resources()
        entries = []
        if not m.stack or not m.fit or not m.fit.transforms:
            raise ValueError("missing fitted stack")
        for uid, v in zip(self.movies, self.rows, strict=True):
            if not v.frames or not v.image:
                raise ValueError("missing movie or average")
            entries.append(
                dict(
                    alias=uid,
                    average=alias(v),
                    view=v.id,
                    exposure=v.exposure,
                    section=v.section,
                    acquisition=v.acquisition,
                    prior_e_A2=v.prior_e_A2,
                    dose_e_A2=v.dose_e_A2,
                    movie=v.frames.movie,
                    movie_sha256=files[v.frames.movie].sha256,
                    image=v.image,
                    image_sha256=files[v.image].sha256,
                    plane_sha256=v.plane_sha256,
                )
            )
        return (
            encode(
                dict(
                    format="wedge.warp-tilts/1",
                    series=m.series,
                    pitch_A=self.pitch,
                    stack_sha256=files[m.stack].sha256,
                    fit_sha256=files[m.fit.transforms].sha256,
                    views=entries,
                )
            )
            + "\n"
        ).encode()

    def volume(self, m: s.Member, native_sha: str) -> s.Volume:
        if not m.stack:
            raise ValueError("missing aligned projection references")
        files = m.resources()
        return s.Volume(
            asset=VOLUME,
            shape_xyz=(512, 512, DEPTH),
            voxel_A=(self.pitch,) * 3,
            origin_A=self.origin,
            algorithm="Warp local Fourier backprojection",
            filter=FILTER,
            producer="WarpWorker2",
            weighting=WEIGHT,
            included=self.ids,
            parents=(
                *[files[k].sha256 for k in (m.stack, ALIGNMENT, "warp-ctf.zip")],
                native_sha,
            ),
        )


def history() -> tuple[s.Treatment, ...]:
    def applied(
        op: str, model: str, **settings: str | int | float | bool
    ) -> s.Treatment:
        return s.Treatment.model_validate(
            dict(
                operation=op,
                state="applied",
                model=model,
                evidence=NATIVE,
                branch="volume",
                settings=tuple(s.Setting(name=k, value=v) for k, v in settings.items()),
            )
        )

    return (
        applied(
            "normalization",
            "Warp per-view normalization",
            mean_grid=1,
            margin_px=16,
            invert=False,
        ),
        applied(
            "filter",
            FILTER,
            highpass_nyquist_fraction=1 / 32,
            lowpass_nyquist_fraction=1.0,
        ),
        applied(
            "resample",
            "Warp local projection extraction",
            alignment="imported global",
            tiles=128,
            side_px=64,
            working_side_px=128,
        ),
        applied(
            "ctf",
            "Warp local phase correction",
            defocus_hand="positive",
            center="specimen",
            denominator="unweighted absolute CTF",
            floor=0.01,
        ),
        applied(
            "dose", WEIGHT, prior="chronological before exposure", B_A2_per_e_A2=-4
        ),
    )


def series(m: s.Member, *, correct: bool, ids: tuple[str, ...] | None = None) -> Series:
    key = fit_plan.stored(m)
    if not key or not isinstance(m.acquisition, s.MovieAcquisition):
        raise ValueError("select a fixed global fit with original Warp movies")
    source = fit_plan.series(m, key, retained=True)
    selected = m.included if ids is None else ids
    rows = tuple(v for v in source.views if v.id in selected)
    require(
        tuple(v.id for v in rows) == selected
        and set(m.included) <= set(selected)
        and 11 <= len(rows) <= 61
        and rows[0].effective_deg < 0 < rows[-1].effective_deg
        and "warp-motion.zip" in m.resources()
        and all(
            v.image
            and v.motion
            and v.frames
            and v.prior_e_A2 is not None
            and v.dose_e_A2
            for v in rows
        )
        and m.acquisition.encoding in ("mrc2014-f32", "tiff-lzw-u16"),
        "expected 11–61 selected views spanning both tilt signs with unweighted motion sums and prior doses",
    )
    cfg = Series(
        source.frame,
        source.axis,
        "tif" if m.acquisition.encoding == "tiff-lzw-u16" else "mrc",
        rows,
    )
    if correct:
        require(
            ALIGNMENT in m.resources()
            and not m.aligned
            and "warp-ctf.zip" in m.resources()
            and cfg.pitch in (2.0, 4.0)
            and m.optics.voltage_kV == 300
            and m.optics.cs_mm == 2.7
            and m.optics.amplitude_contrast == 0.07
            and m.optics.defocus_hand == "positive"
            and all(
                v.focus
                and v.focus.evidence == "warp-ctf.zip"
                and v.focus.phase_rad == 0
                and v.focus.u_A >= v.focus.v_A > 0
                and v.focus.gradient_A_per_A is None
                for v in rows
            ),
            "corrected reconstruction requires an imported fit, 2 or 4 Å unresampled averages, measured Warp optics at 300 kV, Cs 2.7 mm, contrast 0.07, zero phase and declared positive defocus hand",
        )
    return cfg


def plan(m: s.Member, key: str, p: Record) -> Series:
    correct = key == RECONSTRUCT
    require(
        key in profiles.TILT_SERIES
        and m.stage == "fitted"
        and not m.aligned
        and not set(roles(key)).intersection(m.resources()),
        "expected an unapplied fitted revision without this tilt-series product",
    )
    if correct:
        require(
            p.get("ctf") and p.get("dose_weight") and p.get("thickness_px") == DEPTH,
            "Warp reconstructs 128 slices with both CTF and dose treatment enabled",
        )
    return series(m, correct=correct)


def command(cfg: Series, key: str) -> list[str]:
    tool = profiles.resolve(profiles.WARP[0])
    worker = profiles.resolve(profiles.WARP[2]) if key == RECONSTRUCT else None
    require(tool and (key == IMPORT or worker), "missing Warp executable")
    return [
        sys.executable,
        "-I",
        str(Path(warp_driver.__file__).resolve()),
        str(tool),
        str(worker) if worker else "-",
        key.split(".")[1],
        str(cfg.pitch),
    ]


def outputs(cfg: Series, key: str) -> list[str]:
    names = (
        [cfg.raw, "complete"] if key == RECONSTRUCT else ["import.xml", "import.json"]
    )
    return [
        "tilts/" + name for name in (*names, SETTINGS, XML, "proc/processed_items.json")
    ]


def execution(base: s.Execution, cfg: Series) -> s.Execution:
    key = base.operation
    correct = key == RECONSTRUCT
    builds = warp_plan.builds()
    args = warp_driver.tilt_commands(str(cfg.pitch), correct)
    commands = [s.Command(program="WarpTools", arguments=tuple(v)) for v in args]
    if correct:
        commands.append(
            s.Command(
                program="WarpWorker2",
                arguments=("-d", "0", "-q", "proc/tasks", "--log-dir", "proc/logs"),
            )
        )
    extra = (
        s.Setting(name="native_view_ids", value=cfg.ids),
        s.Setting(name="native_pitch_A", value=cfg.pitch, unit="Å/px"),
        s.Setting(name="native_angle_sign", value=-1),
        s.Setting(name="native_center", value="half dimensions"),
        s.Setting(name="motion_branch", value="unweighted"),
        s.Setting(name="refit", value=False),
        *(
            s.Setting(
                name=name.split("/")[-1] + "_sha256",
                value=hashlib.sha256(text).hexdigest(),
            )
            for name, text in cfg.controls().items()
        ),
    )
    return s.Execution.model_validate(
        {
            **base.model_dump(),
            "producer": profiles.get(key).producer,
            "commands": tuple(commands),
            "builds": (base.builds[0], *(builds if correct else builds[:1])),
            "effective": (*base.effective, *extra),
        }
    )


def assess(test: "Conversion", root: Path, p: Record, ready: bool) -> None:
    if not ready:
        return
    from . import ts_archive

    m = test.member
    key = test.profile.key
    try:
        cfg = plan(m, key, p)
        if key == RECONSTRUCT:
            ts_archive.read_import(root, m, strict=True)
        source = projections.Stack.from_member(m, aligned=False)
        for row, _ in zip(cfg.rows, source.planes(root), strict=True):
            projections.image(root, m, row)
        files = m.resources()
        size = sum(
            (files[r.frames.movie].size or 0) + (files[r.image].size or 0)
            for r in cfg.rows
            if r.frames and r.image
        )
        require(
            shutil.disk_usage(root).free >= size + 2**30,
            "insufficient space for staged Warp inputs and native products",
        )
    except (OSError, ValueError) as exc:
        test.add(
            "WARP_TILTS",
            "unsupported",
            "alignment",
            str(exc)[:480],
            "Import a fresh global fit for this selection. Preserve original movies, optical estimates and chronological dose.",
        )
        return
    test.add(
        "WARP_TILTS",
        "fully-supported",
        "alignment",
        "Warp can use this selection without a second fit.",
        "Keep the original movies and the unweighted motion sums.",
        values={
            "native_angles": [-v.effective_deg for v in cfg.rows],
            "movies": list(cfg.movies),
            "pitch_A": cfg.pitch,
            "staged_bytes": size,
            "ctf_and_dose": key == RECONSTRUCT,
        },
        change=test.profile.scope,
    )
