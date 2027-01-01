"""Metadata-only consumer inputs. Image bindings are required separately at launch."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Literal

from . import relion_star, science
from .geometry import require
from .measured import Name, Record
from .recovery import Convention, Reconstruction, View

Consumer = Literal["pytom", "relion"]
Row = dict[str, str | int | float]


class NativeInputs(Record):
    format: Literal["wedge.reconstruction-inputs/1"] = "wedge.reconstruction-inputs/1"
    consumer: Consumer
    source: science.Source
    series: Name
    ordered_ids: tuple[Name, ...]
    convention: Convention
    arguments: tuple[str, ...]
    files: dict[str, str]
    images: dict[str, science.Resource]
    requires_pixels: Literal[True] = True

    def write(self, directory: Path) -> None:
        """Write to a new directory. The caller supplies image files at dispatch."""
        directory.mkdir(mode=0o700)
        try:
            for name, content in self.files.items():
                require(
                    Path(name).name == name and name not in (".", ".."),
                    "invalid metadata filename",
                )
                with (directory / name).open(
                    "x", encoding="utf-8", newline="\n"
                ) as stream:
                    stream.write(content)
        except BaseException:
            shutil.rmtree(directory)
            raise


def _focus(view: View, job: Consumer) -> science.Focus:
    uid = view.exposure.id
    f = view.focus
    if f is None:
        raise ValueError(f"{job}: view {uid} needs fitted defocus U/V in Å")
    require(
        f.phase_rad is not None,
        f"{job}: view {uid} needs phase_rad including a confirmed zero",
    )
    require(
        f.gradient_A_per_A in (None, (0, 0)),
        f"{job}: view {uid} has an unsupported fitted defocus gradient",
    )
    return f


def _required(job: Consumer, value: float | None, field: str, uid: str) -> float:
    if value is None:
        raise ValueError(f"{job}: view {uid} needs {field}")
    return value


def _lines(values: list[float]) -> str:
    return "".join(f"{x:.17g}\n" for x in values)


def generate(data: Reconstruction, consumer: Consumer) -> NativeInputs:
    require(consumer in ("pytom", "relion"), "select pytom or relion")
    views = data.contributors()
    require(
        len(views) >= 2, f"{consumer}: reconstruction needs at least two projections"
    )
    first = views[0].exposure.id
    optics = data.optics
    voltage = _required(consumer, optics.voltage_kV, "voltage_kV", first)
    cs = _required(consumer, optics.cs_mm, "cs_mm", first)
    contrast = _required(
        consumer, optics.amplitude_contrast, "amplitude_contrast", first
    )
    require(
        optics.defocus_hand != "unknown",
        f"{consumer}: view {first} needs defocus_hand separately from specimen hand",
    )
    hand = 1 if optics.defocus_hand == "positive" else -1
    for view in views:
        require(
            view.exposure.acquisition is not None,
            f"{consumer}: view {view.exposure.id} needs acquisition order",
        )
    images: dict[str, science.Resource] = {}
    if consumer == "pytom":
        ctf = data.ctf
        require(
            ctf.state == "absent"
            or (ctf.state == "applied" and ctf.model == "phase-flip"),
            f"pytom: view {first} unsupported reconstruction CTF {ctf.model or ctf.state}",
        )
        require(
            data.volume.axes_crs == (1, 2, 3) and len(set(data.volume.voxel_A)) == 1,
            f"pytom: view {first} needs a canonical isotropic XYZ tomogram",
        )
        require(
            data.dose_weighting.state == "absent",
            f"pytom: view {first} needs a confirmed unweighted dose branch",
        )
        require(
            cs > 0 and 0 < contrast < 1,
            f"pytom: view {first} requires positive Cs and amplitude contrast in (0,1)",
        )
        views = tuple(sorted(views, key=lambda v: v.effective_deg))
        angles = [v.effective_deg for v in views]
        require(
            len(set(angles)) == len(angles),
            f"pytom: view {first} has ambiguous repeated tilts",
        )
        doses, focus = [], []
        phase = None
        for view in views:
            uid = view.exposure.id
            fit = _focus(view, consumer)
            require(
                fit.u_A == fit.v_A and fit.u_A > 0,
                f"pytom: view {uid} requires one positive defocus, cannot discard astigmatism",
            )
            require(
                view.projection is None or view.projection.x_deg == 0,
                f"pytom: view {uid} has unsupported X leveling",
            )
            value = _required(consumer, fit.phase_rad, "phase_rad", uid)
            require(
                value >= 0 and (phase is None or phase == value),
                f"pytom: view {uid} needs a shared nonnegative phase shift",
            )
            phase = value
            doses.append(
                _required(
                    consumer,
                    view.cumulative_e_A2,
                    f"{data.convention} cumulative dose (e-/Å²)",
                    uid,
                )
            )
            focus.append(fit.u_A / 1e4)
        args = [
            "--tilt-angles",
            "views.tlt",
            "--per-tilt-weighting",
            "--dose-accumulation",
            "dose.txt",
            "--defocus",
            "focus.txt",
            "--voltage",
            str(voltage),
            "--spherical-aberration",
            str(cs),
            "--amplitude-contrast",
            str(contrast),
            "--defocus-handedness",
            str(hand),
        ]
        # 0.14.1 accepts a positive --phase-shift or a confirmed zero via the default.
        if phase:
            args.extend(("--phase-shift", str(math.degrees(phase))))
        if ctf.state == "applied":
            args.extend(("--tomogram-ctf-model", "phase-flip"))
        files = {
            "views.tlt": _lines(angles),
            "dose.txt": _lines(doses),
            "focus.txt": _lines(focus),
        }
        convention = data.convention
    else:
        frame = data.frame
        if not frame or not data.group:
            raise ValueError(
                f"relion: view {first} needs a calibrated detector and optics group"
            )
        header: Row = dict(
            TomoName=data.series,
            TomoTiltSeriesStarFile="views.star",
            TomoTiltSeriesPixelSize=frame.angpix,
            OpticsGroupName=data.group,
            TomoHand=hand,
            Voltage=voltage,
            SphericalAberration=cs,
            AmplitudeContrast=contrast,
        )
        if data.original_pitch_A is not None:
            header["MicrographOriginalPixelSize"] = data.original_pitch_A
        if data.group_id is not None:
            header["OpticsGroup"] = data.group_id
        # Sizes describe the unbinned source grid. No reconstructed pixels are
        # supplied by this metadata-only path.
        factor = data.volume.voxel_A[0] / frame.angpix
        require(
            factor > 0
            and len(set(data.volume.voxel_A)) == 1
            and data.volume.axes_crs == (1, 2, 3),
            f"relion: view {first} needs a calibrated isotropic XYZ tomogram",
        )
        header["TomoTomogramBinning"] = factor
        for axis, n in zip("XYZ", data.volume.shape_xyz, strict=True):
            require(
                math.isclose(n * factor, round(n * factor), abs_tol=1e-7),
                "nonintegral RELION source grid",
            )
            header["TomoSize" + axis] = round(n * factor)
        rows: list[Row] = []
        by_sha: dict[str, list[science.Resource]] = {}
        for a in data.inputs.values():
            by_sha.setdefault(a.sha256, []).append(a)
        for view in views:
            v = view.exposure
            r = view.projection
            if r is None or v.image is None:
                raise ValueError(
                    f"relion: view {v.id} needs calibrated X/Y/Z and original image"
                )
            fit = _focus(view, consumer)
            phase_rad = _required(consumer, fit.phase_rad, "phase_rad", v.id)
            images[r.image.path] = data.inputs[v.image]
            require(
                images[r.image.path].sha256 == r.image.sha256,
                f"relion: view {v.id} image identity differs",
            )
            row: Row = dict(
                MicrographName=r.image.path,
                MicrographPreExposure=_required(
                    consumer, view.start_e_A2, "prior dose", v.id
                ),
                TomoNominalStageTiltAngle=v.nominal_deg,
                TomoNominalTiltAxisAngle=r.axis_deg,
                TomoXTilt=r.x_deg,
                TomoYTilt=view.effective_deg,
                TomoZRot=r.z_deg,
                TomoXShiftAngst=r.shift_A[0],
                TomoYShiftAngst=r.shift_A[1],
                DefocusU=fit.u_A,
                DefocusV=fit.v_A,
                DefocusAngle=fit.azimuth_deg,
                PhaseShift=math.degrees(phase_rad),
            )
            if r.nominal_defocus_um is not None:
                row["TomoNominalDefocus"] = r.nominal_defocus_um
            if r.ctf_scale is not None:
                row["CtfScalefactor"] = r.ctf_scale
            if data.group_id is not None:
                row["OpticsGroup"] = data.group_id
            for label, half in (("Even", r.even), ("Odd", r.odd)):
                if half:
                    matches = by_sha.get(half.sha256, [])
                    require(
                        len(matches) == 1,
                        f"relion: view {v.id} missing or ambiguous {label} half image",
                    )
                    images[half.path] = matches[0]
                    row["MicrographName" + label] = half.path
            rows.append(row)
        files = {
            "global.star": relion_star.encode("global", [header]).decode(),
            "views.star": relion_star.encode(data.series, rows).decode(),
        }
        args = ["--t", "global.star"]
        convention = "start"
    return NativeInputs(
        consumer=consumer,
        source=data.source,
        series=data.series,
        ordered_ids=tuple(v.exposure.id for v in views),
        convention=convention,
        arguments=tuple(args),
        files=files,
        images=images,
    )
