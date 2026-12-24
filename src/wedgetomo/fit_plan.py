"""One selected section ledger for the fixed IMOD and AreTomo3 fit recipes."""

import hashlib
import math
import shutil
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import (
    cuda_events,
    image_steps,
    measured_alignment,
    pixelio,
    profiles,
    snapshot,
    warp_native,
)
from . import science as s
from .adapter_io import Step
from .geometry import require
from .markerless import ARETOMO, KEYS, ORIGIN, PATCH, Series
from .projections import Stack, view_order
from .storage import Record

if TYPE_CHECKING:
    from .checks import Conversion

ARCHIVE = "global-native.zip"
LOW_DOSE = "4 by 4 low-dose patch tracking"
DIAGNOSTICS = "global-fit.json"
VOLUME = "aretomo-wbp.mrc"
ALN = "global.aln"
XF = "global.xf"
MOTION = "warp-motion.zip"
DEPTH = 128
STAGED = "input/scene.mrc"
HALVES = {"odd": "input/scene_ODD.mrc", "even": "input/scene_EVN.mrc"}
TILT = "input/scene_TLT.txt"
RAW = "out/scene_Vol.mrc"
NATIVE_AT = (
    "AreTomo3_Session.json",
    "scene.aln",
    "TiltSeries_Metrics.csv",
    "scene_Imod/scene_st.tlt",
    "scene_Imod/scene_st.xtilt",
    "scene_Imod/scene_st.xf",
    "scene_Imod/scene_order_list.csv",
    "scene_Imod/tilt.com",
    "scene_Imod/newst.com",
)


def stored(m: s.Member) -> str | None:
    if m.fit and m.fit.diagnostics == DIAGNOSTICS:
        require(m.fit.transforms in (ALN, XF), "missing rigid native transform file")
        return ARETOMO if m.fit.transforms == ALN else PATCH
    return None


def series(m: s.Member, key: str, *, retained: bool = False) -> Series:
    available = m.resources()
    if not m.frame or not m.stack or m.axis_deg is None:
        raise ValueError("missing unresampled stack, detector or nominal axis")
    if retained:
        require(stored(m) == key, "missing original global fit")
        rows = tuple(
            sorted((v for v in m.views if v.transform), key=lambda v: v.tilt_order)
        )
    else:
        require(
            m.stage == "unaligned"
            and not (m.fit or m.aligned or m.associated or m.tracks or m.metrics)
            and "intake.json" in available
            and not any(v.transform or v.projection_A for v in m.views),
            "a new global fit requires an unaligned intake series",
        )
        require(
            not set(roles(key)).intersection(available), "existing global fit roles"
        )
        rows = view_order(m)
    low_dose = bool(retained and key == PATCH and m.fit and m.fit.method == LOW_DOSE)
    candidate = Series(m.frame, m.axis_deg, rows, low_dose)
    candidate.check(key)
    # A retained fit refers to the original stack. The explicit low-pass
    # treatment is downstream of this fit and only affects aligned pixels.
    applied = m.applied("unweighted")
    require(
        available[m.stack].branch == "unweighted"
        and set(candidate.ids) <= set(m.stack_ids)
        and set(m.included) <= set(candidate.ids)
        and all(v.plane_sha256 for v in rows)
        and not {"dose", "ctf"}.intersection(applied)
        and ("filter" not in applied or (retained and image_steps.lowpass_applied(m))),
        "missing original unweighted stack sections or unsupported corrections",
    )
    if key == ARETOMO:
        require(
            MOTION in available
            and all(v.frames and v.motion and v.image for v in rows),
            "AreTomo3 requires matched full and genuine odd and even images from unweighted Warp motion",
        )
    return candidate


def plan(m: s.Member, key: str, params: Record) -> Series:
    arg = (profiles.Patch if key == PATCH else profiles.Fit).model_validate(params)
    cfg = series(m, key)
    require(
        arg.tilt_axis_deg == cfg.axis,
        "nominal tilt axis differs from the intake ledger",
    )
    return replace(
        cfg, low_dose=isinstance(arg, profiles.Patch) and arg.correlation == "low-dose"
    )


def _text(x: float) -> str:
    return format(x, ".12g")


def controls(cfg: Series, key: str) -> dict[str, str]:
    if key == ARETOMO:
        ranks = cfg.ranks
        return {
            TILT: "".join(
                f"{_text(v.effective_deg)} {ranks[v.id]} {_text(v.dose_e_A2 or 0)}\n"
                for v in cfg.views
            )
        }
    pivot = min(range(len(cfg.views)), key=lambda i: abs(cfg.angles[i])) + 1
    options = (
        measured_alignment.FIT.replace(
            "RotationAngle -93.5", "RotationAngle " + _text(cfg.axis)
        )
        .replace(
            "UnbinnedPixelSize 1", "UnbinnedPixelSize " + _text(cfg.frame.angpix / 10)
        )
        .replace("MagReferenceView 21", f"MagReferenceView {pivot}")
        .replace("RotOption -1", "RotOption 0")
    )
    return {
        "angles.tlt": "".join(f"{_text(v)}\n" for v in cfg.angles),
        "fit.in": options,
    }


def recipe(cfg: Series, key: str) -> tuple[Step, ...]:
    if key == ARETOMO:
        # kV=0 is the verified stack-only switch to skip internal CTF fitting.
        # Physical acquisition voltage stays on the source member.
        flags = (
            "-Cmd 1 -Serial 0 -Resume 0 -Gpu 0 -InPrefix input/scene.mrc "
            "-OutDir out/ -TmpDir tmp/ -LogDir log/ "
            f"-PixSize {_text(cfg.frame.angpix)} -kV 0 -Cs 2.7 -AmpContrast 0.07 "
            "-ExtPhase 0 0 -FmDose 0 -McPatch 0 0 0 -SplitSum 0 -Align 1 "
            f"-TiltAxis {_text(cfg.axis)} -1 -TiltCor 0 0 -AtPatch 0 0 -DarkTol 0 "
            f"-AtBin 1 -OutImod 1 -CorrCTF 0 -Wbp 1 -AlignZ {DEPTH} -VolZ {DEPTH} -FlipVol 1"
        )
        return (
            Step(
                ("AreTomo3", *flags.split()),
                (*(f"out/{n}" for n in NATIVE_AT), RAW),
                "aretomo.log",
            ),
        )
    require(key == PATCH, "unknown global fit")
    # The last Stage 2 step resamples. Here we publish the fit, leaving the
    # original detector stack untouched for the independently selected reader.
    steps = []
    for step in measured_alignment.STEPS[:-1]:
        if step.argv[0] != "tiltxcorr":
            steps.append(step)
            continue
        patch = "-size" in step.argv
        argv = list(step.argv)
        settings = {"-rotation": _text(cfg.axis)}
        if patch:
            settings.update({"-number": "4,4", "-border": "80,80"})
        if cfg.low_dose:
            settings.update(
                {"-sigma1": "0.006", "-radius2": "0.07", "-sigma2": "0.015"}
            )
            if patch:
                settings["-size"] = "164,164"
            argv.extend(("-shift", "16,16" if patch else "64,64"))
        for flag, value in settings.items():
            argv[argv.index(flag) + 1] = value
        steps.append(replace(step, argv=tuple(argv)))
    return tuple(steps)


def commands(cfg: Series, key: str) -> tuple[list[list[str]], list[list[str]]]:
    profile = profiles.get(key)
    binaries = {item.name: item for item in reversed(profile.binaries)}
    argv = []
    outputs = []
    for step in recipe(cfg, key):
        first, *args = step.argv
        executable = profiles.resolve(binaries[first])
        if executable is None:
            raise ValueError(f"missing {first}")
        argv.append([str(executable), *args])
        outputs.append(list(step.outputs))
    return argv, outputs


def execution(base: s.Execution, cfg: Series) -> s.Execution:
    key = base.operation
    profile = profiles.get(key)
    builds = tuple(
        s.Build(name=b.name, version=profile.build, sha256=b.sha256)
        for b in profile.binaries
    )
    if key == ARETOMO:
        builds = (
            builds[-1].model_copy(update={"launcher_sha256": builds[0].sha256}),
            s.Build(name="wedge-trace", version="1", sha256=profiles.PROFILER),
            s.Build(name="cupti", version="12", sha256=profiles.CUPTI),
        )
    commands = tuple(
        s.Command(program=step.argv[0], arguments=step.argv[1:], stdin=step.stdin)
        for step in recipe(cfg, key)
    )
    settings = (
        s.Setting(name="origin_rule", value=ORIGIN),
        s.Setting(name="fit_ids", value=cfg.ids),
        *(
            s.Setting(
                name="control_" + str(i) + "_sha256",
                value=hashlib.sha256(text.encode("ascii")).hexdigest(),
            )
            for i, text in enumerate(controls(cfg, key).values())
        ),
    )
    return s.Execution.model_validate(
        {
            **base.model_dump(),
            "producer": profile.producer,
            "commands": commands,
            "builds": (base.builds[0], *builds),
            "effective": (*base.effective, *settings),
        }
    )


def history(key: str) -> s.Treatment:
    return s.Treatment(
        operation="alignment",
        state="estimated",
        model="global-rigid-fixed-tilts",
        evidence=ALN if key == ARETOMO else XF,
        settings=(s.Setting(name="origin_rule", value=ORIGIN),),
    )


def roles(key: str, *, volume: bool = True) -> dict[str, tuple[str, str]]:
    require(key in KEYS, "unexpected global alignment operation")
    out = {
        ARCHIVE: ("native", "unknown"),
        DIAGNOSTICS: ("metadata", "unknown"),
        (ALN if key == ARETOMO else XF): ("native", "unknown"),
    }
    if key == ARETOMO:
        out.update(
            (name, ("native", "unknown")) for name in cuda_events.artifacts(key, 1)
        )
        if volume:
            out[VOLUME] = ("volume", "unweighted")
    return out


def partners(
    z: zipfile.ZipFile, cfg: Series, check: Callable[[], None]
) -> Iterator[dict[str, pixelio.Float]]:
    """Map Warp's unweighted sum and parity images by original ledger position."""
    require(len(z.namelist()) == len(set(z.namelist())), "ambiguous motion image name")
    for v in cfg.views:
        check()
        if not v.frames or v.image != f"warp-sum-{v.section:04}.mrc":
            raise ValueError("Warp sums lack their original section identities")
        images = {}
        for k in ("", *HALVES.keys()):
            name = f"proc/average/{k + '/' if k else ''}v{v.section:04}.mrc"
            require(
                name in z.namelist()
                and z.getinfo(name).file_size == 1024 + 2 * math.prod(cfg.frame.xy),
                "missing or incomplete matching Warp half or full sum",
            )
            images[k] = warp_native.raster(
                z.read(name), cfg.frame.xy, cfg.frame.angpix, half=True
            )
        image, _, _ = warp_native.average(
            images[""], images["odd"], images["even"], v.frames.count
        )
        require(
            pixelio.plane_sha256(image) == v.plane_sha256,
            "Warp sum disagrees with source stack",
        )
        yield images


def validate_partners(
    root: Path, m: s.Member, cfg: Series, check: Callable[[], None]
) -> dict[str, list[str]]:
    hashes: dict[str, list[str]] = {name: [] for name in HALVES}
    try:
        with (
            snapshot.open_asset(root, m.resources()[MOTION]) as f,
            zipfile.ZipFile(f) as z,
        ):
            for batch in partners(z, cfg, check):
                for key in HALVES:
                    hashes[key].append(pixelio.plane_sha256(batch[key]))
    except (zipfile.BadZipFile, KeyError, EOFError) as exc:
        raise ValueError("incomplete Warp motion evidence") from exc
    return hashes


def assess(test: "Conversion", root: Path, params: Record, ready: bool) -> None:
    key = test.profile.key
    try:
        cfg = plan(test.member, key, params)
        if not ready:
            return
        require(
            shutil.disk_usage(root).free >= 4 * 2**30,
            "at least 4 GiB of free scratch space required",
        )
        for plane in Stack.from_member(test.member, aligned=False).planes(root):
            require(
                np.max(plane) > np.min(plane),
                "blank projection must be explicitly excluded",
            )
        if key == ARETOMO:
            validate_partners(root, test.member, cfg, lambda: None)
    except (ValueError, OSError) as exc:
        test.add(
            "GLOBAL_FIT_INPUT",
            "unsupported",
            "stack",
            str(exc)[:500],
            "Choose an original, unweighted 512-square stack with increasing signed tilts and its recorded axis.",
        )
        return
    test.add(
        "GLOBAL_FIT_INPUT",
        "fully-supported",
        "stack",
        "The identical selected detector sections will define the fitted frame.",
        "Keep the native fit and the view ledger.",
        ids=list(cfg.ids),
        values={
            "axis_deg": cfg.axis,
            "origin": ORIGIN,
            "patch_size_px": (164 if cfg.low_dose else 100) if key == PATCH else None,
            "coupled_wbp": key == ARETOMO,
            "automatic_dark_removal": False,
            "internal_ctf": False,
            "acquisition_ranks": cfg.ranks if key == ARETOMO else {},
        },
        change="Project out only the three unconstrained origin coordinates.",
    )
