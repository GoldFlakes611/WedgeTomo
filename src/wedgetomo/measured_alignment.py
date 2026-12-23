"""IMOD 5.1.12 CPU patch tracking and import of a measured global solution."""

import math
import re
from pathlib import Path

import mrcfile
import numpy as np

from . import alignment, catalog, imports, patches, ts1
from .adapter_io import Stage, Step, angles
from .execution import Product
from .geometry import Pixels, read_mrc, require
from .measured import Asset, Fit, Series
from .readers import fingerprint
from .storage import Record, digest

FIT = (
    alignment.FIT.replace("selected.mrc", "pre.mrc")
    .replace("RotationAngle 0", "RotationAngle -93.5")
    .replace("RotOption 0", "RotOption -1")
    .replace("MagReferenceView 16", "MagReferenceView 21")
    + "RobustFitting\n"
)
CORRELATION = (
    "-tiltfile",
    "angles.tlt",
    "-rotation",
    "-93.5",
    "-sigma1",
    "0.03",
    "-radius2",
    "0.25",
    "-sigma2",
    "0.05",
)
STEPS = (
    Step(
        ("tiltxcorr", "-input", "raw.mrc", "-output", "coarse.prexf", *CORRELATION),
        ("coarse.prexf",),
        "coarse.log",
    ),
    Step(
        ("xftoxg", "-nfit", "0", "coarse.prexf", "coarse.xg"),
        ("coarse.xg",),
        "shifts.log",
    ),
    Step(
        (
            "newstack",
            "-xform",
            "coarse.xg",
            "-mode",
            "2",
            "-fill",
            "0",
            "raw.mrc",
            "pre.mrc",
        ),
        ("pre.mrc",),
        "pre.log",
    ),
    Step(
        (
            "tiltxcorr",
            "-input",
            "pre.mrc",
            "-output",
            "patches.fid",
            *CORRELATION,
            "-prexf",
            "coarse.xg",
            "-imagebinned",
            "1",
            "-border",
            "20,20",
            "-size",
            "100,100",
            "-number",
            "6,4",
            "-iterate",
            "1",
        ),
        ("patches.fid",),
        "patches.log",
    ),
    Step(
        ("imodchopconts", "-overlap", "4", "-surfaces", "patches.fid", "tracks.fid"),
        ("tracks.fid",),
        "chop.log",
    ),
    Step(
        ("model2point", "-object", "tracks.fid", "tracks.txt"),
        ("tracks.txt",),
        "points.log",
    ),
    Step(
        ("tiltalign", "-StandardInput"), tuple(alignment.FIT_FILES), "fit.log", "fit.in"
    ),
    Step(
        ("xfproduct", "coarse.xg", "fit.xf", "total.xf"), ("total.xf",), "product.log"
    ),
    Step(
        (
            "newstack",
            "-xform",
            "total.xf",
            "-mode",
            "2",
            "-fill",
            "0",
            "-size",
            "348,474",
            "-taper",
            "8,1",
            "raw.mrc",
            "registered.mrc",
        ),
        ("registered.mrc",),
        "newstack.log",
    ),
)


def _correlation_log(
    log: str, attempt: str, pixels: Pixels, second_title: str | None
) -> None:
    tracking = second_title is not None
    name = "pre.mrc" if tracking else "raw.mrc"
    lines = [" ".join(line.split()) for line in log.splitlines() if line.strip()]
    require(
        len(lines) == (61 if tracking else 60)
        and lines[0] == f"RO image file on unit 1 : {name} Size= 23559 K",
        "incomplete correlation input",
    )
    count = 12 if tracking else 13
    alignment.check_input_header(lines[1 : count + 1], pixels, rms=not tracking)
    rest = lines[count + 1 :]
    header = ["2 Titles :" if tracking else "1 Titles :", f"WedgeTomo {attempt}"]
    if second_title is not None:
        header.append(second_title)
    header.append("FORMATTED ro file opened: angles.tlt")
    if tracking:
        header.extend(
            ("FORMATTED ro file opened: coarse.xg", "24 patches will be tracked")
        )
    padded = "110 by 110" if tracking else "546 by 390"
    header.append(f"Binning is 1; padded, reduced size is {padded}")
    require(
        rest[: len(header)] == header, "contradictory correlation inputs or binning"
    )
    views = rest[len(header) :]
    for v, line in zip([*range(22, 42), *range(20, 0, -1)], views[:40], strict=True):
        require(
            line == f"View {v} processed"
            if tracking
            else bool(
                re.fullmatch(
                    rf"View {v}, shifts -?\d+\.\d{{2}} -?\d+\.\d{{2}} peak [-+0-9.Ee]+",
                    line,
                )
            ),
            "inconsistent correlation view or shift",
        )
    footer = [] if tracking else ["FORMATTED new file opened: coarse.prexf"]
    require(
        views[40:] == [*footer, "PROGRAM EXECUTED TO END."],
        "incomplete correlation report",
    )


def reported_directory(
    logs: dict[str, str], attempt: str, directory: str | None
) -> Path | None:
    """Only compare strings from the original run. Never visit a historic path."""
    absolute = any(
        re.match(r"\s*FORMATTED +ro +file opened: +/", logs[k])
        for k in ("pre.log", "newstack.log")
    )
    if not absolute:
        return None
    if not isinstance(directory, str):
        raise ValueError("missing original Newstack working directory")
    parent = Path(directory)
    require(
        parent.is_absolute()
        and parent.parts[-2:] == ("runs", attempt)
        and ".." not in parent.parts
        and str(parent) == directory,
        "invalid original Newstack working directory",
    )
    return parent


def check_messages(
    logs: dict[str, str],
    folder: Path,
    attempt: str,
    raw: Pixels,
    pre: Pixels,
    pixels: Pixels,
    directory: Path | None,
) -> None:
    with mrcfile.open(folder / "pre.mrc", header_only=True) as f:
        second = " ".join(bytes(f.header.label[1]).decode("ascii").split())
    _correlation_log(logs["coarse.log"], attempt, raw, None)
    _correlation_log(logs["patches.log"], attempt, pre, second)
    for name, expected in (
        ("chop.log", "Number of contours in selected objects changed from 24 to 24"),
        (
            "points.log",
            "FORMATTED new file opened: tracks.txt 984 points output to file",
        ),
        (
            "shifts.log",
            "FORMATTED old file opened: coarse.prexf FORMATTED new file opened: coarse.xg",
        ),
        (
            "product.log",
            "FORMATTED ro file opened: coarse.xg FORMATTED ro file opened: fit.xf "
            "41 transforms in first file 41 transforms in second file FORMATTED new file opened: total.xf 41 new transforms written",
        ),
    ):
        require(" ".join(logs[name].split()) == expected, f"unexpected {name}")
    alignment.check_stack_report(
        logs["pre.log"], attempt, directory, raw, pre, measured=True, coarse=True
    )
    alignment.check_stack_report(
        logs["newstack.log"], attempt, directory, raw, pixels, measured=True
    )


def _measured(
    stage: Stage, source: Series, stack: Pixels, raw: Pixels, pre: Pixels, log: str
) -> tuple[Series, Record]:
    tilt = np.array([v.nominal_deg for v in source.views], dtype=np.float64)
    transforms, result = patches.geometry(stage.folder, tilt, log)
    result["correlation"] = patches.correlation(
        stage.folder, tilt, stage.files["coarse.log"].read_text()
    )
    coarse, _ = patches.coarse_transforms(stage.folder)
    result["prealignment"] = patches.sample_check(raw, pre, coarse, coarse=True)
    result["reslicing"] = patches.sample_check(raw, stack, transforms)
    result["ctf_angle_rule"] = (
        "Input astigmatism angle plus forward XF rotation, modulo 180 degrees. Metadata only."
    )
    result["physical_hand"] = None
    proof = stage.record("geometry.json", result)

    def asset(role: str) -> Asset:
        return Asset(path=role, sha256=digest(stage.files[role]))

    fit = Fit(
        model="global-rigid-fixed-tilts",
        axis_deg=result["axis_deg"],
        method="robust patch tracking",
        producer="IMOD 5.1.12",
        observations=result["observations"],
        mean_residual_nm=result["native_mean_nm"],
        tracks=asset("tracks.txt"),
        transforms=asset("total.xf"),
        diagnostics=proof,
    )
    views = []
    for view, xf, pixels in zip(source.views, transforms, stack, strict=True):
        require(
            view.ctf is not None and view.transform is None and view.exclusion is None,
            "ambiguous measured correction history",
        )
        assert view.ctf is not None
        angle = math.degrees(math.atan2(xf.matrix[2], xf.matrix[0]))
        ctf = view.ctf.model_copy(
            update={"astigmatism_deg": (view.ctf.astigmatism_deg + angle) % 180}
        )
        views.append(
            view.model_copy(
                update={
                    "transform": xf,
                    "plane_sha256": fingerprint(pixels),
                    "ctf": ctf,
                }
            )
        )
    measured = source.model_copy(
        update={
            "applied": (*source.applied, "alignment"),
            "fit": fit,
            "stack_xy": (348, 474),
            "stack": stage.image("aligned.mrc", stack, stack=True),
            "views": tuple(views),
            "provenance": (
                *source.provenance,
                source.stack,
                asset("fit.in"),
                asset("fit.xf"),
                asset("coarse.xg"),
                asset("angles.tlt"),
                asset("fit.resid"),
                asset("fit.xyz"),
                asset("fit.log"),
                asset("registered.mrc"),
            ),
        }
    )
    return Series.model_validate(measured), result


def run(stage: Stage, parent: Record, source: Series, raw: Pixels) -> Product:
    stage.write("angles.tlt", angles(source))
    stage.write("fit.in", FIT)
    logs = stage.perform(STEPS[:1])
    _correlation_log(logs["coarse.log"], stage.ctx.attempt, raw, None)
    patches.correlation(
        stage.folder,
        np.array([v.nominal_deg for v in source.views]),
        logs["coarse.log"],
    )
    logs.update(stage.perform(STEPS[1:]))
    pre = read_mrc(stage.folder / "pre.mrc", (41, 324, 454), native="aligned")
    alignment.check_stats(stage.files["pre.mrc"], pre)
    pixels = read_mrc(stage.folder / "registered.mrc", (41, 474, 348), native="aligned")
    alignment.check_stats(stage.files["registered.mrc"], pixels)
    directory = reported_directory(logs, stage.ctx.attempt, str(stage.folder))
    check_messages(logs, stage.folder, stage.ctx.attempt, raw, pre, pixels, directory)
    measured, report = _measured(stage, source, pixels, raw, pre, logs["fit.log"])
    # Resolve every evidence path in the record to a local or inherited role.
    local: dict[str, str] = {}
    inherited: dict[str, str] = {}
    for item in measured.assets():
        if item.path in parent["metadata"]["assets"]:
            role = parent["metadata"]["assets"][item.path]
            require(
                parent["digests"][role] == item.sha256, "mismatched source evidence"
            )
            inherited[item.path] = role
        else:
            require(
                item.path in stage.files
                and digest(stage.files[item.path]) == item.sha256,
                "mismatched fit evidence",
            )
            local[item.path] = item.path
    stage.record("record.json", measured.model_dump(mode="json"))
    metadata = {
        **imports.series_summary(measured),
        "prepared_xy": list(measured.prepared_xy),
        "source_profile": measured.profile,
        "native_profile": ts1.ALIGNED_PROFILE,
        "verified_by": catalog.INTAKE,
        "native_checks": catalog.PROCESSING,
        "reported_xf_directory": str(directory) if directory is not None else None,
        "assets": local,
        "inherited_assets": {"revision": parent["revision"], "roles": inherited},
        "source_record_sha256": parent["record_sha256"],
        "volumes": [],
        "validation": report,
        "conversion": [
            "IMOD global fine after coarse, applied once to 454 × 324 prepared pixels",
            "Newstack 348 × 474, zero fill, inner taper 8, canonical stack header, same float32 samples",
        ],
        "eligibility": {
            "reconstruct": ts1.READERS,
            "align": "already aligned",
            "exclude": "available",
            "collect": "available",
            "extract-volume": "no associated volumes",
        },
    }
    return stage.complete("measured-alignment", metadata)
