"""Native measured exports from the same immutable global alignment."""

from pathlib import Path

import numpy as np

from . import (
    alignment,
    catalog,
    diagnostics,
    maps,
    measured_density,
    readers,
    reconstruction,
)
from .adapter_io import Stage, Step, angles
from .execution import Product
from .geometry import Pixels, read_mrc, require
from .measured import Series
from .storage import Record, digest

TILT = readers.TILT.replace("160 160", "348 474").replace(
    "THICKNESS 64", "THICKNESS 78"
)
GLOBAL = (
    readers.GLOBAL.split("P1 views.star")[0]
    + "TS_1 views.star 10 -1 300.0 2.47509803666684 0.07\n\n"
)
IMOD = (Step(("tilt", "-StandardInput"), ("volume.mrc",), "tilt.log", "tilt.in"),)
RELION = (
    Step(
        (
            diagnostics.RELION,
            "--t",
            "global.star",
            "--tn",
            "TS_1",
            "--o",
            "./",
            "--w",
            "348",
            "--h",
            "474",
            "--d",
            "78",
            "--x0",
            "0.5",
            "--y0",
            "0.5",
            "--z0",
            "0.5",
            "--j",
            "1",
            "--no_weight",
        ),
        ("tomograms/rec_TS_1.mrc",),
        "relion.log",
    ),
)


def star(series: Series) -> str:
    """All optics are in the aligned frame. No post-export XF is applied."""
    lines = [readers.VIEWS.replace("data_P1", "data_TS_1")]
    for v in series.views:
        ctf = v.ctf
        if ctf is None or v.pre_exposure_e_A2 is None:
            raise ValueError(
                f"RELION requires CTF and dose metadata at {v.id} even with corrections disabled"
            )
        lines.append(
            f"{v.id}.mrc {v.pre_exposure_e_A2} {ctf.defocus_u_A:.8f} {ctf.defocus_v_A:.8f} "
            f"{ctf.astigmatism_deg:.7f} 0 {v.effective_deg:.7f} 0 -5 -5\n"
        )
    return "".join(lines) + "\n"


def views(series: Series) -> list[Record]:
    return [
        {
            "id": v.id,
            "movie": v.movie.path.split("/")[-1],
            "section": v.section,
            "acquisition": v.acquisition,
            "angle_deg": v.effective_deg,
            "sha256": v.plane_sha256,
            "exclusion": v.exclusion,
        }
        for v in series.views
    ]


def export(stage: Stage, engine: str, series: Series, stack: Pixels) -> None:
    stage.write("angles.tlt", angles(series))
    stage.record("views.json", views(series))
    if engine == "imod":
        stage.write("tilt.in", TILT)
    elif engine == "relion":
        stage.write("global.star", GLOBAL)
        stage.write("views.star", star(series))
        for v, plane in zip(series.views, stack, strict=True):
            image = stage.image(f"{v.id}.mrc", plane)
            check = read_mrc(stage.folder / image.path, (1, 474, 348))[0]
            require(
                readers.fingerprint(check) == v.plane_sha256,
                f"RELION plane mismatch {v.id}",
            )
    else:
        raise ValueError("unsupported reader")


def interpret(
    series: Series, engine: str, native: Path, aligned: Path, log: str, attempt: str
) -> tuple[Pixels, str, str]:
    """Read the actual controls and orientation before any canonical conversion."""
    tilt = [v.effective_deg for v in series.views]
    readers.native_log(
        engine,
        log,
        tilt,
        attempt=attempt if engine == "imod" else None,
        measured=True,
    )
    if engine == "imod":
        alignment.check_title(native, attempt, b"TILT:")
        original = read_mrc(native, (474, 78, 348), native="imod")
        alignment.check_stats(native, original)
        reconstruction.check_tilt_report(log, aligned, native)
        volume = original.transpose(1, 0, 2)[::-1]
        rule = "IMOD PERPENDICULAR, native YX sections, transpose row and depth then reverse depth, center XYZ"
        method = "interval-weighted radial ramp, cutoff 0.35 and Gaussian sigma 0.035"
    else:
        require(engine == "relion", "unsupported reader")
        reconstruction.relion_title(native, None)
        volume = read_mrc(native, (78, 474, 348), native="relion")
        alignment.check_stats(native, volume, rms_optional=False)
        rule = "RELION half-pixel XYZ origins and -5 Å detector shifts, preserve native ZYX indices"
        method = "unweighted real-space back-projection"
    return volume, rule, method


def describe(
    series: Series,
    engine: str,
    parent: Record,
    native: Path,
    aligned: Path,
    canonical: Path,
    rule: str,
    method: str,
    report: Record,
) -> Record:
    tilt = [v.effective_deg for v in series.views]
    grid = maps.inspect(canonical, mask=False)
    require(
        grid.grid.shape_xyz == (348, 474, 78) and grid.grid.angpix == 10.0,
        "canonical volume grid changed",
    )
    assert series.fit is not None
    metadata = {
        **grid.model_dump(mode="json"),
        "source_profile": series.profile,
        "series_id": series.series_id,
        "parent": parent["revision"],
        "source_record_sha256": parent["record_sha256"],
        "producer": "IMOD 5.1.12" if engine == "imod" else "RELION 5.1.1 double",
        "weighting": method,
        "conversion": [rule],
        "native_sha256": digest(native),
        "native_checks": catalog.PROCESSING,
        "volume_sha256": digest(canonical),
        "stack_sha256": series.stack.sha256,
        "staged_stack_sha256": digest(aligned),
        "transform_sha256": series.fit.transforms.sha256,
        "ordered_ids": list(series.included),
        "excluded": {},
        "plane_sha256": [v.plane_sha256 for v in series.views],
        "angles_deg": tilt,
        "coordinates": series.coordinates,
        "center_xyz_px": [173.5, 236.5, 38.5],
        "angpix": series.sampling.angpix,
        "physical_hand": None,
        "defocus_hand": None,
        "applied": list(series.applied),
        "ctf_corrected": False,
        "dose_weighted": False,
        "validation": report,
        "eligibility": {
            "link": "available",
            "reconstruct": "use the pinned alignment for a new branch",
        },
    }
    if engine == "relion":
        metadata["reader_hand"] = (
            "-1 is the disabled-CTF reader convention, physical and defocus hands unknown"
        )
    return metadata


def run(
    stage: Stage, parent: Record, series: Series, stack: Pixels, engine: str
) -> Product:
    export(stage, engine, series, stack)
    steps = IMOD if engine == "imod" else RELION
    logs = stage.perform(steps)
    native = stage.folder / steps[0].outputs[0]
    aligned = stage.files["aligned.mrc"]
    volume, rule, method = interpret(
        series, engine, native, aligned, logs[steps[0].log], stage.ctx.attempt
    )
    tilt = [v.effective_deg for v in series.views]
    report = measured_density.validate(
        engine, stack, np.asarray(tilt), volume, stage.ctx.check
    )
    stage.record("density.json", report)
    stage.image(
        "canonical.mrc",
        volume,
        role="volume.mrc",
        label=f"TS_1 | {engine.upper()} | 41 views | XYZ, 10 A | no CTF or dose correction",
    )
    metadata = describe(
        series,
        engine,
        parent,
        native,
        aligned,
        stage.files["volume.mrc"],
        rule,
        method,
        report,
    )
    stage.record(
        "record.json",
        {
            "format": catalog.PROFILE,
            "kind": "tomogram",
            "metadata": metadata,
            "pins": {"alignment": parent["revision"]},
        },
    )
    return stage.complete("tomogram", metadata)
