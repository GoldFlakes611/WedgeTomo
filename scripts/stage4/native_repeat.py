"""Repeat the fixed CPU reconstructions directly from a mixed demo's aligned planes."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import mrcfile
import numpy as np

from wedgetomo import metadata, storage
from wedgetomo.geometry import require

TILT = """InputProjections stack.mrc
OutputFile direct.mrc
IMAGEBINNED 1
TILTFILE direct.tlt
THICKNESS 128
RADIAL .35 .035
FalloffIsTrueSigma 1
XAXISTILT 0
PERPENDICULAR
MODE 2
FULLIMAGE 512 512
SUBSETSTART 0 0
SHIFT 0 0
AdjustOrigin 1
COSINTERP 0
"""


def command(work, args, stdin=None):
    executable = shutil.which(args[0])
    require(executable is not None, f"missing {args[0]}")
    result = subprocess.run(
        args, input=stdin, cwd=work, capture_output=True, text=True, timeout=900
    )
    require(
        result.returncode == 0,
        f"{args[0]} failed: {result.stderr[-500:]} {result.stdout[-500:]}",
    )
    return dict(
        argv=args,
        sha256=storage.digest(Path(executable)),
        stdout=result.stdout,
        stderr=result.stderr,
    )


def repeat(work, source, series, angles, pitch, relion):
    shutil.copyfile(source, work / "stack.mrc")
    np.savetxt(work / "direct.tlt", angles, fmt="%.12f")
    report = {
        "series": series,
        "source": storage.digest(source),
        "tilt": command(work, ["tilt", "-StandardInput"], TILT),
    }
    lookup = {v.id: v for v in relion.views}
    rows = []
    with mrcfile.mmap(source) as f:
        for i, (plane, uid) in enumerate(zip(f.data, relion.included, strict=True)):
            name = f"view{i:04}.mrc"
            with mrcfile.new(work / name) as image:
                image.set_data(plane.copy())
                image.voxel_size = pitch
            v = lookup[uid]
            rows.append(
                f"{name} {v.prior_e_A2:.15g} 0 0 0 0 {angles[i]:.15g} 0 {-pitch / 2:.15g} {-pitch / 2:.15g}"
            )
    optics = relion.optics

    def star(name, labels, lines):
        return (
            f"data_{name}\n\nloop_\n"
            + "".join(f"_rln{k}\n" for k in labels.split())
            + "\n".join(lines)
            + "\n\n"
        )

    (work / "views.star").write_text(
        star(
            "S4",
            "MicrographName MicrographPreExposure DefocusU DefocusV DefocusAngle TomoXTilt TomoYTilt TomoZRot TomoXShiftAngst TomoYShiftAngst",
            rows,
        )
    )
    (work / "global.star").write_text(
        star(
            "global",
            "TomoName TomoTiltSeriesStarFile TomoTiltSeriesPixelSize TomoHand Voltage SphericalAberration AmplitudeContrast",
            [f"S4 views.star {pitch:.15g} 0 300 2.7 {optics.amplitude_contrast}"],
        )
    )
    report["relion"] = command(
        work,
        "relion_tomo_reconstruct_tomogram --t global.star --tn S4 --o ./ --w 512 --h 512 --d 128 --x0 0.5 --y0 0.5 --z0 0.5 --j 1 --no_weight".split(),
    )
    return report


def check(folder):
    root = folder / "project"
    summary = json.loads((folder / "summary.json").read_text())
    reports = []
    for series in summary["fits"]:
        with storage.transaction(root, reading=True) as db:
            parent = metadata.load(db, summary["pins"]["aligned"], series).members[
                series
            ]
            members = {
                k: metadata.load(db, r, series).members[series]
                for k, r in summary["volumes"].items()
            }
        views = {v.id: v for v in parent.views}
        angles = [views[k].effective_deg for k in parent.included]
        source = root / parent.resources()[parent.aligned].path
        with tempfile.TemporaryDirectory() as scratch:
            work = Path(scratch)
            result = repeat(
                work, source, series, angles, parent.frame.angpix, members["relion"]
            )
            for key, raw, direct in (
                ("cpu", "tilt-raw.mrc", "direct.mrc"),
                ("relion", "relion-raw.mrc", "tomograms/rec_S4.mrc"),
            ):
                with (
                    mrcfile.mmap(root / members[key].resources()[raw].path) as a,
                    mrcfile.mmap(work / direct) as b,
                ):
                    require(
                        a.data.shape == b.data.shape and np.array_equal(a.data, b.data),
                        f"{key} direct density mismatch for {series}",
                    )
                    result[key + "_identical_voxels"] = int(a.data.size)
            reports.append(result)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(check(parser.parse_args().folder), indent=2, allow_nan=False))
