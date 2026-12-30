"""Write 21 synthetic RELION projections and two parameter files in a new directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import mrcfile
import numpy as np

from wedgetomo import relion_star, storage

SERIES = "WT_seriesA"
SIZE, PITCH_A = 160, 4
TILTS = [0] + [sign * a for a in range(6, 61, 6) for sign in (-1, 1)]
# X, Y, Z from the specimen centre in pixels, dark contrast, Gaussian width.
MARKERS = (
    (-31, -17, 9, 36, 1.7),
    (24, -15, -13, 31, 2.1),
    (14, 30, 17, 28, 2.4),
    (-18, 24, -15, 24, 1.9),
)


def drift(i: int) -> tuple[int, float]:
    """Detector translations in angstroms before the STAR origin adjustment."""
    return (i * 3) % 7 - 3, ((i * 7) % 9 - 4) / 2


def projections(folder: Path) -> list[str]:
    """Render frames in acquisition order and retain only unweighted sums."""
    rng = np.random.Generator(np.random.PCG64(601205))
    yy, xx = np.indices((SIZE, SIZE), dtype=np.float64)
    centre = (SIZE - 1) / 2
    digests = []
    for i, tilt in enumerate(TILTS):
        dx, dy = drift(i)
        a, b, c = map(math.radians, (1.5, tilt, 13))
        image = 64 + (xx - yy * 0.375) / SIZE
        for x0, y0, z0, peak, width in MARKERS:
            # Rotate around X, then Y, then Z. Positive detector Y follows rows.
            y = y0 * math.cos(a) - z0 * math.sin(a)
            z = y0 * math.sin(a) + z0 * math.cos(a)
            x = x0 * math.cos(b) + z * math.sin(b)
            u = x * math.cos(c) - y * math.sin(c) + centre + dx / PITCH_A
            v = x * math.sin(c) + y * math.cos(c) + centre + dy / PITCH_A
            image -= peak * np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * width**2))
        frames = (image + rng.normal(0, 0.5, (8, SIZE, SIZE))).astype("<f4")
        for name, subset in (
            ("full", frames),
            ("even", frames[::2]),
            ("odd", frames[1::2]),
        ):
            plane = subset.sum(axis=0, dtype=np.float64).astype("<f4")
            with mrcfile.new(folder / name / f"{SERIES}_{i:02}.mrc") as f:
                f.set_data(plane)
                f.voxel_size = PITCH_A
                f.update_header_stats()
                f.header.label[:] = b""  # Remove the writer's timestamp.
                f.header.nlabl = 0
            if name == "full":
                digests.append(hashlib.sha256(plane.tobytes()).hexdigest())
    return digests


def write_json(folder: Path, name: str, data: object) -> None:
    with (folder / name).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(folder: Path) -> Path:
    folder.mkdir()
    for kind in ("full", "even", "odd"):
        (folder / kind).mkdir()
    hashes = projections(folder)
    header: dict[str, str | int | float] = dict(
        TomoName=SERIES,
        Voltage=300,
        SphericalAberration=2.7,
        AmplitudeContrast=0.07,
        MicrographOriginalPixelSize=PITCH_A,
        OpticsGroupName="WC",
        TomoHand=1,
        TomoTiltSeriesStarFile="views.star",
        TomoTiltSeriesPixelSize=PITCH_A,
    )
    (folder / "global.star").write_bytes(relion_star.encode("global", [header]))

    def asset(name: str) -> dict[str, str]:
        return dict(path=name, sha256=storage.digest(folder / name))

    ids: list[str] = []
    images: list[dict[str, object]] = []
    views: list[dict[str, object]] = []
    halves: list[dict[str, str]] = []
    rows: list[dict[str, str | float | int]] = []
    # Ledger sections and STAR rows follow tilt order. Dose follows acquisition.
    for section, i in enumerate(sorted(range(len(TILTS)), key=TILTS.__getitem__)):
        uid = f"{SERIES}_{i:02}"
        full, even, odd = (f"{kind}/{uid}.mrc" for kind in ("full", "even", "odd"))
        ids.append(uid)
        images.append(dict(view=uid, file=asset(full), plane_sha256=hashes[i]))
        halves.extend((asset(even), asset(odd)))
        views.append(
            dict(
                id=uid,
                section=section,
                acquisition=i + 1,
                tilt_deg=TILTS[i],
                prior_e_A2=2 * i,
                exposure_e_A2=2,
                exclusion=None,
            )
        )
        dx, dy = drift(i)
        mean = 20500 + 50 * i
        # RELION measures offsets from SIZE / 2. Shift both axes by minus half a pixel.
        rows.append(
            dict(
                TomoNominalStageTiltAngle=TILTS[i],
                TomoNominalTiltAxisAngle=13,
                MicrographPreExposure=2 * i,
                TomoNominalDefocus=-mean / 10000,
                MicrographName=full,
                MicrographNameEven=even,
                MicrographNameOdd=odd,
                DefocusU=mean + 2000,
                DefocusV=mean - 2000,
                DefocusAngle=27,
                PhaseShift=19,
                TomoXTilt=1.5,
                TomoYTilt=TILTS[i],
                TomoZRot=13,
                TomoXShiftAngst=dx - PITCH_A // 2,
                TomoYShiftAngst=dy - PITCH_A // 2,
            )
        )
    (folder / "views.star").write_bytes(relion_star.encode(SERIES, rows))
    source = dict(
        kind="views",
        encoding="mrc2014-f32",
        xy=[SIZE, SIZE],
        pitch_A=PITCH_A,
        axis_deg=13,
        preparation="Static synthetic full sums of eight unweighted frames with zero motion and no gain.",
        sampling_note="4 Å calibrated synthetic detector",
        gain_applied=False,
        state="motion-corrected-unweighted-no-ctf",
        images=images,
        optics=dict(
            voltage_kV=300,
            cs_mm=2.7,
            amplitude_contrast=0.07,
            defocus_hand="positive",
            specimen_hand="unknown",
        ),
        views=views,
    )
    native = dict(
        profile="relion-projections-5.1.1-e7823d2",
        files=[asset("global.star"), asset("views.star"), *halves],
        views=ids,
    )
    write_json(
        folder,
        "source.json",
        dict(format="wedge.intake/2", series=SERIES, source=source, native=native),
    )
    common = dict(x0=0.5, y0=0.5, z0=0.5, no_weight=True)
    write_json(folder, "scalar.json", dict(**common, keep_mean=True))
    write_json(folder, "ctf.json", dict(**common, ctf=True, SNR=6))
    return folder / "source.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        print(prepare(args.directory))
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
