"""Prepare one reproducible center window of EMPIAR-11198 L1T1 from the deposit.

The input argument is the data/dataset_1/frames directory. This script never
reads producer fits, applies gain to the frames or changes the source files.
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path, PureWindowsPath
from xml.etree import ElementTree as ET

import mrcfile
import numpy as np
import tifffile

PITCH = 4.265
HEIGHT, WIDTH = 3838, 3710
X, Y = (WIDTH - 512) // 2, (HEIGHT - 512) // 2
# SHA-256 of sorted "digest  relative-name\n" rows for 54 raw movies,
# the gain, MDOC, previous.settings and TOMOSTAR. Excludes prior fits.
RECEIPT = "d47ae6fe71b6892cc3b0dda2ce30122da9fd54fa518fab4f598becfe74a819e2"


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def asset(path):
    return dict(path=path.name, sha256=digest(path))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def window(array):
    """Forward (+90°) rotation of the centered native samples, X toward Y."""
    expect(
        array.shape == (HEIGHT, WIDTH),
        "expected raw detector size, not the narrower MDOC sum",
    )
    crop = array[Y : Y + 512, X : X + 512]
    return np.ascontiguousarray(np.rot90(crop, k=-1))


def frames(path, dest):
    with tifffile.TiffFile(path) as data:
        expect(len(data.pages) == 10, "expected 10 frames per exposure")
        planes = []
        for page in data.pages:
            expect(
                page.dtype == np.dtype("<u2") and page.tags.valueof(274, 1) == 1,
                "expected original uint16 coordinates",
            )
            planes.append(window(page.asarray(maxworkers=1)))
    tifffile.imwrite(
        dest,
        np.stack(planes),
        photometric="minisblack",
        compression="lzw",
        predictor=True,
        rowsperstrip=64,
        metadata=None,
        maxworkers=1,
    )
    with tifffile.TiffFile(dest) as saved:
        for p, plane in zip(saved.pages, planes, strict=True):
            expect(
                np.array_equal(p.asarray(maxworkers=1), plane), "lossy movie conversion"
            )
    return asset(dest)


def prepare(folder, out):
    original = sorted(
        [
            *folder.glob("*.tif"),
            *folder.glob("gain*.mrc"),
            *folder.glob("*.tomostar"),
            *folder.glob("mdocs/*.mdoc"),
            folder / "previous.settings",
        ]
    )
    checksums = {p.relative_to(folder).as_posix(): digest(p) for p in original}
    observed = "".join(f"{sha}  {name}\n" for name, sha in sorted(checksums.items()))
    expect(
        hashlib.sha256(observed.encode()).hexdigest() == RECEIPT,
        "expected the original 58 EMPIAR-11198 L1T1 acquisition files",
    )
    (mdoc,) = folder.glob("mdocs/*.mdoc")
    (star,) = folder.glob("*.tomostar")
    (gain,) = folder.glob("gain*.mrc")
    parts = mdoc.read_text().split("[ZValue = ")
    tilts = [r.split() for r in star.read_text().splitlines() if ".tif" in r]
    expect(
        len(parts) - 1 == len(tilts) == 54
        and "ImageSize = 3708 3838" in parts[0]
        and "Tilt axis angle = -93.1" in parts[0],
        "unexpected tilt table",
    )
    settings = ET.parse(folder / "previous.settings").find("CTF")
    optics = {p.get("Name"): p.get("Value") for p in settings}
    expect(
        [float(optics[x]) for x in ("Voltage", "Cs", "Amplitude")] == [300, 2.7, 0.1],
        "unexpected microscope settings",
    )
    out.mkdir()
    with mrcfile.mmap(gain) as raw:
        expect(
            abs(float(raw.voxel_size.x) - 4.2517) < 1e-6,
            "unexpected calibration reference",
        )
        corrected = window(raw.data.T[::-1, ::-1])
        expect(np.isfinite(corrected).all() and corrected.min() > 0, "invalid gain")
        with mrcfile.new(out / "gain.mrc") as f:
            f.set_data(corrected)
            f.voxel_size = PITCH
    oriented = hashlib.sha256(corrected.tobytes()).hexdigest()
    views = []
    movies = []
    ledger = []
    times = {}
    for i, (block, nominal) in enumerate(zip(parts[1:], tilts, strict=True)):
        tags = dict(row.split(" = ", 1) for row in block.splitlines() if " = " in row)
        name = PureWindowsPath(tags["SubFramePath"]).name
        rank = 1 + int(name.split("_")[-2])
        key = f"M{rank - 1:03}"
        stamp = datetime.strptime(tags["DateTime"], "%d-%b-%y  %H:%M:%S").isoformat()
        theta = -54 + 2 * i
        measured = float(tags["TiltAngle"])
        expect(
            name == nominal[0]
            and name in checksums
            and int(block.partition("]")[0]) == i
            and -float(nominal[1]) == theta
            and abs(theta - measured) < 0.02
            and rank not in times
            and float(tags["PixelSpacing"]) == PITCH
            and int(tags["NumSubFrames"]) == 10
            and float(tags["ExposureDose"]) == float(tags["PriorRecordDose"]) == 0,
            f"conflicting acquisition data at section {i}",
        )
        times[rank] = stamp
        result = frames(folder / name, out / f"{key}.tif")
        ledger.append(
            dict(
                view=key,
                original=name,
                section=i,
                acquisition=rank,
                measured_deg=measured,
                nominal_deg=theta,
                original_tomostar=nominal,
                acquired_local=stamp,
                derived=result,
            )
        )
        views.append(
            dict(
                id=key,
                acquisition=rank,
                section=i,
                tilt_deg=theta,
                exclusion=None,
                prior_e_A2=2.19 * (rank - 1),
                exposure_e_A2=2.19,
                acquired_local=stamp,
            )
        )
        movies.append(dict(view=key, file=result, frames=10, uniform_e_A2=0.219))
        print(i, key, theta, measured, stamp, result["sha256"], flush=True)
    expect(
        len(set(times.values())) == 54
        and sorted(times, key=times.get) == list(range(1, 55)),
        "ambiguous chronological order",
    )
    receipt = out / "acquisition.json"
    write(
        receipt,
        dict(
            deposit="EMPIAR-11198 dataset_1 L1T1",
            source_sha256=checksums,
            detector_xy=[WIDTH, HEIGHT],
            mdoc_sum_xy=[3708, 3838],
            gain_header_A=4.2517,
            pitch_A=PITCH,
            mdoc_tilt_axis_deg=-93.1,
            axis_deg=-3.1,
            crop_origin_xy=[X, Y],
            mapping="raw(x,y) = (1599+v,2174-u) for window column u, row v",
            gain="Transpose and reverse both detector directions before cropping and rotating.",
            prior="MDOC prior and dose are zero. Use 2.19 e⁻/Å² per tilt from the deposit with uniform frames.",
            views=ledger,
        ),
    )
    source = dict(
        kind="movies",
        xy=[512, 512],
        pitch_A=PITCH,
        encoding="tiff-lzw-u16",
        axis_deg=-3.1,
        sampling_note="EMPIAR-11198 L1T1, MDOC pitch. Window to raw (1599+v,2174-u), nominal tilts opposite Warp. Gain transposed and reversed on both axes before crop, pitch from 4.2517. Deposit 2.19 per tilt, equal frames. MDOC dose zero. acquisition.json SHA256 "
        + digest(receipt),
        optics=dict(voltage_kV=300.0, cs_mm=2.7, amplitude_contrast=0.1),
        gain=dict(
            file=asset(out / "gain.mrc"),
            operation="multiply",
            transpose=False,
            flip_x=False,
            flip_y=False,
            oriented_sha256=oriented,
        ),
        views=views,
        movies=movies,
    )
    write(
        out / "source.json", dict(format="wedge.intake/1", series="L1T1", source=source)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path, help="new directory")
    args = parser.parse_args()
    prepare(args.frames, args.output)
