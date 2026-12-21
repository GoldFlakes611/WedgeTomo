"""Create miniature synthetic files for metadata, import and transfer exercises."""

import argparse
import hashlib
import json
from pathlib import Path

import mrcfile
import numpy as np


def write(folder, name, data, *, stack=False):
    with mrcfile.new(folder / name, data=np.asarray(data, dtype="<f4")) as f:
        if stack:
            f.set_image_stack()
        f.voxel_size = 2.5
        f.header.label[:] = b""
        f.header.nlabl = 0
    return asset(folder, name)


def asset(folder, name):
    return {
        "path": name,
        "sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest(),
    }


def build_series(folder, series, *, aligned=False):
    folder.mkdir()
    xyz = np.arange(4 * 7 * 9, dtype="<f4").reshape(4, 7, 9)
    if series == "B":
        xyz = xyz[:, ::-1].copy() + 0.125
    identities = [("v4", 4, -23.0), ("v2", 2, -23.0), ("v1", 1, 2.0), ("v3", 3, 49.0)]
    (folder / "notes.txt").write_text(
        "Synthetic metadata exercise only. 2.5 Å/px, single frame, zero axis.\n"
        + json.dumps(identities)
        + "\n"
    )
    note = asset(folder, "notes.txt")
    cal = dict(
        angpix=2.5, origin="measured", evidence=note, prior_angpix=None, reason=None
    )
    rows = []
    for index, (name, acq, angle) in enumerate(identities):
        raw = write(folder, name + ".mrc", xyz[index])
        rows.append(
            dict(
                id=name,
                acquisition=acq,
                section=index,
                movie=raw,
                frames=1,
                nominal_deg=angle,
                effective_deg=angle,
                pre_exposure_e_A2=None,
                dose_evidence=None,
                ctf=None,
                exclusion=None,
                plane_sha256=hashlib.sha256(xyz[index].tobytes()).hexdigest(),
                transform={"matrix": [1, 0, 0, 1], "shift_px": [0, 0]}
                if aligned
                else None,
            )
        )
    stack = write(folder, "stack.mrc", xyz, stack=True)
    volumes = []
    if aligned:
        for i in range(2):
            name = f"branch{i}.mrc"
            volumes.append(
                dict(
                    file=write(folder, name, xyz * (i + 2)),
                    shape_xyz=[9, 7, 4],
                    angpix=2.5,
                    producer="synthetic fixture",
                    weighting=f"test branch {i}",
                    stack_sha256=stack["sha256"],
                    included_ids=[r["id"] for r in rows],
                )
            )
    data = dict(
        profile="wedge.measured/1",
        series_id=series,
        acquisition=dict(
            detector_xy=[9, 7],
            sampling=cal,
            voltage_kv=None,
            nominal_axis_deg=0.0,
            metadata=note,
        ),
        coordinates="right-handed-xyz-centered",
        defocus_hand=None,
        physical_hand=None,
        binning=1,
        binned_angpix=2.5,
        sampling=cal,
        prepared_xy=[9, 7],
        stack_xy=[9, 7],
        stack=stack,
        gain=None,
        motion=None,
        applied=["alignment"] if aligned else [],
        dose_weighted=False,
        ctf_corrected=False,
        fit=dict(
            model="global-rigid-fixed-tilts",
            axis_deg=0,
            method="identity",
            producer="synthetic fixture",
            observations=4,
            mean_residual_nm=0.0,
            tracks=note,
            transforms=note,
            diagnostics=note,
        )
        if aligned
        else None,
        views=rows,
        volumes=volumes,
        provenance=[note],
    )
    (folder / "series.json").write_text(json.dumps(data, indent=2) + "\n")


def acquisition_fixture(root):
    """Independent metadata fixture, two frames per view with zero frame shifts."""
    from PIL import Image

    base = root / "raw"
    for part in ("metadata", "frames", "gain"):
        (base / part).mkdir(parents=True)
    names = [("v04", 4, -23.0), ("v02", 2, -23.0), ("v01", 1, 2.0), ("v03", 3, 49.0)]
    header = "PixelSpacing = 2.5\nVoltage = 200\nImageFile = toy.mrc\nImageSize = 9 7\nDataMode = 1\n"
    header += "[T = SerialEM: synthetic metadata exercise]\n[T = Tilt axis angle = 0.0, binning = 1]\n"
    frames = []
    originals = []
    for i, (identifier, order, angle) in enumerate(names):
        name = identifier + ".tif"
        header += f"""[ZValue = {i}]
Binning = 1
PixelSpacing = 2.5
TiltAngle = {angle}
RotationAngle = 90.0
DateTime = 18-Dec-26  11:05:{order:02}
NumSubFrames = 2
ExposureDose = 0
PriorRecordDose = 0
FrameDosesAndNumber = 0 2
SubFramePath = X:\\scope\\{name}
"""
        pixels = np.arange(63, dtype=np.uint8).reshape(7, 9) + i
        first, second = Image.fromarray(pixels), Image.fromarray(pixels[:, ::-1])
        first.save(
            base / "frames" / name,
            save_all=True,
            append_images=[second],
            compression="tiff_lzw",
        )
        originals.append(asset(root, "raw/frames/" + name))
        frames.append((pixels + pixels[:, ::-1]).astype("<f4")[::-1])
    (base / "metadata/toy.mrc.mdoc").write_text(header)
    md = asset(root, "raw/metadata/toy.mrc.mdoc")
    gain = write(root, "raw/gain/gain_ref.mrc", np.ones((7, 9)))
    evidence = "Synthetic detector pixels. Identity gain, motion shifts exactly zero. Sum frames and reverse rows for +Y.\n"
    (root / "preparation.txt").write_text(evidence)
    proof = asset(root, "preparation.txt")
    series = json.loads((root / "A/series.json").read_text())
    series.update(
        series_id="toy",
        applied=["gain", "motion"],
        gain=gain,
        motion=proof,
        provenance=[proof],
        stack=write(root, "prepared.mrc", np.stack(frames), stack=True),
    )
    series["acquisition"].update(metadata=md, voltage_kv=200)
    for cal in (series["sampling"], series["acquisition"]["sampling"]):
        cal["evidence"] = md
    for i, view in enumerate(series["views"]):
        view.update(
            id=names[i][0],
            frames=2,
            movie=originals[i],
            plane_sha256=hashlib.sha256(frames[i].tobytes()).hexdigest(),
        )
    (root / "prepared.json").write_text(json.dumps(series, indent=2) + "\n")


def generate(dest):
    dest.mkdir()
    build_series(dest / "A", "A")
    build_series(dest / "B", "B")
    build_series(dest / "aligned", "A", aligned=True)
    acquisition_fixture(dest)
    pixels = np.arange(3 * 4 * 5).reshape(3, 4, 5)
    write(dest, "reference.mrc", pixels)
    write(dest, "mask.mrc", pixels > 20)
    write(dest, "soft.mrc", pixels / pixels.max())
    write(dest, "tomogram.mrc", np.arange(7 * 8 * 9).reshape(7, 8, 9))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    generate(parser.parse_args().destination)
