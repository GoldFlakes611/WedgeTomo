"""Independent tiny tilted images. Retain non-storage order and a repeated angle."""

import hashlib
import json
import shutil

import mrcfile
import numpy as np

PITCH = 1.75
XY = (12, 10)
IDS = ("plus", "minus", "repeat", "center")
INCLUDED = ("plus", "minus", "center")
ANGLES = (17.5, -32.0, 17.5, 0.0)
ORDER = (3, 1, 2, 4)
DOSE = (1.0, 1.25, 1.5, 1.75)
SHIFTS = ((0.375, -0.5), (-0.75, 0.125), (1.0, 1.0), (0.25, -0.25))


def assert_intake_previews(project, cli, service):
    """Compare estimates and decisions exactly, checking each live space reading."""
    # Other writers can change the free space between two independent calls.
    total = shutil.disk_usage(project).total
    for preview in (cli, service):
        cost = preview["storage"]
        free = cost["free_bytes"]
        needed = cost["peak_growth_bytes"] + cost["reserve_bytes"]
        assert type(free) is int and needed <= free <= total
        assert cost["shortfall_bytes"] == 0
    assert cli == {
        **service,
        "storage": {**service["storage"], "free_bytes": cli["storage"]["free_bytes"]},
    }


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def asset(path):
    return dict(path=path.name, sha256=sha(path.read_bytes()))


def mrc(path, pixels, volume=False):
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(np.asarray(pixels, dtype="<f4"))
        if pixels.ndim == 3:
            if volume:
                f.set_volume()
            else:
                f.set_image_stack()
        f.voxel_size = PITCH
    return asset(path)


def frame(i, t):
    y, x = np.indices(XY[::-1])
    return (3 + x * 17 + y * 29 + 4 * i * x * y + 7 * t * (2 + x) + 20 * i).astype(
        "<u2"
    )


def projection(i):
    return (frame(i, 2) * 1.375 + i * 0.125).astype("<f4")


def gain():
    x, y = np.indices(XY)
    return (1 + (0.01 * x * x + 0.015 * y)).astype("<f4")


def document(path, kind="movies", *, tiff=False, linked=False):
    path.mkdir(exist_ok=True)

    def series(k):
        data = {
            "kind": k,
            "pitch_A": PITCH,
            "xy": list(XY),
            "sampling_note": "calibrated pitch",
            "axis_deg": 0.0,
            "optics": {"voltage_kV": 300.0, "cs_mm": 2.7, "amplitude_contrast": 0.08},
            "views": [
                dict(
                    id=name,
                    acquisition=ORDER[i],
                    section=i,
                    tilt_deg=ANGLES[i],
                    exclusion="poor contrast" if i == 2 else None,
                    prior_e_A2=sum(DOSE[: ORDER[i] - 1]),
                    exposure_e_A2=DOSE[ORDER[i] - 1],
                )
                for i, name in enumerate(IDS)
            ],
            "encoding": "mrc2014-f32",
        }
        if k == "movies":
            if tiff:
                data["encoding"] = "tiff-lzw-u16"
            data["movies"] = []
            for i, uid in enumerate(IDS):
                cube = np.stack([frame(i, t) for t in range(3)])
                if tiff:
                    import tifffile

                    target = path / f"{uid}.tif"
                    tifffile.imwrite(
                        target,
                        cube,
                        photometric="minisblack",
                        compression="lzw",
                        predictor=True,
                        rowsperstrip=4,
                        metadata=None,
                    )
                    file = asset(target)
                else:
                    file = mrc(path / f"{uid}.mrc", cube)
                data["movies"].append(
                    dict(
                        view=uid,
                        frames=3,
                        file=file,
                        doses_e_A2=[0.25, 0.5, DOSE[ORDER[i] - 1] - 0.75],
                    )
                )
            g = gain()
            data["gain"] = dict(
                file=mrc(path / "detector.mrc", g),
                operation="divide" if tiff else "multiply",
                transpose=True,
                flip_x=True,
                flip_y=False,
                oriented_sha256=sha(g[::-1, :].T.tobytes()),
            )
        else:
            data.update(
                state="motion-corrected-unweighted-no-ctf",
                gain_applied=True,
                preparation="independent corrected projections",
            )
            ledger = [
                dict(view=name, sha256=sha(projection(i).tobytes()))
                for i, name in enumerate(IDS)
            ]
            if k == "views":
                data["images"] = [
                    dict(
                        view=row["view"],
                        plane_sha256=row["sha256"],
                        file=mrc(path / (row["view"] + ".mrc"), projection(i)),
                    )
                    for i, row in enumerate(ledger)
                ]
            else:
                data.update(
                    file=mrc(
                        path / f"{k}.mrc",
                        np.stack([projection(i) for i in range(len(IDS))]),
                    ),
                    planes=ledger,
                )
                if k == "fitted":
                    data.update(
                        direction="source-to-aligned-centered-px",
                        source_sha256=data["file"]["sha256"],
                        producer="manual",
                        target_xy=[13, 9],
                        transforms=[
                            dict(
                                view=uid,
                                rigid=dict(
                                    matrix=[1.0, 0.0, 0.0, 1.0],
                                    shift_px=list(SHIFTS[i]),
                                ),
                            )
                            for i, uid in enumerate(IDS)
                        ],
                    )
                if k == "resampled":
                    data.update(
                        frame="aligned-y-axis", producer="external interpolation"
                    )
        return data

    if kind == "volume":
        imgs = series("resampled") if linked else None
        volume = np.stack([projection(i) for i in range(5)])
        source = dict(
            kind=kind,
            file=mrc(path / "volume.mrc", volume, volume=True),
            shape_xyz=[*XY, 5],
            pitch_A=PITCH,
            axes="XYZ",
            projections=imgs,
            parent_sha256=imgs["file"]["sha256"] if imgs else None,
            included=list(INCLUDED) if linked else [],
        )
    else:
        source = series(kind)
    return {"format": "wedge.intake/1", "series": "setB", "source": source}


def write(path, doc):
    file = path / "exposure ledger.json"
    file.write_text(json.dumps(doc, indent=2))
    return file
