"""Check the 4 Å demonstration against its withheld truth, without any producers."""

import argparse
import json
import zipfile
from pathlib import Path

import mrcfile
import numpy as np

from wedgetomo import metadata, storage
from wedgetomo.geometry import require


def positions(data, origin, truth):
    """Find a local dark extremum inside each fixed 15³ box. Never register maps."""
    peaks = []
    errors = []
    contrasts = []
    for point in truth:
        center = np.rint(point - origin).astype(int)
        box = data[tuple(slice(i - 7, i + 8) for i in center[::-1])]
        require(box.shape == (15, 15, 15), "landmark outside the volume")
        found = np.array(np.unravel_index(box.argmin(), box.shape))[::-1]
        peaks.append(origin + center + found - 7)
        errors.append(peaks[-1] - point)
        sd = box.std(dtype=float)
        contrasts.append(float((box.mean(dtype=float) - box.min()) / sd) if sd else 0.0)
    sign = np.linalg.det(np.array(peaks[1:]) - peaks[0])
    norm = np.linalg.norm(errors, axis=1)
    return dict(
        passed=bool(
            np.all(np.abs(errors) <= [2.5, 2.5, 4.5])
            and max(norm) <= 5
            and min(contrasts) >= 2.5
            and sign * np.linalg.det(truth[1:] - truth[0]) > 0
        ),
        error_xyz_px=np.array(errors).tolist(),
        worst_px=float(max(norm)),
        contrast_sd=contrasts,
        signed_determinant=float(sign),
    )


def check_map(path, volume, points, pitch):
    origin = np.array(volume.origin_A)
    with mrcfile.mmap(path, mode="r") as file:
        header = file.header
        data = file.data
        require(
            data.shape == (128, 512, 512)
            and header.mode == 2
            and (header.mapc, header.mapr, header.maps) == (1, 2, 3)
            and np.allclose(file.voxel_size.tolist(), pitch, atol=0.0001, rtol=0)
            and np.allclose(header.origin.tolist(), origin, atol=0.0001, rtol=0)
            and all(np.isfinite(p).all() for p in data)
            and data.min() < data.max(),
            "invalid density, sampling or orientation",
        )
        result = positions(data, origin / pitch, points)
        require(result["passed"], f"missed landmarks in {path.name} {result}")
        for negative in (data[::-1], data[:, :, ::-1], data[::-1, :, ::-1]):
            require(
                not positions(negative, origin / pitch, points)["passed"],
                "reflection negative control failed",
            )
        return result


def compare_imod(cpu, gpu):
    """Compare the complete lattice, including the edge pixels."""
    with mrcfile.mmap(cpu) as a, mrcfile.mmap(gpu) as b:
        peak = max(abs(float(a.data.min())), abs(float(a.data.max())))
        require(peak > 0 and a.data.shape == b.data.shape, "IMOD grid mismatch")
        worst, total = 0.0, 0.0
        for x, y in zip(a.data, b.data, strict=True):
            error = np.abs(x.astype(float) - y) / peak
            worst = max(worst, float(error.max()))
            total += float(np.sum(error**2))
        rms = (total / a.data.size) ** 0.5
        require(worst <= 0.001 and rms <= 0.0002, f"IMOD discrepancy {worst}, {rms}")
        return dict(samples=a.data.size, peak_relative=worst, rms_relative=rms)


def check_fit(root, data, truth):
    m = data.members["asym"]
    pitch = truth["pitch_A"]
    points = np.array(truth["beads_xyz_px"])
    rows = truth["views"]
    by_id = {v.id: v for v in m.views}
    selected = [by_id[r["id"]] for r in rows]
    require(
        len(m.views) == 32
        and m.included == tuple(v.id for v in selected)
        and len(selected) == 31
        and by_id["retake"].exclusion
        and by_id["retake"].acquisition == 5
        and not by_id["retake"].transform
        and all(v.prior_e_A2 == 2 * (v.acquisition - 1) for v in m.views)
        and m.frame.angpix == pitch == 4.0,
        "wrong view selection, sampling or dose",
    )
    motion = np.array([data.blocks[v.motion.block].decode() for v in m.views]) / pitch
    require(np.abs(motion).max() <= 0.5, "unexpected motion in stationary exposures")
    optical = truth["optics"]
    estimates = []
    for v in selected:
        f = v.focus
        require(
            f and f.phase_rad == 0.0 and f.u_A - f.v_A >= 3000,
            "missing anisotropic CTF",
        )
        estimates.append(
            [
                f.u_A - optical["u_A"],
                f.v_A - optical["v_A"],
                (f.azimuth_deg - optical["azimuth_deg"] + 90) % 180 - 90,
            ]
        )
    maxima = np.max(np.abs(estimates), axis=0)
    require(np.all(maxima <= [1000, 1000, 10]), "CTF principal values or angle")
    a = np.radians(truth["axis_deg"])
    rotation = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    rays = np.array(
        [
            [[np.cos(t), 0, np.sin(t)], [0, 1, 0]]
            for t in np.radians([r["tilt_deg"] for r in rows])
        ]
    )
    files = m.resources()
    table = np.loadtxt(root / files[m.fit.transforms].path)
    if m.fit.producer == "AreTomo3":
        require(np.array_equal(table[:, 0], np.arange(1, 32)), "ALN numbering")
        native = -table[:, 3:5] @ rotation.T
        with zipfile.ZipFile(root / files["global-native.zip"].path) as z:
            sections = json.loads(z.read("sections.json"))["views"]
            order = sorted(m.included, key=lambda uid: by_id[uid].acquisition)
            require(
                [r["id"] for r in sections] == list(m.included)
                and all(
                    r["native_rank"] == order.index(v.id) + 1
                    and r["acquisition"] == v.acquisition
                    for r, v in zip(sections, selected, strict=True)
                ),
                "parity section ledger",
            )
        center = m.associated[0].origin_A
    else:
        require(
            m.fit.producer == "tiltalign"
            and len(m.tracks) == 1
            and m.tracks[0].view_ids == m.included
            and data.blocks[m.tracks[0].block].spec.shape == (496, 4),
            "incomplete patch trajectories",
        )
        native = table[:, 4:6]
        center = None
    # Solve the origin from the native table only, before looking at the beads.
    g = np.linalg.lstsq(rays.reshape(-1, 3), native.ravel(), rcond=None)[0]
    expected = native - rays @ g
    if center:
        require(
            np.max(abs(np.array(center) / pitch + [255.5, 255.5, 63.5] + g)) < 1e-9,
            "wrong coupled volume origin",
        )
    shifts = np.array([v.transform.rigid.shift_px for v in selected])
    require(np.max(abs(expected - shifts)) < 1e-9, "fit changed on transfer")
    for v, r, ray in zip(selected, rows, rays, strict=True):
        require(
            v.effective_deg == r["tilt_deg"]
            and v.acquisition == r["acquisition"]
            and np.max(abs(rotation.ravel() - v.transform.rigid.matrix)) < 1e-10
            and np.max(abs(ray - np.array(v.projection_A).reshape(2, 4)[:, :3]))
            < 1e-10,
            "wrong view, rotation or projection",
        )
    raw = np.array([r["raw_beads"] for r in rows])
    prediction = points @ rays.transpose(0, 2, 1)
    rotated = raw @ rotation.T
    mapped = rotated + shifts[:, None]
    checks = {}
    for label, values in (
        ("fit", mapped),
        ("reversed", mapped[::-1]),
        ("wrong_shift", rotated - shifts[:, None]),
        ("no_rotation", raw + shifts[:, None]),
        ("twice", mapped @ rotation.T + shifts[:, None]),
        ("depth", mapped + prediction - prediction[::-1]),
    ):
        errors = np.linalg.norm(values - prediction, axis=-1)
        peak, rms = float(errors.max()), float(np.sqrt(np.mean(errors**2)))
        require(
            (peak <= 3 and rms <= 1.5) == (label == "fit"), f"geometry control {label}"
        )
        checks[label] = dict(peak_px=peak, rms_px=rms)
    return dict(
        geometry=checks,
        motion_peak_px=float(abs(motion).max()),
        ctf_max_error_U_A_V_A_azimuth_deg=maxima.tolist(),
    )


def check(folder):
    project = folder / "project"
    summary = json.loads((folder / "summary.json").read_text())
    truth = json.loads((folder / "synthetic/truth.json").read_text())
    points = np.array(truth["beads_xyz_px"])

    def load(rev):
        with storage.transaction(project, reading=True) as db:
            return metadata.load(db, rev, "asym")

    checks = {}
    for key in ("patch", "low_dose", "global_fit"):
        snapshot = load(summary[key])
        checks[key] = check_fit(project, snapshot, truth)
        m = snapshot.members["asym"]
        for v in m.associated:
            checks["coupled"] = check_map(
                project / m.resources()[v.asset].path, v, points, 4.0
            )
    aligned = load(summary["common"]).members["asym"]
    paths = {}
    hashes = set()
    for mode in ("uncorrected", "corrected"):
        for name, rev in summary[mode].items():
            m = load(rev).members["asym"]
            volume = m.volume
            key = f"{name}-{mode}"
            reference = (
                aligned
                if mode == "uncorrected"
                else load(
                    summary["patch" if name == "patch" else "global_fit"]
                ).members["asym"]
            )
            applied = [
                h.operation
                for h in m.history
                if h.state == "applied" and h.operation in ("dose", "ctf")
            ]
            require(
                m.views == reference.views
                and m.fit == reference.fit
                and volume.included == reference.included
                and volume.origin_A == (-1022.0, -1022.0, -254.0)
                and applied == ([] if mode == "uncorrected" else ["ctf", "dose"]),
                "selection, grid or treatment mismatch",
            )
            path = project / m.resources()[volume.asset].path
            if mode == "uncorrected":
                paths[name] = path
                hashes.add(m.resources()["tilt-input.mrc"].sha256)
            checks[key] = check_map(path, volume, points, 4.0)
    require(len(hashes) == 1, "different detector planes")
    checks["common_sha256"] = hashes.pop()
    checks["imod"] = compare_imod(paths["cpu"], paths["gpu"])
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(check(parser.parse_args().folder), indent=2, allow_nan=False))
