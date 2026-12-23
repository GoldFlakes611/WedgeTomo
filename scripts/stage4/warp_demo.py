"""Make independent motion, gain and CTF controls. Use --run for a real local GPU."""

import argparse
import hashlib
import json
import math
import os
import runpy
import time
from pathlib import Path

import mrcfile
import numpy as np


def save(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    return path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def asset(path):
    return {"path": path.name, "sha256": sha(path.read_bytes())}


def mrc(path, data, pitch):
    with mrcfile.new(path) as f:
        f.set_data(np.ascontiguousarray(data, dtype="<f4"))
        if data.ndim == 3:
            f.set_image_stack()
        f.voxel_size = pitch
        f.header.label[:] = b""
        f.header.nlabl = 0
    return asset(path)


def detector(n, pitch, contrast, ids, exposure):
    rows = []
    for section, (name, angle, rank, reason) in enumerate(ids):
        rows.append(
            dict(
                id=name,
                section=section,
                acquisition=rank,
                tilt_deg=angle,
                exclusion=reason,
                exposure_e_A2=exposure,
                prior_e_A2=(rank - 1) * exposure,
            )
        )
    return dict(
        xy=[n, n],
        pitch_A=pitch,
        sampling_note="Synthetic square detector with known sampling",
        optics=dict(voltage_kV=300.0, cs_mm=2.7, amplitude_contrast=contrast),
        axis_deg=0.0,
        encoding="mrc2014-f32",
        views=rows,
    )


def movie_input(folder, *, tiff=False):
    folder.mkdir()
    scene = runpy.run_path(str(Path(__file__).with_name("scene.py")))
    scene["scene"](folder / "reference")
    with mrcfile.open(folder / "reference/movies/frame.mrc") as f:
        shifted = f.data.copy()
    trajectory = json.loads((folder / "reference/truth.json").read_text())[
        "movie_shifts_xy_px"
    ]
    rng = np.random.default_rng(41917)
    noise = rng.normal(12.0, 2.0, size=(512, 512))
    stationary = np.repeat(noise[None], 7, axis=0)
    # Different exposure order, a deliberate omission, and three different signals.
    ids = (
        ("shifted", -16.0, 3, None),
        ("omit", 0.0, 1, "Calibration omission"),
        ("static", 14.0, 2, None),
    )
    source = detector(512, 4.0, 0.07, ids, 42.0)
    source.update(kind="movies", movies=[])
    gy, gx = np.mgrid[:512, :512]
    gain = (
        0.79 + 0.14 * gx / 511 + 0.17 * gy / 511 + 0.08 * np.sin(0.37 * gx + 0.23 * gy)
    ).astype("<f4")
    scale = gain.T[:, ::-1]
    source["gain"] = dict(
        file=mrc(folder / "gain.mrc", gain, 4.0),
        operation="multiply",
        transpose=True,
        flip_x=True,
        flip_y=False,
        oriented_sha256=sha(scale.tobytes()),
    )
    expected = {}
    for (name, *_), cube in zip(
        ids, (shifted, shifted[::-1] * 0.73, stationary), strict=True
    ):
        if tiff:
            import tifffile

            source["encoding"] = "tiff-lzw-u16"
            # Stay inside Warp's binary16 range after summation and native scaling.
            data = np.rint(cube * 8 / scale).astype("<u2")
            path = folder / (name + ".tif")
            tifffile.imwrite(
                path,
                data,
                photometric="minisblack",
                compression="lzw",
                predictor=True,
                rowsperstrip=64,
                metadata=None,
            )
            file = asset(path)
        else:
            data = np.asarray(cube / scale, dtype="<f4")
            file = mrc(folder / (name + ".mrc"), data, 4.0)
        corrected = np.multiply(data, scale, dtype="<f4")
        positions = (
            trajectory
            if name == "shifted"
            else trajectory[::-1]
            if name == "omit"
            else [[0, 0]] * 7
        )
        expected[name] = dict(
            displacement_xy_px=positions,
            calibrated_sha256=[sha(x.tobytes()) for x in corrected],
        )
        source["movies"].append(dict(view=name, file=file, frames=7, uniform_e_A2=6.0))
    save(folder / "expected.json", expected)
    return save(
        folder / "source.json",
        dict(format="wedge.intake/1", series="motion", source=source),
    )


def spectrum(seed, angle, mean, amplitude, phase):
    """Independent phase-contrast model. Azimuth increases from column to row."""
    h, charge, c, mass = 6.62607015e-34, 1.602176634e-19, 299792458, 9.1093837139e-31
    energy = 300000 * charge
    wavelength = h * 1e10 / math.sqrt(2 * mass * energy + (energy / c) ** 2)
    n = 1024
    y, x = np.fft.fftfreq(n, 2.0)[:, None], np.fft.rfftfreq(n, 2.0)[None, :]
    q2 = x * x + y * y
    focus = mean + 2500 * np.cos(2 * (np.arctan2(y, x) - math.radians(angle)))
    chi = (
        wavelength * focus * q2 - 0.5 * 2.7e7 * wavelength**3 * q2**2 + phase
    ) * np.pi + math.asin(amplitude)
    rng = np.random.default_rng(seed)
    signal = np.fft.irfft2(
        np.fft.rfft2(rng.normal(size=(n, n))) * np.sin(chi) * np.exp(-12 * q2)
    )
    frames = (10.0 + signal + rng.normal(0, 0.1, size=(7, n, n))).astype("<f4")
    return frames.sum(axis=0, dtype=np.float64).astype("<f4")


def optical_input(folder, *, extended=False, phase=False):
    folder.mkdir()
    if extended and phase:
        raise ValueError("the extended control uses a fixed zero phase")
    contrast, mean, seed = (0.10, 56000, 41916) if extended else (0.07, 21000, 41912)
    ids = (("positive", -12.0, 2, None), ("negative", 17.5, 1, None))
    source = detector(1024, 2.0, contrast, ids, 2.0)
    source.update(
        kind="views",
        gain_applied=True,
        preparation="Independent phase contrast model",
        state="motion-corrected-unweighted-no-ctf",
        images=[],
    )
    expected = {}
    for i, (name, *_) in enumerate(ids):
        azimuth = (1 - 2 * i) * 31
        phase_pi = 0.15 if phase else 0.0
        pixels = spectrum(
            seed + i + (2 if phase else 0), azimuth, mean, contrast, phase_pi
        )
        file = mrc(folder / (name + ".mrc"), pixels, 2.0)
        source["images"].append(
            dict(view=name, file=file, plane_sha256=sha(pixels.tobytes()))
        )
        expected[name] = dict(
            u_A=mean + 2500,
            v_A=mean - 2500,
            azimuth_deg=azimuth,
            phase_rad=math.pi * phase_pi,
        )
    save(folder / "expected.json", expected)
    return save(
        folder / "source.json",
        dict(format="wedge.intake/1", series="optics", source=source),
    )


def check_optics(folder, member):
    from wedgetomo.geometry import require

    expected = json.loads((folder / "expected.json").read_text())
    checks = {}
    require(
        member.optics.defocus_hand == member.optics.specimen_hand == "unknown",
        "single-plane fit changed hand",
    )
    points = np.asarray(((3, 2), (-3, 2), (2, 3), (2, -3)))
    phi = np.arctan2(points[:, 1], points[:, 0])
    for view in member.views:
        actual = view.focus
        if not actual or actual.phase_rad is None:
            raise ValueError("missing CTF estimate")
        truth = expected[view.id]
        angle = truth["azimuth_deg"]

        def profile(u, v, azimuth):
            return (u + v + (u - v) * np.cos(2 * (phi - math.radians(azimuth)))) / 2

        target = profile(truth["u_A"], truth["v_A"], angle)
        pred = profile(actual.u_A, actual.v_A, actual.azimuth_deg)
        reflected = profile(actual.u_A, actual.v_A, -actual.azimuth_deg)
        swapped = profile(actual.v_A, actual.u_A, actual.azimuth_deg)
        errors = [float(np.max(abs(a - target))) for a in (pred, reflected, swapped)]
        angle_error = (actual.azimuth_deg - angle + 90) % 180 - 90
        phase_error = math.remainder(actual.phase_rad - truth["phase_rad"], math.pi)
        checks[view.id] = dict(
            azimuth_error_deg=angle_error,
            phase_error_rad=phase_error,
            principal_error_A=[actual.u_A - truth["u_A"], actual.v_A - truth["v_A"]],
            off_axis_error_A=errors,
        )
        require(
            max(abs(q) for q in checks[view.id]["principal_error_A"]) <= 1000
            and actual.u_A - actual.v_A >= 3000
            and abs(angle_error) <= 10
            and (
                abs(phase_error) <= 0.1 * math.pi
                if truth["phase_rad"]
                else actual.phase_rad == 0
            )
            and actual.gradient_A_per_A is None
            and errors[0] < 1000 < min(errors[1:]),
            f"optical control outside tolerance for {view.id}",
        )
    return checks


def check_motion(folder, project, snap):
    import zipfile

    from wedgetomo.geometry import require

    truth = json.loads((folder / "expected.json").read_text())
    spec = json.loads((folder / "source.json").read_text())["source"]
    m = snap.members["motion"]
    require(
        m.included == ("shifted", "static")
        and [v.acquisition for v in m.views] == [3, 1, 2]
        and [v.prior_e_A2 for v in m.views] == [84.0, 0.0, 42.0],
        "exposure or pre-dose order changed",
    )
    files = {n: project / v.path for n, v in m.resources().items()}
    with mrcfile.open(folder / "gain.mrc") as f:
        gain = f.data[::-1, :].T.copy()
    nu = np.fft.fftfreq(512, 4.0)
    q2 = nu[:, None] ** 2 + nu[None, :] ** 2
    weights = np.exp(-4.5 * q2[None] * (np.arange(7)[:, None, None] + 0.5))
    results = {}
    for i, row in enumerate(m.views):
        path = folder / spec["movies"][i]["file"]["path"]
        if path.suffix == ".tif":
            from PIL import Image

            with Image.open(path) as image:
                frames = []
                for k in range(image.n_frames):
                    image.seek(k)
                    frames.append(np.asarray(image).copy())
                values = np.stack(frames)
        else:
            with mrcfile.open(path) as f:
                values = f.data.copy()
        samples = np.multiply(values, gain, dtype="<f4")
        expected = truth[row.id]
        addresses = [sha(p.tobytes()) for p in samples]
        require(
            addresses == expected["calibrated_sha256"], "detector calibration changed"
        )
        delta = np.array(expected["displacement_xy_px"])
        shift = snap.blocks[row.motion.block].decode().reshape(7, 2) / 4
        error = float(abs(shift + delta).max())
        require(error <= 0.5, "trajectory outside tolerance")
        aligned = np.stack(
            [
                np.roll(x, (-dy, -dx), axis=(0, 1))
                for x, (dx, dy) in zip(samples, delta, strict=True)
            ]
        ).astype(float)
        ft = np.fft.fft2(aligned)
        checks = dict(max_shift_error_px=error)
        for mode, role in (("motion", "sum"), ("dose", "weighted")):
            with zipfile.ZipFile(files[f"warp-{mode}.zip"]) as z:
                archived = json.loads(z.read("inputs.json"))
                require(
                    archived["views"][i]["plane_sha256"] == addresses,
                    "changed native inputs",
                )
            with mrcfile.open(files[f"warp-{role}-{i:04}.mrc"]) as image:
                actual = image.data.reshape(512, 512).astype(float)
                require(
                    np.allclose(image.voxel_size.tolist(), 4.0, rtol=1e-6),
                    "image sampling changed",
                )
            filtered = ft * weights if mode == "dose" else ft
            oracle = np.fft.ifft2(filtered.sum(axis=0)).real
            a, b = (v[10:-10, 10:-10] for v in (actual, oracle))
            ratio = float(a.mean() / b.mean())
            corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
            require(
                abs(ratio - 1) < 0.01 and corr >= 0.98,
                f"image mismatch on {row.id} {role}",
            )
            checks[role] = dict(mean_ratio=ratio, correlation=corr)
            if mode == "dose" and row.id == "static":
                ref = ft.sum(0)
                measured = np.fft.fft2(actual)
                transfer = weights.mean(0)
                ring_errors = []
                for j in range(1, 9):
                    ring = (q2 >= (0.0125 * j) ** 2) & (q2 < (0.0125 * (j + 1)) ** 2)
                    energy = abs(ref[ring]) ** 2
                    ratio = float(
                        np.vdot(ref[ring], measured[ring]).real / energy.sum()
                    )
                    once = float(np.average(transfer[ring], weights=energy))
                    twice = float(np.average(transfer[ring] ** 2, weights=energy))
                    ring_errors.append(abs(ratio - once))
                    require(
                        abs(ratio - once) <= 0.005
                        and abs(ratio - once) < min(abs(ratio - 1), abs(ratio - twice)),
                        "dose transfer mismatch",
                    )
                checks["ring_errors"] = ring_errors
        results[row.id] = checks
    return results


def ready_preview(preview, *, wait_s=60):
    """Allow transient pressure from fixture generation to subside before launch."""
    deadline = time.monotonic() + wait_s
    result = preview()
    while result.runtime.device == "busy":
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        print("Waiting for GPU admission.", result.runtime.device_detail, flush=True)
        time.sleep(min(5, remaining))
        result = preview()
    return result


def run(out, key, file, parameters):
    from wedgetomo import intake, metadata, profiles, requests, services, storage
    from wedgetomo.geometry import require

    root = out / "project"
    if not root.exists():
        storage.initialize(root, "Warp controls")
    rec = intake.ingest(root, file, expected=intake.preview(root, file)["receipt"])
    require(rec["state"] == "succeeded", rec["detail"])
    series = json.loads(file.read_text())["series"]

    def request(revision, profile, settings):
        pins = {profiles.get(profile).role: revision}
        return requests.Request(
            format="wedge.science-request/1",
            profile=profile,
            inputs=[requests.Target(series=series, pins=pins)],
            parameters=settings,
            timeout_s=300,
        )

    def execute(req, label):
        save(out / (label + "-request.json"), req.model_dump(mode="json"))
        pre = ready_preview(lambda: services.preview(root, req))
        save(out / (label + "-preview.json"), pre.model_dump(mode="json"))
        require(
            pre.eligible == [series],
            f"See {label}-preview.json for the compatibility report",
        )
        result = services.execute(root, req, expected=pre.receipt)
        save(out / (label + "-result.json"), result.model_dump(mode="json"))
        require(
            result.state == "succeeded" and result.publication,
            f"See {label}-result.json for the attempt",
        )
        with storage.transaction(root, reading=True) as db:
            data = metadata.load(db, result.publication)
        return result.publication, data

    revision, data = execute(request(rec["revision"], key, parameters), series)
    require(
        not services.preview(root, request(revision, key, parameters)).eligible,
        "unexpected repeated processing",
    )
    if series == "motion":
        checks = check_motion(file.parent, root, data)
    else:
        checks = check_optics(file.parent, data.members[series])
    _, stack = execute(request(revision, "wedge.stack", {}), series + "-stack")
    m = stack.members[series]
    require(m.stack_ids == m.included, "stack order differs")
    rows = {v.id: v for v in m.views}
    with mrcfile.open(root / m.resources()[m.stack].path) as f:
        for uid, plane in zip(m.included, f.data, strict=True):
            require(
                sha(plane.tobytes()) == rows[uid].plane_sha256,
                "assembled projection changed",
            )
    print(save(out / (series + "-checks.json"), checks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new local directory")
    parser.add_argument(
        "--tiff", action="store_true", help="use LZW TIFF detector movies"
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="process using the configured GPU and WarpTools",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--phase", action="store_true", help="generate 0.15π phase and estimate it"
    )
    group.add_argument(
        "--extended",
        action="store_true",
        help="test 0.10 amplitude and 0.5–8 µm defocus",
    )
    args = parser.parse_args()
    out = args.directory.absolute()
    out.mkdir()
    os.environ["WEDGE_HOME"] = str(out / "home")
    raw = movie_input(out / "movies", tiff=args.tiff)
    optics = optical_input(out / "views", extended=args.extended, phase=args.phase)
    print(raw, optics, sep="\n")
    if args.run:
        run(out, "warp.motion", raw, dict(dose_weight=True))
        run(
            out,
            "warp.ctf",
            optics,
            dict(
                fit_phase=args.phase,
                amplitude_contrast=0.10 if args.extended else 0.07,
                defocus_max_um=8 if args.extended else 5,
            ),
        )


if __name__ == "__main__":
    main()
