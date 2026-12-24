"""Make 32 asymmetric 4 Å movies and separate ground truth for the stage 4 demo.

The reconstruction engines receive only the movie intake descriptor. The
diagnostic file contains a reference for the 31 distinct included views.
"""

import argparse
import math
import runpy
from pathlib import Path

import numpy as np


def project():
    """Project one set of compact scatterers. The four landmarks are withheld."""
    seed = 42021
    rng = np.random.default_rng(seed)
    theta = 11.0
    phi = math.radians(theta)
    c, s = math.cos(phi), math.sin(phi)
    angles = list(range(-60, 61, 4))
    order = [0] + [sign * a for a in range(4, 61, 4) for sign in (-1, 1)]
    # Isotropic distribution, finite depth. No regeneration between views.
    xyz = rng.uniform([-210, -208, -31], [210, 208, 31], (12288, 3))
    contrast = rng.uniform(-1.0, 0.55, len(xyz))
    beads = np.array(
        [
            [-118.5, -122.5, 20.5],
            [145.5, -113.5, -29.5],
            [-88.5, 128.5, -25.5],
            [122.5, 156.5, 27.5],
        ]
    )
    print("signed determinant", float(np.linalg.det(beads[1:] - beads[0])))
    # Equal positive and negative samples in each axis, independently shuffled.
    drift = np.array([0] + list(range(-3, 0)) * 5 + list(range(1, 4)) * 5)
    shifts = np.stack([rng.permutation(drift), rng.permutation(drift)], axis=1)
    assert np.all(shifts.sum(axis=0) == 0)
    y, x = np.mgrid[:512, :512] - 255.5
    q2 = np.fft.fftfreq(512)[:, None] ** 2 + np.fft.rfftfreq(512)[None, :] ** 2
    kernel = np.exp(-2 * math.pi**2 * 1.65**2 * q2)
    views = []
    projections = []
    for index, angle in enumerate(angles):
        rad = math.radians(angle)

        def forward(p, rad=rad, index=index):
            u = p[:, 0] * math.cos(rad) + p[:, 2] * math.sin(rad)
            v = p[:, 1]
            dx, dy = shifts[index]
            return np.stack([c * u - s * v + dx, s * u + c * v + dy], axis=1)

        u, v = (forward(xyz) + 255.5).T
        buf = np.zeros((512, 512), dtype=np.float64)
        i, j = np.floor(u).astype("i"), np.floor(v).astype("i")
        for m in (0, 1):
            for n in (0, 1):
                keep = (i + m >= 0) & (i + m < 512) & (j + n >= 0) & (j + n < 512)
                signal = contrast * (1 - np.abs(i + m - u)) * (1 - np.abs(j + n - v))
                np.add.at(buf, ((j + n)[keep], (i + m)[keep]), signal[keep])
        body = 90.0 + 72.0 * np.fft.irfft2(np.fft.rfft2(buf) * kernel)
        for a, b in forward(beads):
            body -= 40.0 * np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * 1.8**2))
        parts = (0.5 * body + rng.normal(0, 0.08, (2, 512, 512))).astype("<f4")
        projections.append(parts[0] + parts[1])
        k = order.index(angle)
        views.append(
            dict(
                id=f"v{k + 1:02d}",
                acquisition=k + 1,
                tilt_deg=angle,
                drift_xy_px=shifts[index].tolist(),
                raw_beads=forward(beads).tolist(),
            )
        )
    return projections, dict(
        seed=seed, axis_deg=theta, beads_xyz_px=beads.tolist(), views=views
    )


def generate(folder):
    folder.mkdir()
    helper = runpy.run_path(str(Path(__file__).with_name("warp_demo.py")))
    projections, truth = project()
    ice, texture, seed = 3.0, 1.0, 42908
    truth.update(
        pitch_A=4.0,
        optics=dict(
            wave_seed=seed,
            ice=ice,
            texture=texture,
            amplitude=0.07,
            cs_mm=2.7,
            kV=300.0,
            sigma_nm=0.72,
            u_A=23500.0,
            v_A=18500.0,
            azimuth_deg=31.0,
            phase_rad=0.0,
            depth_sign=1,
        ),
    )
    rows = truth["views"]
    ids = [
        (v["id"], v["tilt_deg"], v["acquisition"] + int(v["acquisition"] >= 5), None)
        for v in rows
    ]
    ids.insert(
        18, ("retake", 12.0, 5, "Rejected reference exposure at the repeated angle")
    )
    source = helper["detector"](512, 4.0, 0.07, ids, 2.0)
    source.update(kind="movies", axis_deg=truth["axis_deg"], movies=[])
    source["optics"].update(defocus_hand="positive")
    source.update(
        sampling_note="Simulated 4 A detector. Positive depth increases underfocus at zero tilt"
    )
    gy, gx = np.mgrid[:512, :512]
    gain = (
        0.81 + 0.18 * gx / 511 + 0.16 * gy / 511 + 0.075 * np.sin(0.3 * gx + 0.25 * gy)
    ).astype("<f4")
    scale = gain.T[:, ::-1]
    source.update(
        gain=dict(
            file=helper["mrc"](folder / "field.mrc", gain, 4.0),
            operation="multiply",
            transpose=True,
            flip_x=True,
            flip_y=False,
            oriented_sha256=helper["sha"](scale.tobytes()),
        )
    )
    # Relativistic de Broglie wavelength
    h, charge, c, m = 6.62607015e-34, 1.602176634e-19, 299792458, 9.1093837139e-31
    e = 300000 * charge
    lam = h * 1e10 / math.sqrt(2 * m * e + (e / c) ** 2)
    ky, kx = np.fft.fftfreq(512, 4.0)[:, None], np.fft.rfftfreq(512, 4.0)[None, :]
    q2 = kx**2 + ky**2
    chi = np.pi * (
        lam * (21000 + 2500 * np.cos(2 * (np.arctan2(ky, kx) - math.radians(31)))) * q2
        - 0.5 * 2.7e7 * (lam**3) * q2**2
    ) + math.asin(0.07)
    envelope = np.exp(-12 * q2)
    transfer = np.sin(chi) * envelope
    # Use the full compact source support with a Hermitian real spectrum.
    transfer[:, -1] = 0
    transfer[256] = 0
    rng = np.random.default_rng(seed)
    print("wavelength", lam, "sigma and contrast", ice, texture)
    for uid, ang, rank, _ in ids:
        i = [r["tilt_deg"] for r in rows].index(ang)
        im = projections[i].astype("f8") - 90.0
        tilt = math.radians(ang)
        spectral = np.zeros_like(transfer, dtype="complex128")
        for (x, _, z), (a, b) in zip(
            truth["beads_xyz_px"], rows[i]["raw_beads"], strict=True
        ):
            bead = -40 * np.exp(
                -((gx - 255.5 - a) ** 2 + (gy - 255.5 - b) ** 2) / (2 * 1.8**2)
            )
            depth = 4 * (-x * math.sin(tilt) + z * math.cos(tilt))
            local = np.sin(chi + math.pi * lam * depth * q2) * envelope
            local[:, -1] = 0
            local[256] = 0
            spectral += np.fft.rfft2(bead) * local
            im -= bead
        spectral += (
            np.fft.rfft2(texture * im + ice * rng.normal(size=im.shape)) * transfer
        )
        image = 90 + np.fft.irfft2(spectral)
        stack = ((image / 6 + rng.normal(0, 0.04, (6, 512, 512))) / scale).astype("<f4")
        source["movies"].append(
            dict(
                view=uid,
                file=helper["mrc"](folder / (uid + ".mrc"), stack, 4.0),
                frames=6,
                uniform_e_A2=2.0 / 6,
            )
        )
        if i in (0, 15, 30):
            print(uid, ang, rank, image.min(), image.mean(), image.max(), image.std())
    helper["save"](
        folder / "source.json",
        dict(format="wedge.intake/1", series="asym", source=source),
    )
    # Record the original exposure order, including the repeat at rank 5.
    ledger = {v["id"]: v for v in source["views"]}
    for view in rows:
        view.update(ledger[view["id"]])
    truth["excluded"] = [ledger["retake"]]
    helper["save"](folder / "truth.json", truth)
    print(helper["asset"](folder / "source.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="new directory")
    generate(p.parse_args().output)
