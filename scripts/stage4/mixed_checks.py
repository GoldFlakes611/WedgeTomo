"""Read a mixed_demo output without producers and test the physical mappings."""

import argparse
import json
import runpy
import zipfile
from pathlib import Path

import mrcfile
import numpy as np

from wedgetomo import metadata, storage
from wedgetomo.geometry import require

controls = runpy.run_path(str(Path(__file__).with_name("geometry_checks.py")))


def describe(data):
    array = np.asarray(data, dtype=float)
    require(array.size > 0 and np.isfinite(array).all(), "invalid measurement")
    return dict(
        count=array.size,
        minimum=float(array.min()),
        median=float(np.median(array)),
        p95=float(np.percentile(array, 95)),
        maximum=float(array.max()),
    )


def ordered(m):
    lookup = {v.id: v for v in m.views}
    return [lookup[k] for k in m.included]


def patches(project, data, member, angles):
    (tracks,) = member.tracks
    n = len(angles)
    table = data.blocks[tracks.block].decode().reshape(16, n, 4)
    require(
        tracks.view_ids == member.included
        and np.all(table[:, :, 0] == np.arange(16)[:, None])
        and np.all(table[:, :, 1] == np.arange(n)),
        "patch identity mismatch",
    )
    with zipfile.ZipFile(project / member.resources()["global-native.zip"].path) as z:
        coarse = np.loadtxt(z.open("coarse.xg"))
        fine = np.loadtxt(z.open("fit.xf"))
    report = json.loads(
        (project / member.resources()["global-fit.json"].path).read_text()
    )
    diagnostics = report["diagnostics"]
    xyz = np.array(diagnostics["native_xyz_px"])
    errors = []
    for j, angle in enumerate(angles):
        pred = np.column_stack(
            (xyz[:, 0] * np.cos(angle) + xyz[:, 2] * np.sin(angle), xyz[:, 1])
        )
        location = (table[:, j, 2:] - 255.5) @ coarse[j, :4].reshape(2, 2).T + coarse[
            j, 4:
        ]
        expected = (pred - fine[j, 4:]) @ np.linalg.inv(fine[j, :4].reshape(2, 2)).T
        errors.append(expected - location)
    errors = np.stack(errors, axis=1)
    delta = float(np.max(np.abs(errors - diagnostics["signed_residuals_px"])))
    require(delta <= 0.020, "signed patch residual changed")
    return dict(
        max_discrepancy_px=delta,
        residual_nm=describe(np.linalg.norm(errors, axis=2) * member.frame.angpix / 10),
    )


def mappings(project, data, series):
    m = data.members[series]
    views = ordered(m)
    angles = np.deg2rad([v.effective_deg for v in views])
    axis = np.deg2rad(m.axis_deg)
    rotation = np.array([[np.cos(axis), np.sin(axis)], [-np.sin(axis), np.cos(axis)]])
    native = np.loadtxt(project / m.resources()[m.fit.transforms].path)
    report = {}
    if m.fit.transforms == "global.aln":
        require(
            np.array_equal(native[:, 0], np.arange(1, len(views) + 1))
            and np.allclose(native[:, 1], m.axis_deg, atol=0.005001, rtol=0)
            and np.allclose(native[:, 9], np.rad2deg(angles), atol=0.005001, rtol=0),
            "wrong ALN projection",
        )
        shifts = -native[:, 3:5] @ rotation.T
    else:
        require(
            np.max(abs(native[:, :4] - rotation.ravel())) <= 3e-6, "wrong IMOD axes"
        )
        shifts = native[:, 4:]
        report.update(patches(project, data, m, angles))
    p = np.zeros((len(views), 2, 3))
    p[:, 0, 0] = np.cos(angles)
    p[:, 0, 2] = np.sin(angles)
    p[:, 1, 1] = 1
    gauge = np.linalg.lstsq(p.reshape(-1, 3), shifts.ravel(), rcond=None)[0]
    centered = shifts - p @ gauge
    points = np.array([[-121, 43, -41], [75, -126, 0], [81, 98, 52]], dtype=float)
    projected = points @ p.swapaxes(1, 2)
    raw = (projected - centered[:, None, :]) @ rotation
    actual = np.stack(
        [
            raw[j] @ np.array(v.transform.rigid.matrix).reshape(2, 2).T
            + v.transform.rigid.shift_px
            for j, v in enumerate(views)
        ]
    )
    peak = float(np.max(np.abs(actual - projected)))
    require(peak <= 1e-8, "native and stored mappings disagree")
    wrong = {
        "depth": (points * [1, 1, -1]) @ p.swapaxes(1, 2),
        "reverse_order": projected[::-1],
        "no_rotation": raw + centered[:, None, :],
        "twice": actual @ rotation.T + centered[:, None, :],
    }
    negatives = {
        key: float(np.max(np.abs(values - projected))) for key, values in wrong.items()
    }
    require(min(negatives.values()) > 3, "ineffective coordinate negative control")
    report.update(
        mapping_peak_px=peak,
        wrong_peak_px=negatives,
        shift_px=describe(np.linalg.norm(shifts, axis=1)),
    )
    return report


def window(edge):
    i = np.arange(512)
    d = np.minimum(np.minimum(i, 511 - i), edge)
    w = (1 - np.cos(np.pi * d / edge)) / 2
    return np.outer(w, w)


def pull(plane, transform, grid, source_window):
    """Invert the centered native mapping and gather four zero-extended neighbors."""
    rigid = transform.rigid
    matrix = np.array(rigid.matrix).reshape(2, 2)
    x, y = np.linalg.solve(matrix, grid - np.array(rigid.shift_px)[:, None]) + 255.5
    # Outside the image the raised-cosine endpoints are exactly zero.
    u = x.clip(0, 511)
    v = y.clip(0, 511)
    i, j = u.astype(int).clip(max=510), v.astype(int).clip(max=510)
    fx, fy = u - i, v - j
    centered = plane.astype(float) - plane.mean(dtype=float)
    a = (centered * source_window).astype("f4")
    top = (1 - fx) * a[j, i] + fx * a[j, i + 1]
    bottom = (1 - fx) * a[j + 1, i] + fx * a[j + 1, i + 1]
    return ((1 - fy) * top + fy * bottom).reshape(512, 512).astype("f4")


def check_lowpass(project, parent):
    """Check every selected pixel using the closed-form Fourier response."""
    files = parent.resources()
    raw, aligned = files[parent.stack], files[parent.aligned]
    require(
        parent.included == parent.aligned_ids
        and storage.digest(project / raw.path) == raw.sha256
        and storage.digest(project / aligned.path) == aligned.sha256,
        "incorrect input or aligned stack",
    )
    steps = parent.history[-3:]
    require(
        [s.operation for s in steps] == ["normalization", "alignment", "filter"]
        and all(s.state == "applied" and s.branch == "unweighted" for s in steps)
        and [{k.name: k.value for k in step.settings} for step in steps]
        == [
            {"window": "raised cosine", "edge_px": 32},
            {"kernel": "bilinear", "boundary": "zero extension"},
            {
                "order": 16,
                "axes": "X then Y",
                "boundary": "zero extension",
                "window": "raised cosine",
                "edge_px": 64,
            },
        ],
        "incorrect structural treatment history",
    )
    # Pad by the full 16-sample support increase to avoid circular wrap.
    n = 512 + 16
    hx = np.cos(np.pi * np.fft.rfftfreq(n)) ** 16
    hy = np.cos(np.pi * np.fft.fftfreq(n)) ** 16
    response = np.outer(hy, hx)
    source, target = window(32), window(64)
    grid = np.indices((512, 512))[::-1].reshape(2, -1) - 255.5
    errors = []
    wrong = {}
    with (
        mrcfile.mmap(project / raw.path) as original,
        mrcfile.mmap(project / aligned.path) as output,
    ):
        for view, actual in zip(ordered(parent), output.data, strict=True):
            section = original.data[parent.stack_ids.index(view.id)]
            plane = pull(section, view.transform, grid, source)
            spectrum = np.fft.rfft2(plane.astype(float), s=(n, n))

            def predict(h, spectrum=spectrum):
                return np.fft.irfft2(spectrum * h)[:512, :512] * target

            expected = predict(response)
            scale = float(np.abs(expected).max())
            require(
                scale > 0
                and not actual[[0, -1], :].any()
                and not actual[:, [0, -1]].any(),
                "degenerate or untapered projection",
            )
            errors.append(float(np.abs(actual - expected).max()) / scale)
            if not wrong:
                for label, h in (
                    ("omitted", 1),
                    ("x_only", hx),
                    ("y_only", hy[:, None]),
                    ("double", response**2),
                ):
                    wrong[label] = float(np.abs(actual - predict(h)).max()) / scale
    require(
        max(errors) <= 2e-6 < min(wrong.values()),
        f"low-pass disagreement {max(errors)}, {wrong}",
    )
    return dict(peak_fraction=describe(errors), wrong_peak_fraction=wrong)


def correlation(a, b):
    a = a.astype(float) - a.mean(dtype=float)
    b = b.astype(float) - b.mean(dtype=float)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


def adjacent(stack):
    binned = (
        stack[:, 128:384, 128:384]
        .reshape(len(stack), 64, 4, 64, 4)
        .mean(axis=(2, 4), dtype=float)
    )
    return {
        key: describe(
            [
                correlation(a, np.roll(b, shift, axis=1))
                for a, b in zip(binned[:-1], binned[1:], strict=True)
            ]
        )
        for key, shift in (("adjacent", 0), ("shifted", 8))
    }


def reprojection(stack, angles):
    """Integrate predictions along each held-out ray, excluding its own image."""
    y = np.arange(132, 388, 8)
    columns = np.arange(178, 338, 5)
    x = columns - 255.5
    z = np.arange(4, 128, 8)[:, None] - 63.5
    c, s = np.cos(angles), np.sin(angles)
    planes = stack[:, y, :].astype(float)
    rows = []
    for j in range(len(angles)):
        spatial = (x - z * s[j]) / c[j]
        pred = np.zeros((len(y), len(x)))
        for k, plane in enumerate(planes):
            if k == j:
                continue
            u = 255.5 + spatial * c[k] + z * s[k]
            require(u.min() >= 0 and u.max() < 511, "ray outside the detector")
            left = np.floor(u).astype(int)
            f = u - left
            pred += (plane[:, left] * (1 - f) + plane[:, left + 1] * f).mean(axis=1)
        target = planes[j][:, columns]
        rows.append(
            (correlation(pred, target), correlation(pred, planes[j][:, columns + 32]))
        )
    return dict(
        held_out=describe(np.array(rows)[:, 0]),
        shifted=describe(np.array(rows)[:, 1]),
        per_view=rows,
    )


def rays(stack, volume, angles):
    z, y, x = np.meshgrid(
        [11, 61, 102], [95, 197, 315, 402], [84, 160, 291, 422], indexing="ij"
    )
    sample = volume[z, y, x]
    means = stack.mean(axis=(1, 2), dtype=float)
    limit = max(
        2e-5,
        5e-7
        * max(float(np.max(np.abs(a - b))) for a, b in zip(stack, means, strict=True)),
    )
    result = {}
    for label, mult in (("forward", 1), ("reversed", -1)):
        summed = np.zeros(x.shape)
        for a, plane, mean in zip(angles, stack, means, strict=True):
            u = 255.5 + (x - 255.5) * np.cos(a) + mult * (z - 63.5) * np.sin(a)
            left = np.floor(u).astype(int)
            require(left.min() >= 0 and left.max() < 511, "test point outside detector")
            f = u - left
            summed += (1 - f) * plane[y, left] + f * plane[y, left + 1] - mean
        diff = sample - summed / len(stack)
        peak = float(np.max(abs(diff)))
        rms = float(np.sqrt(np.mean(diff**2)))
        require(
            (peak <= limit and rms <= limit / 2) if mult == 1 else peak > limit,
            "ray prediction or sign control failed",
        )
        result[label] = dict(peak=peak, rms=rms, limit=limit)
    return result


def volumes(project, parent, products, truth):
    pitch = parent.frame.angpix
    ids = parent.included
    paths = {}
    report = {"lowpass": check_lowpass(project, parent)}
    views = ordered(parent)
    radians = np.deg2rad([v.effective_deg for v in views])
    for label, m in products.items():
        vol = m.volume
        files = m.resources()
        require(
            m.views == parent.views
            and m.fit == parent.fit
            and m.history[:-1] == parent.history
            and vol.included == ids
            and files["tilt-input.mrc"].sha256
            == parent.resources()[parent.aligned].sha256
            and not any(
                h.state == "applied" and h.operation in ("dose", "ctf")
                for h in m.history
            ),
            "changed geometry, projections or treatments",
        )
        paths[label] = project / files[vol.asset].path
        require(
            storage.digest(paths[label]) == files[vol.asset].sha256,
            "missing or changed volume",
        )
        with mrcfile.mmap(paths[label]) as f:
            require(
                f.data.shape == (128, 512, 512)
                and np.allclose(f.voxel_size.tolist(), pitch, rtol=0, atol=0.0001)
                and np.allclose(
                    f.header.origin.tolist(),
                    np.array([-255.5, -255.5, -63.5]) * pitch,
                    rtol=0,
                    atol=0.0001,
                )
                and (f.header.mapc, f.header.mapr, f.header.maps) == (1, 2, 3)
                and np.isfinite(f.data).all()
                and f.data.min() < f.data.max(),
                "wrong volume sampling, frame or density",
            )
            report[label] = dict(
                minimum=float(f.data.min()),
                maximum=float(f.data.max()),
                sd=float(f.data.std(dtype=float)),
            )
        if truth:
            report[label]["landmarks"] = controls["check_map"](
                paths[label], vol, np.array(truth["beads_xyz_px"]), pitch
            )
    if "gpu" in paths:
        report["imod"] = controls["compare_imod"](paths["cpu"], paths["gpu"])
    with (
        mrcfile.mmap(project / parent.resources()[parent.aligned].path) as aligned,
        mrcfile.mmap(paths["relion"]) as relion,
    ):
        report["rays"] = rays(aligned.data, relion.data, radians)
        if not truth:
            with mrcfile.mmap(project / parent.resources()[parent.stack].path) as raw:
                report["raw"] = adjacent(raw.data)
            report["aligned"] = adjacent(aligned.data)
            report["reprojection"] = reprojection(aligned.data, radians)
    return report


def measured_ledger(folder, member):
    """Match the fitted exposures to the original acquisition receipt by identity."""
    receipt = folder / "measured/acquisition.json"
    records = json.loads(receipt.read_text())["views"]
    require(
        storage.digest(receipt) in member.acquisition.sampling_note
        and len(records) == len(member.views) == len(member.included) == 54
        and member.frame.angpix == 4.265
        and member.axis_deg == -3.1,
        "wrong measured acquisition",
    )
    files = member.resources()
    errors = []
    for i, (view, item) in enumerate(zip(ordered(member), records, strict=True)):
        rank = 1 + int(item["original"].split("_")[-2])
        require(
            view.id == item["view"] == f"M{rank - 1:03}"
            and view.acquisition == item["acquisition"] == rank
            and view.section == item["section"] == i
            and view.acquired_local == item["acquired_local"]
            and view.effective_deg == item["nominal_deg"] == -54 + 2 * i
            and view.effective_deg == -float(item["original_tomostar"][1])
            and view.dose_e_A2 == 2.19
            and view.prior_e_A2 == 2.19 * (rank - 1)
            and view.frames.count == 10
            and view.frames.uniform_e_A2 == 0.219
            and files[view.frames.movie].sha256 == item["derived"]["sha256"],
            f"measured view, dose or identity mismatch at section {i}",
        )
        errors.append(abs(view.effective_deg - item["measured_deg"]))
    require(max(errors) < 0.02, "measured and nominal tilt disagreement")
    return describe(errors)


def check(folder):
    project = folder / "project"
    summary = json.loads((folder / "summary.json").read_text())
    truth = json.loads((folder / "synthetic/truth.json").read_text())
    pins = summary["pins"]

    def read(revision, series):
        with storage.transaction(project, reading=True) as db:
            return metadata.load(db, revision, series)

    report = {}
    for series, choices in summary["fits"].items():
        fits = {key: read(rid, series) for key, rid in choices.items()}
        row = {key: mappings(project, fit, series) for key, fit in fits.items()}
        if series == "asym":
            for key, fit in fits.items():
                row[key]["truth"] = controls["check_fit"](project, fit, truth)
        else:
            for key, fit in fits.items():
                row[key]["angle_error_deg"] = measured_ledger(
                    folder, fit.members[series]
                )
        chosen = fits["patch" if series == "asym" else "global_fit"].members[series]
        first = read(pins["first"], series).members[series]
        aligned = read(pins["aligned"], series).members[series]
        require(
            first == chosen
            and first.views == aligned.views
            and first.fit == aligned.fit
            and first.history == aligned.history[:-3],
            "wrong preferred branch",
        )
        products = {
            label: read(rid, series).members[series]
            for label, rid in summary["volumes"].items()
        }
        row["volumes"] = volumes(
            project, aligned, products, truth if series == "asym" else None
        )
        second = read(pins["second"], series).members[series]
        if series == "asym":
            previous = fits["global_fit"].members[series]
            require(
                second.included == tuple(v for v in previous.included if v != "v01")
                and not second.associated
                and previous.associated
                and second.fit == previous.fit
                and all(
                    a.model_dump(exclude={"exclusion"})
                    == b.model_dump(exclude={"exclusion"})
                    for a, b in zip(previous.views, second.views, strict=True)
                ),
                "changed surviving view, dose or coupled volume",
            )
            changed = read(summary["changed"], series).members[series]
            require(
                changed.views == second.views
                and changed.fit == second.fit
                and changed.history[:-3] == second.history,
                "wrong changed selection",
            )
            row["alternate"] = volumes(
                project,
                changed,
                {"relion": read(summary["alternate"], series).members[series]},
                truth,
            )
        else:
            require(second == fits["patch"].members[series], "wrong second selection")
        report[series] = row
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(check(parser.parse_args().folder), indent=2, allow_nan=False))
