"""Ordinary intake in section order with an excluded exposure and repeated angle."""

import json

import numpy as np
import pytest
from entry_fixtures import IDS, PITCH, document, mrc, sha

from wedgetomo import (
    entry,
    intake_pixels,
    intake_records,
    relion_star,
    science,
    storage,
)
from wedgetomo import relion_movie as film


def member(folder, kind, *, nonuniform=False, voltage=300):
    doc = document(folder, kind)
    source = doc["source"]
    source["xy"] = [256, 192]
    source["optics"]["voltage_kV"] = voltage
    y, x = np.indices((192, 256))
    if kind == "movies":
        gain = (1.0 + x / 512 + y / 1024).astype("<f4")
        source["gain"].update(
            file=mrc(folder / "detector.mrc", gain[:, ::-1].T),
            oriented_sha256=sha(gain.tobytes()),
        )
    for i, name in enumerate(IDS):
        frame = (x + 2 * y + (i + 1) * ((x - 150) ** 2 + (y - 51) ** 2) / 2048).astype(
            "<f4"
        )
        path = folder / (name + ".mrc")
        if kind == "movies":
            frames = np.stack([np.roll(frame, j, axis=0) for j in range(8)])
            dose = [0.25] * 8
            if i == 0 and nonuniform:
                dose[:2] = [0.1, 0.4]
            source["movies"][i].update(
                frames=8, file=mrc(path, frames), doses_e_A2=dose
            )
            row = source["views"][i]
            row.update(exposure_e_A2=2.0, prior_e_A2=2.0 * (row["acquisition"] - 1))
        else:
            source["images"][i].update(
                file=mrc(path, frame), plane_sha256=sha(frame.tobytes())
            )
    request = entry.Request.model_validate_json(json.dumps(doc))
    resources = intake_pixels.files(request)
    intake_pixels.inspect(folder, request, resources, pixels=True)
    manifest = folder / intake_pixels.MANIFEST
    manifest.write_text(request.model_dump_json())
    resources[manifest.name] = science.Resource(
        role=manifest.name,
        path=manifest.name,
        kind="metadata",
        sha256=storage.digest(manifest),
    )
    files = tuple(
        r.model_copy(update={"size": (folder / r.path).stat().st_size})
        for r in resources.values()
    )
    return intake_records.regular(request, files, None)


def test_chronological_staging_and_native_identity(tmp_path):
    m = member(tmp_path, "views")
    c = film.prepare(m, False).calibration
    assert [v.id for v in c.views] == ["minus", "plus", "center"]
    assert [v.section for v in c.views] == [1, 0, 3]
    assert [v.prior_e_A2 for v in c.views] == [0.0, 2.25, 3.75]
    rows = relion_star.parse(c.controls()["views.star"])["WT"]
    assert [v["MicrographName"] for v in rows] == [
        "images/v0001.mrc",
        "images/v0000.mrc",
        "images/v0003.mrc",
    ]
    out = tmp_path / "ctf"
    out.mkdir()
    (out / "series.star").write_bytes(
        relion_star.encode("global", [c.global_row("ctf/")])
    )
    path = out / "views.star"
    path.write_bytes(c.controls()["views.star"])
    assert c.output(tmp_path, "ctf/series.star") == rows
    for invalid in (
        rows[::-1],
        rows[1:],
        [rows[0], {**rows[1], "MicrographPreExposure": "1.0"}, rows[2]],
    ):
        path.write_bytes(relion_star.encode("WT", invalid))
        with pytest.raises(ValueError):
            c.output(tmp_path, "ctf/series.star")


def test_native_plane_and_pdf_checks(tmp_path):
    target = tmp_path / "product.mrc"
    pixels = np.arange(35, dtype="<f4").reshape(5, 7)
    mrc(target, pixels)
    valid = film.image(
        tmp_path, target.name, (7, 5), PITCH, expected_plane=sha(pixels.tobytes())
    )
    assert valid.sha256 == storage.digest(target)
    with pytest.raises(ValueError, match="gain orientation"):
        film.image(
            tmp_path,
            target.name,
            (7, 5),
            PITCH,
            expected_plane=sha(pixels[::-1].tobytes()),
        )
    with pytest.raises(ValueError, match="pixel size"):
        film.image(tmp_path, target.name, (7, 5), PITCH * 2)
    with pytest.raises(ValueError, match="axes"):
        film.image(tmp_path, target.name, (5, 7), PITCH)
    target.write_bytes(target.read_bytes()[:-4])
    with pytest.raises(ValueError, match="size"):
        film.image(tmp_path, target.name, (7, 5), None)
    mrc(target, np.ones_like(pixels))
    with pytest.raises(ValueError, match="flat"):
        film.image(tmp_path, target.name, (7, 5), PITCH)
    pdf = tmp_path / "logfile.pdf"
    for raw in (b"", b"%PDF-1.7\n%%EOF", b"%PDF-1.7\n" + b"." * 720):
        pdf.write_bytes(raw)
        with pytest.raises(ValueError, match="report"):
            film.pdf(tmp_path, pdf.name)
