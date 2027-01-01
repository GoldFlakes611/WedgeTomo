"""Ordered IDs, recorded acquisitions, frame exposures and supported CLI behavior."""

import json
import struct
import subprocess
import sys

import numpy as np
import pytest
from sensor_fixtures import asset, digest, mrc, ramp, spec

from wedgetomo import detector

TILTS = (12.375, -17.12, 12.375)
RANKS = (3, 1, 2)
TOTAL = (0.625, 0.25, 0.5)
PRIOR = (0.75, 0.0, 0.25)


def exposure(section):
    rank = RANKS[section]
    return dict(
        section=section,
        id=("retry", "first", "discarded")[section],
        acquisition=rank,
        tilt_deg=TILTS[section],
        exposure_e_A2=TOTAL[section],
        prior_e_A2=PRIOR[section],
        exclusion="blur" if section == 2 else None,
        acquired_local=f"2026-01-05T09:45:0{rank}",
    )


def stack(root, *, image="views.mrc", binning=1):
    planes = ramp(1)
    views = tuple(
        exposure(i) | dict(plane_sha256=digest(p)) for i, p in enumerate(planes)
    )
    ext = struct.pack("<3h", 1238, -1712, 1238) + bytes(1024 - 6)
    path = mrc(root / image, planes, 1, pitch=(1.25, 1.25, 1.0), extension=ext)
    text = f"""ImageFile = {image}
ImageSize = 7 5
PixelSpacing = 1.25
DataMode = 1
[T = SerialEM: independent sample]
"""
    for i in (2, 0, 1):
        p = planes[i]
        text += f"""
[ZValue = {i}]
TiltAngle = {TILTS[i]}
Binning = {binning}
MinMaxMean = {p.min()} {p.max()} {p.mean():.3f}
ExposureDose = {TOTAL[i]}
FrameDosesAndNumber = {TOTAL[i] / 2} 2
PriorRecordDose = {PRIOR[i]}
SubFramePath = D:\\raw\\frame{i}.tif
NumSubFrames = 2
DateTime = 05-Jan-26  09:45:0{RANKS[i]}
"""
    meta = root / (image + ".mdoc")
    meta.write_text(text)
    return spec(
        path, encoding="mrc2014", role="views", frames=3, views=views, mdoc=asset(meta)
    )


def cli(root, *args):
    return subprocess.run(
        [sys.executable, "-m", "wedgetomo.cli", "detector", *args],
        cwd=root,
        text=True,
        capture_output=True,
        timeout=18,
    )


def test_stack_order_tilt_retake_dose_and_cli(tmp_path):
    doc = stack(tmp_path)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(doc))
    request = detector.load(path)
    report = detector.inspect(request, tmp_path)
    assert [p.sha256 for p in report.planes] == [
        v["plane_sha256"] for v in doc["views"]
    ]
    assert [v.acquisition for v in report.plan.association.matched] == list(RANKS)
    assert not report.limits
    assert report.plan.request.views[2].exclusion == "blur"
    assert report.plan.request.views[0].prior_e_A2 == 0.25 + 0.5
    assert report.plan.space.peak_growth_bytes == 0
    assert report.plan.space.shared_source_bytes == sum(
        (tmp_path / f.path).stat().st_size for f in request.assets()
    )
    result = cli(tmp_path, "inspect", path.name, "--progress")
    assert result.returncode == 0, result.stderr
    assert [json.loads(v)["completed"] for v in result.stderr.splitlines()] == [1, 2, 3]
    from_cli = json.loads(result.stdout)
    expected = report.model_dump(mode="json")
    for obj in (from_cli, expected):
        obj["plan"]["space"].pop("free_bytes")
    assert from_cli == expected
    schema = cli(tmp_path, "schema")
    assert (
        json.loads(schema.stdout)["properties"]["format"]["const"] == "wedge.detector/1"
    )
    path.write_text(path.read_text().replace('"frames": 3', '"frames": 2'))
    refused = cli(tmp_path, "inspect", path.name)
    assert refused.returncode == 1 and not refused.stdout
    error = json.loads(refused.stderr)
    assert (
        error["format"] == "wedge.detector-error/1" and error["code"] == "INVALID_INPUT"
    )
    path.write_text('{"format":"bad",' + json.dumps(doc)[1:])
    with pytest.raises(ValueError, match="uplicate"):
        detector.load(path)


@pytest.mark.parametrize(
    "wrong",
    (
        dict(id="first"),
        dict(section=1),
        dict(acquisition=1),
        dict(acquired_local="2026-01-05T08:00:00"),
        dict(prior_e_A2=0.25),
        dict(tilt_deg=-12.375),
        dict(exposure_e_A2=6.25),
        dict(plane_sha256=digest(ramp(1)[2])),
    ),
)
def test_wrong_but_plausible_projection_bindings(tmp_path, wrong):
    doc = stack(tmp_path)
    doc["views"][0].update(wrong)
    with pytest.raises(ValueError):
        detector.inspect(detector.Request.model_validate(doc), tmp_path)


@pytest.mark.parametrize(
    "before,after",
    (
        ("1.25", "0.125"),
        ("7 5", "5 7"),
        ("ZValue = 2", "ZValue = 1"),
        ("TiltAngle = 12.375", "TiltAngle = -12.375"),
        ("09:45:01", "09:45:02"),
        ("frame0.tif", "frame1.tif"),
        ("MinMaxMean = -32768 32767", "MinMaxMean = -32767 32767"),
        ("image-absent", "image-absent"),
        ("ExposureDose = 0.25", "ExposureDose = 0.125"),
    ),
)
def test_bad_mdoc_join_does_not_hide_original(tmp_path, before, after):
    doc = stack(tmp_path)
    m = tmp_path / doc["mdoc"]["path"]
    if before == "image-absent":
        m.rename(tmp_path / "disconnected.mdoc")
    else:
        text = m.read_text()
        assert before in text
        m.write_text(text.replace(before, after, 1))
        doc["mdoc"] = asset(m)
    with pytest.raises((ValueError, FileNotFoundError)):
        detector.inspect(detector.Request.model_validate(doc), tmp_path)
    independent = detector.Request.model_validate(doc | dict(mdoc=None, views=None))
    assert detector.inspect(independent, tmp_path).planes[0].sha256 == digest(
        ramp(1)[0]
    )


def test_raw_sampling_and_nonuniform_evidence(tmp_path):
    pytest.importorskip("imagecodecs")
    tf = pytest.importorskip("tifffile")
    views = stack(tmp_path, binning=4)
    movie = tmp_path / "frame1.tif"
    pixels = np.arange(2 * 13 * 21, dtype="<u2").reshape(2, 13, 21)
    tf.imwrite(movie, pixels, compression="lzw", photometric="minisblack")
    doc = spec(
        movie,
        encoding="tiff",
        role="movie",
        frames=2,
        mdoc=views["mdoc"],
        sampling=dict(
            angpix=0.32,
            origin="override",
            prior_angpix=1.25,
            evidence="raw camera note",
            reason="binned projection",
        ),
        exposure=exposure(1),
        frame_doses_e_A2=(0.125, 0.125),
    )
    r = detector.Request.model_validate
    verified = detector.inspect(r(doc), tmp_path)
    assert [p.sha256 for p in verified.planes] == list(map(digest, pixels))
    assert verified.plan.header.xy == (21, 13)
    assert verified.plan.association.image_xy == (7, 5)
    assert len(verified.plan.association.matched) == 1
    for corrupt in (
        dict(sampling=dict(angpix=0.32, origin="supplied", evidence="size")),
        dict(sampling=dict(angpix=1.25, origin="MDOC", evidence="size")),
        dict(frame_doses_e_A2=(0.125,)),
        dict(frame_doses_e_A2=(0.25, 0.25)),
        dict(frame_doses_e_A2=(0.05, 0.2)),
        dict(exposure=exposure(2)),
    ):
        with pytest.raises(ValueError):
            detector.inspect(r(doc | corrupt), tmp_path)
    other = tmp_path / "frame0.tif"
    movie.rename(other)
    with pytest.raises(ValueError, match="identity"):
        detector.inspect(r(doc | dict(file=asset(other))), tmp_path)


def test_routine_preview_skips_bulk_and_invalidates_on_change(tmp_path, monkeypatch):
    doc = stack(tmp_path)
    request = detector.Request.model_validate(doc)

    def no_bulk(*args, **kwargs):
        pytest.fail("read pixels or hashed a movie during preview")

    with monkeypatch.context() as m:
        m.setattr(detector, "_verify", no_bulk)
        m.setattr(detector.mrc2014.Header, "bands", no_bulk)
        assert not detector.preview(request, tmp_path).verified_pixels
    path = tmp_path / "views.mrc"
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="digest"):
        detector.inspect(request, tmp_path)
    path.write_bytes(raw)
    assert detector.inspect(request, tmp_path).verified_pixels


@pytest.mark.parametrize("missing", ["prior", "exposure", "both"])
def test_mdoc_prior_covers_excluded_sections(tmp_path, missing):
    doc = stack(tmp_path)
    for v in doc["views"]:
        if missing in ("prior", "both"):
            v["prior_e_A2"] = None
        if missing in ("exposure", "both"):
            v["exposure_e_A2"] = None
    # Acquisition order first, discarded, retry differs from both file orders.
    assert not detector.inspect(detector.Request.model_validate(doc), tmp_path).limits
    path = tmp_path / doc["mdoc"]["path"]
    path.write_text(
        path.read_text().replace("PriorRecordDose = 0.75", "PriorRecordDose = 0.25")
    )
    doc["mdoc"] = asset(path)
    with pytest.raises(ValueError, match="prior"):
        detector.inspect(detector.Request.model_validate(doc), tmp_path)
    # Pixels and original records remain accessible without endorsing the join.
    only = detector.Request.model_validate(doc | dict(views=None))
    report = detector.inspect(only, tmp_path)
    assert report.plan.association.matched[0].reported_prior_e_A2 == 0.25
    assert any("prior dose" in message for message in report.limits)


def test_complementary_exposure_sources(tmp_path):
    doc = stack(tmp_path)
    doc["views"][0]["prior_e_A2"] = None
    path = tmp_path / doc["mdoc"]["path"]
    text = path.read_text().replace("ExposureDose = 0.5\n", "")
    path.write_text(text.replace("PriorRecordDose = 0.75", "PriorRecordDose = 0.25"))
    doc["mdoc"] = asset(path)
    with pytest.raises(ValueError, match="prior dose"):
        detector.preview(detector.Request.model_validate(doc), tmp_path)
