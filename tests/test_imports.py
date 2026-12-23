"""Raw, measured and external import contracts. Use disposable source copies only."""

import json
import runpy
import shutil
from pathlib import Path

import mrcfile
import pytest
from PIL import Image

from wedgetomo import jobs, metadata, operations, projects, science, series, storage
from wedgetomo.recipes import Resources


@pytest.fixture
def inputs(tmp_path):
    files = tmp_path / "files"
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/miniature.py"))[
        "generate"
    ](files)
    return files


def stage(project, path, kind=None, pins=None, preview=False, save=False, **options):
    if kind:
        options["type"] = kind
    req = operations.definition(
        project, "import", [str(path)], pins or {}, options, Resources()
    )
    return operations.submit(project, req, dry_run=preview, save_only=save)


def inventory(project):
    return {
        str(f.relative_to(project)): storage.digest(f)
        for f in project.rglob("*")
        if f.is_file()
    }


def test_raw_association_and_complete_transfer(project, inputs, tmp_path):
    source = inventory(inputs)
    request = stage(project, inputs / "raw", preview=True)
    assert request["profile"] == "wedge.serialem-mdoc/1" and request["included"] == 4
    assert (
        request["metadata"]["frames"] == 8 and request["metadata"]["voltage_kv"] == 200
    )
    assert (
        request["metadata"]["producer_version"] is None
        and request["metadata"]["dose_records"] == 0
    )
    assert not jobs.status(project)
    saved = stage(
        project, inputs / "raw/metadata/toy.mrc.mdoc", "acquisition", track_source=True
    )
    rid = saved["revision"]
    raw = series.describe(project, rid)
    assert raw["kind"] == "acquisition" and raw["metadata"]["ordered_ids"] == [
        "v04",
        "v02",
        "v01",
        "v03",
    ]
    assert [v["nominal_deg"] for v in raw["metadata"]["views"]] == [-23, -23, 2, 49]
    assert len(raw["artifacts"]) == 7 and raw["metadata"]["applied"] == []
    assert all(v["pre_exposure_e_A2"] is None for v in raw["metadata"]["views"])
    assert raw["digests"]["source.mdoc"] == source["raw/metadata/toy.mrc.mdoc"]
    assert all(
        raw["digests"][f"movie-{i:04}.tif"] == source[f"raw/frames/v{n:02}.tif"]
        for i, n in enumerate([4, 2, 1, 3])
    )
    linked = stage(
        project,
        inputs / "prepared.json",
        "tilt-series",
        {"acquisition": saved["folder"]},
    )
    data = series.describe(project, linked["revision"])
    assert data["pins"] == {"acquisition": rid}
    assert data["metadata"]["raw_revision"] == rid
    assert data["metadata"]["applied"] == ["gain", "motion"]
    # Historical summary and native proof serialization must remain unchanged.
    assert not {"gain", "motion"} & data["metadata"].keys()
    item = next(iter(metadata.inspect(project, linked["revision"])["members"].values()))
    assets = {a["role"]: a for a in item["assets"]}
    gain, motion = item["history"]
    assert assets[gain["evidence"]]["kind"] == "gain"
    assert (
        assets[motion["evidence"]]["sha256"]
        == json.loads((inputs / "prepared.json").read_text())["motion"]["sha256"]
    )
    assert data["metadata"]["ordered_ids"] == raw["metadata"]["ordered_ids"]
    assert source == inventory(inputs)
    projects.backup(project, tmp_path / "archive")
    inputs.rename(tmp_path / "hidden")
    moved = tmp_path / "dest"
    status = projects.restore(tmp_path / "archive", moved)
    assert len(status["external"]) == 6 and all(
        r["status"] == "missing" for r in status["external"]
    )
    assert series.describe(moved, rid) == raw
    assert series.describe(moved, linked["revision"]) == data
    select = operations.definition(
        moved, "exclude", ["2"], {}, {"ids": ["v04"], "reason": "blur"}, Resources()
    )
    assert operations.submit(moved, select)["state"] == "succeeded"


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("[ZValue = 3]", "[ZValue = 0]"),
        ("[ZValue = 2]", "[ZValue = 4]"),
        ("[ZValue = 2]", "[Image = a.tif]"),
        ("TiltAngle = -23.0", "TiltAngle = nan"),
        ("TiltAngle = -23.0", "TiltAngle = 93.0"),
        ("TiltAngle = -23.0", "TiltAngle = 3.0\nTiltAngle = -23.0"),
        ("RotationAngle = 90.0", "RotationAngle = 92.0"),
        ("Binning = 1", "Binning = 4"),
        ("NumSubFrames = 2", "NumSubFrames = 1"),
        ("v04.tif", "v02.tif"),
        ("11:05:04", "11:05:02"),
        ("PixelSpacing = 2.5", "PixelSpacing = 5.0"),
        ("SerialEM:", "Unknown:"),
        ("ImageFile = toy.mrc", "ImageFile = wrong.mrc"),
        ("PriorRecordDose = 0", "PriorRecordDose = 1.7"),
        ("DataMode = 1", "DataMode = 1\nMontage = 1"),
        ("ImageSize = 9 7", "ImageSize = 7 9"),
    ],
)
def test_invalid_metadata_rolls_back_before_definition(
    project, inputs, field, replacement
):
    doc = inputs / "raw/metadata/toy.mrc.mdoc"
    initial = inventory(project)
    original = doc.read_text()
    assert field in original
    doc.write_text(original.replace(field, replacement, 1))
    with pytest.raises(ValueError):
        stage(project, inputs / "raw")
    assert initial == inventory(project)


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "extra",
        "duplicate",
        "link",
        "incomplete",
        "wrong-mode",
        "gain",
        "two-gains",
        "two-sidecars",
    ],
)
def test_dependency_conflicts_never_change_existing_project(damage, project, inputs):
    stage(project, inputs / "A")
    initial = inventory(project)
    path = inputs / "raw"
    doc = path / "metadata/toy.mrc.mdoc"
    gain = path / "gain/gain_ref.mrc"
    movie = path / "frames/v04.tif"
    match damage:
        case "missing":
            movie.unlink()
        case "extra":
            shutil.copyfile(movie, path / "frames/unmapped.tif")
        case "duplicate":
            shutil.copyfile(movie, path / "frames/v03.tif")
        case "link":
            movie.unlink()
            movie.symlink_to(path / "frames/v03.tif")
        case "incomplete":
            movie.write_bytes(movie.read_bytes()[:118])
        case "wrong-mode":
            image = Image.new("RGB", (9, 7))
            image.save(movie, save_all=True, append_images=[image.copy()])
        case "gain":
            with mrcfile.open(gain, "r+") as m:
                m.data[1, 2] = 0
        case "two-gains":
            shutil.copyfile(gain, path / "gain_ref.mrc")
        case "two-sidecars":
            shutil.copyfile(doc, path / "metadata/other.mrc.mdoc")
    with pytest.raises((OSError, ValueError)):
        stage(project, path)
    assert initial == inventory(project)


def test_frozen_movies_are_verified_again_on_launch(project, inputs):
    from wedgetomo import runner

    req = stage(project, inputs / "raw", save=True)
    assert len(req["config"]["parameters"]["dependencies"]) == 5
    file = inputs / "raw/frames/v03.tif"
    image = Image.new("L", (9, 7), color=120)
    image.save(file, save_all=True, append_images=[image.copy()])
    before = inventory(project)
    with pytest.raises(ValueError, match="digest"):
        runner.run(project, 1)
    assert before == inventory(project)
    assert not jobs.status(project, 1)["attempts"]


def test_missing_sampling_and_missing_gain_are_explicit(project, inputs):
    doc = inputs / "raw/metadata/toy.mrc.mdoc"
    doc.write_text(doc.read_text().replace("PixelSpacing = 2.5\n", ""))
    (inputs / "raw/gain/gain_ref.mrc").unlink()
    with pytest.raises(ValueError, match="supply --angpix"):
        stage(project, inputs / "raw")
    result = stage(project, doc, "acquisition", angpix=3.75)
    data = series.describe(project, result["revision"])["metadata"]
    assert "gain reference" in data["unknown"] and data["gain_sha256"] is None
    assert data["sampling_source"] == "supplied" and data["angpix"] == 3.75
    assert operations.compatibility(project, "1", "align")["eligibility"] == {
        "align": "requires prepared projections"
    }
    with pytest.raises(ValueError):
        stage(project, inputs / "raw", angpix=float("nan"))


@pytest.mark.parametrize(
    "field", ["nominal", "id", "order", "movie", "voltage", "gain"]
)
def test_measured_wrong_acquisition_link(project, inputs, field):
    stage(project, inputs / "raw")
    before = inventory(project)
    path = inputs / "prepared.json"
    config = json.loads(path.read_text())
    a, b = config["views"][:2]
    match field:
        case "nominal":
            a.update(nominal_deg=2, effective_deg=2)
        case "id":
            a["id"], b["id"] = b["id"], a["id"]
        case "order":
            a["acquisition"], b["acquisition"] = b["acquisition"], a["acquisition"]
        case "movie":
            a["movie"], b["movie"] = b["movie"], a["movie"]
        case "voltage":
            config["acquisition"]["voltage_kv"] = 230.0
        case "gain":
            config["gain"] = {
                "path": "reference.mrc",
                "sha256": storage.digest(inputs / "reference.mrc"),
            }
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="MDOC|acquisition"):
        stage(project, path, "tilt-series", {"acquisition": "1"})
    assert before == inventory(project)


def test_external_xf_and_attached_volume(project, inputs):
    base = inputs / "aligned"
    record = base / "series.json"
    cfg = json.loads(record.read_text())
    xf = base / "global.xf"
    xf.write_text("1 0 0 1 0 0\n" * 4)
    cfg["fit"]["transforms"] = {"path": xf.name, "sha256": storage.digest(xf)}
    record.write_text(json.dumps(cfg))
    out = stage(project, base, "alignment")
    assert out["eligibility"]["extract-volume"] == "available"
    req = operations.definition(
        project, "extract-volume", ["1"], {}, {"index": 1}, Resources()
    )
    vol = operations.submit(project, req)
    member = metadata.inspect(project, out["revision"])["members"]["A"]
    assert member["aligned_ids"] == [v["id"] for v in cfg["views"]]
    assert member["fit"]["method"] == "identity"
    assert member["fit"]["producer"] == "synthetic fixture"
    (metric,) = member["metrics"]
    assert (metric["name"], metric["count"], metric["unit"], metric["value"]) == (
        "mean residual",
        4,
        "nm",
        0,
    )
    assert (
        member["acquisition"]["sampling"]["angpix"]
        == cfg["acquisition"]["sampling"]["angpix"]
    )
    assert member["acquisition"]["binning"] == cfg["binning"]
    assert [a["weighting"] for a in member["associated"]] == [
        "test branch 0",
        "test branch 1",
    ]
    extracted = metadata.inspect(project, vol["revision"])["members"]["A"]["volume"]
    assert (
        extracted["producer"] == "synthetic fixture"
        and extracted["weighting"] == "test branch 1"
    )
    assert extracted["parents"] == [cfg["stack"]["sha256"]]
    wrong = metadata.inspect(project, vol["revision"])["members"]["A"]
    wrong["history"].append(
        dict(operation="ctf", state="applied", branch="volume", model="phase flip")
    )
    with pytest.raises(ValueError, match="unsupported measured volume"):
        science.Member.model_validate_json(json.dumps(wrong))
    altered = metadata.inspect(project, vol["revision"])["members"]["A"]
    altered["volume"].update(shape_xyz=[57, 43, 4], voxel_A=[25.0] * 3)
    with pytest.raises(ValueError, match="volume grid"):
        science.Member.model_validate_json(json.dumps(altered))
    assert storage.digest(base / "branch1.mrc") == storage.digest(
        project / vol["folder"] / "attempt-001/outputs/volume.mrc"
    )
    initial = inventory(project)
    cfg["views"][2]["transform"]["shift_px"][0] = 2
    record.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="XF contradicts"):
        stage(project, base, "alignment")
    assert initial == inventory(project)


@pytest.mark.parametrize(
    "offset,pattern,values,error",
    [
        (16, "3i", (1, 0, 0), "origin"),
        (196, "3f", (0.0, 0.0, -1.25), "origin"),
        (64, "3i", (2, 1, 3), "axes"),
        (52, "3f", (90.0, 89.9, 90.0), "axes"),
        (28, "3i", (5, 4, 4), "grid"),
        (108, "i", (20280,), "MRC2014"),
        (88, "2i", (1, 1024), "MRC2014"),
        (40, "3f", (13.0, 10.0, 7.5), "sampling"),
        (40, "3f", (15.0, 12.0, 9.0), "sampling"),
        (40, "3f", (12.5, 0.0, 7.5), "sampling"),
        (40, "3f", (0.0, 0.0, 0.0), "missing sampling"),
        (1024, "f", (-0.000001,), "mask values"),
        (1024, "f", (1.0001,), "mask values"),
        (1024, "f", (float("nan"),), "nonfinite"),
    ],
)
def test_mask_mismatch_never_publishes(project, inputs, offset, pattern, values, error):
    import struct

    stage(project, inputs / "reference.mrc", "reference")
    mask = inputs / "mask.mrc"
    with mask.open("r+b") as stream:
        stream.seek(offset)
        stream.write(struct.pack("<" + pattern, *values))
    original = inventory(inputs)
    before = inventory(project)
    with pytest.raises(ValueError, match=error):
        stage(project, mask, "mask", {"reference": "1"})
    assert inventory(inputs) == original and inventory(project) == before


def test_mask_geometry_values_and_exact_reference(project, inputs):
    import struct

    import numpy as np

    stage(project, inputs / "reference.mrc", "reference")
    for name, value_type in (("mask.mrc", "binary"), ("soft.mrc", "soft")):
        meta = stage(project, inputs / name, "mask", {"reference": "1"}, preview=True)
        assert meta["metadata"]["values"] == value_type and meta["metadata"]["grid"][
            "shape_xyz"
        ] == [5, 4, 3]
    path = inputs / "mask.mrc"
    with path.open("r+b") as stream:
        stream.seek(40)
        stream.write(struct.pack("<3f", 0, 0, 0))
    original = storage.digest(path)
    meta = stage(project, path, "mask", {"reference": "1"}, angpix=2.5)
    actual = series.describe(project, meta["revision"])
    assert actual["digests"]["mask.mrc"] == original == storage.digest(path)
    assert actual["metadata"]["sampling_source"] == "supplied"
    with pytest.raises(ValueError, match="sampling"):
        stage(project, inputs / "reference.mrc", "reference", angpix=9)
    with pytest.raises(ValueError, match="duplicates"):
        stage(
            project,
            inputs / "soft.mrc",
            "mask",
            {"reference": stage(project, inputs / "soft.mrc", "reference")["revision"]},
        )
    bad = inputs / "swapped.mrc"
    with mrcfile.new(
        bad, data=(np.arange(60) % 2).reshape((3, 5, 4)).astype("<f4")
    ) as m:
        m.voxel_size = 2.5
    with pytest.raises(ValueError, match="dimensions"):
        stage(project, bad, "mask", {"reference": "1"})
    with pytest.raises(ValueError, match="reference"):
        stage(project, path, "mask", angpix=2.5)
    with pytest.raises(ValueError, match="reference"):
        stage(project, path, "mask", {"reference": "2"}, angpix=2.5)


@pytest.mark.parametrize(
    "fault", ["camera", "partial-camera", "low-prior", "resolution", "aspect"]
)
def test_acquisition_contradictions_even_without_title_camera(project, inputs, fault):
    import re

    raw = inputs / "raw"
    doc = raw / "metadata/toy.mrc.mdoc"
    text = doc.read_text()
    if fault in ("resolution", "aspect"):
        movie = raw / "frames/v04.tif"
        a, b = Image.new("L", (9, 7)), Image.new("L", (9, 7), color=15)
        dpi = (50800000, 50800000 if fault == "resolution" else 101600000)
        a.save(movie, save_all=True, append_images=[b], dpi=dpi)
    elif fault == "low-prior":
        prior = iter(("0.03", "0.01", "0", "0.02"))
        text = re.sub(
            "PriorRecordDose = 0", lambda _: "PriorRecordDose = " + next(prior), text
        )
        text = text.replace("ExposureDose = 0", "ExposureDose = 2").replace(
            "FrameDosesAndNumber = 0", "FrameDosesAndNumber = 1"
        )
    else:
        text = text.replace("Binning = 1", "CameraIndex = 2\nBinning = 1")
        text = text.replace(
            "CameraIndex = 2", "CameraIndex = 3" if fault == "camera" else "", 1
        )
    doc.write_text(text)
    before = inventory(project)
    with pytest.raises(ValueError, match="camera|dose|resolution"):
        stage(project, raw)
    assert before == inventory(project)


def test_consistent_detector_calibration_and_extra_prior_exposure(project, inputs):
    import re

    raw = inputs / "raw"
    doc = raw / "metadata/toy.mrc.mdoc"
    prior = iter(("6.3", "2", "0", "4.3"))
    text = re.sub(
        "PriorRecordDose = 0",
        lambda _: "PriorRecordDose = " + next(prior),
        doc.read_text(),
    )
    text = text.replace("Binning = 1", "CameraIndex = 3\nBinning = 1")
    doc.write_text(
        text.replace("ExposureDose = 0", "ExposureDose = 2").replace(
            "FrameDosesAndNumber = 0", "FrameDosesAndNumber = 1"
        )
    )
    a, b = Image.new("L", (9, 7)), Image.new("L", (9, 7), color=15)
    a.save(
        raw / "frames/v04.tif",
        save_all=True,
        append_images=[b],
        dpi=(101600000, 101600000),
    )
    result = stage(project, raw)
    data = series.describe(project, result["revision"])["metadata"]
    assert [v["pre_exposure_e_A2"] for v in data["views"]] == [6.3, 2, 0, 4.3]


@pytest.mark.parametrize(
    "fault",
    [
        "single-frame",
        "gain",
        "gain-flags",
        "version",
        "extra",
        "constant",
        "stack-version",
        "stack-extra",
    ],
)
def test_rehashed_measured_dependencies_must_remain_valid(project, inputs, fault):
    import struct

    stage(project, inputs / "A")
    before = inventory(project)
    if fault in ("single-frame", "gain", "gain-flags"):
        record = inputs / "prepared.json"
        path = inputs / (
            "raw/frames/v04.tif" if fault == "single-frame" else "raw/gain/gain_ref.mrc"
        )
    else:
        record = inputs / "aligned/series.json"
        path = record.parent / (
            "stack.mrc" if fault.startswith("stack") else "branch0.mrc"
        )
    original = storage.digest(path)
    if fault == "single-frame":
        Image.new("L", (9, 7), color=17).save(path)
    elif fault == "gain":
        shutil.copyfile(inputs / "reference.mrc", path)
    else:
        data = bytearray(path.read_bytes())
        if fault == "constant":
            data[1024:] = bytes(len(data) - 1024)
        else:
            offset = (
                108
                if fault.endswith("version")
                else 156
                if fault == "gain-flags"
                else 120
            )
            struct.pack_into("<i", data, offset, 20999)
        path.write_bytes(data)
    assert original in record.read_text()
    record.write_text(record.read_text().replace(original, storage.digest(path)))
    for preview in (True, False):
        with pytest.raises(
            ValueError, match="frame count|gain|metadata|version|MRC2014|constant"
        ):
            stage(project, record, preview=preview)
        assert before == inventory(project)


@pytest.mark.parametrize("fault", ["view", "prior"])
def test_raw_pin_cannot_be_bypassed_with_renamed_sidecar(project, inputs, fault):
    import re

    from wedgetomo import acquisition, measured

    file = inputs / "prepared.json"
    doc = inputs / "raw/metadata/toy.mrc.mdoc"
    source = file.read_text()
    if fault == "prior":
        old = storage.digest(doc)
        prior = iter(("6", "2", "0", "4"))
        text = re.sub(
            "PriorRecordDose = 0",
            lambda _: "PriorRecordDose = " + next(prior),
            doc.read_text(),
        )
        doc.write_text(
            text.replace("ExposureDose = 0", "ExposureDose = 2").replace(
                "FrameDosesAndNumber = 0", "FrameDosesAndNumber = 1"
            )
        )
        source = source.replace(old, storage.digest(doc))
    job = stage(project, inputs / "raw")
    before = inventory(project)
    renamed = doc.with_suffix(".txt")
    shutil.copyfile(doc, renamed)
    data = json.loads(source.replace(doc.name, renamed.name))
    if fault == "view":
        a, b = data["views"][:2]
        a["id"], b["id"] = b["id"], a["id"]
    else:
        for row in data["views"]:
            row.update(
                pre_exposure_e_A2=row["acquisition"] - 1,
                dose_evidence=data["acquisition"]["metadata"],
            )
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="pinned acquisition"):
        acquisition.match(
            measured.read_series(file), series.describe(project, job["revision"])
        )
    for preview in (True, False):
        with pytest.raises(ValueError, match="MDOC"):
            stage(project, file, "tilt-series", {"acquisition": "1"}, preview=preview)
        assert inventory(project) == before


def test_old_attached_map_stays_readable_but_cannot_be_reused(
    project, inputs, monkeypatch
):
    import struct

    from wedgetomo import maps

    record = inputs / "aligned/series.json"
    source = record.parent / "branch0.mrc"
    old = storage.digest(source)
    with source.open("r+b") as stream:
        stream.seek(108)
        stream.write(struct.pack("<i", 20999))
    record.write_text(record.read_text().replace(old, storage.digest(source)))
    # Reproduce the earlier read policy for the two historical jobs only.
    previous = maps.inspect
    alternate = record.parent / "branch1.mrc"
    with monkeypatch.context() as patch:
        patch.setattr(
            maps,
            "inspect",
            lambda p, **kw: previous(
                alternate if storage.digest(p) == storage.digest(source) else p, **kw
            ),
        )
        attached = stage(project, record)
        request = operations.definition(
            project, "extract-volume", ["1"], {}, {"index": 0}, Resources()
        )
        extracted = operations.submit(project, request)
    stage(project, inputs / "reference.mrc", "reference")
    stage(project, inputs / "mask.mrc", "mask", {"reference": "3"})
    link = operations.definition(
        project, "link", ["2"], {"reference": "3", "mask": "4"}, {}, Resources()
    )
    initial = inventory(project)
    for job, key in [(attached, "extract-volume"), (extracted, "link")]:
        assert series.describe(project, job["revision"])["revision"] == job["revision"]
        assert (
            "unsupported"
            in operations.compatibility(project, str(job["job"]), key)["eligibility"][
                key
            ]
        )
    for req in (request, link):
        for preview in (True, False):
            with pytest.raises(ValueError, match="MRC2014"):
                operations.submit(project, req, dry_run=preview)
            assert inventory(project) == initial
    alternate_req = operations.definition(
        project, "extract-volume", ["1"], {}, {"index": 1}, Resources()
    )
    assert operations.submit(project, alternate_req)["state"] == "succeeded"


@pytest.mark.parametrize(
    "priors,accepted",
    [
        ([0.5, 2.5, 4.5, 6.5], True),
        ([0.5, None, 4.5, None], True),
        ([None, None, None, None], True),
        ([0.5, 1.5, 2.5, 3.5], False),
        ([0, None, 2, None], False),
        ([0, 0, 0, 0], False),
        ([None, None, 3.8, None], False),
    ],
)
def test_known_exposures_constrain_external_priors(project, inputs, priors, accepted):
    path = inputs / "raw/metadata/toy.mrc.mdoc"
    prior = storage.digest(path)
    text = (
        path.read_text()
        .replace("PriorRecordDose = 0\n", "")
        .replace("ExposureDose = 0", "ExposureDose = 2")
        .replace("FrameDosesAndNumber = 0", "FrameDosesAndNumber = 1")
    )
    path.write_text(text)
    record = inputs / "prepared.json"
    evidence = inputs / "dose.json"
    evidence.write_text(json.dumps(priors))
    config = json.loads(record.read_text().replace(prior, storage.digest(path)))
    for view in config["views"]:
        val = priors[view["acquisition"] - 1]
        view.update(
            pre_exposure_e_A2=val,
            dose_evidence=None
            if val is None
            else {"path": evidence.name, "sha256": storage.digest(evidence)},
        )
    record.write_text(json.dumps(config))
    stage(project, inputs / "raw")
    before = inventory(project)
    for roles in ({}, {"acquisition": "1"}):
        if accepted:
            stage(project, record, "tilt-series", roles, preview=True)
        else:
            with pytest.raises(ValueError, match="dose"):
                stage(project, record, "tilt-series", roles)
        assert inventory(project) == before


def test_preflight_retires_unverified_measured_inputs_without_rewriting_history(
    project, inputs, monkeypatch
):
    from wedgetomo import catalog

    with monkeypatch.context() as old:
        old.setattr(catalog, "INTAKE", "prior-import-policy")
        raw = stage(project, inputs / "raw")
        job = stage(
            project, inputs / "prepared.json", "tilt-series", {"acquisition": "1"}
        )
        selection = operations.definition(
            project,
            "exclude",
            ["2"],
            {},
            {"ids": ["v02"], "reason": "prior"},
            Resources(),
        )
        saved = operations.submit(project, selection)
        history = [series.describe(project, v["revision"]) for v in (raw, job, saved)]
    initial = inventory(project)
    for n, old_record in enumerate(history, 1):
        assert series.describe(project, old_record["revision"]) == old_record
        assert all(
            "read-only" in s
            for s in operations.compatibility(project, str(n), None)[
                "eligibility"
            ].values()
        )
    with pytest.raises(ValueError, match="historical"):
        stage(project, inputs / "prepared.json", "tilt-series", {"acquisition": "1"})
    for n in ("2", "3"):
        for preview in (False, True):
            req = operations.definition(
                project,
                "exclude",
                [n],
                {},
                {"ids": ["v04"], "reason": "new"},
                Resources(),
            )
            with pytest.raises(ValueError, match="historical"):
                operations.submit(project, req, dry_run=preview)
    assert inventory(project) == initial
    new = stage(
        project,
        inputs / "prepared.json",
        "tilt-series",
        {"previous": "2"},
        reason="verify with current importer",
    )
    assert (
        series.describe(project, new["revision"])["pins"]["previous"] == job["revision"]
    )
    next_req = operations.definition(
        project, "exclude", ["4"], {}, {"ids": ["v04"], "reason": "new"}, Resources()
    )
    assert operations.submit(project, next_req)["state"] == "succeeded"


def test_disqualified_historical_reference_cannot_supply_a_new_mask(
    project, inputs, monkeypatch
):
    import struct

    from wedgetomo import maps

    path = inputs / "reference.mrc"
    alternate = inputs / "original.mrc"
    shutil.copyfile(path, alternate)
    with path.open("r+b") as stream:
        stream.seek(40)
        stream.write(struct.pack("<fff", 5 * 2.5000023, 4 * 2.4999979, 3 * 2.5))
    previous = maps.inspect
    with monkeypatch.context() as old:
        old.setattr(
            maps,
            "inspect",
            lambda f, **kw: previous(
                alternate if storage.digest(f) == storage.digest(path) else f, **kw
            ),
        )
        ref = stage(project, path, "reference", angpix=2.5)
        linked = stage(project, inputs / "mask.mrc", "mask", {"reference": "1"})
    before = inventory(project)
    for job in (ref, linked):
        assert (
            "unsupported"
            in operations.compatibility(project, str(job["job"]), "link")[
                "eligibility"
            ]["link"]
        )
    for preview in (True, False):
        with pytest.raises(ValueError, match="anisotropic"):
            stage(
                project,
                inputs / "soft.mrc",
                "mask",
                {"reference": "1"},
                preview=preview,
            )
        assert before == inventory(project)


def test_unapplied_fit_and_binned_detector(project, inputs):
    base = inputs / "aligned"
    file = base / "series.json"
    data = json.loads(file.read_text())
    data.update(applied=[], volumes=[], binning=2)
    data["acquisition"]["sampling"]["angpix"] = 1.25
    data["acquisition"]["detector_xy"] = [18, 14]
    file.write_text(json.dumps(data))
    result = stage(project, base, "tilt-series")
    member = metadata.inspect(project, result["revision"])["members"]["A"]
    assert member["stage"] == "fitted" and not member["aligned"]
    assert member["views"][0]["transform"]["rigid"] == data["views"][0]["transform"]
    assert member["stack"] == "stack.mrc"
    assert member["acquisition"]["binning"] == 2
    assert member["acquisition"]["sampling"]["angpix"] == 1.25
    assert member["acquisition"]["detector_xy"] == [18, 14]
    assert member["frame"]["angpix"] == 2.5
    assert [v["state"] for v in member["history"] if v["operation"] == "alignment"] == [
        "estimated"
    ]
    assert (
        next(a["sha256"] for a in member["assets"] if a["role"] == "stack.mrc")
        == data["stack"]["sha256"]
    )

    member["history"][0]["settings"][0]["value"] = 3
    with pytest.raises(ValueError, match="bin factor"):
        science.Member.model_validate_json(json.dumps(member))
    member["history"][0]["settings"][0]["value"] = 2
    member["fit"]["axis_deg"] = 90.0
    with pytest.raises(ValueError, match="fit axis"):
        science.Member.model_validate_json(json.dumps(member))
    member["fit"]["axis_deg"] = 0.0
    member["acquisition"]["detector_xy"] = [3, 2]
    with pytest.raises(ValueError, match="detector size"):
        science.Member.model_validate_json(json.dumps(member))

    member["history"].append(
        {"operation": "resample", "state": "applied", "model": "test"}
    )
    member["acquisition"]["prepared"].update(origin="derived", reason="resample")
    with pytest.raises(ValueError, match="unexplained crop"):
        science.Member.model_validate_json(json.dumps(member))
    member["acquisition"]["detector_xy"] = [18, 14]
    science.Member.model_validate_json(json.dumps(member))


def test_historical_aligned_grid_comes_from_verified_manifest(project, inputs):
    import hashlib

    import numpy as np

    from wedgetomo import canonical

    folder = inputs / "aligned"
    file = folder / "series.json"
    record = json.loads(file.read_text())
    generate = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/miniature.py")
    )
    with mrcfile.open(folder / "stack.mrc") as image:
        data = np.pad(image.data, ((0, 0), (1, 1), (1, 1)))
    record.update(
        volumes=[],
        stack_xy=[11, 9],
        stack=generate["write"](folder, "padded.mrc", data, stack=True),
    )
    for view, plane in zip(record["views"], data, strict=True):
        view["plane_sha256"] = hashlib.sha256(plane.tobytes()).hexdigest()
    file.write_text(json.dumps(record))
    rev = stage(project, folder, "alignment")["revision"]
    original = series.describe(project, rev)["metadata"]
    original.pop("prepared_xy")

    def convert():
        with storage.transaction(project, reading=True) as db:
            result = canonical._legacy(
                project,
                db,
                rev,
                "measured-alignment",
                json.loads(json.dumps(original)),
                {},
                canonical.artifacts(db, rev),
            )
        return result.members[0]

    member = convert()
    assert member.frame.xy == (9, 7)
    assert member.views[0].transform.target.xy == (11, 9)
    assert member.views[0].transform.forward(3, 4) == (4, 5)
    (project / "objects" / rev / "record.json").write_text("changed")
    unknown = convert()
    assert unknown.frame.xy == (11, 9)
    assert unknown.unlocated[0].rigid == member.views[0].transform.rigid
    assert (
        unknown.views[0].transform is None
        and unknown.views[0].transform_state == "unknown"
    )
    assert any("cannot be evaluated" in gap for gap in unknown.gaps)


def test_measured_quality_and_grid_must_agree(project, inputs):
    rev = stage(project, inputs / "aligned", "alignment")["revision"]
    member = metadata.inspect(project, rev)["members"]["A"]
    member["metrics"][0]["value"] = -5.0
    with pytest.raises(ValueError, match="negative norm"):
        science.Member.model_validate_json(json.dumps(member))
    member["metrics"][0]["value"] = 0.0
    member["associated"][0].update(shape_xyz=[57, 43, 4], voxel_A=[25.0] * 3)
    with pytest.raises(ValueError, match="associated volume grid"):
        science.Member.model_validate_json(json.dumps(member))


def test_rounded_dose_and_original_readouts_follow_pinned_acquisition(project, inputs):
    import re

    path = inputs / "raw/metadata/toy.mrc.mdoc"
    before = storage.digest(path)
    priors = [0.0, 1.99999, 4.0, 6.0]
    raw = (
        path.read_text()
        .replace("ExposureDose = 0", "ExposureDose = 2")
        .replace("FrameDosesAndNumber = 0", "FrameDosesAndNumber = 1")
    )
    parts = raw.split("[ZValue = ")
    for i, item in enumerate(parts[1:], 1):
        rank = int(re.search(r"v0([1-4])\.tif", item)[1])
        parts[i] = item.replace(
            "PriorRecordDose = 0", f"PriorRecordDose = {priors[rank - 1]}"
        )
    path.write_text("[ZValue = ".join(parts))
    prepared = inputs / "prepared.json"
    cfg = json.loads(prepared.read_text().replace(before, storage.digest(path)))
    for view in cfg["views"]:
        view["pre_exposure_e_A2"] = priors[view["acquisition"] - 1]
        view["dose_evidence"] = cfg["acquisition"]["metadata"]
    prepared.write_text(json.dumps(cfg))
    acq = stage(project, path, "acquisition")
    linked = stage(project, prepared, "tilt-series", {"acquisition": acq["folder"]})
    standalone = stage(project, prepared, "tilt-series")
    for job in (acq, linked, standalone):
        member = metadata.inspect(project, job["revision"])["members"]["toy"]
        check = science.Member.model_validate_json(json.dumps(member))
        assert [
            v.prior_e_A2 for v in sorted(check.views, key=lambda x: x.acquisition)
        ] == priors
        assert all(
            v.frames.group_dose(1) == 1 and v.dose_e_A2 == 2 and v.acquired_local
            for v in check.views
        )
        a, b = member["views"][:2]
        first, second = a["acquired_local"], b["acquired_local"]
        assert first > second
        for left, right in (
            (first, first),
            (second, first),
            ("2026-02-30T01:21:01", second),
        ):
            a["acquired_local"], b["acquired_local"] = left, right
            with pytest.raises(ValueError):
                science.Member.model_validate_json(json.dumps(member))
        a["acquired_local"], b["acquired_local"] = first, second
        for view in member["views"]:
            view["prior_e_A2"] = [1000, 1001.9995, 1004, 1006][view["acquisition"] - 1]
        with pytest.raises(ValueError, match="prior dose"):
            science.Member.model_validate_json(json.dumps(member))


@pytest.mark.parametrize("extension", ["MRC", "mRc"])
def test_acquisition_recovers_original_imagefile_case(project, inputs, extension):
    path = inputs / "raw/metadata/toy.mrc.mdoc"
    renamed = path.rename(path.with_name(f"toy.{extension}.mdoc"))
    with pytest.raises(ValueError, match="ImageFile and MDOC"):
        stage(project, renamed, "acquisition", preview=True)
    renamed.write_text(
        renamed.read_text().replace(
            "ImageFile = toy.mrc", f"ImageFile = toy.{extension}"
        )
    )
    assert stage(project, renamed, "acquisition", preview=True)["included"] == 4
    saved = stage(project, renamed, "acquisition")
    assert saved["state"] == "succeeded"
    member = metadata.inspect(project, saved["revision"])["members"]["toy"]
    assert all(v["acquired_local"] for v in member["views"])


@pytest.mark.parametrize(
    "case",
    [
        "axis",
        "basename",
        "identity",
        "bytes",
        "missing",
        "rank",
        "chronology",
        "angle",
        "role",
        "duplicate",
        "ts1",
        "flip",
    ],
)
def test_serialem_profile_remains_in_force_after_publication(project, inputs, case):
    item = stage(project, inputs / "raw", "acquisition")
    record = metadata.inspect(project, item["revision"])["members"]["toy"]
    first, second = record["views"][:2]
    source = {a["role"]: a for a in record["assets"]}
    if case == "axis":
        record["axis_deg"] = 90.0
    if case == "basename":
        first["source_label"] = second["source_label"].upper()
    if case == "identity":
        first["id"] = first["exposure"] = record["projection_ids"][0] = "v91"
    if case == "bytes":
        src = source[first["frames"]["movie"]]
        other = source[second["frames"]["movie"]]
        assert src["path"] != other["path"]
        other["sha256"] = src["sha256"]
        other["size"] = src["size"]
    if case == "missing":
        for v in record["views"]:
            v["acquisition"] = None
    if case == "rank":
        first["acquisition"] = 6
    if case == "chronology":
        first["acquired_local"] = None
    if case == "angle":
        first["nominal_deg"] += 1.0
    if case == "role":
        a, b = first["frames"], second["frames"]
        a["movie"], b["movie"] = b["movie"], a["movie"]
    if case == "duplicate":
        record["views"][0]["id"] = second["id"]
    if case == "ts1":
        first["source_label"] = "2Dvs3D_53-1_00001_55.0_Jul31_12.1.tif"
    if case == "flip":
        record["window"] = dict(
            detector=record["frame"],
            start_xy=[0, 0],
            extent_xy=[9, 7],
            flip_x=True,
            flip_y=False,
            binning=1.0,
        )
    with pytest.raises(ValueError):
        science.Member.model_validate_json(json.dumps(record))


def test_verified_preparation_mdoc_restores_missing_original_dose(project, inputs):
    from wedgetomo import canonical
    from wedgetomo.snapshot import Snapshot

    path = inputs / "raw/metadata/toy.mrc.mdoc"
    original = storage.digest(path)
    path.write_text(
        path.read_text()
        .replace("ExposureDose = 0", "ExposureDose = 2")
        .replace("FrameDosesAndNumber = 0", "FrameDosesAndNumber = 1")
        .replace("PriorRecordDose = 0", "")
    )
    prepared = inputs / "prepared.json"
    prepared.write_text(prepared.read_text().replace(original, storage.digest(path)))
    raw = stage(project, path, "acquisition")
    linked = stage(project, prepared, "tilt-series", {"acquisition": raw["folder"]})
    with storage.transaction(project, reading=True) as db:
        before = metadata.load(db, raw["revision"])
        original = before.members["toy"]
        views = tuple(
            v.model_copy(
                update={"frames": v.frames.model_copy(update={"uniform_e_A2": None})}
            )
            for v in original.views
        )
        unavailable = original.model_copy(
            update={
                "views": views,
                "gaps": ("original MDOC not available for frame dose readback",),
            }
        )
        parent = Snapshot.freeze(
            before.header.provenance, (unavailable,), dict(before.blocks)
        )
        m = json.loads(
            storage.one(
                db, "SELECT metadata FROM revisions WHERE id=?", linked["revision"]
            )[0]
        )
        canonical._acquisition_context(project, db, linked["revision"], m, parent)
    assert all(v["frame_dose_e_A2"] == 1 for v in m["views"])


@pytest.mark.parametrize("change", ["alias", "window", "motion", "gain"])
def test_measured_profile_survives_transfer(project, inputs, change):
    raw = stage(project, inputs / "raw", "acquisition")
    saved = stage(
        project, inputs / "prepared.json", "tilt-series", {"acquisition": raw["folder"]}
    )
    record = metadata.inspect(project, saved["revision"])["members"]["toy"]
    assets = {a["role"]: a for a in record["assets"]}
    gain, motion = record["history"]
    if change == "alias":
        stack = assets[record["stack"]]
        assets[gain["evidence"]].update(sha256=stack["sha256"], size=stack["size"])
    if change == "window":
        detector = dict(record["frame"], name="original", xy=[13, 13])
        record["window"] = dict(
            detector=detector,
            start_xy=[4, 5],
            extent_xy=[9, 7],
            flip_x=True,
            flip_y=True,
            binning=1.0,
        )
        record["acquisition"]["detector_xy"] = detector["xy"]
    if change == "motion":
        motion["evidence"] = None
    if change == "gain":
        gain["evidence"] = None
    with pytest.raises(
        ValueError, match="gain source|detector window|correction evidence"
    ):
        science.Member.model_validate_json(json.dumps(record))
