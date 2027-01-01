"""Early and late checks on project intake, including CLI and recovery boundaries."""

import json
import subprocess
import sys

import pytest
from entry_fixtures import (
    IDS,
    INCLUDED,
    ORDER,
    PITCH,
    XY,
    assert_intake_previews,
    document,
    sha,
    write,
)

from wedgetomo import intake, metadata, requests, science, services, storage


def files(root):
    return {
        p.relative_to(root): storage.digest(p) if p.is_file() else None
        for p in root.rglob("*")
    }


def publish(project, file):
    info = intake.preview(project, file)
    outcome = intake.ingest(project, file, expected=info["receipt"])
    assert outcome["state"] == "succeeded", outcome
    return outcome["revision"]


@pytest.mark.parametrize(
    "kind",
    ["movies", "tiff", "views", "unaligned", "fitted", "resampled", "volume", "linked"],
)
def test_committed_profiles(project, tmp_path, kind):
    if kind == "tiff":
        pytest.importorskip("imagecodecs")
        pytest.importorskip("tifffile")
    root = tmp_path / "external"
    source = {"linked": "volume", "tiff": "movies"}.get(kind, kind)
    file = write(
        root, document(root, source, linked=kind == "linked", tiff=kind == "tiff")
    )
    originals = files(root)
    initial = files(project)
    preview = intake.preview(project, file)
    assert files(project) == initial
    assert preview["state"] == "preview" and preview["profile"] == source
    expected = () if kind == "volume" else INCLUDED
    assert preview["ordered_ids"] == list(expected)
    result = intake.ingest(project, file, expected=preview["receipt"])
    assert result["state"] == "succeeded", result
    assert originals == files(root)
    with storage.transaction(project, reading=True) as db:
        data = metadata.load(db, result["revision"], "setB")
    m = data.members["setB"]
    assert m.included == expected and m.stage == source
    assert data.header.provenance.execution.operation == "intake"
    assert data.header.provenance.execution.adapter == "wedge.intake/1"
    for item in m.assets:
        assert item.path.startswith("objects/")
        saved = project / item.path
        assert (
            storage.digest(saved) == item.sha256 and saved.stat().st_size == item.size
        )
        assert (
            saved.read_bytes()
            == (root / item.origin.path if item.origin else file).read_bytes()
        )
    if expected:
        assert (
            tuple(v.id for v in m.views) == IDS
            and tuple(v.acquisition for v in m.views) == ORDER
        )
        assert [v.tilt_order for v in m.views] == [2, 0, 3, 1]
        assert m.frame.xy == XY and m.frame.angpix == PITCH
        assert m.views[2].exclusion == "poor contrast"
    if kind in ("movies", "tiff"):
        assert isinstance(m.acquisition, science.MovieAcquisition)
        assert m.gain and m.gain.transpose and m.gain.flip_x
        assert m.views[1].frames.count == 3 and m.views[0].frames.dose_e_A2 == (
            0.25,
            0.5,
            0.75,
        )
    if kind == "resampled":
        assert m.aligned_ids == IDS and all(v.transform is None for v in m.views)
    if kind == "fitted":
        assert m.stack_ids == IDS and m.views[0].transform.rigid.shift_px == (
            0.375,
            -0.5,
        )
        assert not m.aligned
    if source == "volume":
        assert (
            m.density.grid.shape_xyz == (*XY, 5)
            and m.volume.producer is None
            and m.volume.algorithm is None
        )
        assert m.volume.parents == (
            (m.resources()[m.aligned].sha256,) if expected else ()
        )
    if kind in ("volume", "linked", "resampled"):
        req = requests.Request(
            format="wedge.science-request/1",
            profile="wedge.rigid-table",
            inputs=[
                requests.Target(series=m.series, pins={"alignment": result["revision"]})
            ],
        )
        assert not services.preview(project, req).eligible


def cli(*args, code=0):
    result = subprocess.run(
        [sys.executable, "-m", "wedgetomo.cli", "intake", *map(str, args)],
        text=True,
        capture_output=True,
    )
    assert result.returncode == code, result.stderr + result.stdout
    return json.loads(result.stdout) if code == 0 else result.stderr


def test_cli_matches_service(project, tmp_path):
    path = tmp_path / "raw"
    doc = document(path, "fitted")
    file = write(tmp_path, doc)
    schema = cli("schema")
    assert len(schema["properties"]["source"]["oneOf"]) == 7
    p = cli("preview", project, file, "--assets", path)
    assert_intake_previews(project, p, intake.preview(project, file, assets=path))
    assert (
        cli("execute", project, file, "--assets", path, "--expect", p["receipt"])[
            "state"
        ]
        == "succeeded"
    )


@pytest.mark.parametrize(
    "kind,case",
    [
        ("movies", "duplicate"),
        ("movies", "count"),
        ("movies", "duplicate-source"),
        ("movies", "reordered"),
        ("movies", "frames"),
        ("movies", "uniform"),
        ("movies", "dose"),
        ("movies", "gain"),
        ("movies", "oriented"),
        ("movies", "section"),
        ("movies", "acquisition"),
        ("movies", "sampling"),
        ("movies", "encoding"),
        ("movies", "unexpected"),
        ("views", "reordered"),
        ("views", "pixel"),
        ("unaligned", "missing"),
        ("unaligned", "angle-only"),
        ("unaligned", "map"),
        ("unaligned", "pixel"),
        ("fitted", "source"),
        ("fitted", "mirror"),
        ("fitted", "direction"),
        ("fitted", "missing"),
        ("resampled", "transform"),
        ("volume", "axes"),
        ("volume", "size"),
        ("volume", "parent"),
        ("linked", "projection"),
        ("linked", "order"),
        ("linked", "sampling"),
    ],
)
def test_invalid_profile_never_publishes(project, tmp_path, kind, case):
    root = tmp_path / "external"
    doc = document(
        root, "volume" if kind == "linked" else kind, linked=kind == "linked"
    )
    data = doc["source"]
    match case:
        case "duplicate":
            data["views"][1]["id"] = IDS[0]
        case "count":
            data["movies"][0]["frames"] = 4
        case "duplicate-source":
            data["movies"][0]["file"] = data["movies"][1]["file"]
        case "reordered":
            data["movies" if kind == "movies" else "images"].reverse()
        case "frames":
            data["movies"][1]["doses_e_A2"].pop()
        case "uniform":
            data["movies"][1]["uniform_e_A2"] = 0.3
        case "dose":
            data["views"][0]["prior_e_A2"] = 1
        case "gain":
            data["gain"]["transpose"] = False
        case "oriented":
            data["gain"]["flip_y"] = True
        case "section":
            data["views"][0]["section"] = 1
        case "acquisition":
            data["views"][0]["acquisition"] = 4
        case "sampling":
            data["pitch_A"] = 3.0
        case "encoding":
            data["encoding"] = "mrc"
        case "unexpected":
            data["reorder_by_angle"] = True
        case "pixel":
            data["images" if kind == "views" else "planes"][2][
                "plane_sha256" if kind == "views" else "sha256"
            ] = "0" * 64
        case "missing":
            data["transforms" if kind == "fitted" else "planes"].pop()
        case "angle-only":
            for v in data["views"]:
                del v["id"]
        case "map":
            data["planes"][0]["sha256"], data["planes"][2]["sha256"] = (
                data["planes"][2]["sha256"],
                data["planes"][0]["sha256"],
            )
        case "source":
            data["source_sha256"] = "a" * 64
        case "mirror":
            data["transforms"][2]["rigid"]["matrix"][0] = -1.0
        case "direction":
            data["direction"] = "reverse"
        case "transform":
            data["transforms"] = []
        case "axes":
            data["axes"] = "XZY"
        case "size":
            data["shape_xyz"][2] += 1
        case "parent" | "projection":
            data["parent_sha256"] = "a" * 64
        case "order":
            data["included"].reverse()
        case _:
            raise AssertionError()
    file = write(root, doc)
    before = files(project)
    with pytest.raises(ValueError):
        intake.preview(project, file)
    assert files(project) == before


@pytest.mark.parametrize(
    "case",
    [
        "short",
        "trailing",
        "axis",
        "volume",
        "grid",
        "frame",
        "nonfinite",
        "gain",
        "zero",
        "hardlink",
        "symlink",
        "parent",
        "extra",
    ],
)
def test_malformed_or_unmanaged_pixels_rejected(project, tmp_path, case):
    import os
    import struct

    root = tmp_path / "raw"
    doc = document(root)
    source = doc["source"]
    ref = (source["gain"] if case in ("gain", "zero") else source["movies"][0])["file"]
    f = root / ref["path"]
    raw = bytearray(f.read_bytes())
    if case == "short":
        raw.pop()
    elif case == "trailing":
        raw.extend(b"\x00")
    elif case == "axis":
        struct.pack_into("<iii", raw, 64, 2, 1, 3)
    elif case == "volume":
        struct.pack_into("<i", raw, 88, 1)
    elif case == "grid":
        struct.pack_into("<i", raw, 36, 3)
    elif case == "frame":
        struct.pack_into("<i", raw, 8, 2)
    elif case == "nonfinite":
        struct.pack_into("<f", raw, 1024, float("nan"))
    elif case in ("gain", "zero"):
        struct.pack_into("<f", raw, 1024, -0.1 if case == "gain" else 0.0)
        # Preserve the digest of the oriented bad gain to reach the value check.
        import numpy as np

        matrix = np.frombuffer(raw, offset=1024, dtype="<f4").reshape(XY)
        source["gain"]["oriented_sha256"] = sha(matrix[::-1].T.tobytes())
    elif case == "extra":
        struct.pack_into("<i", raw, 92, 4)
        raw[1024:1024] = b"abcd"
    f.write_bytes(raw)
    if case == "hardlink":
        os.link(f, f.with_suffix(".link"))
    elif case == "symlink":
        target = f.rename(f.with_suffix(".source"))
        f.symlink_to(target)
    elif case == "parent":
        ref["path"] = "../raw/" + f.name
    ref["sha256"] = sha(raw)
    file = write(root, doc)
    with pytest.raises((ValueError, OSError)):
        intake.preview(project, file)


def test_repeated_document_key_refused(project, tmp_path):
    doc = document(tmp_path)
    file = write(tmp_path, doc)
    file.write_text('{"format":"wedge.intake/1",' + file.read_text()[1:])
    with pytest.raises(ValueError):
        intake.preview(project, file)


def test_postcopy_source_change_rolls_back(project, tmp_path, monkeypatch):
    from wedgetomo import runner

    root = tmp_path / "raw"
    file = write(root, document(root, "unaligned"))
    preview = intake.preview(project, file)
    save = intake.ingest(project, file, expected=preview["receipt"], save=True)
    original = intake.execute
    source = root / "unaligned.mrc"
    before = source.read_bytes()

    def damage(*args):
        result = original(*args)
        source.write_bytes(before[:-1] + bytes([before[-1] ^ 1]))
        return result

    monkeypatch.setattr(intake, "execute", damage)
    failed = runner.run(project, save["job"])
    assert (
        failed["state"] == "failed"
        and "digest" in failed["detail"]
        and "revision" not in failed
    )
    with storage.transaction(project, reading=True) as db:
        assert db.execute("SELECT count(*) FROM revisions").fetchone()[0] == 0
    monkeypatch.setattr(intake, "execute", original)
    source.write_bytes(before)
    retry = runner.run(project, save["job"], retry=True)
    assert retry["state"] == "succeeded" and retry["number"] == 2


def test_saved_preview_project_and_runtime_pins(project, tmp_path, monkeypatch):
    other = tmp_path / "other"
    storage.initialize(other, "other")
    file = write(tmp_path, document(tmp_path))
    info = intake.preview(project, file)
    with pytest.raises(ValueError, match="stale"):
        intake.ingest(other, file, expected=info["receipt"])
    original = file.read_bytes()
    file.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="stale"):
        intake.ingest(project, file, expected=info["receipt"])
    file.write_bytes(original)
    monkeypatch.setattr(intake, "__version__", "test-other")
    with pytest.raises(ValueError, match="stale"):
        intake.ingest(project, file, expected=info["receipt"])


@pytest.mark.parametrize("linked", [True, False])
@pytest.mark.parametrize("pitch", [1.75, 4.265, 2.414, 0.735])
def test_volume_exports_are_portable(project, tmp_path, linked, pitch, monkeypatch):
    import entry_fixtures

    monkeypatch.setattr(entry_fixtures, "PITCH", pitch)
    from wedgetomo import projects, snapshot, transfer

    root = tmp_path / "archives"
    file = write(root, document(root, "volume", linked=linked))
    original = (root / "volume.mrc").read_bytes()
    rid = publish(project, file)
    exported = list(project.glob("**/outputs/volume.mrc"))
    assert len(exported) == 1 and exported[0].read_bytes() == original
    prior = metadata.inspect(project, rid, "setB")
    root.rename(tmp_path / "detached")
    backup = tmp_path / "backup"
    projects.backup(project, backup)
    relocated = tmp_path / "moved"
    projects.restore(backup, relocated)
    assert metadata.inspect(relocated, rid, "setB") == prior
    meta = next(relocated.rglob("job.wtmd"))
    assert snapshot.read(meta).members["setB"].volume.shape_xyz == (*XY, 5)
    separate = tmp_path / "separate"
    storage.initialize(separate, "other")
    imported = transfer.ingest(
        separate, meta, expected=storage.digest(meta), assets=relocated
    )
    with storage.transaction(separate, reading=True) as db:
        member = metadata.load(db, imported["revision"], "setB").members["setB"]
    assert (
        separate / member.resources()[member.volume.asset].path
    ).read_bytes() == original
    assert bool(member.views) == linked and member.volume.algorithm is None
    assert member.density.grid.angpix == pitch
    assert member.volume.voxel_A == (pitch,) * 3
    assert member.volume.physical(2, 1, 3) == (2 * pitch, pitch, 3 * pitch)


@pytest.mark.parametrize("tiff", [False, True])
def test_explicit_frame_dose_and_prior_tolerance(project, tmp_path, tiff):
    if tiff:
        pytest.importorskip("imagecodecs")
        pytest.importorskip("tifffile")
    root = tmp_path / "source"
    doc = document(root, tiff=tiff)
    data = doc["source"]
    movie = data["movies"][0]
    del movie["doses_e_A2"]
    movie["uniform_e_A2"] = 0.500004
    with pytest.raises(ValueError, match="uniform frame dose"):
        intake.preview(project, write(root, doc))
    movie["uniform_e_A2"] = 0.5000004
    assert intake.preview(project, write(root, doc))["state"] == "preview"
    data["views"][0]["prior_e_A2"] = 2.24999
    with pytest.raises(ValueError, match="prior dose"):
        intake.preview(project, write(root, doc))
    data["views"][0]["prior_e_A2"] = 2.249999
    # A known prior is a lower bound on all intervening recorded exposures.
    assert intake.preview(project, write(root, doc))["state"] == "preview"
