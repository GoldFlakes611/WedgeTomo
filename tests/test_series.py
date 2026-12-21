import json
import math
import sqlite3
import subprocess

import mrcfile
import numpy as np
import pytest

from wedgetomo import projects, series, storage
from wedgetomo.geometry import project as detector


def test_hand_projection():
    assert detector((100, 20, -30), 0) == (89.5, 81.5)
    assert detector((100, 20, -30), 90) == pytest.approx((76.5, 81.5))
    assert detector((100, 20, -30), -30) == pytest.approx((81 + 5 * math.sqrt(3), 81.5))


def test_cli_copy_reopen(project, bundle):
    source = json.loads((bundle / "bundle.json").read_text())
    result = json.loads(
        subprocess.check_output(["wedge", "import", project, bundle, "--track-source"])
    )
    rid = result["revision"]
    assert result["selected"] == 31
    view = json.loads(subprocess.check_output(["wedge", "revisions", project, rid]))
    restored = view["metadata"]
    for k, v in source.items():
        assert v == restored[k]
    assert [v["id"] for v in restored["views"] if v["angle_deg"] == 12] == [
        "e06",
        "e31",
    ]
    assert "e06" in restored["selection"] and "e31" not in restored["selection"]
    for item in view["artifacts"]:
        original = bundle / item["role"]
        assert (project / item["path"]).read_bytes() == original.read_bytes()
        original.unlink()
    assert all(a["status"] == "missing" for a in projects.inspect(project)["external"])
    assert all(
        a["status"] == "available" for a in series.describe(project, rid)["artifacts"]
    )
    with pytest.raises(sqlite3.IntegrityError), storage.transaction(project) as db:
        db.execute("UPDATE exposures SET acquisition=-1")


def test_valid_reorder(project, bundle, prepared):
    path = bundle / "bundle.json"
    m = json.loads(path.read_text())
    m["views"].reverse()
    m["note"] = "reverse order"
    for view in m["views"]:
        view["section"] = 31 - view["section"]
    with mrcfile.open(bundle / "raw.mrc", mode="r+") as f:
        f.data[:] = f.data[::-1].copy()
    path.write_text(json.dumps(m))
    other = series.import_bundle(project, bundle)["revision"]
    assert prepared != other
    with storage.transaction(project) as db:
        a, _ = series.source_data(project, db, prepared)
        b, _ = series.source_data(project, db, other)
        assert [v.row() for v in a.selected()] == [v.row() for v in b.selected()]
        assert b.note == "reverse order"


def test_rejections_atomic(project, bundle):
    path = bundle / "bundle.json"
    original = path.read_text()
    for update in (
        lambda m: m.update(schema_version=True),
        lambda m: m.update(pixel_A="10"),
        lambda m: m.update(pixel_nm=1),
        lambda m: m.update(axis_deg=1),
        lambda m: m.update(frame="left-handed"),
        lambda m: m.update(history=["motion_corrected", "aligned"]),
        lambda m: m.update(history=[]),
        lambda m: m["views"].pop(),
        lambda m: m["views"][1].update(id="E00"),
        lambda m: m["views"][1].update(acquisition=0),
        lambda m: m["views"][2].update(section=3),
        lambda m: m["views"][2].update(defocus_A=float("nan")),
        lambda m: m["views"][-1].update(exclusion=" "),
        lambda m: m["views"][0].pop("pre_exposure_e_A2"),
        lambda m: m["views"][0].update(angle_deg=float("inf")),
        lambda m: m["views"][0].update(sha256="a" * 64),
        lambda m: m["views"][0]["tracks_px"].reverse(),
        lambda m: m["selection"].reverse(),
        lambda m: m["selection"].__setitem__(0, "e31"),
        lambda m: m["optics"].update(hand=1),
        lambda m: m["landmarks_A"][9].__setitem__(2, 155),
    ):
        data = json.loads(original)
        update(data)
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            series.import_bundle(project, bundle)
        assert not series.revisions(project)
    path.write_text('{"series":"fake",' + original[1:])
    with pytest.raises(ValueError, match="duplicate JSON"):
        series.import_bundle(project, bundle)
    path.write_text(original)
    with mrcfile.open(bundle / "raw.mrc", mode="r+") as f:
        f.data[2, 0, 0] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        series.import_bundle(project, bundle)
    (bundle / "raw.mrc").unlink()
    with pytest.raises(ValueError, match="missing"):
        series.import_bundle(project, bundle)
    assert not list((project / "objects").iterdir())
    assert not series.revisions(project)


def test_failed_publication(project, bundle, monkeypatch):
    original = series.publish

    def fail(*a):
        original(*a)
        raise OSError("interrupted after writing")

    monkeypatch.setattr(series, "publish", fail)
    with pytest.raises(OSError):
        series.import_bundle(project, bundle)
    assert not projects.inspect(project)["artifacts"]
    assert not series.revisions(project)
    with storage.transaction(project) as db:
        assert not db.execute("SELECT * FROM exposures").fetchall()


def test_unsupported_mrc_history(project, bundle):
    path = bundle / "raw.mrc"
    original = path.read_bytes()
    for address, corrupt in [
        (152, b"IMOD\x20"),
        (156, b"\x02"),
        (108, bytes(4)),
        (104, b"FEI1"),
        (172, b"\x01"),
        (208, b"MAPX"),
    ]:
        damaged = bytearray(original)
        damaged[address : address + len(corrupt)] = corrupt
        path.write_bytes(damaged)
        with pytest.raises(ValueError, match="MRC"):
            series.import_bundle(project, bundle)
        assert not series.revisions(project)
        assert not list((project / "objects").iterdir())


@pytest.mark.parametrize(
    "fault", ["short", "altered", "staging", "changed_source", "later_damage"]
)
def test_bad_copy_not_catalogued(project, bundle, prepared, monkeypatch, fault):
    import shutil
    from pathlib import Path

    old = series.describe(project, prepared)
    copier = shutil.copyfileobj
    stage = shutil.copyfile

    def damaged(inp, out, *args, **kw):
        path = Path(out.name)
        if path.name == "raw.mrc" and "objects" in path.parts:
            if fault == "short":
                out.write(inp.read(1024))
                return
            if fault == "altered":
                out.write(b"\x00" * 4 + inp.read()[4:])
                return
            if fault == "changed_source":
                (bundle / "bundle.json").write_text("{}")
            if fault == "later_damage":
                (path.parent / "bundle.json").write_text("{}")
        return copier(inp, out, *args, **kw)

    def tamper(src, dst):
        result = stage(src, dst)
        if fault == "staging" and dst.name == "bundle.json":
            dst.write_bytes(dst.read_bytes() + b" ")
        return result

    monkeypatch.setattr(shutil, "copyfileobj", damaged)
    monkeypatch.setattr(shutil, "copyfile", tamper)
    with pytest.raises(ValueError, match="changed|damaged"):
        series.import_bundle(project, bundle, track_source=True)
    assert series.describe(project, prepared) == old
    assert len(series.revisions(project)) == 1
    assert not projects.inspect(project)["external"]
    with storage.transaction(project) as db:
        for table, count in [("series", 1), ("exposures", 32), ("artifacts", 2)]:
            assert db.execute(f"select count(*) from {table}").fetchone()[0] == count


@pytest.mark.parametrize("field,wrong", [("defocus_A", 25001), ("sha256", "2" * 64)])
def test_reopen_cross_checks_source(project, prepared, field, wrong):
    # Simulate damaged catalog bytes while retaining a valid foreign-key graph.
    with storage.transaction(project) as db:
        db.execute("DROP TRIGGER immutable_exposures_UPDATE")
        db.execute(f"UPDATE exposures SET {field}=? WHERE uid='e00'", (wrong,))
    with pytest.raises(ValueError, match="agrees with original"):
        series.describe(project, prepared)
    result = subprocess.run(
        ["wedge", "revisions", project, prepared], capture_output=True, text=True
    )
    assert result.returncode == 1 and "agrees with original" in result.stderr


def test_reopen_unavailable_evidence(project, prepared):
    (project / "objects" / prepared / "raw.mrc").unlink()
    description = series.describe(project, prepared)
    assert description["artifacts"][1]["status"] == "missing"
    (project / "objects" / prepared / "bundle.json").write_bytes(b"damaged")
    description = series.describe(project, prepared)
    assert description["artifacts"][0]["status"] == "damaged"
    assert "unverified" in description["warning"]


def test_tracking_external_paths_needs_boolean(project, bundle):
    for value in ("false", "0", 1, 0, [], None):
        with pytest.raises(ValueError, match="track_source must be boolean"):
            series.import_bundle(project, bundle, track_source=value)
        assert series.revisions(project) == []
        assert projects.inspect(project)["external"] == []
    series.import_bundle(project, bundle, track_source=False)
    assert not projects.inspect(project)["external"]
