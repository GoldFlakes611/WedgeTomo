"""Read-only transfers, semantic rejection without a trusted checksum and bounded I/O."""

import base64
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest
from science_fixtures import fitted, provenance

from wedgetomo import snapshot as s
from wedgetomo.fields import Block


@pytest.fixture
def sample(tmp_path):
    a, first = fitted()
    b, second = fitted("s2", 0.17)
    data = s.Snapshot.freeze(provenance(), (a, b), {**first, **second})
    f = tmp_path / "job with spaces #3.wtmd"
    receipt = s.write(f, data)
    return data, f, receipt


def test_complete_and_selective(sample, tmp_path, monkeypatch):
    data, file, receipt = sample
    moved = tmp_path / "standalone"
    moved.mkdir()
    dest = moved / "job.wtmd"
    shutil.copy2(file, dest)
    before = dest.stat().st_mtime_ns
    assert s.read(dest, expected=receipt).equivalent(data)
    with pytest.raises(ValueError, match="exists"):
        s.write(dest, data)
    with pytest.raises(ValueError, match="external"):
        s.read(dest, expected="0" * 64)
    original = Block.decode
    seen = []

    def record(block):
        seen.append(block.spec.id)
        return original(block)

    monkeypatch.setattr(Block, "decode", record)
    partial = s.read(dest, series="s2")
    assert set(partial.members) == {"s2"}
    assert (
        set(seen) == set(data.members["s2"].block_ids())
        and set(seen) < data.blocks.keys()
    )
    with pytest.raises(ValueError, match="membership"):
        s.write(moved / "partial.wtmd", partial)
    with pytest.raises(ValueError, match="unknown"):
        s.read(dest, series="' OR 1=1 --")
    assert list(moved.iterdir()) == [dest] and dest.stat().st_mtime_ns == before


def cli(*args, success=True):
    command = [sys.executable, "-m", "wedgetomo.cli", "metadata", *map(str, args)]
    result = subprocess.run(
        command, text=True, capture_output=True, env={**os.environ, "PATH": ""}
    )
    assert result.returncode == (0 if success else 1), result.stderr
    return json.loads(result.stdout if success else result.stderr)


def test_cli_without_project_or_backends(sample, tmp_path):
    data, file, receipt = sample
    view = cli("inspect", file, "--series", "s1")
    assert view["internal"] == "selected-member" and view["loaded_blocks"] == 3
    assert view["members"][0]["included"] == ["v0", "v1"]
    assert view["external_digest"] == "not-supplied" and {
        a["state"] for a in view["assets"]
    } == {"unresolved"}
    observed = cli("validate", file, "--sha256", receipt, "--assets", tmp_path)
    assert observed["sha256"] == receipt and observed["external_digest"] == "verified"
    assert observed["provenance"]["missing"][0]["series"] == "s3"
    assert {a["state"] for a in observed["assets"]} == {"missing"}
    result = cli("export", file, "--json")
    assert result == data.export()
    for key, b in result["blocks"].items():
        assert base64.b64decode(b["base64"]) == data.blocks[key].data
    assert (
        "digest mismatch"
        in cli("validate", file, "--sha256", "0" * 64, success=False)["error"]
    )


def test_asset_root_and_link_escape(sample, tmp_path):
    data, file, _ = sample
    asset = data.members["s1"].assets[0]
    folder = tmp_path / "assets"
    path = folder / asset.path
    path.parent.mkdir(parents=True)
    path.write_text(asset.path)
    assert s.status(folder, asset) == "verified"
    path.write_text("changed")
    assert s.status(folder, asset) == "damaged"
    path.unlink()
    path.symlink_to(file)
    assert "unsafe" in s.status(folder, asset)
    path.parent.rename(folder / "outside")
    path.parent.symlink_to(folder / "outside", target_is_directory=True)
    assert "unsafe" in s.status(folder, asset)
    assert s.read(file).members == data.members


@pytest.mark.parametrize(
    "fault",
    [
        "truncate",
        "symlink",
        "wal",
        "version",
        "header",
        "member",
        "schema",
        "extra-block",
        "lost-block",
        "wrong-axes",
        "noncanonical",
        "invalid-pitch",
        "payload",
        "self-hidden",
    ],
)
def test_adversarial_standalone(sample, fault, tmp_path):
    data, file, _ = sample
    if fault == "truncate":
        file.write_bytes(file.read_bytes()[:-10])
    elif fault == "symlink":
        original = file.rename(tmp_path / "original")
        file.symlink_to(original)
    elif fault == "wal":
        file.with_name(file.name + "-wal").touch()
    else:
        with closing(sqlite3.connect(file)) as db, db:
            if fault == "version":
                db.execute("PRAGMA user_version=2")
            elif fault == "header":
                db.execute("UPDATE header SET document='{}'")
            elif fault == "member":
                db.execute("DELETE FROM member WHERE series='s1'")
            elif fault == "schema":
                db.execute("CREATE VIEW harmless AS SELECT * FROM member")
            elif fault == "extra-block":
                db.execute(
                    "INSERT INTO block SELECT 'extra',spec,data FROM block LIMIT 1"
                )
            elif fault == "lost-block":
                db.execute("DELETE FROM block WHERE id=(SELECT id FROM block LIMIT 1)")
            elif fault == "payload":
                db.execute("UPDATE block SET data=x'11'")
            elif fault == "wrong-axes":
                db.execute("UPDATE block SET spec=replace(spec,'\"xy\"','\"yx\"')")
            elif fault == "noncanonical":
                db.execute("UPDATE header SET document=document||' '")
                doc = db.execute("SELECT document FROM header").fetchone()[0]
                db.execute("UPDATE header SET sha256=?", (s.fingerprint(doc),))
            else:
                doc = json.loads(
                    db.execute("SELECT document FROM header").fetchone()[0]
                )
                if fault == "invalid-pitch":
                    record = json.loads(
                        db.execute(
                            "SELECT document FROM member WHERE series='s1'"
                        ).fetchone()[0]
                    )
                    record["frame"]["angpix"] = 0.0
                    member = json.dumps(
                        record,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    doc["members"][0]["sha256"] = s.fingerprint(member)
                    db.execute(
                        "UPDATE member SET document=? WHERE series='s1'", (member,)
                    )
                else:
                    doc["provenance"]["missing"][0]["series"] = "s1"
                header = json.dumps(
                    doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                )
                db.execute(
                    "UPDATE header SET document=?,sha256=?",
                    (header, hashlib.sha256(header.encode()).hexdigest()),
                )
    with pytest.raises(ValueError):
        s.read(file)


def test_independent_script_imports_no_project_code(tmp_path):
    from pathlib import Path

    import numpy as np

    global_model, b1 = fitted("global", local=False)
    local_model, b2 = fitted("local", offset=0.125)
    data = s.Snapshot.freeze(provenance(), (global_model, local_model), {**b1, **b2})
    dest = tmp_path / "job.wtmd"
    receipt = s.write(dest, data)
    script = Path(__file__).resolve().parents[1] / "scripts/stage4/read_wtmd.py"

    def run(name, uv, inverse=False):
        args = [
            sys.executable,
            "-I",
            script,
            dest,
            "--sha256",
            receipt,
            "--series",
            name,
            "--view",
            "v0",
            "--xy",
            *map(str, uv),
        ]
        if inverse:
            args.append("--inverse")
        result = subprocess.run(
            args, capture_output=True, text=True, cwd=tmp_path, check=True
        )
        return json.loads(result.stdout)["mapped_xy"]

    for u, v in [(32.25, 25.125), (-4, -0.5), (68, 63.5)]:
        point = np.array((u, v))
        shift = point - [32, 31.5]
        expected = np.array([[0.8, -0.6], [0.6, 0.8]]) @ shift + [32.125, 30.125]
        assert run("global", point) == pytest.approx(expected, abs=4e-11, rel=0)
        assert run("global", expected, True) == pytest.approx(point, abs=4e-11, rel=0)
        field = local_model.views[0].transform.local
        predicted = local_model.views[0].transform.forward(u, v, b2[field.block])
        assert run("local", point) == pytest.approx(predicted, abs=4e-11, rel=0)
