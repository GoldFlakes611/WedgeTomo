"""Frozen multi-series requests, independent numerical checks and adverse launches."""

import json
import math
import os
import sqlite3
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from science_fixtures import fitted, provenance

from wedgetomo import (
    checks,
    dispatch,
    jobs,
    metadata,
    processing,
    profiles,
    projects,
    requests,
    runner,
    services,
    snapshot,
    storage,
    transfer,
)
from wedgetomo.execution import Product
from wedgetomo.recipes import Recipe

ROOT = Path(__file__).resolve().parents[1]
POINTS = [[-4.0, -0.5], [32.0, 31.5], [49.25, 13.125], [68.0, 63.5]]


def install(project, path, offset=0.0):
    path.mkdir()
    x, a = fitted("s1", offset, local=False)
    y, b = fitted("s2", offset, local=True)
    data = snapshot.Snapshot.freeze(provenance(), (x, y), {**a, **b})
    for asset in data.assets():
        f = path / asset.path
        f.parent.mkdir(exist_ok=True)
        f.write_text(asset.path)
    item = path / "pair.wtmd"
    digest = snapshot.write(item, data)
    return transfer.ingest(project, item, expected=digest, assets=path)["revision"]


@pytest.fixture
def rid(project, tmp_path):
    return install(project, tmp_path / "source")


def request_for(rid, key="wedge.coordinates", series=("s1", "s2"), **params):
    return requests.Request(
        format="wedge.science-request/1",
        profile=key,
        parameters=params,
        inputs=[
            requests.Target(series=s, pins={profiles.get(key).role: rid})
            for s in series
        ],
    )


def invoke(*args, code=0, human=False):
    p = subprocess.run(
        [sys.executable, "-m", "wedgetomo.cli", "science", *map(str, args)],
        text=True,
        capture_output=True,
        env={**os.environ, "PATH": ""},
    )
    assert p.returncode == code, p.stderr or p.stdout
    if code == 1:
        return json.loads(p.stderr)["error"]
    return p.stdout if human else json.loads(p.stdout)


def inventory(project):
    return {
        str(f.relative_to(project)): storage.digest(f) if f.is_file() else "dir"
        for f in project.rglob("*")
    }


def run(project, req, **params):
    preview = services.preview(project, req)
    return services.execute(project, req, expected=preview.receipt, **params)


def artifact(project, rid, role):
    with storage.transaction(project, reading=True) as db:
        return (
            project
            / storage.one(
                db, "SELECT path FROM artifacts WHERE revision=? AND role=?", rid, role
            )[0]
        )


def test_registry_schema_matrix_and_cli(monkeypatch):
    monkeypatch.delenv("IMOD_DIR", raising=False)
    # The Etomo runtime is discovered as a unit, outside the executable list.
    for suffix in ("IMOD", "JAVA", "QT", "LIB"):
        monkeypatch.delenv("WEDGE_ETOMO_" + suffix, raising=False)
    monkeypatch.setenv("PATH", "")
    for binary in profiles.WARP:
        if binary.variable:
            monkeypatch.delenv(binary.variable, raising=False)
    for item in profiles.REGISTRY.values():
        for tool in item.binaries:
            if tool.variable:
                monkeypatch.delenv(tool.variable, raising=False)
    obj = invoke("discover")
    assert obj == services.discover()
    assert obj["format"] == "wedge.discovery/1"
    table = invoke("matrix", human=True)
    assert (
        table
        == profiles.matrix()
        == (ROOT / "docs/stages/stage-7/matrix.md").read_text()
    )
    schema = invoke("schemas")
    assert schema == requests.schemas()
    assert {"Request", "Preview", "Result", "Selection", "Compared"} <= set(
        schema["models"]
    )
    for row in obj["profiles"]:
        key = row["profile"]
        d = profiles.get(key)
        assert row["parameters"] == schema["parameters"][key]
        assert row["build"] == d.build and row["required_roles"] == [d.role]
        assert f"`{key}`" in table and d.scope in table
        if d.binaries:
            assert row["runtime"]["installation"] == "missing"
    assert profiles.get("aretomo3.global").coupled
    assert profiles.get("warp.motion").producer == "WarpWorker2"
    assert profiles.get("warp.motion").wrappers == ("WarpTools fs_motion",)
    assert profiles.get("relion.native-gpu").verdict == "unsupported"
    assert "unsupported" in invoke("discover", "--profile", "not.a.profile", code=1)


def test_cli_and_python_preview_are_read_only(project, tmp_path, rid):
    req = request_for(rid, "wedge.rigid-table")
    file = tmp_path / "input.json"
    file.write_text(req.model_dump_json())
    before = inventory(project)
    mixed = services.preview(project, req)
    assert mixed.model_dump(mode="json") == invoke("preview", project, file)
    text = invoke("preview", project, file, "--human", human=True)
    assert mixed.receipt in text and "LOCAL_FIELD_LOSS" in text and "blocked" in text
    assert mixed.eligible == ["s1"]
    assert mixed.effective == {"direction": "forward", "units": "Å"}
    assert mixed.requested == {} and mixed.resources["threads"] == 1
    assert mixed.launched is mixed.published is False
    g, local = mixed.members
    assert g.status == "fully-supported" and g.loaded_blocks == 2
    assert local.status == "partially-supported" and local.loaded_blocks == 3
    assert local.pending == ["VALIDATE_PRODUCTS", "RECHECK_INPUTS"]
    loss = next(f for f in local.findings if f.code == "LOCAL_FIELD_LOSS")
    assert loss.field == "transform.local" and loss.affected == ["v0", "v1"]
    # The maximum of the Euclidean norm of a bilinear interpolant occurs
    # at a knot. Here the upper right knot is (0.6, 0.7).
    assert loss.preserved["maximum_displacement_A"] == pytest.approx(
        dict.fromkeys(("v0", "v1"), math.sqrt(85) / 10), abs=1e-12
    )
    assert loss.discarded and loss.evidence and loss.consequence and loss.mitigation
    assert mixed.status == "partially-supported"
    assert inventory(project) == before
    err = invoke("execute", project, file, "--expect", mixed.receipt, code=1)
    assert "explicitly" in err
    for only in ([], ["s2"], ["s1", "s1"], ["absent"]):
        with pytest.raises(ValueError):
            services.execute(project, req, expected=mixed.receipt, only=only)
    assert inventory(project) == before
    result = invoke("execute", project, file, "--expect", mixed.receipt, "--only", "s1")
    assert result["state"] == "succeeded" and result["omitted"] == ["s2"]
    job = result["tasks"][0]
    table = json.loads(artifact(project, job["revision"], "rigid.json").read_text())
    assert table["rows"][1]["shift_A"] == [0.3125, -3.4375]
    assert table["rows"][0]["matrix"] == [0.8, -0.6, 0.6, 0.8]
    assert invoke("submission", project, result["batch"])["request"] == req.model_dump(
        mode="json"
    )
    assert invoke("status", project, result["batch"]) == result
    assert "rigid.json" in invoke("logs", project, result["batch"], "s1")["log"]
    assert len(invoke("lineage", project, result["publication"])["nodes"]) == 3


def test_independent_off_grid_forward_and_inverse(project, rid):
    r = run(project, request_for(rid, points_px=POINTS))
    assert r.state == "succeeded" and r.publication
    for t in r.tasks:
        table = json.loads(
            artifact(project, t.revision, "coordinates.json").read_text()
        )
        assert [row["view"] for row in table["rows"]] == ["v0", "v1"]
        for row in table["rows"]:
            for (x, y), pair in zip(POINTS, row["results_px"], strict=True):
                z = complex(x - 32, y - 31.5) * complex(4, 3) / 5 + complex(
                    32.125, 30.125
                )
                if t.series == "s2":
                    a, b = (x + 4) / 24, (y + 0.5) / 32
                    i = min(2, math.floor(a))
                    z += complex(a * b, i * i + (2 * i + 1) * (a - i) - b) / 25
                assert abs(z - complex(*pair)) * 2.5 < 1e-10
    table = json.loads(
        artifact(project, r.tasks[0].revision, "coordinates.json").read_text()
    )
    inverse = run(
        project,
        request_for(
            rid,
            series=("s1",),
            direction="inverse",
            points_px=table["rows"][0]["results_px"],
        ),
    )
    result = json.loads(
        artifact(project, inverse.tasks[0].revision, "coordinates.json").read_text()
    )
    for p, q in zip(POINTS, result["rows"][0]["results_px"], strict=True):
        assert math.dist(p, q) < 1e-10


@pytest.mark.parametrize(
    ("key", "options", "reason"),
    [
        ("wedge.coordinates", {"direction": "inverse"}, "LOCAL_INVERSE_UNDEFINED"),
        ("wedge.coordinates", {"points_px": [[68.0001, 1]]}, "OUTSIDE_FIELD"),
        ("wedge.exclude", {"ids": ["v2"], "reason": "bad"}, "INVALID_EXCLUSION"),
        ("wedge.exclude", {"ids": ["v0", "v1"], "reason": "bad"}, "INVALID_EXCLUSION"),
        ("warp.motion", {"gain": "none"}, "GAIN_CONFLICT"),
        ("warp.ctf", {"voltage_kV": 100}, "OPTICS_CONFLICT"),
        ("imod.patch", {}, "UNALIGNED_REQUIRED"),
        ("warp.import", {}, "ORIGINALS_REQUIRED"),
        ("relion.native-gpu", {}, "PROFILE_SCOPE"),
    ],
)
def test_unsupported_dominates_other_findings(
    project, rid, key, options, reason, monkeypatch
):
    monkeypatch.setenv("PATH", "")
    req = request_for(rid, key, ("s2",), **options).model_copy(
        update={"build": "unrecognized"}
    )
    before = inventory(project)
    monkeypatch.setattr(runner, "run", lambda *a, **kw: pytest.fail("launched"))
    view = services.preview(project, req)
    assert view.status == "unsupported" and not view.eligible
    assert {reason, "UNVERIFIED_BUILD"} <= {x.code for x in view.members[0].findings}
    with pytest.raises(ValueError):
        services.execute(project, req, expected=view.receipt)
    assert inventory(project) == before


def test_missing_binary_distinct_from_qualification_and_changed_build(
    project, rid, tmp_path, monkeypatch
):
    monkeypatch.setenv("PATH", "")
    for b in profiles.RELION:
        if b.variable:
            monkeypatch.delenv(b.variable, raising=False)
    req = request_for(rid, "relion.cpu", ("s1",))
    preview = services.preview(project, req)
    assert preview.runtime.installation == "missing" and preview.status == "unverified"
    exe = tmp_path / profiles.RELION[0].name
    exe.write_text("#!/bin/sh\nexit 88\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    if profiles.RELION[0].variable:
        monkeypatch.setenv(profiles.RELION[0].variable, str(exe))
    changed = services.preview(project, req)
    assert (
        changed.runtime.installation == "different-build"
        and changed.receipt != preview.receipt
    )
    with pytest.raises(ValueError, match="stale"):
        services.execute(project, req, expected=preview.receipt)
    assert not (project / "ScientificJobs").exists()
    mixed = request_for(rid, "wedge.rigid-table").model_copy(update={"build": "0.0.1"})
    blocked = services.preview(project, mixed)
    assert blocked.status == "unverified" and not blocked.eligible
    assert "LOCAL_FIELD_LOSS" in {f.code for f in blocked.members[1].findings}


@pytest.mark.parametrize(
    "change",
    [
        {"format": "wedge.science-request/2"},
        {"profile": "x.unknown"},
        {"parameters": {"direction": "forwards"}},
        {"parameters": {"lossy": True}},
        {"parameters": {"points_px": [[3.0]]}},
        {"parameters": {"points_px": [[True, 0]]}},
        {"parameters": {"points_px": [[float("inf"), 0]]}},
        {"timeout_s": True},
        {"selection": {"name": "both"}},
        {"inputs": []},
        {"build": ""},
        {"inputs": [{"series": "s1", "pins": {"views": "d" * 32}}]},
        {"inputs": [{"series": "s1", "pins": {"alignment": "d" * 32}}] * 2},
        {
            "inputs": [
                {"series": "s1", "pins": {"alignment": "d" * 32, "extra": "b" * 32}}
            ]
        },
        {"parameters": {"ctf": "yes"}, "profile": "relion.cpu"},
        {"parameters": {"thickness_px": 33}, "profile": "relion.cpu"},
    ],
)
def test_refuse_unversioned_coercive_or_ambiguous_requests(change):
    with pytest.raises(ValueError):
        requests.Request.model_validate(
            {**request_for("d" * 32, series=("s1",)).model_dump(), **change}
        )


def test_no_duplicate_json_keys_and_invalid_text(tmp_path):
    f = tmp_path / "request"
    for bad in (
        b'{"name":1,"name":2}',
        b'{"value":NaN}',
        b"\xff",
        b"[" * 10000,
        b" " * (requests.MAX_REQUEST + 1),
    ):
        f.write_bytes(bad)
        with pytest.raises(ValueError):
            requests.read(f, requests.Request)


def choice(a, b, previous=None):
    return requests.Selection(
        format="wedge.science-selection/1",
        name="preferred",
        previous=previous,
        choices=[
            requests.Choice(series=s, revision=r, reason="inspect reprojection")
            for s, r in (("s1", a), ("s2", b))
        ],
    )


def test_selection_cas_old_pins_comparison_and_relocation(project, rid, tmp_path):
    other = install(project, tmp_path / "alternative", offset=0.125)
    f = tmp_path / "choose.json"
    f.write_text(choice(rid, other).model_dump_json())
    first = invoke("select", project, f)["revision"]
    req = requests.Request(
        format="wedge.science-request/1",
        profile="wedge.coordinates",
        selection=requests.Preference(name="preferred"),
    )
    before = services.preview(project, req)
    assert before.selection == first
    assert all(m.pins == {"alignment": first} for m in before.members)
    a = services.execute(project, req, expected=before.receipt, save=True)
    assert a.selection == first and a.state == "saved"
    assert all(not (project / t.folder).exists() for t in a.tasks)
    newer = services.select(project, choice(other, rid, first))["revision"]
    with pytest.raises(ValueError, match="stale"):
        services.select(project, choice(rid, rid, first))
    with pytest.raises(ValueError, match="stale"):
        services.execute(project, req, expected=before.receipt)
    assert services.preview(project, req).selection == newer
    old_req = req.model_copy(
        update={"selection": requests.Preference(name="preferred", revision=first)}
    )
    assert services.preview(project, old_req).members == before.members
    assert services.submission(project, a.batch)["selection"] == first
    outcomes = services.resume(project, a.batch)
    assert outcomes.state == "succeeded" and outcomes.selection == first
    assert [t.pins["alignment"] for t in outcomes.tasks] == [first, first]
    saved = metadata.inspect(project, outcomes.publication)
    assert [
        saved["members"][s]["views"][0]["transform"]["rigid"]["shift_px"][0]
        for s in ("s1", "s2")
    ] == [0.125, 0.25]
    assert (
        metadata.inspect(project, newer)["members"]["s1"]["views"][0]["transform"][
            "rigid"
        ]["shift_px"][0]
        == 0.25
    )
    nodes = services.lineage(project, outcomes.publication)["nodes"]
    assert {n["revision"] for n in nodes} == {
        rid,
        other,
        first,
        outcomes.publication,
        *(t.revision for t in outcomes.tasks),
    }
    comparison = services.compare(project, "s1", first, newer)
    assert (
        comparison.compatible
        and comparison.metrics[0]["delta"] == 0
        and not comparison.warnings
    )
    assert comparison.model_dump(mode="json") == invoke(
        "compare", project, "s1", first, newer
    )
    jobs.remove(project, a.tasks[0].job)
    assert services.status(project, a.batch) == outcomes
    backup, copy = tmp_path / "backup", tmp_path / "restored"
    projects.backup(project, backup)
    projects.restore(backup, copy)
    assert services.status(copy, a.batch) == outcomes
    assert services.preview(copy, req).selection == newer
    assert services.resume(copy, a.batch) == outcomes


def test_exclusion_preserves_original_doses_and_reports_incomparable(project, rid):
    r = run(
        project,
        request_for(rid, "wedge.exclude", ("s1",), ids=["v0"], reason="low contrast"),
    )
    assert r.state == "succeeded"
    result = r.tasks[0].revision
    changed = metadata.inspect(project, result)["members"]["s1"]
    source = metadata.inspect(project, rid, "s1")["members"]["s1"]
    assert source["views"][0]["exclusion"] is None
    assert changed["projection_ids"] == ["v1"]
    assert changed["views"][0]["exclusion"] == "low contrast"
    assert changed["views"][1:] == source["views"][1:]
    assert changed["views"][0]["dose_e_A2"] == 1.0
    diff = services.compare(project, "s1", rid, result)
    assert diff.coverage["left_only"] == ["v0"] and diff.warnings and not diff.metrics
    assert not diff.compatible


def test_cancellation_and_immutable_partial_retry_on_cli(project, rid, tmp_path):
    f = tmp_path / "request"
    req = request_for(rid)
    f.write_text(req.model_dump_json())
    view = services.preview(project, req)
    saved = invoke("execute", project, f, "--expect", view.receipt, "--save")
    batch = saved["batch"]
    assert (
        invoke("cancel", project, batch, "--only", "s2")["tasks"][1]["state"]
        == "cancelled"
    )
    with pytest.raises(ValueError, match="cancelled"):
        runner.run(project, saved["tasks"][1]["job"])
    partial = invoke("resume", project, batch, code=2)
    assert partial["state"] == "partial" and partial["tasks"][1]["number"] == 0
    before = metadata.inspect(project, partial["publication"])
    assert before["header"]["provenance"]["missing"][0]["code"] == "CANCELLED"
    assert "retry only" in invoke("retry", project, batch, "--only", "s1", code=1)
    complete = invoke("retry", project, batch, "--only", "s2")
    assert complete["state"] == "succeeded"
    assert complete["tasks"][0] == partial["tasks"][0]
    assert complete["tasks"][1]["number"] == 1
    assert metadata.inspect(project, partial["publication"]) == before
    assert complete["publication"] != partial["publication"]
    with pytest.raises(ValueError, match="targeted"):
        runner.run(project, complete["tasks"][0]["job"])
    assert services.resume(project, batch).model_dump(mode="json") == complete
    group = dispatch.gather(services.status(project, batch))
    with pytest.raises(ValueError, match="no changed"):
        jobs.create(
            project,
            Recipe(
                kind="science-set", parameters=group.model_dump(), pins=group.pins()
            ),
        )
    forged = group.model_copy(
        update={"choices": [group.choices[0].model_copy(update={"revision": rid})]}
    )
    with pytest.raises(ValueError, match="task outcomes"):
        jobs.create(
            project,
            Recipe(
                kind="science-set", parameters=forged.model_dump(), pins=forged.pins()
            ),
        )


def test_saved_plan_invalidated_by_build_and_input_edits(project, rid, monkeypatch):
    req = request_for(rid)
    v = services.preview(project, req)
    t = services.execute(project, req, expected=v.receipt, save=True)
    location = (
        project
        / metadata.inspect(project, rid, "s1")["members"]["s1"]["assets"][0]["path"]
    )
    original = location.read_bytes()
    location.write_bytes(b"plausible but incorrect")
    with pytest.raises(ValueError, match="stale"):
        services.execute(project, req, expected=v.receipt)
    bad = services.preview(project, req)
    assert bad.status == "unsupported" and bad.eligible == ["s2"]
    assert any(x.code == "ASSET_UNAVAILABLE" for x in bad.members[0].findings)
    partial = services.resume(project, t.batch)
    assert partial.state == "partial" and partial.tasks[0].state == "blocked"
    assert partial.tasks[0].number == 0 and partial.tasks[1].number == 1
    location.write_bytes(original)
    with monkeypatch.context() as m:
        p = profiles.get(req.profile)
        m.setitem(profiles.REGISTRY, req.profile, replace(p, build="next"))
        with pytest.raises(ValueError, match="stale"):
            services.execute(project, req, expected=v.receipt)
        unchanged = services.retry(project, t.batch, ["s1"])
        assert unchanged.tasks[0].state == "blocked" and unchanged.tasks[0].number == 0
        assert "build" in unchanged.tasks[0].detail
    done = services.retry(project, t.batch, ["s1"])
    assert done.state == "succeeded" and done.tasks[1] == partial.tasks[1]


def test_freeze_is_atomic_on_second_folder_failure(project, rid, monkeypatch):
    req = request_for(rid)
    before = inventory(project)
    old = jobs.register_recipe
    count = 0

    def broken(*args, **kwargs):
        nonlocal count
        count += 1
        result = old(*args, **kwargs)
        if count == 2:
            raise OSError("reservation collision")
        return result

    monkeypatch.setattr(jobs, "register_recipe", broken)
    with pytest.raises(OSError, match="collision"):
        run(project, req, save=True)
    assert inventory(project) == before
    with storage.transaction(project, reading=True) as db:
        assert not dispatch.enabled(db)


@pytest.mark.parametrize(
    "case", ["coordinates", "input", "build", "ledger", "cancellation"]
)
def test_after_staging_recheck_then_retry(project, rid, case, monkeypatch):
    req = request_for(rid, points_px=POINTS)
    saved = run(project, req, save=True)
    source = (
        project
        / metadata.inspect(project, rid, "s1")["members"]["s1"]["assets"][0]["path"]
    )
    prior = source.read_bytes()
    original = processing.execute

    def wrong(ctx, c):
        product = original(ctx, c)
        if c.kind == "process" and c.parameters["series"] == "s1":
            if case == "input":
                source.write_bytes(b"later source")
            elif case == "build":
                p = profiles.get(req.profile)
                monkeypatch.setitem(
                    profiles.REGISTRY, req.profile, replace(p, build="replaced")
                )
            elif case == "cancellation":
                jobs.cancel(project, saved.tasks[0].job)
            elif case == "ledger":
                m = product.payload.members[0].model_copy(update={"series": "other"})
                return replace(product, payload=replace(product.payload, members=(m,)))
            else:
                f = product.files["coordinates.json"]
                text = json.loads(f.read_text())
                text["rows"][0]["results_px"][1][0] += 0.01
                f.write_text(storage.encode(text) + "\n")
                meta = {**product.metadata, "table_sha256": storage.digest(f)}
                rec = product.files["record.json"]
                rec.write_text(
                    storage.encode({**json.loads(rec.read_text()), "metadata": meta})
                    + "\n"
                )
                return Product(product.kind, meta, product.files, product.payload)
        return product

    monkeypatch.setattr(processing, "execute", wrong)
    failed = services.resume(project, saved.batch)
    monkeypatch.undo()
    if case == "input":
        source.write_bytes(prior)
    assert failed.tasks[0].state == (
        "cancelled" if case == "cancellation" else "failed"
    )
    assert failed.tasks[0].number == 1 and failed.tasks[0].revision is None
    assert len(metadata.inspect(project)["publications"]) == (
        1 if case == "build" else 3
    )
    if case == "build":
        assert failed.tasks[1].number == 0 and failed.tasks[1].state == "blocked"
    else:
        assert failed.tasks[1].state == "succeeded" and failed.state == "partial"
    old = services.logs(project, saved.batch, "s1", 1)
    assert "staged" in old["log"]
    with pytest.raises(ValueError, match="targeted"):
        runner.run(project, saved.tasks[0].job, retry=True)
    result = services.retry(
        project, saved.batch, ["s1", "s2"] if case == "build" else ["s1"]
    )
    assert result.state == "succeeded" and result.tasks[0].number == 2
    assert result.tasks[0].attempt != failed.tasks[0].attempt
    assert services.logs(project, saved.batch, "s1", 1) == old
    if case != "build":
        assert result.tasks[1] == failed.tasks[1]


def test_reconcile_abandoned_process_is_explicit(project, rid):
    saved = run(project, request_for(rid, series=("s1",)), save=True)
    cmd = """import os,sys
from pathlib import Path
from wedgetomo import processing, services
orig=processing.execute
def stop(ctx,recipe):
    orig(ctx,recipe)
    os._exit(72)
processing.execute=stop
services.resume(Path(sys.argv[1]),sys.argv[2])
"""
    p = subprocess.run([sys.executable, "-c", cmd, str(project), saved.batch])
    assert p.returncode == 72
    assert services.status(project, saved.batch).tasks[0].state == "running"
    with pytest.raises(ValueError, match="retry only"):
        services.retry(project, saved.batch, ["s1"])
    reconciled = invoke("reconcile", project, saved.batch, "s1", code=2)
    assert reconciled["tasks"][0]["state"] == "interrupted"
    assert services.retry(project, saved.batch, ["s1"]).tasks[0].number == 2
    assert len(metadata.inspect(project)["publications"]) == 3


def test_changed_relationships_are_not_ignored(project, rid):
    done = run(project, request_for(rid, series=("s1",)))
    t = done.tasks[0]
    with storage.transaction(project, reading=True) as db:
        graph = checks.Graph(db)
        graph.verify(done.publication)
        assert graph.visited == {done.publication, t.revision, rid}
    with sqlite3.connect(project / storage.DB) as db:
        for (name,) in list(
            db.execute(
                "SELECT name FROM sqlite_schema WHERE type='trigger' AND tbl_name='attempt_roles'"
            )
        ):
            db.execute(f'DROP TRIGGER "{name}"')
        db.execute(
            "UPDATE attempt_roles SET revision=? WHERE attempt=?",
            (done.publication, t.attempt),
        )
    with pytest.raises(ValueError):
        services.preview(project, request_for(done.publication, series=("s1",)))


def test_coordinator_interruption_during_partial_retry(project, rid, monkeypatch):
    saved = run(project, request_for(rid), save=True)
    services.cancel(project, saved.batch, ["s2"])
    first = services.resume(project, saved.batch)
    assert first.state == "partial" and first.publication

    def interrupted(*args):
        raise RuntimeError("coordinator interrupted")

    with monkeypatch.context() as m:
        m.setattr(services, "_finish", interrupted)
        with pytest.raises(RuntimeError, match="coordinator interrupted"):
            services.retry(project, saved.batch, ["s2"])
    pending = services.status(project, saved.batch)
    assert pending.state == "succeeded" and pending.publication_pending
    assert (
        pending.publication is None
        and pending.previous_publication == first.publication
    )
    complete = services.resume(project, saved.batch)
    assert complete.publication and complete.publication != first.publication
    assert (
        complete.previous_publication == first.publication
        and not complete.publication_pending
    )
    assert complete.tasks == pending.tasks
    assert not metadata.inspect(project, complete.publication)["header"]["provenance"][
        "missing"
    ]


@pytest.mark.parametrize("damage", ["missing", "edited"])
def test_set_requires_exact_outputs_even_after_child_success(project, rid, damage):
    t = run(project, request_for(rid, series=("s1",)), save=True)
    child = runner.run(project, t.tasks[0].job)
    target = artifact(project, child["revision"], "coordinates.json")
    original = target.read_bytes()
    if damage == "missing":
        target.unlink()
    else:
        target.write_bytes(b"X" + original[1:])
    with pytest.raises(ValueError, match="missing or damaged task outputs"):
        services.resume(project, t.batch)
    pending = services.status(project, t.batch)
    assert pending.publication is None and pending.publication_pending
    target.write_bytes(original)
    restored = services.resume(project, t.batch)
    assert restored.publication and restored.tasks == pending.tasks


def test_runtime_change_prevents_saved_dispatch(project, rid, tmp_path, monkeypatch):
    import shutil

    path = tmp_path / "installed" / "wedgetomo"
    shutil.copytree(
        Path(profiles.__file__).parent,
        path,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    monkeypatch.setattr(profiles, "__file__", str(path / "profiles.py"))
    req = request_for(rid, series=("s1",))
    before = services.preview(project, req)
    saved = services.execute(project, req, expected=before.receipt, save=True)
    helper = path / "measured.py"
    original = helper.read_text()
    edited = original.replace("a * x + b * y + dx,", "a * x + b * y + dx + 0.0625,")
    assert original != edited
    helper.write_text(edited)
    assert services.preview(project, req).receipt != before.receipt
    with pytest.raises(requests.Refused, match="preview"):
        services.execute(project, req, expected=before.receipt)
    blocked = services.resume(project, saved.batch)
    assert blocked.tasks[0].state == "blocked" and blocked.tasks[0].number == 0
    helper.write_text(original)
    assert services.preview(project, req) == before
    monkeypatch.setattr(profiles.np, "__version__", "changed")
    assert services.preview(project, req).receipt != before.receipt


@pytest.fixture
def variants(project, tmp_path):
    from science_fixtures import resource, sha

    from wedgetomo import science as s

    base, blocks = fitted("s1", local=False)

    def store(member):
        name = tmp_path / "variants"
        name.mkdir(exist_ok=True)
        for asset in member.assets:
            f = name / asset.path
            f.parent.mkdir(exist_ok=True)
            f.write_text(asset.path)
        file = name / (str(len(list(name.glob("*.wtmd")))) + ".wtmd")
        data = snapshot.Snapshot.freeze(
            provenance(),
            (member,),
            {k: b for k, b in blocks.items() if k in member.block_ids()},
        )
        digest = snapshot.write(file, data)
        return transfer.ingest(project, file, expected=digest, assets=name)["revision"]

    def resampled(label="aligned", order=("v0", "v1")):
        aligned = resource(label, "aligned")
        return base.model_copy(
            update=dict(
                stage="resampled",
                stack=None,
                stack_ids=(),
                aligned=label,
                aligned_ids=order,
                assets=(*base.assets[1:], aligned),
                history=(
                    *base.history,
                    s.Treatment(operation="alignment", state="applied", model="rigid"),
                ),
                views=tuple(
                    v.model_copy(update={"plane_sha256": sha("plane" + v.id)})
                    for v in base.views
                ),
            )
        )

    return base, store, resampled


def test_use_source_stack_mapping_for_comparison_and_export(project, variants):
    from science_fixtures import resource

    from wedgetomo import science as s

    base, store, resampled = variants
    only = resampled()
    rid = store(only)
    for other in (resampled(order=("v1", "v0")), resampled("other")):
        diff = services.compare(project, "s1", rid, store(other))
        assert not diff.compatible and not diff.metrics and diff.warnings
    changed = base.tracks[0].model_copy(update={"track_ids": ("different",)})
    diff = services.compare(
        project,
        "s1",
        store(base),
        store(base.model_copy(update={"tracks": (changed,)})),
    )
    assert (
        not diff.compatible
        and not diff.metrics
        and "track populations" in diff.warnings[0]
    )
    mapped = only.model_copy(
        update=dict(
            stage="volume",
            assets=(*only.assets, resource("vol", "volume")),
            volume=s.Volume(
                asset="vol",
                shape_xyz=(65, 64, 12),
                voxel_A=(2.5,) * 3,
                origin_A=(0.0, 0.0, 0.0),
                algorithm="recon",
                filter=None,
                included=only.included,
                parents=(only.resources()[only.aligned].sha256,),
            ),
        )
    )
    context = base.model_copy(
        update=dict(
            stage="context",
            assets=base.assets[1:],
            stack=None,
            stack_ids=(),
            gaps=("missing projections",),
        )
    )
    for item in (mapped, context, only):
        req = request_for(store(item), "wedge.rigid-table", ("s1",))
        preview = services.preview(project, req)
        assert "ORIGINALS_REQUIRED" in {f.code for f in preview.members[0].findings}
        assert not preview.eligible
        with pytest.raises(requests.Refused):
            services.execute(project, req, expected=preview.receipt)


def test_assess_treatments_on_requested_pixels(project, variants):
    from science_fixtures import resource

    from wedgetomo import science as s

    base, store, _ = variants

    def inspect(member, key, **kwargs):
        req = request_for(store(member), key, ("s1",), **kwargs)
        return {f.code for f in services.preview(project, req).members[0].findings}

    extra = resource("weighted", "stack").model_copy(update={"branch": "weighted"})
    primary = base.assets[0].model_copy(update={"branch": "unweighted"})
    weighted = base.model_copy(
        update=dict(
            assets=(primary, *base.assets[1:], extra),
            history=(
                *base.history,
                s.Treatment(
                    operation="dose", state="applied", model="exp", branch="weighted"
                ),
            ),
        )
    )
    assert "REPEATED_DOSE" not in inspect(weighted, "relion.cpu", dose_weight=True)
    selected = weighted.model_copy(update={"stack": "weighted"})
    assert "REPEATED_DOSE" in inspect(selected, "relion.cpu", dose_weight=True)
    only = base.model_copy(
        update=dict(
            assets=(
                primary.model_copy(update={"branch": "weighted"}),
                *base.assets[1:],
            ),
            views=tuple(
                v.model_copy(
                    update=dict(
                        prior_e_A2=None,
                        dose_e_A2=None,
                        frames=v.frames.model_copy(update=dict(dose_e_A2=None)),
                    )
                )
                for v in base.views
            ),
        )
    )
    assert {"UNWEIGHTED_REQUIRED", "MISSING_EXPOSURE"} <= inspect(
        only, "warp.ctf", voltage_kV=300, cs_mm=2.7, amplitude_contrast=0.08
    )
    corrected = base.model_copy(
        update={
            "history": (
                *base.history,
                s.Treatment(
                    operation="ctf", state="applied", model="phase", branch="unweighted"
                ),
            )
        }
    )
    assert {"REPEATED_CTF", "BRANCH_UNKNOWN"} <= inspect(
        corrected, "relion.cpu", ctf=True
    )
    movies = base.model_copy(
        update=dict(
            stage="movies",
            stack=None,
            stack_ids=(),
            assets=(
                *base.assets[1:],
                *(resource(v.frames.movie, "movie") for v in base.views),
            ),
            tracks=(),
            history=base.history[:1],
            views=tuple(
                v.model_copy(
                    update=dict(
                        transform=None,
                        transform_state="absent",
                        motion=None,
                        motion_state="absent",
                        focus=None,
                    )
                )
                for v in base.views
            ),
        )
    )
    assert "REPEATED_GAIN" in inspect(movies, "warp.motion", gain="declared")


def _damage_calibration(project, rid):
    # Model a repair restoring the wrong set of self-consistent SQLite rows.
    # The publication hash and revision id are deliberately unchanged.
    with storage.transaction(project) as db:
        for (name,) in db.execute(
            "SELECT name FROM sqlite_schema WHERE type='trigger' "
            "AND tbl_name IN ('science_members','science_jobs')"
        ).fetchall():
            db.execute(f'DROP TRIGGER "{name}"')
        member = storage.one(
            db,
            "SELECT document FROM science_members WHERE revision=? AND series='s1'",
            rid,
        )[0]
        header = storage.one(
            db, "SELECT header FROM science_jobs WHERE revision=?", rid
        )[0]
        edit = member.replace(
            '"shift_px":[0.125,-1.375]', '"shift_px":[0.625,-1.375]', 1
        )
        revised = header.replace(
            snapshot.fingerprint(member), snapshot.fingerprint(edit)
        )
        assert edit != member and revised != header
        db.execute(
            "UPDATE science_members SET document=? WHERE revision=? AND series='s1'",
            (edit, rid),
        )
        db.execute(
            "UPDATE science_jobs SET header=?,sha256=? WHERE revision=?",
            (revised, snapshot.fingerprint(revised), rid),
        )


def test_gather_rechecks_the_sealed_task_after_crash(project, rid):
    saved = run(project, request_for(rid, series=("s1",)), save=True)
    child = runner.run(project, saved.tasks[0].job)
    assert child["state"] == "succeeded"
    _damage_calibration(project, child["revision"])
    with pytest.raises(
        ValueError, match="disagrees with its published scientific snapshot"
    ):
        services.resume(project, saved.batch)
    pending = services.status(project, saved.batch)
    assert pending.publication is None and pending.publication_pending


def test_resume_requires_same_canonical_coefficients(project, rid):
    req = request_for(rid, series=("s1",), points_px=[[32, 31.5]])
    original = services.preview(project, req).receipt
    saved = services.execute(project, req, expected=original, save=True)
    _damage_calibration(project, rid)
    assert services.preview(project, req).receipt != original
    with pytest.raises(requests.Refused, match="preview"):
        services.execute(project, req, expected=original)
    blocked = services.resume(project, saved.batch)
    assert blocked.tasks[0].state == "blocked" and blocked.tasks[0].number == 0


def test_older_resident_code_invalidates_installation(project, rid, monkeypatch):
    req = request_for(rid, series=("s1",))
    initial = services.preview(project, req)
    batch = services.execute(project, req, expected=initial.receipt, save=True)
    monkeypatch.setattr(profiles, "_loaded_sources", profiles._loaded_sources[:-1])
    preview = services.preview(project, req)
    assert preview.receipt != initial.receipt and not preview.eligible
    assert preview.runtime.installation == "different-build"
    blocked = services.resume(project, batch.batch)
    assert blocked.tasks[0].state == "blocked" and blocked.tasks[0].number == 0


def test_compare_requires_same_measured_observable_and_acquisition(project, variants):
    from science_fixtures import resource

    base, store, _ = variants
    raw = tuple(resource(v.frames.movie, "movie") for v in base.views)
    first = base.model_copy(update={"assets": (*base.assets, *raw)})
    left = store(first)
    swapped = tuple(
        resource(a.role + "alt", "movie").model_copy(update={"role": a.role})
        for a in raw
    )
    for changes in (
        {"assets": (*base.assets, *swapped)},
        {
            "tracks": (
                base.tracks[0].model_copy(
                    update={"residual": "horizontal component only"}
                ),
            )
        },
    ):
        other = store(first.model_copy(update=changes))
        report = services.compare(project, "s1", left, other)
        assert not report.compatible and not report.metrics and report.warnings


@pytest.mark.parametrize("reference", [True, False])
def test_exclude_detaches_only_dependent_maps(project, variants, reference):
    from science_fixtures import resource

    from wedgetomo import science as s
    from wedgetomo.maps import Density, Grid

    _, store, resampled = variants
    item = resampled()
    volume = s.Volume(
        asset="full",
        halves=("first", "second"),
        shape_xyz=(65, 64, 12),
        voxel_A=(2.5,) * 3,
        origin_A=(0.0,) * 3,
        algorithm="wbp",
        filter=None,
        included=item.included,
        parents=(item.resources()[item.aligned].sha256,),
    )
    maps = (
        resource("full", "volume"),
        resource("first", "half"),
        resource("second", "half"),
    )
    if reference:
        maps += (resource("independent", "reference"),)
    density = Density(
        mrc_version=20141,
        grid=Grid(shape_xyz=(65, 64, 12), angpix=2.5),
        values="density",
        minimum=-2.0,
        maximum=1.152,
        sampling_source="header",
    )
    source = store(
        item.model_copy(
            update={
                "assets": (*item.assets, *maps),
                "associated": (volume,),
                "density": density,
            }
        )
    )
    outcome = run(
        project, request_for(source, "wedge.exclude", ("s1",), ids=["v1"], reason="bad")
    )
    assert outcome.state == "succeeded"
    with storage.transaction(project, reading=True) as db:
        later = metadata.load(db, outcome.publication, "s1").members["s1"]
        prior = metadata.load(db, source, "s1").members["s1"]
    assert prior.associated and prior.density == density
    assert later.included == ("v0",) and not later.associated
    assert later.density == (density if reference else None)
    assert not {"full", "first", "second"} & later.resources().keys()
    assert ("independent" in later.resources()) == reference


def test_weighted_sibling_does_not_treat_original_movies(project, variants):
    from science_fixtures import resource

    from wedgetomo import science as s

    base, store, _ = variants
    raw = tuple(
        resource(v.frames.movie, "movie").model_copy(update={"branch": "original"})
        for v in base.views
    )
    weight = resource("wd", "stack").model_copy(update={"branch": "weighted"})
    plain = resource("ud", "stack").model_copy(update={"branch": "unweighted"})
    dose = s.Treatment(
        operation="dose", model="exp", state="applied", branch="weighted"
    )
    ctf = s.Treatment(
        operation="ctf", model="phase", state="applied", branch="weighted"
    )
    views = tuple(
        v.model_copy(
            update=dict(
                transform=None,
                transform_state="absent",
                motion=None,
                motion_state="absent",
                focus=None,
            )
        )
        for v in base.views
    )

    def codes(item, profile, **opts):
        req = request_for(store(item), profile, ("s1",), **opts)
        preview = services.preview(project, req)
        assert not preview.eligible
        return {x.code for x in preview.members[0].findings}

    movies = base.model_copy(
        update=dict(
            stage="movies",
            assets=(*base.assets[1:], *raw, weight, plain),
            stack=None,
            stack_ids=(),
            views=views,
            tracks=(),
            history=(dose,),
        )
    )
    assert "REPEATED_DOSE" not in codes(movies, "warp.motion", dose_weight=True)
    stack = base.model_copy(
        update=dict(
            assets=(plain, weight, *base.assets[1:]),
            stack="ud",
            history=(*base.history, ctf),
        )
    )
    assert "CTF_ALREADY_CORRECTED" not in codes(
        stack, "warp.ctf", amplitude_contrast=0.08
    )
    weighted = stack.model_copy(update={"stack": "wd"})
    assert {"UNWEIGHTED_REQUIRED", "CTF_ALREADY_CORRECTED"} <= codes(
        weighted, "warp.ctf", amplitude_contrast=0.08
    )


def test_reading_source_pins_even_with_stale_interpreter_cache(tmp_path):
    import py_compile
    import shutil

    # Stock unchecked-hash cache files always look valid to the default importer.
    # The same effect occurs after equal-size edits inside the one-second mtime tick.
    module = tmp_path / "wedgetomo"
    shutil.copytree(
        Path(profiles.__file__).parent,
        module,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    code = module / "measured.py"
    original = code.read_text()
    edited = original.replace("a * x + b * y + dx,", "a * x + b * y - dx,")
    assert edited != original and len(original) == len(edited)
    code.write_text(edited)
    py_compile.compile(
        str(code),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )
    code.write_text(original)
    snippet = """from wedgetomo.measured import Transform
t=Transform(matrix=(1.,0.,0.,1.),shift_px=(.125,-1.375))
print(t.forward(0.,0.))
"""
    child = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        check=True,
    )
    assert child.stdout.strip() == "(0.125, -1.375)"


def test_comparison_checks_detector_and_unavailable_movie_declarations(
    project, variants
):
    from science_fixtures import resource

    from wedgetomo import science as s
    from wedgetomo.fields import Detector

    base, store, _ = variants
    mdoc = resource("mdoc", "metadata")
    calibration = s.Sampling(origin="MDOC", angpix=2.5, evidence="mdoc")
    acq = s.Acquisition(
        detector_xy=(65, 64),
        sampling=calibration,
        prepared=calibration,
        binning=1.0,
        metadata="mdoc",
        nominal_axis_deg=-10.0,
    )
    window = s.Window(
        detector=Detector(name="camera", xy=(65, 64), angpix=2.5),
        start_xy=(0, 0),
        extent_xy=(65, 64),
        flip_x=False,
        flip_y=False,
        binning=1.0,
    )
    record = base.model_copy(
        update={"acquisition": acq, "window": window, "assets": (*base.assets, mdoc)}
    )
    left = store(record)
    control = record.model_copy(
        update={"metrics": (base.metrics[0].model_copy(update={"value": 1.5}),)}
    )
    assert (
        services.compare(project, "s1", left, store(control)).metrics[0]["delta"] == 1.1
    )
    v = record.views[0]
    changes = [
        {"window": window.model_copy(update={"flip_x": True})},
        {
            "assets": (
                *base.assets,
                resource("different", "metadata").model_copy(update={"role": "mdoc"}),
            )
        },
        {"acquisition": acq.model_copy(update={"nominal_axis_deg": 10.0})},
        {"gain": record.gain.model_copy(update={"flip_y": True})},
    ]
    for fields in (
        {"count": 8, "group_size": 4},
        {"movie": "different"},
        {"group_size": 5},
        {"dose_e_A2": tuple(reversed(v.frames.dose_e_A2))},
    ):
        view = v.model_copy(update={"frames": v.frames.model_copy(update=fields)})
        changes.append({"views": (view, *record.views[1:])})
    for change in changes:
        other = store(control.model_copy(update=change))
        result = services.compare(project, "s1", left, other)
        assert not result.compatible and not result.metrics and result.warnings


@pytest.mark.parametrize("through", ["batch", "job", "master", "preflight"])
def test_queued_cancellation_survives_resume(project, rid, through, monkeypatch):
    from wedgetomo import local_queue, scheduler

    saved = run(project, request_for(rid, series=("s1",)), save=True)
    task = saved.tasks[0]
    state = "blocked" if through == "preflight" else "cancelled"
    with local_queue.own(project):
        ticket = local_queue.enqueue(project, [task.job], 512, False)[0]
        assert services.status(project, saved.batch).tasks[0].state == "queued"
        item = local_queue.entries(project, pending=True)[0]
        if through == "batch":
            services.cancel(project, saved.batch, [task.series])
        elif through == "job":
            assert jobs.cancel(project, task.job) == {"cancelled": ticket}
        elif through == "master":
            scheduler.cancel_all(project)
        else:

            def reject(*args, **kw):
                raise ValueError("deliberate preflight refusal")

            with monkeypatch.context() as patch:
                patch.setattr(runner, "_plan", reject)
                local_queue.execute(project, item)
        # A competing dispatcher may have already read the old pending list.
        local_queue.execute(project, item)
        event = local_queue.entries(project)[0]
        assert event["state"] == ("rejected" if through == "preflight" else state)
        with storage.transaction(project, reading=True) as db:
            assert (
                db.execute(
                    "SELECT event FROM science_events WHERE job=?", (task.job,)
                ).fetchall()[0][0]
                == state
            )
        with pytest.raises(ValueError, match="cancelled or blocked"):
            local_queue.enqueue(project, [task.job], 512, False)
        resume = services.resume(project, saved.batch)
        assert (
            resume.tasks[0].state == state
            and resume.tasks[0].number == 0
            and not resume.publication
        )
        rerun = services.retry(project, saved.batch, [task.series])
        assert rerun.state == "succeeded" and rerun.tasks[0].number == 1


def test_mixed_correction_diagnostics_name_only_affected_views(project, variants):
    from science_fixtures import resource

    from wedgetomo import science as s

    base, store, _ = variants
    images = tuple(
        resource("image-" + v.id, "view").model_copy(
            update={"branch": "weighted" if v.id == "v1" else "unweighted"}
        )
        for v in base.views
    )
    rows = tuple(
        v.model_copy(
            update={"transform": None, "transform_state": "absent", "image": img.role}
        )
        for v, img in zip(base.views, images, strict=True)
    )
    correction = s.Treatment(
        operation="ctf", state="applied", model="phase", branch="weighted"
    )
    views = base.model_copy(
        update=dict(
            stage="views",
            stack=None,
            stack_ids=(),
            assets=(*base.assets[1:], *images),
            views=rows,
            history=(*base.history, correction),
        )
    )
    req = request_for(store(views), "warp.ctf", ("s1",), amplitude_contrast=0.08)
    report = services.preview(project, req)
    assert not report.eligible
    codes = {finding.code: finding.affected for finding in report.members[0].findings}
    assert codes["UNWEIGHTED_REQUIRED"] == codes["CTF_ALREADY_CORRECTED"] == ["v1"]


@pytest.mark.parametrize("stage", ["acquisition", "movies"])
@pytest.mark.parametrize("uncalibrated", [0, 1])
def test_skip_gain_requires_every_selected_movie_to_be_calibrated(
    project, variants, uncalibrated, stage
):
    from science_fixtures import resource

    base, store, _ = variants
    raw = tuple(
        resource(v.frames.movie, "movie").model_copy(
            update={"branch": "original" if i == uncalibrated else "unweighted"}
        )
        for i, v in enumerate(base.views)
    )
    record = base.model_copy(
        update=dict(
            stage=stage,
            assets=(*base.assets[1:], *raw),
            stack=None,
            stack_ids=(),
            tracks=(),
            history=(base.history[0].model_copy(update={"branch": "unweighted"}),),
            views=tuple(
                v.model_copy(
                    update=dict(
                        transform=None,
                        transform_state="absent",
                        motion=None,
                        motion_state="absent",
                        focus=None,
                    )
                )
                for v in base.views
            ),
        )
    )
    rid = store(record)
    for option, code, index in (
        ("none", "GAIN_CONFLICT", uncalibrated),
        ("declared", "REPEATED_GAIN", 1 - uncalibrated),
    ):
        req = request_for(rid, "warp.motion", ("s1",), gain=option)
        preview = services.preview(project, req)
        (finding,) = (f for f in preview.members[0].findings if f.code == code)
        assert finding.affected == [f"v{index}"] and finding.status == "unsupported"
        with pytest.raises(requests.Refused):
            services.execute(project, req, expected=preview.receipt)


def test_retained_fit_metrics_still_bind_observations_and_sources(project, variants):
    base, store, _ = variants

    def omit_second(member):
        rid = store(member)
        req = request_for(
            rid, "wedge.exclude", ("s1",), ids=["v1"], reason="after fitting"
        )
        return run(project, req).tasks[0].revision

    left = omit_second(base)
    control = base.model_copy(
        update={"metrics": (base.metrics[0].model_copy(update={"value": 1.5}),)}
    )
    result = services.compare(project, "s1", left, omit_second(control))
    assert result.metrics[0]["delta"] == 1.1
    assert result.coverage["common"] == ["v0"]
    for update in [
        {"tracks": (base.tracks[0].model_copy(update={"view_ids": ("v0", "v2")}),)},
        {
            "views": (
                base.views[0],
                base.views[1].model_copy(update={"exposure": "other"}),
                base.views[2],
            )
        },
        {"stack_ids": ("v1", "v2", "v0")},
    ]:
        right = omit_second(control.model_copy(update=update))
        diff = services.compare(project, "s1", left, right)
        assert (
            not diff.compatible
            and not diff.metrics
            and diff.coverage["common"] == ["v0"]
        )


def test_retained_native_fit_binds_opaque_evidence_and_all_exposures(project, variants):
    from science_fixtures import resource

    from wedgetomo import science as s

    base, store, _ = variants
    native = base.model_copy(
        update={
            "tracks": (),
            "gain": None,
            "assets": (
                *base.assets,
                resource("points", "tracks"),
                resource("motion", "native"),
                *(resource(v.frames.movie, "movie") for v in base.views),
            ),
            "fit": s.Fit(
                model="global",
                axis_deg=0.0,
                method="bead",
                producer="imported",
                tracks="points",
            ),
            "history": (
                base.history[0].model_copy(update={"evidence": "gain"}),
                base.history[1].model_copy(update={"evidence": "motion"}),
                *base.history[2:],
            ),
        }
    )

    def after(member):
        rev = store(member)
        req = request_for(
            rev, "wedge.exclude", ("s1",), ids=["v1"], reason="geometry already fixed"
        )
        return run(project, req).publication

    first = after(native)
    for role in (None, "movie1", "movie2", "points", "gain", "motion"):
        second = native.model_copy(
            update={
                "assets": tuple(
                    resource("replacement", a.kind).model_copy(update={"role": a.role})
                    if a.role == role
                    else a
                    for a in native.assets
                ),
                "metrics": (base.metrics[0].model_copy(update={"value": 1.5}),),
            }
        )
        result = services.compare(project, "s1", first, after(second))
        if role is None:
            assert result.compatible and result.metrics[0]["delta"] == 1.1
        else:
            assert not result.compatible and result.warnings and not result.metrics


def test_comparison_binds_instrument_and_known_motion(project, variants):
    base, store, _ = variants
    left = store(base)
    v = base.views[1]
    for update in (
        {"optics": base.optics.model_copy(update={"voltage_kV": 120.0})},
        {"optics": base.optics.model_copy(update={"cs_mm": 2.8})},
        {"optics": base.optics.model_copy(update={"amplitude_contrast": 0.1})},
        {"optics": base.optics.model_copy(update={"defocus_hand": "negative"})},
        {
            "views": (
                base.views[0],
                v.model_copy(update={"motion": None, "motion_state": "unknown"}),
                base.views[2],
            )
        },
        {
            "views": (
                base.views[0],
                v.model_copy(
                    update={
                        "motion": v.motion.model_copy(
                            update={"step_txy": (1.0, 2.0, 1.0)}
                        )
                    }
                ),
                base.views[2],
            )
        },
    ):
        right = store(base.model_copy(update=update))
        report = services.compare(project, "s1", left, right)
        assert not report.compatible and not report.metrics and report.warnings


@pytest.mark.parametrize(
    "value",
    ["/root/input", "../input", r"C:\input", "https://domain.test/movie", "~/input"],
)
def test_private_identifiers_are_rejected_before_dispatch(rid, value):
    with pytest.raises(ValueError, match="machine path"):
        request_for(rid, "wedge.exclude", ("s1",), ids=[value], reason="bad")
    with pytest.raises(ValueError, match="machine path"):
        request_for(rid, series=(value,))
    with pytest.raises(ValueError, match="machine path"):
        requests.Selection(
            format="wedge.science-selection/1",
            name="head",
            choices=[requests.Choice(series=value, revision=rid, reason="ok")],
        )


def test_slashes_in_human_identifiers_survive_collection(project, variants):
    base, store, _ = variants
    observed = "repeat / redo"
    series = "Batch 1 / Sample 2"
    m = base.model_copy(
        update={
            "series": series,
            "views": (
                base.views[0],
                base.views[1].model_copy(update={"id": observed}),
                base.views[2],
            ),
            "stack_ids": ("v2", observed, "v0"),
            "tracks": (
                base.tracks[0].model_copy(update={"view_ids": ("v0", observed)}),
            ),
        }
    )
    result = run(
        project,
        request_for(
            store(m), "wedge.exclude", (series,), ids=[observed], reason="after fit"
        ),
    )
    assert result.state == "succeeded" and result.publication
    assert (
        metadata.inspect(project, result.publication)["members"][series]["views"][1][
            "id"
        ]
        == observed
    )
    assert services.resume(project, result.batch).publication == result.publication


def test_metric_voxel_populations_require_a_common_physical_grid(project, variants):
    from science_fixtures import resource

    from wedgetomo import science as s

    base, store, _ = variants

    def volume(label, value, **changes):
        output = resource(label, "volume")
        v = s.Volume(
            asset=label,
            shape_xyz=(5, 4, 3),
            voxel_A=(2.5,) * 3,
            origin_A=(0.0,) * 3,
            algorithm="wbp",
            filter=None,
            included=base.included,
            parents=(base.resources()[base.stack].sha256,),
        )
        metric = s.Metric(
            name="rms",
            unit="density",
            count=60,
            method="RMS at voxel centers",
            population="reconstructed voxels",
            value=value,
        )
        return store(
            base.model_copy(
                update={
                    "assets": (*base.assets, output),
                    "stage": "volume",
                    "volume": v.model_copy(update=changes),
                    "metrics": (metric,),
                }
            )
        )

    left = volume("a", 0.125)
    same = services.compare(project, "s1", left, volume("b", 0.375))
    assert same.compatible and same.metrics[0]["delta"] == 0.25
    for change in (
        {"origin_A": (250.0, 0.0, 0.0)},
        {"origin_A": None},
        {"voxel_A": (5.0,) * 3},
        {"axes_crs": (-1, 2, 3)},
        {"shape_xyz": (3, 4, 5)},
        {"landmarks_A": ((2.5, 0.0, 0.0),)},
    ):
        result = services.compare(project, "s1", left, volume("c", 0.375, **change))
        assert not result.compatible and not result.metrics
        assert any("Volume grids" in w for w in result.warnings)
    assert not services.compare(
        project,
        "s1",
        volume("d", 0.125, origin_A=None),
        volume("e", 0.375, origin_A=None),
    ).compatible


def test_deltas_do_not_subtract_different_thresholds(project, variants):
    from wedgetomo import science as s

    base, store, _ = variants

    def counts(limit):
        count = sum(v > limit for v in (0.5, 1.5)) if limit is not None else 2
        m = s.Metric(
            name="exceedances",
            unit="observations",
            population="bead observations",
            method="residual greater than limit in Å",
            count=2,
            value=float(count),
            limit=limit,
        )
        return store(base.model_copy(update={"metrics": (m,)}))

    left = counts(0.375)
    same = services.compare(project, "s1", left, counts(0.375))
    assert (
        same.compatible
        and same.metrics[0]["delta"] == 0
        and same.metrics[0]["limit"] == 0.375
    )
    for x, y in ((1.0, 0.375), (None, 0.0), (0.375, None)):
        result = services.compare(project, "s1", counts(x), counts(y))
        assert not result.compatible and not result.metrics and result.warnings


@pytest.mark.parametrize("kind", ["mask", "reference", "half"])
def test_metrics_need_identical_mask_reference_and_half_inputs(project, variants, kind):
    from science_fixtures import resource

    from wedgetomo import maps

    base, store, _ = variants

    def revision(
        label, *, role="support", branch="unknown", semantics="binary", value=0.4
    ):
        linked = resource(label, kind).model_copy(
            update={"role": role, "branch": branch}
        )
        density = (
            maps.Density(
                mrc_version=20141,
                grid=maps.Grid(shape_xyz=(4, 4, 4), angpix=2.5),
                values=semantics,
                minimum=0.0,
                maximum=1.0,
                sampling_source="header",
            )
            if kind == "mask"
            else None
        )
        return store(
            base.model_copy(
                update={
                    "assets": (*base.assets, linked),
                    "density": density,
                    "metrics": (base.metrics[0].model_copy(update={"value": value}),),
                }
            )
        )

    left = revision("selected")
    control = services.compare(project, "s1", left, revision("selected", value=1.5))
    assert control.compatible and control.metrics[0]["delta"] == 1.1
    alternatives = [
        revision("disjoint"),
        revision("selected", role="complement"),
        revision("selected", branch="original"),
        store(base),
    ]
    if kind == "mask":
        alternatives.append(revision("selected", semantics="soft"))
    for right in alternatives:
        result = services.compare(project, "s1", left, right)
        assert (
            not result.compatible
            and not result.metrics
            and any("mask" in w for w in result.warnings)
        )


@pytest.mark.parametrize("associated", [False, True])
def test_comparison_binds_active_half_pairs(project, variants, associated):
    from science_fixtures import resource

    from wedgetomo import science as s

    base, store, resampled = variants
    if associated:
        base = resampled()
    items = (
        resource("output", "volume"),
        *(resource(role, "half") for role in ("one", "two", "three", "four")),
    )

    def revision(halves, reverse=False):
        result = s.Volume(
            asset="output",
            shape_xyz=(65, 64, 3),
            voxel_A=(2.5,) * 3,
            origin_A=(0.0,) * 3,
            algorithm="wbp",
            filter=None,
            included=base.included,
            parents=(base.resources()[base.aligned or base.stack].sha256,),
            halves=halves,
        )
        changed = (
            dict(associated=(result,))
            if associated
            else dict(stage="volume", volume=result)
        )
        return store(
            base.model_copy(
                update={
                    "assets": (*base.assets, *(reversed(items) if reverse else items)),
                    **changed,
                }
            )
        )

    active = ("one", "two")
    left = revision(active)
    same = services.compare(project, "s1", left, revision(active, reverse=True))
    assert same.compatible and same.metrics[0]["delta"] == 0.0
    for pair in (("three", "four"), ("two", "one"), None):
        diff = services.compare(project, "s1", left, revision(pair))
        assert not diff.compatible and not diff.metrics
        assert any("half-set" in w for w in diff.warnings)


def test_exposure_confidence_and_observation_set_must_match(project, variants):
    base, store, _ = variants

    def revision(first, second):
        # The same count can mean different exposures after thresholding.
        selected = [x for score, x in ((first, 7.0), (second, 5.5)) if score > 0.5]
        assert len(selected) == 1
        metric = base.metrics[0].model_copy(
            update={
                "count": 1,
                "population": "views above confidence limit",
                "limit": 0.5,
                "value": (32 - selected[0]) * 2.5,
            }
        )
        views = tuple(
            v.model_copy(update={"confidence": c})
            for v, c in zip(base.views, (first, second, None), strict=True)
        )
        return store(base.model_copy(update={"views": views, "metrics": (metric,)}))

    left = revision(0.75, 0.25)
    same = services.compare(project, "s1", left, revision(0.75, 0.25))
    assert same.compatible and same.metrics[0]["delta"] == 0
    diff = services.compare(project, "s1", left, revision(0.25, 0.75))
    assert not diff.compatible and not diff.metrics
    assert any("confidence" in w for w in diff.warnings)


@pytest.mark.parametrize("associated", [False, True])
def test_active_volume_parents_are_part_of_measurement_support(
    project, variants, associated
):
    from science_fixtures import resource

    from wedgetomo import science as s

    base, store, resampled = variants
    if associated:
        base = resampled()
    masks = (resource("east", "mask"), resource("west", "mask"))
    files = (*base.assets, *masks, resource("result", "volume"))
    source = base.resources()[base.aligned or base.stack]

    def revision(parent, value, reordered=False):
        volume = s.Volume(
            asset="result",
            shape_xyz=(65, 64, 3),
            voxel_A=(2.5,) * 3,
            origin_A=(0.0,) * 3,
            algorithm="wbp",
            filter=None,
            included=base.included,
            parents=(source.sha256, parent.sha256),
        )
        fields = (
            dict(associated=(volume,))
            if associated
            else dict(stage="volume", volume=volume)
        )
        return store(
            base.model_copy(
                update={
                    "metrics": (base.metrics[0].model_copy(update={"value": value}),),
                    "assets": tuple(reversed(files)) if reordered else files,
                    **fields,
                }
            )
        )

    left = revision(masks[0], 2.0)
    control = services.compare(project, "s1", left, revision(masks[0], 3.0, True))
    assert control.compatible and control.metrics[0]["delta"] == 1.0
    changed = services.compare(project, "s1", left, revision(masks[1], 7.0))
    assert not changed.compatible and not changed.metrics
    assert any("parent" in w for w in changed.warnings)


def test_explicit_members_and_save_flags_are_checked_before_writes(project, rid):
    req = request_for(rid)
    receipt = services.preview(project, req).receipt
    saved = services.execute(project, req, expected=receipt, save=True)
    malformed = (
        "s1",
        "s1s2",
        {"s1"},
        ("s1",),
        1,
        [],
        [False],
        ["s1", ["s2"]],
        ["s1", "s1"],
    )
    before = inventory(project)
    for bad in malformed:
        with pytest.raises(ValueError):
            services.execute(project, req, expected=receipt, only=bad)
        with pytest.raises(ValueError):
            services.cancel(project, saved.batch, only=bad)
        with pytest.raises(ValueError):
            dispatch.freeze(project, req, receipt, bad)
    for bad in (None, 0, 1, [], "false"):
        with pytest.raises(ValueError, match="boolean"):
            services.execute(project, req, expected=receipt, save=bad)
    assert inventory(project) == before
    cancelled = services.cancel(project, saved.batch)
    assert all(t.state == "cancelled" for t in cancelled.tasks)
    before = inventory(project)
    for bad in (*malformed, None):
        with pytest.raises(ValueError):
            services.retry(project, saved.batch, bad)
    assert inventory(project) == before
    retried = services.retry(project, saved.batch, ["s1"])
    assert (
        retried.tasks[0].state == "succeeded" and retried.tasks[1].state == "cancelled"
    )


def test_sparse_metric_binds_all_declared_tracks_and_exposures(project, variants):
    base, store, _ = variants

    def variant(track_ids=("b1", "b2"), view_ids=("v0", "v1"), repeat="e2"):
        tracks = base.tracks[0].model_copy(
            update={"track_ids": track_ids, "view_ids": view_ids}
        )
        metric = base.metrics[0].model_copy(
            update={
                "name": "completeness",
                "method": "mean fraction of targets observed",
                "unit": "fraction",
                "count": 2,
                "value": 1 / len(track_ids),
            }
        )
        rows = (*base.views[:2], base.views[2].model_copy(update={"exposure": repeat}))
        return store(
            base.model_copy(
                update={"tracks": (tracks,), "metrics": (metric,), "views": rows}
            )
        )

    left = variant()
    assert services.compare(project, "s1", left, variant()).metrics[0]["delta"] == 0.0
    wider = variant(view_ids=("v0", "v1", "v2"))
    for a, b in (
        (left, variant(("b1", "b2", "b3", "b4"))),
        (left, wider),
        (wider, variant(view_ids=("v0", "v1", "v2"), repeat="another")),
    ):
        result = services.compare(project, "s1", a, b)
        assert not result.compatible and not result.metrics and result.warnings
