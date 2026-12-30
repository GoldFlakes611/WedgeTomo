"""Reproducible science requests, direct native controls and offline diagnostics."""

import json
import os
import subprocess
import sys

import mrcfile
import numpy as np
import pytest
from test_services import install, request_for
from test_tilt_job import ANGLES, D, H, W, projections, request, start

from wedgetomo import backend_catalog as catalog
from wedgetomo import backend_recipe as recipe
from wedgetomo import metadata, profiles, requests, services, storage


def cli(*args, status=0):
    p = subprocess.run(
        [sys.executable, "-m", "wedgetomo.cli", "science", *args],
        text=True,
        capture_output=True,
        timeout=45,
    )
    assert p.returncode == status, (p.stdout, p.stderr)
    return json.loads(p.stdout if status == 0 else p.stderr)


def test_pinned_recipe_reloads_and_keeps_named_selection(project, tmp_path):
    rid = install(project, tmp_path / "source")

    def choose(pin, previous=None):
        return services.select(
            project,
            requests.Selection(
                format="wedge.science-selection/1",
                name="chosen",
                previous=previous,
                choices=[
                    requests.Choice(series="s1", revision=pin, reason="calibration")
                ],
            ),
        )["revision"]

    first = choose(rid)
    q = requests.Request(
        format="wedge.science-request/1",
        profile="wedge.coordinates",
        selection=requests.Preference(name="chosen"),
        parameters={"points_px": [[4.125, 8.25]]},
    )
    plan = recipe.prepare(project, q)
    assert plan.request.selection.revision == first and plan.defaults_applied == {
        "direction": "forward"
    }
    assert plan.members[0].pins == {"alignment": first}
    assert plan.members[0].commands == [] and plan.resources["gpus"] == 0
    path = tmp_path / "query.json"
    path.write_text(q.model_dump_json())
    saved = cli("recipe", project, path)
    assert saved == plan.model_dump(mode="json")
    path.write_text(json.dumps(saved))
    second = choose(install(project, tmp_path / "new", offset=0.25), first)
    assert second != first
    frozen = cli("replay", project, path, "--save")
    assert frozen["tasks"][0]["number"] == 0
    batch = frozen["batch"]
    assert (
        services.submission(project, batch)["request"]["selection"]["revision"] == first
    )
    assert services.resume(project, batch).state == "succeeded"
    assert (
        recipe.replay(project, requests.read(path, recipe.Recipe)).state == "succeeded"
    )


def test_recipe_refuses_partial_or_changed_requests(project, tmp_path):
    rid = install(project, tmp_path / "source")
    for query in (
        request_for(rid, "wedge.rigid-table"),
        request_for(rid).model_copy(update={"build": "new"}),
    ):
        with pytest.raises(requests.Refused, match="eligible"):
            recipe.prepare(project, query)
    q = request_for(rid)
    plan = recipe.prepare(project, q)
    moved = plan.model_copy(
        update={"request": request_for(rid, points_px=[[3.0, 4.0]])}
    )
    with pytest.raises(requests.Refused, match="changed"):
        recipe.replay(project, moved)
    with pytest.raises(ValueError):
        request_for(rid, arguments="--unsafe")
    with pytest.raises(ValueError):
        request_for(rid, "imod.tilt", thickness_px=35)
    with pytest.raises(ValueError):
        request_for(rid, "imod.tilt", ctf="false")
    path = tmp_path / "bad.json"
    path.write_text('{"profile":"wedge.stack","profile":"wedge.exclude"}')
    assert cli("recipe", project, path, status=1)["code"] == "INVALID_REQUEST"


def test_require_installed_engine_and_valid_input(project, tmp_path, monkeypatch):
    rid = start(project, tmp_path / "input", "resampled")
    monkeypatch.delenv("IMOD_DIR", raising=False)
    monkeypatch.setenv("PATH", "")
    assert profiles.runtime(profiles.get("imod.tilt")).installation == "missing"
    with pytest.raises(requests.Refused):
        recipe.prepare(project, request(rid))
    for params in (dict(ctf=True), dict(dose_weight=True)):
        preview = services.preview(project, request(rid, **params))
        assert preview.status == "unsupported" and not preview.launched


@pytest.mark.skipif(
    os.getenv("WEDGE_INTEGRATION") not in ("1", "imod"),
    reason="qualified IMOD required",
)
def test_imod_recipe_matches_direct_control(project, tmp_path):
    rid = start(project, tmp_path / "input", "resampled")
    q = request(rid)
    view = services.preview(project, q)
    assert view.resources["threads"] == 1 and view.resources["memory_mib"] == 1536
    assert view.storage.shared_bytes > 0 and view.storage.peak_growth_bytes > 0
    assert view.storage.shortfall_bytes == 0
    saved = recipe.prepare(project, q)
    assert saved.engine == "tilt" and saved.build == "5.1.12"
    assert saved.catalog_sha256 == catalog.identity(q.profile)
    assert saved.defaults_applied == {"ctf": False, "dose_weight": False}
    plan = saved.members[0]
    assert plan.included == [f"cam{i}" for i in range(9) if i != 4]
    assert plan.commands == [
        dict(program="tilt", arguments=["-StandardInput"], stdin="tilt.in")
    ]
    assert (
        "COSINTERP 0" in plan.controls["tilt.in"]
        and f"THICKNESS {D}" in plan.controls["tilt.in"]
    )
    assert (
        list(map(float, plan.controls["angles.tlt"].split()))
        == np.delete(ANGLES, 4).tolist()
    )
    path = tmp_path / "recipe.json"
    path.write_text(saved.model_dump_json())
    result = cli("replay", project, path)
    assert result["state"] == "succeeded"
    with storage.transaction(project, reading=True) as db:
        data = metadata.load(db, result["tasks"][0]["revision"])
        member = data.members["setB"]
        trace = data.header.provenance.execution
    assert plan.commands == [c.model_dump(mode="json") for c in trace.commands]
    # The last two values bind the newly produced record and member. They
    # cannot be known from the input recipe until publication.
    assert plan.effective == [v.model_dump(mode="json") for v in trace.effective[:-2]]
    record, series = trace.effective[-2:]
    assert record.name == "intake_record_sha256"
    assert series.name == "intake_series_sha256"
    assert record.value == storage.digest(
        project / "objects" / result["tasks"][0]["revision"] / "record.json"
    )
    assert len(series.value) == 1 and len(series.value[0]) == 64
    paths = {a.role: project / a.path for a in member.assets}
    direct = tmp_path / "direct"
    direct.mkdir()
    for name, text in plan.controls.items():
        assert paths[name].read_text() == text
        (direct / name).write_text(text)
    (direct / "tilt-input.mrc").write_bytes(paths["tilt-input.mrc"].read_bytes())
    with mrcfile.open(direct / "tilt-input.mrc") as src:
        np.testing.assert_array_equal(src.data, np.delete(projections(), 4, axis=0))
    subprocess.run(
        ["tilt", "-StandardInput"],
        input=plan.controls["tilt.in"],
        text=True,
        cwd=direct,
        check=True,
        timeout=30,
    )
    with (
        mrcfile.open(direct / "tilt-raw.mrc") as raw,
        mrcfile.open(paths[member.volume.asset]) as actual,
    ):
        expected = raw.data.transpose(1, 0, 2)[::-1]
        assert expected.shape == (D, H, W)
        np.testing.assert_array_equal(actual.data, expected)
        assert not np.array_equal(actual.data, expected[::-1])


@pytest.mark.skipif(
    os.getenv("WEDGE_INTEGRATION") != "1" or not os.getenv("WEDGE_RELION_LIB"),
    reason="qualified RELION tomography program and FFT libraries required",
)
def test_fourier_recipe_distinguishes_requested_penalty_from_default(
    project, tmp_path, monkeypatch
):
    import entry_fixtures
    from test_relion_geometry import case

    from wedgetomo import intake

    monkeypatch.setattr(entry_fixtures, "XY", (12, 12))
    source = case(tmp_path / "projections")
    parent = intake.ingest(
        project, source, expected=intake.preview(project, source)["receipt"]
    )
    assert parent["state"] == "succeeded"

    def prepare(penalty):
        params = {
            "fourier": True,
            "binned_angpix": entry_fixtures.PITCH,
            "d": 8,
            **penalty,
        }
        query = requests.Request.model_validate(
            {
                "format": "wedge.science-request/1",
                "profile": "relion.tomogram",
                "inputs": [{"series": "setB", "pins": {"series": parent["revision"]}}],
                "parameters": params,
            }
        )
        plan = recipe.prepare(project, query)
        assert plan.request.parameters == params
        return plan

    omitted = prepare({})
    assert omitted.defaults_applied["regularisation"] is None
    assert "--lambda" not in omitted.members[0].commands[0]["arguments"]
    ordinary = dict(omitted.defaults_applied)
    del ordinary["regularisation"]
    for value in (0, 7, 10):
        canonical = prepare({"regularisation": value})
        alias = prepare({"lambda": value})
        assert alias.defaults_applied == canonical.defaults_applied == ordinary
        assert alias.members == canonical.members
        args = alias.members[0].commands[0]["arguments"]
        assert args.count("--lambda") == 1
        assert float(args[args.index("--lambda") + 1]) == value
    file = tmp_path / "alias.json"
    file.write_text(alias.request.model_dump_json())
    assert cli("recipe", project, file) == alias.model_dump(mode="json")
    with pytest.raises(ValueError):
        prepare({"regularisation": 7, "lambda": 10})


def test_recipe_rechecks_space_and_reuses_unchanged_assets(
    project, tmp_path, monkeypatch
):
    from test_image_steps import request as image_request
    from test_image_steps import start as image_start

    from wedgetomo import capacity, jobs

    monkeypatch.setenv("WEDGE_RESERVE_MIB", "64")
    revision = image_start(project, tmp_path, "views")
    q = image_request(revision, "wedge.stack")
    original = {
        p: storage.digest(p) for p in (project / "objects").rglob("*") if p.is_file()
    }
    preview = services.preview(project, q)
    plan = recipe.prepare(project, q)
    assert plan.receipt == preview.receipt and preview.storage.reserve_bytes == 64 << 20
    before = jobs.status(project)
    with monkeypatch.context() as patch:
        patch.setattr(
            capacity,
            "free",
            lambda _: preview.storage.peak_growth_bytes + (64 << 20) - 1,
        )
        with pytest.raises(ValueError, match="short by 1 bytes"):
            recipe.replay(project, plan, save=True)
    assert jobs.status(project) == before
    saved = recipe.replay(project, plan, save=True)
    assert services.cancel(project, saved.batch).state == "cancelled"
    result = recipe.replay(project, plan)
    assert result.state == "succeeded"
    assert all(storage.digest(p) == h for p, h in original.items())
    retained = project / "objects" / result.tasks[0].revision / "stack.mrc"
    assert retained.stat().st_size == preview.storage.retained_asset_bytes
    assert result.tasks[0].number == 1
