"""Project binding and offline assessment of native IMOD evidence."""

import os
from pathlib import Path

import numpy as np
import pytest
from entry_fixtures import DOSE, IDS, ORDER, document, mrc, sha, write
from test_backend_recipe import cli
from test_intake import publish

from wedgetomo import (
    backend_recipe,
    imod_jobs,
    imod_optics,
    metadata,
    native_results,
    profiles,
    requests,
    services,
    storage,
    transfer,
)


def specimen(project, tmp_path, *, movie=False, omit=False):
    root = tmp_path / "native"
    doc = document(root, "movies" if movie else "unaligned")
    s = doc["source"]
    s["xy"] = [96, 80]
    area = np.arange(80 * 96, dtype=np.float32).reshape(80, 96)
    for i, v in enumerate(s["views"]):
        if not omit:
            v["exclusion"] = None
        v["tilt_deg"] = [-12, -6, 0, 6][i]
    if movie:
        for i, f in enumerate(s["movies"]):
            f["file"] = mrc(
                root / f["file"]["path"], np.stack([area + j + i for j in range(3)])
            )
        s["gain"] = None
    else:
        images = np.stack([np.roll(area, i, axis=1) for i in range(len(IDS))])
        s["file"] = mrc(root / "unaligned.mrc", images)
        for i, row in enumerate(s["planes"]):
            row["sha256"] = sha(images[i].tobytes())
    rid = publish(project, write(root, doc))
    with storage.transaction(project, reading=True) as db:
        m = metadata.load(db, rid, "setB").members["setB"]
    return rid, m


def query(key, rid, **values):
    p = profiles.get(key)
    return requests.Request(
        format="wedge.science-request/1",
        profile=key,
        inputs=[requests.Target(series="setB", pins={p.role: rid})],
        parameters=values,
    )


def dose():
    return dict(
        operation="mtffilter",
        dose_e_A2=[DOSE[i - 1] for i in ORDER],
        prior_e_A2=[sum(DOSE[: i - 1]) for i in ORDER],
    )


def test_preview_uses_chronology_and_immutable_sections(project, tmp_path, monkeypatch):
    rid, m = specimen(project, tmp_path)
    monkeypatch.delenv("IMOD_DIR", raising=False)
    monkeypatch.setenv("PATH", "")
    op = "imod.mtffilter"
    req = query(op, rid, **dose())
    cfg = imod_jobs.plan(project, m, op, req.parameters)
    assert cfg.sources == {"source.mrc": m.resources()["stack.mrc"]}
    assert cfg.angles == (-12, -6, 0, 6)
    view = services.preview(project, req)
    assert not view.eligible and view.runtime.installation == "missing"
    assert not any(f.code == "NATIVE_INPUT_MISMATCH" for f in view.members[0].findings)
    bad = dose()
    bad["prior_e_A2"] = sorted(bad["prior_e_A2"])
    probe = query(op, rid, **bad)
    path = tmp_path / "wrong-dose.json"
    path.write_text(probe.model_dump_json())
    answer = services.preview(project, probe)
    assert answer.status == "unsupported"
    assert cli("preview", project, path) == answer.model_dump(mode="json")
    assert any("acquisition order" in f.consequence for f in answer.members[0].findings)
    with pytest.raises(requests.Refused):
        backend_recipe.prepare(project, probe)
    assert (
        cli("native-result", project, rid, "setB", op, status=1)["code"]
        == "INVALID_REQUEST"
    )


def test_bead_trial_preserves_original_exclusion_and_refuses_missing_fit(
    project, tmp_path
):
    rid, m = specimen(project, tmp_path, omit=True)
    values = dict(seed_xy_px=[33.0, 39.0, 61.0, 23.0, 50.0, 44.0], seed_section=1)
    cfg = imod_jobs.plan(project, m, "imod.beadtrack", values)
    assert cfg.excluded == (2,) and cfg.sources["source.mrc"].role == "stack.mrc"
    assert "3" in cfg.controls["fit.in"].split("ExcludeList ")[1].splitlines()[0]
    with pytest.raises(ValueError, match="excluded seed"):
        imod_jobs.plan(project, m, "imod.beadtrack", {**values, "seed_section": 2})
    with pytest.raises(ValueError, match="missing published"):
        imod_jobs.plan(project, m, "imod.bead-reconstruct", {})
    q = query("imod.mtffilter", rid, **dose())
    assert services.preview(project, q).status == "unsupported"


def test_one_motion_job_names_one_original_movie(project, tmp_path):
    rid, m = specimen(project, tmp_path, movie=True, omit=True)
    values = dict(
        operation="alignframes",
        movie_id=IDS[1],
        frame_doses_e_A2=[0.25, 0.5, 0.25],
        initial_dose_e_A2=0.0,
    )
    cfg = imod_jobs.plan(project, m, "imod.alignframes", values)
    assert cfg.sources == {"source.mrc": m.resources()["movie-0001.mrc"]}
    assert cfg.angles == (-6.0,) * 3
    for change in [
        dict(movie_id=IDS[2]),
        dict(movie_id=None),
        dict(movie_id="other"),
        dict(gain=True),
        dict(fixed_total_dose_e_A2=1.0, frame_doses_e_A2=None),
        dict(initial_dose_e_A2=1.0),
    ]:
        q = query("imod.alignframes", rid, **{**values, **change})
        assert services.preview(project, q).status == "unsupported"


def test_source_voltage_and_engine_must_match(project, tmp_path):
    rid, m = specimen(project, tmp_path)
    key = "imod.ctfphaseflip"
    settings = dict(
        operation="ctfphaseflip", defocus_nm=[2200.0] * 4, amplitude_contrast=0.08
    )
    assert imod_jobs.plan(project, m, key, settings).controls["optics.defocus"]
    for change in [
        dict(voltage_kv=200),
        dict(cs_mm=1.0),
        dict(amplitude_contrast=0.07),
    ]:
        q = query(key, rid, **{**settings, **change})
        assert services.preview(project, q).status == "unsupported"
    with pytest.raises(ValueError, match="choose the profile"):
        imod_jobs.plan(project, m, key, dose())


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_IMOD_STAGE6") != "1",
    reason="requires pinned IMOD 5.1.12 mtffilter",
)
def test_dose_replay_and_transfer(project, tmp_path, monkeypatch):
    rid, m = specimen(project, tmp_path)
    key = "imod.mtffilter"
    req = query(key, rid, **dose())
    plan = backend_recipe.prepare(project, req)
    assert plan.members[0].controls and plan.resources["gpus"] == 0
    result = backend_recipe.replay(
        project, backend_recipe.Recipe.model_validate_json(plan.model_dump_json())
    )
    assert result.state == "succeeded" and result.publication
    with storage.transaction(project, reading=True) as db:
        record = metadata.load(db, result.publication, "setB").members["setB"]
        job = (
            project
            / storage.one(
                db,
                "SELECT path FROM publications WHERE revision=?",
                result.tasks[0].revision,
            )[0]
        )
    assert m.history == record.history and m.views == record.views
    for name, a in m.resources().items():
        assert record.resources()[name] == a
    report = native_results.inspect(
        project, result.publication, "setB", key, audit=True
    )
    assert isinstance(report.report, imod_optics.Report)
    assert report.processed == list(IDS)
    assert "source.mrc" not in report.contents and "weighted.mrc" in report.contents
    assert [d.prior_e_A2 for d in report.report.dose] == dose()["prior_e_A2"]
    assert (
        services.preview(project, query(key, result.publication, **dose())).status
        == "unsupported"
    )
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("IMOD_DIR", raising=False)
    assert cli(
        "native-result", project, result.publication, "setB", key, "--audit"
    ) == report.model_dump(mode="json")
    from wedgetomo import projects

    other = tmp_path / "recipient"
    projects.create(tmp_path / "recipient-home", other, "Transferred")
    partial = transfer.ingest(other, job, expected=storage.digest(job))
    with pytest.raises(ValueError, match="unresolved"):
        native_results.inspect(other, partial["revision"], "setB", key)
    moved = transfer.ingest(other, job, expected=storage.digest(job), assets=project)
    assert (
        native_results.inspect(other, moved["revision"], "setB", key, audit=True)
        == report
    )
    assert not list((project / "runs").glob("**/source.mrc"))
    assert Path(job).is_file()
