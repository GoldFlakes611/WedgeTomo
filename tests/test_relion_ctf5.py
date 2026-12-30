"""Pinned 5.0.2 dialogue, including the branch that suppresses sample tilt."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
from entry_fixtures import mrc
from test_relion_ctf import HEADER, SOURCE, dialogue
from test_relion_movie import member

from wedgetomo import relion_actor as actor
from wedgetomo import relion_ctf as ctf


def scripted(phase):
    data = dialogue(phase)
    extra = "" if phase else "Determine sample tilt? : no\n"
    extra += "Determine samnple thickness? : no\n"
    data["log"] = (
        data["log"]
        .replace("4.1.14", "5.0.2")
        .replace("Do you want", extra + "Do you want")
        .replace("File name:", "Input file looks OK, proceeding\nFile name:")
    )
    data["version"] = "5.0.2"
    if not phase:
        data["worker"] += "no\n"
    return data


@pytest.mark.parametrize("phase", [False, True])
@pytest.mark.parametrize("crop", [False, True])
def test_exact_input_streams(phase, crop, tmp_path, monkeypatch):
    record = scripted(phase)
    path = tmp_path / SOURCE
    path.parent.mkdir(parents=True)
    if crop:
        path = path.with_name("v0000_win.mrc")
        record["p"] = record["p"].model_copy(update={"ctfWin": 768})
        for k in ("script", "manager", "worker", "log"):
            record[k] = record[k].replace(SOURCE, "ctf/images/v0000_win.mrc")
    mrc(path, np.zeros((768, 768) if crop else (1024, 1024), dtype="<f4"))
    manager = record["manager"].encode()
    worker = record["worker"].encode()
    monkeypatch.setattr(actor.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(manager)))
    assert actor._stdin(tmp_path, True) == worker
    assert (tmp_path / "ctf/images/v0000.manager.stdin").read_bytes() == manager
    assert (tmp_path / "ctf/images/v0000.worker.stdin").read_bytes() == worker
    assert len(manager.splitlines()) == (22 if phase else 19)
    assert len(worker.splitlines()) == (22 if phase else 20)
    assert ctf._dialogue(**record) == path.relative_to(tmp_path).as_posix()


@pytest.mark.parametrize("phase", [False, True])
def test_unmodified_4_1_14_worker_input(phase, tmp_path, monkeypatch):
    manager = dialogue(phase)["manager"].encode()
    source = tmp_path / SOURCE
    source.parent.mkdir(parents=True)
    mrc(source, np.zeros((1024, 1024), dtype="<f4"))
    monkeypatch.setattr(actor.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(manager)))
    assert actor._stdin(tmp_path) == manager
    assert source.with_suffix(".manager.stdin").read_bytes() == manager
    assert source.with_suffix(".worker.stdin").read_bytes() == manager


@pytest.mark.parametrize("phase", [False, True])
def test_unexpected_manager_controls_are_refused_before_worker(phase):
    record = scripted(phase)
    stream = record["manager"].encode()
    lines = stream.splitlines(keepends=True)
    for changed in (
        stream + b"no\n",
        stream[:-1],
        stream[:-3],
        stream.replace(b"v0000.ctf", b"v0001.ctf"),
        stream.replace(b"300\n", b"missing\n"),
        b"".join(lines[:-2] + [b"yes\n", b"no\n"]),
        b"".join(lines[:-1] + [b"yes\n"]),
        b"".join(lines[:16] + [b"no\n" if phase else b"yes\n"] + lines[17:]),
    ):
        with pytest.raises(ValueError, match="CTFFIND"):
            actor._ctffind5(changed, record["stem"])


@pytest.mark.parametrize("phase", [False, True])
def test_pin_and_every_worker_question_are_required(phase):
    record = scripted(phase)
    log = record["log"]
    for field, changed in (
        ("log", log.replace("5.0.2", "4.1.14")),
        ("log", log.replace("samnple thickness?", "sample thickness?")),
        ("log", log.replace("thickness? : no", "thickness? : yes")),
        ("log", log.replace("expert options? : no", "expert options? : yes")),
        (
            "log",
            log.replace("Input file looks OK", "New option? : no\nInput file looks OK"),
        ),
        ("worker", record["worker"] + "no\n"),
        ("worker", record["worker"][:-3]),
        ("manager", record["manager"] + "no\n"),
    ):
        with pytest.raises(ValueError):
            ctf._dialogue(**{**record, field: changed})


def test_three_disabled_worker_outputs_are_retained():
    header = HEADER.replace("4.1.14", "5.0.2")
    data = (
        header
        + "# Columns: index U V azimuth phase cc limit tilt_axis tilt thickness\n"
        "1 23500 18500 31 0.466521 0.79 2.83 0 0 0\n"
    )
    result = ctf._fit(data, SOURCE, True, "5.0.2")
    assert isinstance(result, ctf.Fit5)
    assert result.phase_rad == 0.466521
    assert (
        result.raw_tilt_axis_deg == result.raw_tilt_deg == result.raw_thickness_A == 0
    )
    assert ctf.Fit5.model_validate_json(result.model_dump_json()) == result
    for changed in (
        data.replace("5.0.2", "4.1.14"),
        data.replace("2.83 0 0 0", "2.83"),
        data.replace("2.83 0 0 0", "2.83 145 0.68 0"),
        data.replace("2.83 0 0 0", "2.83 0 0 100"),
    ):
        with pytest.raises(ValueError):
            ctf._fit(changed, SOURCE, True, "5.0.2")
    with pytest.raises(ValueError):
        ctf._fit(data, SOURCE, True)


def test_worker_rotational_profile_matches_selected_version():
    data = (
        HEADER.replace("4.1.14", "5.0.2")
        + "# 6 lines per micrograph:\n0 .18 .2 .21 .23 .25\n8 -.5 .75 -1 3 8\n"
        + "1 2 3 4 5 6\n" * 4
    )
    options = ctf.Options(ice_min=0.18, ice_max=0.21)
    total, count, span = ctf._band(data, SOURCE, options, "5.0.2")
    assert total == 2.25 and count == 3 and span == pytest.approx((0.18, 0.21))
    with pytest.raises(ValueError):
        ctf._band(data, SOURCE, options)


def test_distinct_job_identity_and_no_tilt_route(tmp_path):
    src = member(tmp_path, "views")
    params = dict(Box=128, ResMax=5.0, do_phaseshift=True, phase_max=70, phase_step=5)
    old = ctf.plan(tmp_path, src, ctf.KEY, params)
    new = ctf.plan(tmp_path, src, ctf.KEY5, params)
    assert old.command == new.command and old.controls == new.controls
    assert (old.operation, old.worker_version) == ("relion.ctffind", "4.1.14")
    assert (new.operation, new.worker_version) == ("relion.ctffind5", "5.0.2")
    assert ctf.space(src, ctf.KEY5, params) == ctf.space(src, ctf.KEY, params)
    for phase in (False, True):
        with pytest.raises(ValueError):
            ctf.plan(
                tmp_path,
                src,
                ctf.KEY5,
                dict(Box=128, do_phaseshift=phase, tilt_search=True),
            )
    with pytest.raises(ValueError, match="unknown"):
        ctf.plan(tmp_path, src, "relion.ctffind6", params)
