"""Offline transport is discoverable without a project or installation."""

import json

import pytest
from test_backend_recipe import cli

from wedgetomo import backend_command, backend_settings, requests


def test_imod_command(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("IMOD_DIR", raising=False)
    q = backend_settings.Settings(
        format="wedge.native-settings/1",
        package="IMOD",
        build="5.1.12",
        tool="newstack",
        parameters={"input": ["two views.mrc"], "bin": 2},
    )
    path = tmp_path / "settings.json"
    path.write_text(q.model_dump_json())
    report = backend_command.render(q)
    assert report.argv == ["-BinByFactor", "2", "-InputFile", "two views.mrc"]
    assert report.stdin == "" and not report.executable
    assert cli("command", path) == report.model_dump(mode="json")
    assert "Invocation" in requests.schemas()["models"]
    raw = json.loads(path.read_bytes())
    raw["parameters"]["BinByFactor"] = 3
    path.write_text(json.dumps(raw))
    assert cli("command", path, status=1)["code"] == "INVALID_REQUEST"


def test_command_refuses_unqualified_program():
    q = backend_settings.Settings(
        format="wedge.native-settings/1",
        package="IMOD",
        build="5.1.12",
        tool="unknown",
        parameters={"input": "path"},
    )
    with pytest.raises(ValueError):
        backend_command.render(q)
