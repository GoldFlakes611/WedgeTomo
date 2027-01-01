"""Offline catalog reconciliation and partial scientific setting drafts."""

import json

import pytest
from test_backend_recipe import cli

from wedgetomo import backend_catalog as catalog
from wedgetomo import backend_settings as settings
from wedgetomo import profiles, requests


def draft(package, tool, **values):
    return settings.Settings(
        format="wedge.native-settings/1",
        package=package,
        build=catalog.PACKAGES[package][1],
        tool=tool,
        parameters=values,
    )


def test_all_backend_profiles_have_build_bound_catalog_entries():
    inventory = catalog.discover()
    assert inventory["count"] == sum(inventory["coverage"].values())
    assert inventory["count"] >= 1331 + 6
    assert {p["profile"] for p in inventory["profiles"]} == {
        key for key in profiles.REGISTRY if not key.startswith("wedge.")
    }
    assert set(inventory["sha256"]) == set(catalog.PACKAGES)
    registry = {
        (r["package"], r["tool"], r["option"]): r for r in inventory["restrictions"]
    }
    assert set(catalog.PARTIAL) <= registry.keys()
    assert registry["WarpTools", "fs_ctf", "grid"]["scope"] == "Z > 1"
    assert registry["AreTomo3", "AreTomo3", "LogDir"]["category"] == "undocumented"
    by_key = {(r["package"], r["tool"], r["option"]): r for r in inventory["options"]}
    assert len(by_key) == inventory["count"]
    for p in inventory["profiles"]:
        key = p["profile"]
        package = catalog.package_for(key)
        assert p["build"] == catalog.PACKAGES[package][1]
        assert set(p["tools"]) <= {t for pkg, t, _ in by_key if pkg == package}
    for row in by_key.values():
        assert all(
            row[k]
            for k in (
                "evidence",
                "support",
                "limits",
                "summary",
                "checks",
                "engine",
                "units",
                "products",
                "roles",
                "resources",
            )
        )
    assert {"Recipe", "Option", "Draft", "Settings"} <= requests.schemas()[
        "models"
    ].keys()


def test_command_qualified_aliases_and_applicability():
    one = catalog.discover("WarpTools", tool="WarpWorker2", option="d")
    assert one["options"][0]["option"] == "device"
    assert "WarpWorker2" in catalog.help_text(one)
    one["options"][0]["aliases"].clear()
    assert catalog.discover("WarpTools", tool="WarpWorker2", option="d")["count"] == 1
    with pytest.raises(ValueError, match="package and tool"):
        catalog.discover(option="d")
    with pytest.raises(ValueError, match="no matching"):
        catalog.discover("WarpTools", tool="WarpWorker2", option="--device")
    with pytest.raises(ValueError, match="no matching"):
        catalog.discover("AreTomo3", tool="AreTomo3", option="KV")
    control = catalog.discover("AreTomo3", tool="AreTomo3", option="kV")
    assert not control["restrictions"]
    assert "kV" in catalog.help_text(control)
    by_name = {p["profile"]: p for p in control["profiles"]}
    assert by_name["aretomo3.global"]["coupled"] is True
    assert all(p["resources"]["gpus"] == 1 for p in by_name.values())
    assert "native reconstruction" in by_name["aretomo3.global"]["products"]


def test_draft_alias_resolution_and_implicit_overrides(tmp_path):
    req = draft(
        "WarpTools",
        "create_settings",
        angpix=1.7,
        bin_angpix=3.4,
        o="scene.settings",
        exposure=6.1,
        eer_ngroups=8,
        eer_groupexposure=1.5,
    )
    result = settings.validate(req)
    assert result.derived == {"bin": pytest.approx(1.0), "eer_ngroups": 5}
    assert result.canonical["output"] == "scene.settings"
    assert result.defaults["extension"] == "*.mrc"
    assert not result.executable
    file = tmp_path / "draft.json"
    file.write_text(req.model_dump_json())
    assert cli("settings", file) == result.model_dump(mode="json")
    assert cli(
        "catalog",
        "--package",
        "WarpTools",
        "--tool",
        "create_settings",
        "--option",
        "o",
    ) == catalog.discover("WarpTools", tool="create_settings", option="o")
    advanced = catalog.discover("WarpTools", coverage="advanced")
    assert advanced["count"] and all(
        o["coverage"] == "advanced" for o in advanced["options"]
    )
    with pytest.raises(ValueError, match="build"):
        settings.validate(req.model_copy(update={"build": "2.0.0"}))
    file.write_text(
        json.dumps(
            req.model_dump(mode="json") | {"parameters": {"o": "one", "output": "two"}}
        )
    )
    assert cli("settings", file, status=1)["code"] == "INVALID_REQUEST"


@pytest.mark.parametrize(
    "dose,group,expected",
    [(2.1, 0.3, 8), (2.0999999999999996, 0.3, 7), (6.1, 1.5, 5), (4, 0.5, 8)],
)
def test_eer_group_count_matches_create_settings(tmp_path, dose, group, expected):
    # Pinned CreateSettings.cs uses two doubles before taking the ceiling.
    request = draft(
        "WarpTools",
        "create_settings",
        angpix=1.7,
        bin_angpix=3.4,
        exposure=dose,
        eer_ngroups=9,
        eer_groupexposure=group,
    )
    path = tmp_path / "grouping.json"
    path.write_text(request.model_dump_json())
    result = settings.validate(request)
    assert result.derived == {"bin": 1.0, "eer_ngroups": expected}
    assert result.canonical["eer_ngroups"] == 9
    assert cli("settings", path) == result.model_dump(mode="json")
    assert result.executable is False


@pytest.mark.parametrize(
    "tool,options",
    [
        ("create_settings", {"bin": 0, "bin_angpix": 4.0, "angpix": 2.0}),
        ("create_settings", {"bin_angpix": 3.2}),
        ("create_settings", {"angpix": False}),
        ("create_settings", {"eer_ngroups": 0}),
        ("create_settings", {"eer_groupexposure": 0, "exposure": 2.1}),
        ("create_settings", {"eer_groupexposure": 1e-10, "exposure": 2.1}),
        ("create_settings", {"eer_groupexposure": 1e-320, "exposure": 2.1}),
        ("create_settings", {"eer_groupexposure": 1, "exposure": -0.2}),
        ("create_settings", {"o": "one", "output": "two"}),
        ("fs_ctf", {"grid": [1, 1, 2]}),
        ("fs_motion_and_ctf", {"c_grid": [1, 1, 3]}),
        ("fs_motion", {"grid": [1, 1]}),
        ("fs_motion", {"grid": [1, 1, False]}),
        ("fs_motion", {"grid": "1x1x3"}),
        ("fs_motion", {"grid": [1, 0, 2]}),
        ("fs_ctf", {"unknown": "--grid 1x1x1"}),
    ],
)
def test_refuse_invalid_warp_drafts(tool, options):
    with pytest.raises(ValueError):
        settings.validate(draft("WarpTools", tool, **options))


@pytest.mark.parametrize(
    "values",
    [
        {"Cmd": "1"},
        {"LogDir": "run"},
        {"DarkTol": 1},
        {"kV": 0},
        {"ReconRange": [45, -45]},
        {"Wbp": 9},
    ],
)
def test_refuse_ambiguous_coupled_settings(values):
    with pytest.raises(ValueError):
        settings.validate(draft("AreTomo3", "AreTomo3", **values))


def test_native_drafts_do_not_accidentally_enable_gpu_fallback():
    with pytest.raises(ValueError, match="failure actions"):
        settings.validate(draft("IMOD", "tilt", UseGPU=1, ActionIfGPUFails=[1, 2]))
    result = settings.validate(
        draft("IMOD", "tilt", UseGPU=1, ActionIfGPUFails=[2, 2], COSINTERP=[0])
    )
    assert result.canonical["COSINTERP"] == [0]
    assert not result.executable


@pytest.mark.parametrize(
    "options, expected",
    [
        ({"skip_wiener": True}, (True, True, False)),
        ({"pre_weight": True}, (False, False, False)),
        ({"ctf": True, "no_weight": True}, (True, False, True)),
        ({"no_weight": True}, (False, False, False)),
    ],
)
def test_relion_implicit_weighting(options, expected):
    result = settings.validate(draft("RELION", "reconstruct_tomogram", **options))
    assert (
        tuple(result.derived[k] for k in ("ctf", "applyWeight", "wiener_division"))
        == expected
    )


@pytest.mark.parametrize("key", ["SNR", "bin"])
def test_relion_positive_reciprocals(key):
    with pytest.raises(ValueError):
        settings.validate(draft("RELION", "reconstruct_tomogram", **{key: 0}))


def test_tool_scoped_aliases_and_ordinary_defaults():
    for package in catalog.PACKAGES:
        _, rows = catalog._catalog(package)
        names = set()
        for row in rows:
            for spelling in (row.option, *row.aliases):
                assert (row.tool, spelling) not in names
                names.add((row.tool, spelling))
            if row.default is not None and row.coverage in ("common", "advanced"):
                if package == "AreTomo3" and row.option == "kV":
                    # 2.2.2 uses 0 on omission. Positive physical calibration
                    # remains required in user drafts with this field present.
                    assert row.default == 0
                    with pytest.raises(ValueError, match="reserved"):
                        settings.validate(draft(package, row.tool, kV=0))
                    continue
                value = [row.default] if row.repeatable else row.default
                actual = settings.validate(
                    draft(package, row.tool, **{row.option: value})
                )
                assert actual.canonical == {row.option: value}


def test_aretomo_stack_settings_distinguish_correction_from_estimation():
    result = settings.validate(draft("AreTomo3", "AreTomo3", Cmd=1, kV=300, CorrCTF=0))
    assert result.derived["input"] == "tilt series"
    assert result.derived["ctf_estimation_disabled_by_CorrCTF"] is False


def test_ordinary_and_advanced_option_filters():
    for category in ("advanced", "common"):
        result = catalog.discover("IMOD", tool="tilt", coverage=category)
        assert result["count"] > 0
        assert set(result["coverage"]) == {category}
