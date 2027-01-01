"""Portable Warp argument, settings and consumer checks without an installation."""

import json
import math
import sys
from typing import Any

import pytest

from wedgetomo import (
    backend_catalog,
    backend_command,
    backend_settings,
    cli,
    warp_options,
)

FRAME = {"settings": "frame.settings"}
TILT = {"settings": "tilt.settings"}
IMPORT = {
    "frameseries": "processed",
    "mdocs": "files",
    "tilt_exposure": 2,
    "o": "tilts",
}
CREATE = {"folder_data": "raw", "angpix": 2, "o": "frame.settings"}


def settings(tool: str, **values: Any) -> backend_settings.Settings:
    return backend_settings.Settings(
        format="wedge.native-settings/1",
        package="WarpTools",
        build="2.0.0dev41",
        tool=tool,
        parameters=values,
    )


def render(tool: str, **values: Any) -> warp_options.Invocation:
    return warp_options.compile(settings(tool, **values))


def test_qualified_interfaces_and_minimal_saved_invocations():
    interfaces = {
        "WarpTools": {"version": True},
        "WarpWorker2": {"d": 0, "q": "queue"},
        "change_selection": {**FRAME, "select": True},
        "create_settings": CREATE,
        "filter_quality": {**FRAME, "histograms": True},
        "move_data": {**FRAME, "to": "relocated", "new_settings": "moved.settings"},
        "fs_ctf": FRAME,
        "fs_motion": FRAME,
        "fs_motion_and_ctf": FRAME,
        "fs_export_micrographs": {**FRAME, "average_halves": True},
        "ts_import": IMPORT,
        "ts_import_alignments": {**TILT, "alignments": "fit", "alignment_angpix": 1.7},
        "ts_aretomo": {**TILT, "alignz": 600},
        "ts_aretomo3": TILT,
        "ts_etomo_fiducials": {**TILT, "fiducial_size": 10},
        "ts_etomo_patches": TILT,
        "ts_autolevel": TILT,
        "ts_ctf": TILT,
        "ts_defocus_hand": {**TILT, "check": True},
        "ts_eval_model": {**TILT, "input_star": "positions.star", "output": "tables"},
        "ts_reconstruct": {**TILT, "angpix": 4.0},
        "ts_stack": TILT,
    }
    catalog = backend_catalog.discover("WarpTools")
    assert {row["tool"] for row in catalog["options"]} == set(interfaces)
    for tool, values in interfaces.items():
        request = settings(tool, **values)
        result = backend_command.render(request)
        assert isinstance(result, warp_options.Invocation)
        assert (
            isinstance(result.argv, tuple)
            and not result.executable
            and not result.stdin
        )
        assert result.tool == tool and result.build == request.build
        assert result.program == (
            "WarpWorker2" if tool == "WarpWorker2" else "WarpTools"
        )
        if tool not in ("WarpTools", "WarpWorker2"):
            assert result.argv[0] == tool
        assert set(result.transport) == set(result.canonical)
        assert set(result.canonical).isdisjoint(result.defaults)
        assert (
            result.catalog_sha256 == backend_settings.validate(request).catalog_sha256
        )
        assert result == warp_options.Invocation.model_validate_json(
            result.model_dump_json()
        )
        reloaded = backend_settings.Settings.model_validate_json(
            request.model_dump_json()
        )
        assert result == warp_options.compile(reloaded)


def test_motion_exact_boundaries_and_cli_reload(tmp_path, monkeypatch, capsys):
    request = settings(
        "fs_motion",
        settings="run a/frame.settings",
        input_data=["raw/a 1.mrc", "raw/b*.mrc"],
        device_list=[0, 2],
        grid=[2, 3, 6],
        bfac=-350.125,
        averages=True,
        strict=False,
        skip_last=0,
        input_data_recursive=True,
    )
    result = warp_options.compile(request)
    assert result.argv == (
        "fs_motion",
        "--averages",
        "--bfac",
        "-350.125",
        "--device_list",
        "0",
        "2",
        "--grid",
        "2x3x6",
        "--input_data",
        "raw/a 1.mrc",
        "raw/b*.mrc",
        "--input_data_recursive",
        "--settings",
        "run a/frame.settings",
        "--skip_last",
        "0",
    )
    assert result.derived["motion_grid"] == [2, 3, 6]
    assert result.defaults["skip_first"] == 0 and "skip_last" not in result.defaults
    assert result.transport["skip_last"] == "argv"
    assert result.transport["strict"] == "omitted_false"
    assert result.canonical["strict"] is False
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(request.model_dump(), sort_keys=True))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "argv", ["wedge", "science", "command", str(path)])
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out) == result.model_dump(mode="json")
    path.write_text(settings("WarpWorker2", d=0, device=1, q="queue").model_dump_json())
    assert cli.main() == 1
    assert "duplicate native setting" in capsys.readouterr().err


def test_worker_and_external_manager_are_distinct():
    worker = render(
        "WarpWorker2", d=0, q="private", stages=["preprocess", "refine"], s=True
    )
    assert worker.argv == (
        "--device",
        "0",
        "--queue-dir",
        "private",
        "--silent",
        "--stages",
        "preprocess",
        "refine",
    )
    assert worker.derived["log-dir"] == "private/logs"
    assert worker.derived["inactive"] == ["silent"]
    assert "modulo" in worker.derived["required_check"]
    local = render("ts_stack", **TILT, device_list=[0], perdevice=2)
    assert local.derived["worker_provision"] == "local"
    assert local.derived["inactive"] == []
    manager = render(
        "ts_stack",
        **TILT,
        task_dir="private",
        device_list=[0],
        perdevice=2,
        external_provisioner=True,
        thumbnails=True,
    )
    assert manager.derived["inactive"] == ["device_list", "perdevice", "thumbnails"]
    assert manager.derived["worker_provision"] == "external"
    assert "--external_provisioner" in manager.argv
    for tool in ("WarpWorker2", "WarpTools"):
        for switch in ("version", "help"):
            assert render(tool, **{switch: True}).argv == ("--" + switch,)


def test_settings_default_overrides_and_native_double_ceiling():
    omitted = render("create_settings", **CREATE)
    assert omitted.defaults["extension"] == "*.mrc" and omitted.derived["BinTimes"] == 0
    assert omitted.derived["EERGroupFrames"] == -40
    assert omitted.derived["DosePerAngstromFrame"] == -1
    for dose, expected in [(2.1, 8), (2.0999999999999996, 7)]:
        result = render(
            "create_settings",
            **CREATE,
            bin_angpix=3,
            tomo_dimensions=[512, 384, 96],
            exposure=dose,
            extension="*.eer",
            eer_groupexposure=0.3,
            eer_ngroups=9,
        )
        assert "512x384x96" in result.argv and str(dose) in result.argv
        assert result.canonical["eer_ngroups"] == 9 and result.derived["inactive"] == [
            "eer_ngroups"
        ]
        assert result.derived["EERGroupFrames"] == -expected
        assert result.derived["eer_ngroups"] == expected
        assert result.derived["DosePerAngstromFrame"] == -dose
        assert result.derived["BinTimes"] == math.log2(1.5)
        assert result.derived["pitch_A"] == 3
    fixed = render(
        "create_settings",
        **CREATE,
        extension="*.eer",
        exposure=-1.25,
        eer_ngroups=-2,
        gain_path="odd gain.mrc",
        gain_flip_y=True,
        gain_flip_x=True,
        gain_transpose=True,
    )
    assert (
        fixed.derived["EERGroupFrames"] == 2
        and fixed.derived["DosePerAngstromFrame"] == 1.25
    )
    assert fixed.derived["gain_orientation"] == [
        "gain_flip_x",
        "gain_flip_y",
        "gain_transpose",
    ]
    small = render("create_settings", folder_data="raw", o="fit", angpix=1e-5)
    assert small.argv[small.argv.index("--angpix") + 1] == "0.00001"


def test_ordinary_paths_active_settings_and_inert_controls():
    xml = render(
        "change_selection",
        **FRAME,
        input_processing="processed",
        input_norawdata=True,
        invert=True,
    )
    assert (
        xml.derived["search"] == "processed/*.xml"
        and xml.derived["output_processing"] == "processed"
    )
    quality = render(
        "filter_quality",
        **FRAME,
        defocus=[1.25, 4.5],
        o="accepted.txt",
        strict=True,
        input_data=["one.txt"],
        input_norawdata=True,
    )
    assert quality.argv[1:4] == ("--defocus", "1.25", "4.5")
    assert quality.derived["inactive"] == ["input_norawdata", "strict"]
    assert (
        "minima"
        in render("filter_quality", **TILT, ntilts=[1], o="views").derived[
            "filter_limit"
        ]
    )
    imported = render("ts_import", **IMPORT, dont_invert=True, tilt_offset=-1.5)
    assert imported.derived["tilt_sign"] == 1
    assert imported.canonical["output"] == "tilts" and "--output" in imported.argv


def test_coupling_and_reconstruction_effective_settings():
    combined = render(
        "fs_motion_and_ctf",
        **FRAME,
        m_grid=[2, 3, 5],
        c_grid=[3, 2, 1],
        c_use_sum=True,
        out_averages=True,
        out_thumbnails=128,
        out_skip_first=1,
    )
    assert "2x3x5" in combined.argv and "3x2x1" in combined.argv
    assert "queue construction" in combined.derived["sum_source"]
    assert combined.derived["skip_total"] == 1
    standalone = render("fs_ctf", **FRAME, use_sum=True)
    assert "retains the gain" in standalone.derived["sum_source"]
    assert "Z = 1" in standalone.derived["required_check"]
    reconstruction = render(
        "ts_reconstruct",
        **TILT,
        angpix=8,
        halfmap_frames=True,
        subvolume_size=32,
        subvolume_padding=2,
        dont_mask=True,
        dont_normalize=True,
        dont_invert=True,
        dont_overwrite=True,
    )
    assert reconstruction.derived["padded_edge_px"] == 128
    assert reconstruction.derived["inactive"] == ["dont_mask"]
    for key in ("Invert", "Normalize", "OverwriteFiles", "mask_suppression"):
        assert reconstruction.derived[key] is False
    assert (
        render("ts_autolevel", **TILT, angpix=4, patch_size=326).derived["region_px"]
        == 82
    )


def test_distinct_wrappers_nominal_axis_search_and_pixel_units():
    params = dict(**TILT, axis=-3.125, angpix=4, alignz=514, patches=[2, 3])
    old = render("ts_aretomo", **params)
    new = render("ts_aretomo3", **params, axis_iter=1, axis_batch=2)
    assert "2x3" in old.argv and "2,3" in new.argv
    assert (
        old.derived["alignment_engine"] == "AreTomo2"
        and new.derived["alignment_engine"] == "AreTomo3"
    )
    assert old.derived["AlignZ_px"] == new.derived["AlignZ_px"] == 128
    assert new.derived["search_mode"] == 0 and new.derived["search_series"] == 2
    assert new.derived["final_mode"] == -1 and new.derived["final_series"] == "all"
    assert "CorrCTF 0 0" in new.derived["delegation_limit"]
    patch = render(
        "ts_etomo_patches", **TILT, angpix=4, patch_size=322, do_axis_search=True
    )
    assert patch.derived["RotOption"] == [-1, 0] and patch.derived["patch_px"] == 80
    fid = render(
        "ts_etomo_fiducials", **TILT, angpix=4, fiducial_size=10, n_beads_target=36
    )
    assert fid.derived["pixel_nm"] == 0.4 and fid.derived["RotOption"] == [0]


def test_grid_native_integer_spacing_and_singleton_remedy():
    trial = settings(
        "ts_eval_model",
        **TILT,
        output="tables",
        grid_extent=[121, 182, 61],
        grid_dims=[3, 4, 1],
    )
    preview = backend_settings.validate(trial)
    assert preview.derived["first_A"] == [-60.5, -91, -30.5]
    assert preview.derived["last_A"] == [59.5, 89, -30.5]
    assert preview.derived["effective_span_A"] == [120, 180, 0]
    with pytest.raises(ValueError, match="input_star"):
        warp_options.compile(trial)
    regular = render(
        "ts_eval_model",
        **TILT,
        output="tables",
        grid_extent=[120, 180, 0],
        grid_dims=[3, 4, 1],
    )
    assert regular.derived["last_A"] == [60, 90, 0] and regular.derived["points"] == 12
    assert regular.derived["spacing_A"] == [60, 60, 0]
    assert "--grid_dims" in regular.argv and "120x180x0" in regular.argv


@pytest.mark.parametrize(
    "tool, values",
    [
        ("WarpTools", {"help": False}),
        ("WarpTools", {"version": True, "help": True}),
        ("WarpWorker2", {"device": 0}),
        ("WarpWorker2", {"d": 0, "device": 0, "q": "queue"}),
        ("WarpWorker2", {"device": 0, "help": True}),
        ("WarpWorker2", {"device": False, "q": "queue"}),
        ("WarpWorker2", {"d": 0, "q": "queue", "stages": "preprocess"}),
        ("change_selection", FRAME),
        ("change_selection", {**FRAME, "select": True, "invert": True}),
        ("move_data", {**FRAME, "new_settings": "./frame.settings", "to": "new"}),
        ("filter_quality", {**FRAME, "o": "items", "histograms": True}),
        ("filter_quality", {**FRAME, "o": "items", "particles": [5]}),
        ("filter_quality", {**FRAME, "o": "items", "resolution": [0]}),
        ("filter_quality", {**FRAME, "o": "items", "defocus": [3, 1]}),
        ("filter_quality", {**FRAME, "o": "items", "defocus": [1, 2, 3]}),
        ("filter_quality", {**FRAME, "o": "items", "motion": [2], "ntilts": [3]}),
        ("create_settings", {**CREATE, "recursive": True}),
        (
            "create_settings",
            {**CREATE, "recursive": True, "folder_processing": "raw/."},
        ),
        ("create_settings", {**CREATE, "gain_flip_x": True}),
        ("create_settings", {**CREATE, "eer_ngroups": -(2**31)}),
        ("create_settings", {**CREATE, "bin": 200}),
        ("create_settings", {**CREATE, "angpix": 1e-31}),
        ("fs_motion", {"settings": "--strict"}),
        ("fs_motion", {**FRAME, "input_data": ["a/name.mrc", "b/name.mrc"]}),
        ("fs_motion", {**FRAME, "input_data_recursive": True}),
        ("fs_motion", {**FRAME, "input_norawdata": True}),
        ("fs_motion", {**FRAME, "grid": "2x3x6"}),
        ("fs_motion", {**FRAME, "device_list": [0, 0]}),
        ("fs_motion", {**FRAME, "range_min": 10}),
        ("fs_motion", {**FRAME, "skip_first": 1}),
        ("fs_motion_and_ctf", {**FRAME, "out_thumbnails": 96}),
        ("fs_motion_and_ctf", {**FRAME, "c_grid": [1, 1, 3]}),
        ("fs_ctf", {**FRAME, "defocus_min": 6}),
        ("fs_export_micrographs", FRAME),
        ("fs_export_micrographs", {**FRAME, "averages": True, "thumbnails": 3}),
        ("fs_export_micrographs", {**FRAME, "average_halves": True, "highpass": 30}),
        ("ts_aretomo", TILT),
        ("ts_aretomo3", {**TILT, "patches": [0, 3]}),
        ("ts_aretomo3", {**TILT, "axis_batch": 1}),
        ("ts_aretomo3", {**TILT, "angpix": 4, "alignz": 2}),
        ("ts_etomo_fiducials", {**TILT, "fiducial_size": 10, "n_beads_target": 36.5}),
        ("ts_etomo_patches", {**TILT, "patch_size": 0}),
        ("ts_defocus_hand", {**TILT, "check": False}),
        ("ts_import", {**IMPORT, "auto_zero": True, "tilt_offset": 0}),
        ("ts_import_alignments", {**TILT, "alignment_angpix": 0, "alignments": "fits"}),
        ("ts_eval_model", {**TILT, "grid_dims": [3, 3, 1], "output": "eval"}),
        ("ts_eval_model", {**TILT, "input_star": "positions.star"}),
        (
            "ts_eval_model",
            {
                **TILT,
                "grid_dims": [3, 3, 1],
                "grid_extent": [120, 180, 1],
                "output": "eval",
            },
        ),
        (
            "ts_eval_model",
            {
                **TILT,
                "grid_dims": [3, 3, 1],
                "grid_extent": [121, 180, 0],
                "output": "eval",
            },
        ),
        ("ts_ctf", {**TILT, "cs": 0}),
        ("ts_ctf", {**TILT, "range_low": 4}),
        (
            "ts_reconstruct",
            {**TILT, "angpix": 4, "halfmap_tilts": True, "halfmap_frames": True},
        ),
        ("ts_reconstruct", {**TILT, "angpix": 4, "deconv_strength": 1.25}),
        ("ts_stack", {**TILT, "angpix": 0}),
    ],
)
def test_refuse_incomplete_or_ambiguous(tool, values):
    with pytest.raises(ValueError):
        render(tool, **values)


def test_build_mismatch_and_all_exclusions():
    request = settings("fs_ctf", **FRAME)
    with pytest.raises(ValueError, match="build"):
        warp_options.compile(request.model_copy(update={"build": "2.0.1"}))
    with pytest.raises(ValueError, match="expected WarpTools"):
        warp_options.compile(request.model_copy(update={"package": "IMOD"}))
    excluded = backend_catalog.discover("WarpTools", coverage="excluded")
    assert excluded["count"] == 52
    for row in excluded["options"]:
        with pytest.raises(ValueError, match="excluded"):
            render(row["tool"], **{row["option"]: True})
