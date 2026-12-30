"""Offline checks against the pinned Warp option lists and scientific controls."""

import hashlib
import json
from typing import Any

import pytest

from wedgetomo import backend_catalog as catalog


def option(tool: str, name: str) -> dict[str, Any]:
    result = catalog.discover("WarpTools", tool=tool, option=name)
    assert result["count"] == 1
    record: dict[str, Any] = result["options"][0]
    return record


def test_warp_all_documented_names_and_aliases() -> None:
    data = catalog.discover("WarpTools")
    rows = data["options"]
    # Fingerprint of the H0 geometry-index, computed without this generator.
    h0 = sorted(
        (row["tool"], row["option"], row["aliases"], row["roles"])
        for row in rows
        if row["tool"] not in {"WarpWorker2", "WarpTools"}
    )
    assert len(h0) == 397
    assert (
        hashlib.sha256(json.dumps(h0).encode()).hexdigest()
        == "2aeee15295cfd15cb7f325a9aee5ab154e31fd7885adef63cf246bc8ce7138fb"
    )
    assert {row["option"] for row in rows if row["tool"] == "WarpWorker2"} == set(
        "device queue-dir log-dir stages worker-id silent mock debug persistent debug_attach help version".split()
    )
    assert data["count"] == 411
    for row in rows:
        assert row["build"] == "2.0.0dev41"
        assert any(".cs:" in source for source in row["evidence"])
        for field in (
            "checks",
            "limits",
            "support",
            "summary",
            "engine",
            "products",
            "resources",
            "dependencies",
        ):
            assert row[field]
        if row["default"] is None:
            assert (
                "default" in row["limits"]
                or "fixed" in row["limits"]
                or "writer" in row["limits"]
            )
            continue
        values = row["default"] if row["kind"].endswith("_list") else [row["default"]]
        if "arity" in row:
            assert len(values) == row["arity"]
        for value in values:
            if "minimum" in row:
                assert value >= row["minimum"]
            if "maximum" in row:
                assert value <= row["maximum"]


@pytest.mark.parametrize("tool", ["ts_import", "create_settings", "filter_quality"])
def test_output_aliases_are_local(tool: str) -> None:
    assert option(tool, "o") == option(tool, "output")
    with pytest.raises(ValueError, match="no matching"):
        catalog.discover("WarpTools", tool="ts_eval_model", option="o")


def test_warp_device_origin_and_global_settings() -> None:
    assert option("WarpWorker2", "d")["option"] == "device"
    assert "modulo" in option("WarpWorker2", "device")["overrides"][0]
    assert option("WarpWorker2", "q")["option"] == "queue-dir"
    assert option("WarpWorker2", "s")["option"] == "silent"
    assert option("WarpWorker2", "mock")["coverage"] == "excluded"
    assert option("WarpWorker2", "help")["resources"] == ["CPU"]
    for tool in ["fs_ctf", "fs_motion", "ts_aretomo3", "ts_reconstruct"]:
        provision = option(tool, "external_provisioner")
        assert "cluster_script" in provision["exclusions"]
        assert "WarpWorker2" in provision["engine"]
        assert "queue" in " ".join(provision["resources"])
        assert option(tool, "cluster_var")["repeatable"]
        assert option(tool, "cluster_script")["coverage"] == "excluded"


def test_warp_acquisition_and_exposure_conventions() -> None:
    settings = {
        o["option"]: o
        for o in catalog.discover("WarpTools", tool="create_settings")["options"]
    }
    assert settings["bin"]["default"] == 0 and settings["bin"]["exclusions"] == [
        "bin_angpix"
    ]
    assert settings["bin_angpix"]["exclusions"] == ["bin"]
    assert settings["exposure"]["default"] == 1
    assert "negates" in settings["exposure"]["overrides"][0]
    assert settings["eer_ngroups"]["default"] == 40
    assert "Negative counts raw frames" in settings["eer_ngroups"]["summary"]
    assert "drop terminal frames" in settings["eer_ngroups"]["support"]
    assert (
        "ceil(exposure / eer_groupexposure)"
        in settings["eer_groupexposure"]["overrides"][0]
    )
    assert settings["tomo_dimensions"]["default"] == [3712, 3712, 1400]
    assert "4.265" in settings["angpix"]["support"]


@pytest.mark.parametrize("coupled", [False, True])
def test_warp_grids_distinguish_the_temporal_model(coupled: bool) -> None:
    motion = (
        option("fs_motion_and_ctf", "m_grid")
        if coupled
        else option("fs_motion", "grid")
    )
    ctf = option("fs_motion_and_ctf", "c_grid") if coupled else option("fs_ctf", "grid")
    for grid in [motion, ctf]:
        assert grid["kind"] == "int_list" and grid["arity"] == 3
        assert grid["minimum"] == 1 and grid["default"] is None
    assert "Local Z" in motion["overrides"][-1]
    assert "Z > 1 is experimental and deferred" in ctf["support"]
    assert ("c_use_sum" if coupled else "use_sum") + " with Z > 1" in ctf["exclusions"]
    if coupled:
        assert "m_range_max" in " ".join(
            option("fs_motion_and_ctf", "m_range_min")["dependencies"]
        )
        assert "c_range_max" in " ".join(
            option("fs_motion_and_ctf", "c_range_min")["dependencies"]
        )
        assert (
            "out_averages"
            in option("fs_motion_and_ctf", "out_thumbnails")["dependencies"]
        )
        assert "coupled" in " ".join(ctf["products"])
    else:
        assert "1x1x3" in motion["support"] and "1x1x1" in ctf["support"]
        assert "raw frames" in option("fs_ctf", "use_sum")["overrides"][-1]


def test_warp_wrappers_have_distinct_native_engines_and_units() -> None:
    at2 = option("ts_aretomo", "patches")
    at3 = option("ts_aretomo3", "patches")
    assert at2["default"] == [0, 0] and "AreTomo2" in at2["engine"]
    assert at3["default"] == [4, 4] and "AreTomo3" in at3["engine"]
    assert "OutImod 2" in " ".join(at3["overrides"])
    assert "Serial 1" in " ".join(at3["overrides"])
    assert option("ts_aretomo", "alignz")["minimum"] == 1
    assert option("ts_aretomo3", "alignz")["default"] == 0
    fid = option("ts_etomo_fiducials", "fiducial_size")
    patch = option("ts_etomo_patches", "patch_size")
    assert fid["units"] == "nm" and patch["units"] == "Å"
    for row in [fid, patch]:
        assert "batchruntomo" in row["engine"] and "submfg" in row["engine"]
        assert "no cross-validation" in row["overrides"][0]
    assert "0.8 overlap" in " ".join(patch["overrides"])
    imported = option("ts_import_alignments", "alignment_angpix")
    assert "no external fit" in imported["engine"]
    assert "reset enabled tilts" in " ".join(imported["overrides"])


def test_warp_reconstruction_limits_and_known_gaps() -> None:
    assert option("ts_ctf", "range_low")["maximum"] == 999
    assert option("ts_ctf", "window")["minimum"] == 128
    assert option("ts_reconstruct", "halfmap_frames")["exclusions"] == ["halfmap_tilts"]
    assert option("ts_reconstruct", "deconv_highpass")["minimum"] == 10
    assert option("ts_reconstruct", "subvolume_padding")["default"] == 3
    assert "at 1 only" in option("ts_reconstruct", "subvolume_padding")["support"]
    assert "not forwarded" in option("ts_reconstruct", "dont_mask")["support"]
    assert "as minima" in option("filter_quality", "ntilts")["support"]
    assert "contiguous" in " ".join(option("ts_import", "min_intensity")["overrides"])
    assert option("ts_eval_model", "input_star")["exclusions"] == [
        "grid_extent",
        "grid_dims",
    ]
    assert option("ts_defocus_hand", "check")["exclusions"] == [
        "set_auto",
        "set_flip",
        "set_noflip",
        "set_switch",
    ]


def test_pinned_binding_scope_and_consumer_limits():
    data = catalog.discover("WarpTools")
    for category, count in (("common", 199), ("advanced", 160), ("excluded", 52)):
        items = [r for r in data["options"] if r["coverage"] == category]
        assert len(items) == count
        if category != "excluded":
            assert all("parser binding" in r["support"] for r in items)
    for tool in ("filter_quality", "ts_import"):
        assert "No active formatting branch" in option(tool, "strict")["support"]
    assert "without a separate consumer" in option("WarpWorker2", "silent")["support"]
    assert "explicit inputs only" in option("ts_ctf", "input_norawdata")["support"]
    assert "takes precedence" in option("fs_motion", "input_norawdata")["overrides"][-1]
    assert "singleton" in option("ts_eval_model", "grid_dims")["support"]
    assert "nonzero spans" in option("ts_eval_model", "grid_dims")["support"]
    assert "undocumented" in " ".join(option("ts_aretomo3", "patches")["overrides"])
    assert (
        "tracking again"
        in option("ts_etomo_patches", "do_axis_search")["overrides"][-1]
    )
