"""Freeze option references separately from actual native executions."""

import runpy
from copy import deepcopy
from pathlib import Path

from wedgetomo.science import Command

inventory = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/stage5/inventory.py")
)


def test_option_evidence(tmp_path):
    for tool in inventory["IMOD"]:
        (tmp_path / f"{tool}.adoc").write_text("[Field = TiltAngle]\n")
    (tmp_path / "tilt.txt").write_text(" -angle (-an)  OR  -TiltAngle   Float\n")
    for tool in inventory["WARP"]:
        (tmp_path / f"{tool}.txt").write_text(
            "-o, --output   name\n--input   value\n     see --unrelated\n"
        )
    for file in inventory["RELION"]:
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('// p.getOption("--ignored")\np.checkOption("--ctf");\n')
    (tmp_path / "relion.txt").write_text("  --ctf (false) : correction\n")
    (tmp_path / "AreTomo3.txt").write_text("-TiltAxis\n")
    (tmp_path / "at-manual.txt").write_text(" -AtPatch 4 4 -TiltAxis 0\n")
    data = inventory["index"](tmp_path, tmp_path, tmp_path)
    options = {(o["tool"], o["option"]): o for o in data["options"]}
    assert options["tilt", "TiltAngle"]["aliases"] == ["angle", "an"]
    assert options["create_settings", "output"]["aliases"] == ["o"]
    assert ("ts_ctf", "unrelated") not in options
    assert ("reconstruct_tomogram", "ignored") not in options
    assert [r["kind"] for r in options["reconstruct_tomogram", "ctf"]["evidence"]] == [
        "source",
        "help",
    ]
    assert [r["kind"] for r in options["AreTomo3", "AtPatch"]["evidence"]] == [
        "manual-2.2.0"
    ]


def test_execution_switches():
    cmd = Command(
        program="WarpTools", arguments=("fs_motion", "--bfac", "-500", "--other")
    )
    matches = list(inventory["switches"](cmd, {("fs_motion", "bfac"): "bfac"}))
    assert matches == [
        {"tool": "fs_motion", "spelling": "bfac", "option": "bfac"},
        {"tool": "fs_motion", "spelling": "other", "option": None},
    ]


def test_scale_read_counts_and_timing():
    import pytest

    check = runpy.run_path(
        str(Path(__file__).parents[1] / "scripts/stage5/check_scale.py")
    )["check"]
    rows = [
        dict(
            series=n,
            native_jobs=0,
            peak_process_KiB=102400,
            seconds=dict(
                list=[0.01] * 5, one_series=[0.004] * 5, publish_selection=[0.1, 0.2]
            ),
            loaded_blocks=dict(
                list=dict(total=4 * n + 8, distinct=2 * n + 2),
                one=dict(total=3, distinct=3),
                full=n + 2,
            ),
        )
        for n in (5, 30, 100)
    ]
    assert not any(r["violations"] for r in check(rows))
    separate = deepcopy(rows)
    for row in separate:
        blocks = row["loaded_blocks"]
        blocks["audit"] = blocks["list"]
        blocks["list"] = dict(total=0, distinct=0)
    assert not any(r["violations"] for r in check(separate))
    separate[0]["loaded_blocks"]["audit"]["distinct"] -= 1
    separate[1]["loaded_blocks"]["audit"]["total"] -= 1
    separate[2]["loaded_blocks"]["list"] = dict(total=1, distinct=1)
    assert [r["violations"] for r in check(separate)] == [
        ["audit coverage"],
        ["audit coverage"],
        ["listing coverage"],
    ]
    with pytest.raises(ValueError, match="one measurement"):
        check(rows[:-1])
    rows[0]["seconds"]["one_series"] = [0.02, 0.01, 0.005, 0.012, 0.017]
    rows[1]["loaded_blocks"]["one"]["total"] = 4
    rows[2]["seconds"]["publish_selection"][1] = 4.1
    assert [r["violations"] for r in check(rows)] == [
        ["one_series_first_ms"],
        ["selection blocks"],
        ["selection_1_s"],
    ]
    rows[0]["seconds"]["list"][2] = float("nan")
    with pytest.raises(ValueError, match="four repeats"):
        check(rows)
