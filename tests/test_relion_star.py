"""Public RELION 5 scientific tables retain row and optical group boundaries."""

from pathlib import Path

import pytest

from wedgetomo import relion_star as star


def test_original_keys_define_assignment_not_order(tmp_path: Path) -> None:
    rows: list[dict[str, str | int | float]] = [
        {"MicrographName": "image/9.mrc", "TomoYTilt": -53.2, "OpticsGroup": 7},
        {"TomoYTilt": 0.0, "OpticsGroup": 1, "MicrographName": "image/1.mrc"},
    ]
    path = tmp_path / "views.star"
    path.write_bytes(
        b"# version 50001\n\ndata_general\n_rlnVoltage 300\n"
        b"_rlnMicrographName 'name with spaces.mrc' # scalar\n" + star.encode("A", rows)
    )
    result = star.read(path)
    assert result["general"] == [
        {"Voltage": "300", "MicrographName": "name with spaces.mrc"}
    ]
    assert result["A"] == [{k: str(v) for k, v in row.items()} for row in rows]
    assert b"_rlnTomoYTilt #2\n" in path.read_bytes()
    assert path.read_bytes().endswith(b"image/1.mrc 0.0 1\n\n")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# no values",
        "loop_\n_rlnVoltage\n300",
        "data_1\n_rlnVoltage\n",
        "data_1\n_rlnVoltage 1\n_rlnVoltage 2",
        "data_1\n_rlnVoltage 300\ndata_1\n_rlnVoltage 200",
        "data_1\nloop_\n_rlnVoltage #1\n_rlnVoltage #2\n200 300",
        "data_1\nloop_\n_rlnVoltage #2\n300",
        "data_1\nloop_\n_rlnVoltage #1\n_rlnOpticsGroup #2\n300\n2",
        "data_1\nloop_\n_rlnVoltage\n300 2",
        "data_1\nloop_\n_rlnVoltage\n300\nloop_\n_rlnVoltage\n300",
        "data_1\nloop_\n_rlnMicrographName\n'file with no end",
        "data_1\nloop_\n_rlnVoltage\n300\x00",
        "data_1\n_rlnVoltage 300\nloop_\n_rlnVoltage\n300",
        "data_1\n_rlnVoltage 300\ndata_2",
    ],
)
def test_incomplete_or_ambiguous_rows(text: str) -> None:
    with pytest.raises(ValueError):
        star.parse(text.encode())


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        "",
        "alpha beta",
        "a#b",
        "loop_",
        "data_2",
        "'",
        "_rlnVoltage",
    ],
)
def test_reject_unrepresentable_value(value: str | float) -> None:
    with pytest.raises(ValueError):
        star.encode("series", [{"Key": value}])
    with pytest.raises(ValueError):
        star.encode("series", [{"Key": 1}, {"Next": 2}])
