"""Offline inventory, argument mapping and immutable benchmark evidence."""

import json
import subprocess

import pytest

from wedgetomo import benchmark as b
from wedgetomo import science
from wedgetomo import sta_options as native


def test_options_offline(tmp_path):
    result = native.discover()
    assert result["count"] == 715
    assert result["tools"]["refine"] == dict(new=151, resume=88, mpi_only=2)
    for tool, counts in result["tools"].items():
        for mode in ("new", "resume"):
            if mode not in counts:
                continue
            record = native.discover(tool, mode=mode)
            assert record["count"] == len(record["options"]) == counts[mode]
            assert all(row["evidence"] and row["summary"] for row in record["options"])
            fields = {r["option"]: r for r in record["options"]}
            values = {}
            for k, row in fields.items():
                if row["coverage"] == "excluded":
                    continue
                values[k] = {
                    "int": 2,
                    "float": 2.5,
                    "flag": True,
                    "str": "sample",
                    "path": "asset.mrc",
                    "tuple": [1, 2, 3],
                    "int_list": [3, 1],
                }[row["kind"]]
            # Rendering checks spellings. This combination is deliberately not a job.
            typed = native.Options(tool=tool, mode=mode, values=values)
            args = typed.arguments()
            for k, v in values.items():
                j = args.index("--" + k)
                if type(v) in (int, float, str):
                    assert args[j + 1] == str(v)
    fields = native.discover("tomo_subtomo", mpi=True)
    assert not {"no_writing", "sum"} & {r["option"] for r in fields["options"]}
    with pytest.raises(ValueError, match="no supported MPI"):
        native.discover("mask_create", mpi=True)
    with pytest.raises(ValueError, match="requires int"):
        native.Options(tool="tomo_subtomo", values={"b": 4.5})
    with pytest.raises(ValueError, match="outside"):
        native.Options(tool="refine", mpi=True, values={"halt_all_followers_except": 1})
    assert native.Options(
        tool="refine",
        mpi=True,
        mode="resume",
        values={"continue": "keep.star", "gpu": "0,1:3,2"},
    ).arguments() == ("--continue", "keep.star", "--gpu", "0,1:3,2")
    cli = ["wedge", "sta"]
    assert json.loads(subprocess.check_output(cli + ["options"])) == result
    path = tmp_path / "options.json"
    cfg = native.Options(
        tool="tomo_subtomo",
        values={"b": 32, "crop": 24, "stack2d": True, "bin": 2.0, "o": "Extract"},
    )
    path.write_text(cfg.model_dump_json())
    rendered = json.loads(subprocess.check_output(cli + ["render", path]))
    assert rendered == {
        "program": "relion_tomo_subtomo",
        "arguments": list(cfg.arguments()),
        "launch": False,
    }


def test_record_offline(tmp_path):
    unit = b.Resources(
        seconds=1.0,
        peak_ram_bytes=123456,
        peak_vram_bytes=None,
        retained_bytes=1500,
        peak_scratch_bytes=2300,
        method={
            "seconds": "monotonic",
            "peak_ram_bytes": "rusage",
            "retained_bytes": "stat",
            "peak_scratch_bytes": "du sample",
        },
        missing={"peak_vram_bytes": "CPU"},
    )
    run = b.Run(
        label="example",
        operation="extract",
        qualification="synthetic",
        phase="wedge",
        utc="2000-01-01T00:00:00Z",
        code="fixture",
        baseline=None,
        builds=(science.Build(name="RELION", version="example", sha256="a" * 64),),
        host="example",
        devices=(),
        inputs={"table": "b" * 64},
        particle_ids=("c" * 32,),
        selection="set",
        halves={"c" * 32: 1},
        recipe={"box": 32},
        effective={"box": 32},
        result={"example": "d" * 64},
        resources=unit,
        status="succeeded",
        failure=None,
        omissions={"curves": "extraction", "devices": "CPU"},
        evidence=("example",),
    )
    path = run.save(tmp_path)
    assert b.load(tmp_path, run.id) == run
    with pytest.raises(FileExistsError):
        run.save(tmp_path)
    trial = b.Run.model_validate(
        {
            **run.model_dump(),
            "baseline": run.id,
            "status": "failed",
            "failure": "missing input",
            "host": "other",
            "result": {},
            "omissions": {**run.omissions, "result": "no product"},
        }
    )
    trial.save(tmp_path)
    assert run.differences(trial) == ("host",)
    report = b.index(tmp_path)
    assert path.name in report and "failed" in report and "host" in report
    with pytest.raises(ValueError, match="missing"):
        b.Resources.model_validate({**unit.model_dump(), "missing": {}})
