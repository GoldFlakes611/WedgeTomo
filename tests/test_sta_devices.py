"""A recording MPI launcher with distinct physical and process-local ordinals."""

import json
import subprocess
import sys

import pytest

from wedgetomo import science as s
from wedgetomo import sta_devices as gpu
from wedgetomo import sta_native, sta_options


def boards(n):
    return tuple(
        gpu.Board(
            index=i,
            name=f"board {i}",
            uuid=f"GPU-12345678-1234-1234-abcd-{i:012d}",
            driver="simulation",
            total_mib=8192,
        )
        for i in range(n)
    )


def mode(ranks=3, threads=2):
    return sta_options.RefinementMode(
        ranks=ranks, threads=threads, gpu=True, split_halves=ranks > 1
    )


def command(binding, name="relion_refine_mpi"):
    return s.Command(
        program=name, arguments=("--j", str(binding.threads), "--gpu", binding.relion)
    )


@pytest.fixture
def recording(tmp_path, monkeypatch):
    # The worker receives all native arguments and launcher environment.
    programs = {
        "mpiexec": """import os,subprocess,sys
assert sys.argv[1]=='-n'
for rank in range(int(sys.argv[2])):
    subprocess.run(sys.argv[3:],env=dict(os.environ,TEST_RANK=str(rank)),check=True)
""",
        "relion_refine_mpi": """import json,os,sys
print(json.dumps([os.environ.get('TEST_RANK'),sys.argv[1:],os.environ['CUDA_VISIBLE_DEVICES'],os.environ['OMP_THREAD_LIMIT']]))
""",
    }
    programs["relion_refine"] = programs["relion_refine_mpi"]
    for name, script in programs.items():
        path = tmp_path / name
        path.write_text(f"#!{sys.executable}\n" + script)
        path.chmod(0o700)

    def pin(name):
        if not (tmp_path / name).is_file():
            raise ValueError(f"missing native executable {name}")
        return tmp_path / name, s.Build(
            name=name, version="dispatch control", sha256="a" * 64
        )

    monkeypatch.setattr(sta_native, "executable", pin)
    monkeypatch.setenv("WEDGE_STA_GPU_LIB", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize(
    "visible,layout,wire",
    [
        ("1,0", ((0, 1), (1, 0)), "1,0:0,1"),
        ("3,1,0,2", (), "0,1:2,3"),
    ],
)
def test_real_arguments_and_worker_environment(recording, visible, layout, wire):
    pool = boards(len(visible.split(",")))
    seen = gpu.allocation(pool, visible=visible, container="all")
    req = gpu.Request(layout=layout)
    result = gpu.resolve(
        gpu.Request.model_validate_json(req.model_dump_json()), seen, refinement=mode()
    )
    call = gpu.launcher(command(result), 3, 2, result)
    assert call.argv[:4] == [
        str(recording / "mpiexec"),
        "-n",
        "3",
        str(recording / "relion_refine_mpi"),
    ]
    log = subprocess.run(
        call.argv,
        env=call.env,
        check=True,
        text=True,
        capture_output=True,
        cwd=recording,
    )
    devices = ",".join(pool[int(i)].uuid for i in visible.split(","))
    assert [json.loads(line) for line in log.stdout.splitlines()] == [
        [str(rank), ["--j", "2", "--gpu", wire], devices, "2"] for rank in range(3)
    ]


def test_relocation_recomputes_indices_and_limits_visibility(recording):
    first = boards(4)
    new = gpu.allocation(first, visible="3,2,1", container="1,2,3")
    req = gpu.Request(layout=((first[1].uuid, 3),))
    original = gpu.resolve(req, first, refinement=mode(1))
    current = gpu.resolve(req, new, refinement=mode(1))
    assert original.relion == "0,1" and current.relion == "1,0"
    assert current.visible == first[3].uuid + "," + first[1].uuid
    call = gpu.launcher(command(current, "relion_refine"), 1, 2, current)
    assert call.argv[0] == str(recording / "relion_refine")
    assert call.env["CUDA_VISIBLE_DEVICES"] == current.visible
    with pytest.raises(ValueError, match="unavailable"):
        gpu.resolve(req, new[:2], refinement=mode(1))
    assert gpu.resolve(gpu.Request(layout=((3,), (1,))), first).devices == [1, 0]


def test_unsupported_assignments_rejected_before_launch(recording):
    pool = boards(2)
    with pytest.raises(ValueError, match="unavailable"):
        gpu.allocation(pool, visible="0,1", container="1")
    with pytest.raises(ValueError, match="ranks"):
        gpu.resolve(gpu.Request(layout=((0, 1),)), pool, refinement=mode())
    with pytest.raises(ValueError, match="thread"):
        gpu.resolve(gpu.Request(layout=((0,), (1,))), pool, refinement=mode())
    result = gpu.resolve(gpu.Request(), pool, refinement=mode())
    with pytest.raises(ValueError, match="unsupported"):
        gpu.launcher(command(result, "relion_tomo_subtomo_mpi"), 3, 2, result)
    with pytest.raises(ValueError, match="mismatch"):
        gpu.launcher(command(result), 5, 2, result)
    (recording / "mpiexec").unlink()
    with pytest.raises(ValueError, match="missing native executable"):
        gpu.launcher(command(result), 3, 2, result)
