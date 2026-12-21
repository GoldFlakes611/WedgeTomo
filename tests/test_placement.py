"""CPU accounting, topology and simulated GPU previews without scheduler access."""

import json
import sys

import pytest

from wedgetomo import cli
from wedgetomo.placement import Request, preview


def pool(nodes=1, gpus=4):
    return {"nodes": nodes, "per_node": {"gpus": gpus, "memory_mib": 8192, "cpus": 16}}


def request(nodes=1, gpus=4, **task):
    return {
        "task": {"engine": "probe", "memory_mib": 1024, "gpus": 1, **task},
        "tasks": 100,
        "max_concurrent": 20,
        "wall_time_s": 300,
        "placement": {"mode": "fixed", "allocation": pool(nodes, gpus)},
    }


def plan(data):
    return preview(Request.model_validate(data))


@pytest.mark.parametrize(
    "nodes,devices,total", [(1, 4, 4), (2, 2, 4), (4, 1, 4), (4, 4, 16)]
)
def test_fixed_topology(nodes, devices, total):
    data = request(nodes, devices, ranks=2, threads_per_rank=2)
    p = plan(data)
    assert p.allocation_total.model_dump() == {
        "gpus": total,
        "cpus": 16 * nodes,
        "memory_mib": 8192 * nodes,
    }
    assert p.slots_per_node == devices
    assert p.concurrency_ceiling == total
    assert p.peak_ranks == 2 * total
    assert p.peak_task_demand.model_dump() == {
        "cpus": 4 * total,
        "memory_mib": 1024 * total,
        "gpus": total,
    }
    assert p.wall_time_scope == "allocation"
    assert p.request.model_dump(exclude_none=True) == data


@pytest.mark.parametrize("devices,slots", [(4, 1), (2, 2), (1, 4)])
def test_device_sharing(devices, slots):
    data = request(ranks=2)
    data["task"]["gpus"] = devices
    p = plan(data)
    assert p.concurrency_ceiling == slots
    assert p.peak_task_demand.gpus == 4
    assert p.simulated_gpus


@pytest.mark.parametrize(
    "field,amount", [("gpus", 4), ("memory_mib", 8193), ("threads_per_rank", 17)]
)
def test_no_cross_host_task(field, amount):
    data = request(2, 2)
    data["task"][field] = amount
    with pytest.raises(ValueError, match="one host"):
        plan(data)


def test_no_silent_redistribution():
    data = request()
    data["placement"]["eligible"] = pool(2, 2)
    with pytest.raises(ValueError, match="gpus"):
        plan(data)
    data["placement"]["allocation"] = pool(4, 1)
    with pytest.raises(ValueError, match="nodes"):
        plan(data)


def test_array_caps_do_not_imply_distinct_hosts():
    data = request()
    data["tasks"] = 4
    data["placement"] = {"mode": "array"}
    p = plan(data)
    assert p.allocation_total is p.slots_per_node is None
    assert p.wall_time_scope == "array_element"
    assert p.concurrency_ceiling == 4
    for hosts, devices in [(1, 4), (2, 2), (4, 1)]:
        data["placement"]["eligible"] = pool(hosts, devices)
        assert plan(data).concurrency_ceiling == 4
    data["placement"]["eligible"] = pool(1, 2)
    assert plan(data).concurrency_ceiling == 2
    data["task"]["gpus"] = 4
    with pytest.raises(ValueError, match="gpus"):
        plan(data)


def test_local_caps_and_memory_fragmentation():
    data = request(2, 0, memory_mib=3000)
    data["task"]["gpus"] = 0
    assert plan(data).concurrency_ceiling == 4
    data["placement"] = {"mode": "local", "budget": {"cpus": 4, "memory_mib": 8192}}
    p = plan(data)
    assert p.concurrency_ceiling == 2 and p.wall_time_scope == "task"
    assert p.peak_task_demand.memory_mib == 6000
    assert not p.simulated_gpus
    data["task"]["threads_per_rank"] = 3
    assert plan(data).concurrency_ceiling == 1
    data["task"]["threads_per_rank"] = 1
    data["max_concurrent"] = 1
    assert plan(data).concurrency_ceiling == 1
    data["placement"]["budget"]["gpus"] = 1
    with pytest.raises(ValueError, match="CPU-only"):
        plan(data)


@pytest.mark.parametrize(
    "engine",
    ["imod", "relion", "align", "measured-align", "measured-imod", "measured-relion"],
)
def test_cpu_engines(engine):
    data = request(engine=engine)
    with pytest.raises(ValueError, match="CPU-only"):
        plan(data)
    data["task"]["gpus"] = 0
    with pytest.raises(ValueError, match="reserve GPUs"):
        plan(data)
    data["placement"] = {"mode": "array", "eligible": pool()}
    assert plan(data).per_task.cpus == 1
    for field in ("ranks", "threads_per_rank"):
        with pytest.raises(ValueError, match="one rank"):
            plan({**data, "task": {**data["task"], field: 2}})


@pytest.mark.parametrize(
    "field,bad",
    [
        ("tasks", 0),
        ("tasks", True),
        ("tasks", 1.0),
        ("wall_time_s", "300"),
        ("max_concurrent", -1),
        ("shell", "true"),
        ("placement", {"mode": "array", "nodes": 1}),
    ],
)
def test_invalid_request(field, bad):
    with pytest.raises(ValueError):
        plan({**request(), field: bad})


def test_cli_side_effect_free(tmp_path, monkeypatch, capsys):
    path = tmp_path / "plan.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["wedge", "--home", str(tmp_path / "home"), "plan-resources", str(path)],
    )
    data = request()
    path.write_text(json.dumps(data))
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out) == plan(data).model_dump()
    path.write_text(json.dumps(data).replace('"gpus": 1', '"gpus": 4, "gpus": 1'))
    assert cli.main() == 1
    assert "duplicate JSON field" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]
