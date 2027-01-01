"""Independent physical, identity, revision and relocation checks for selections."""

import json
import shutil
import subprocess

import pytest

from wedgetomo import particles as p
from wedgetomo import projects, selections, sta_jobs, sta_particles, storage


def picks(source, xs, *, frame=None, half=None, pose=None):
    frame = frame or p.Frame.relion(
        "A", "5" * 32, "specimen A", (60, 40, 30), 2, evidence="matching grid"
    )
    return p.Picks(
        population="complex",
        frames={"first": frame},
        observations=tuple(
            p.Observation(
                source=source,
                row=i,
                native_id=f"n-{i}",
                frame="first",
                coordinates=(float(x), 0.0, 0.0) if not isinstance(x, tuple) else x,
                units="centered-A",
                pose=pose,
                half=half,
                native={"comment": "preserve me", "value": 0.123},
            )
            for i, x in enumerate(xs)
        ),
        source_sha256="f" * 64,
    )


def observed(data, rev="a" * 32):
    return selections.resolve(rev, selections.Population(picks=data), {})


def save(root, operation, settings, **parents):
    result = sta_jobs.submit(root, sta_jobs.request(operation, "A", parents, settings))
    assert result["state"] == "succeeded", result
    return result["revision"]


def cli(*args):
    return json.loads(subprocess.check_output(["wedge", "sta", *args]))


def test_relocate_reorder_and_trace(tmp_path):
    root = tmp_path / "p"
    storage.initialize(root, "p")
    rot = p.Pose(angles_deg=(23.0, 60.0, 45.0))
    low = save(
        root, "observations", picks("first", [(3.0, 4.0, 0.0), -21], half=1, pose=rot)
    )
    high = save(root, "observations", picks("preferred", [0, 20]))
    a, b = sta_particles.load(root, low).rows
    c, d = sta_particles.load(root, high).rows
    edit = selections.Edit(
        reason="union",
        precedence=("preferred", "first"),
        distance_A=5.0,
        inherit_orientation=True,
    )
    recipe = sta_jobs.request("select", "A", {"left": low, "right": high}, edit)
    spec = tmp_path / "recipe.json"
    spec.write_text(recipe.model_dump_json())
    plan = cli("preview", root, spec)
    assert plan == sta_jobs.preview(root, recipe)
    choice = plan["product"]["metadata"]["preview"]
    assert choice["union"] == 4 and choice["selection"]["ids"] == [b, c, d]
    assert choice["selection"]["excluded"] == [
        {"id": a, "reason": "physical duplicate", "retained": c, "distance_A": 5.0}
    ]
    combined = cli("run", root, spec)["revision"]
    new_pose = p.Pose(angles_deg=(47.0, 71.0, 56.0), origin_A=(-2.0, 1.0, 4.0))
    child = save(
        root,
        "select",
        selections.Edit(
            reason="class decision", ids=(d, c), labels={c: 2}, poses={c: new_pose}
        ),
        particles=combined,
    )
    final = save(
        root,
        "select",
        selections.Edit(reason="second class", classes=(2,)),
        particles=child,
    )
    relocated = tmp_path / "moved"
    shutil.move(root, relocated)
    assert projects.inspect(relocated)["schema"] == 12
    assert list(sta_particles.load(relocated, low).rows) == [a, b]
    assert list(sta_particles.load(relocated, child).rows) == [d, c]
    earlier = sta_particles.load(relocated, combined).rows[c]
    assert (
        earlier.half == 1
        and earlier.pose == rot
        and earlier.pose_from != earlier.centre_from
    )
    assert cli("particles", relocated, final) == sta_particles.export(relocated, final)
    data = sta_particles.load(relocated, final)
    assert list(data.rows) == [c]
    assert data.rows[c].half == 1 and data.rows[c].position() == (2.0, -1.0, -4.0)
    assert data.rows[c].pose == new_pose and data.rows[c].pose_from is None
    trace = cli("trace", relocated, final, c)
    assert trace == data.trace(c)
    assert set(trace["history"]) == {low, high, combined, child, final}
    assert {o["observation"]["source"] for o in trace["sources"].values()} == {
        "preferred",
        "first",
    }
    assert all(
        o["observation"]["native"]["comment"] == "preserve me"
        for o in trace["sources"].values()
    )
    assert not sta_jobs.inspect(relocated, final).result["selection"]["changes"]
    with storage.transaction(relocated, reading=True) as db:
        assert not db.execute(
            "SELECT 1 FROM artifacts WHERE role != 'record.json'"
        ).fetchone()


@pytest.mark.parametrize(("delta", "count"), [(-1e-5, 1), (0.0, 1), (1e-5, 2)])
def test_inclusive_shifted_metric_and_idempotence(delta, count):
    one = picks("one", [0], pose=p.Pose(origin_A=(1.0, 0.0, 0.0)))
    two = picks("two", [4 + delta])
    edit = selections.Edit(reason="test", distance_A=5.0, precedence=("two", "one"))
    groups = {"1" * 32: observed(one), "2" * 32: observed(two), "3" * 32: observed(one)}
    choice = selections.decide(groups, edit)
    assert choice.union == 2 and len(choice.selection.ids) == count
    assert set(choice.selection.ids) == set(
        selections.decide(dict(reversed(groups.items())), edit).selection.ids
    )
    groups["3" * 32] = observed(picks("one", [5]))
    with pytest.raises(ValueError, match="conflicting measurements"):
        selections.decide(groups, edit)


def test_nontransitive_and_internal_groups(tmp_path):
    root = tmp_path / "p"
    storage.initialize(root, "chains")
    rev = save(root, "observations", picks("x", [0, 4, 8]))
    settings = selections.Edit(reason="join", distance_A=5.0, precedence=("x",))
    recipe = sta_jobs.request("select", "A", {"particles": rev}, settings)
    preview = sta_jobs.preview(root, recipe)["product"]["metadata"]["preview"]
    assert preview["blocked"] and len(preview["ambiguous"][0]) == 3
    with pytest.raises(ValueError, match="ambiguous duplicate"):
        sta_jobs.plan(root, recipe)
    parent = observed(picks("x", [0, 1, 4]))
    decision = selections.decide({rev: parent}, settings)
    assert decision.selection.ids == (min(parent.rows),)
    retained = selections.resolve(
        "b" * 32, selections.Population(selection=decision.selection), {rev: parent}
    )
    assert len(next(iter(retained.rows.values())).observations) == 3


def test_physical_registration_and_conflicts():
    local = p.Frame(
        series="A",
        specimen="specimen A",
        reconstruction="5" * 32,
        grid_crs=(12, 21, 10),
        origin_A=(3.0, -4.0, -5.0),
        pitch_crs_A=(2.0, 3.0, 5.0),
        axes_crs=(2, -1, 3),
        evidence="known",
    )
    assert local.centered((2.0, 1.0, 1.0), "voxel") == pytest.approx((0.0, 0.0, 0.0))
    assert local.centered((1.0, 1.0, 1.0), "warp-fraction") == pytest.approx(
        (-57.0, 18.0, 40.0)
    )
    common = observed(picks("first", [0], half=1))
    edit = selections.Edit(
        reason="physical", distance_A=0.0, precedence=("first", "second")
    )

    def decide(frame, half=None):
        other = observed(picks("second", [0], frame=frame, half=half))
        return selections.decide({"a" * 32: common, "b" * 32: other}, edit)

    assert len(decide(local).selection.ids) == 1
    assert len(decide(local.model_copy(update={"series": "B"})).selection.ids) == 2
    with pytest.raises(ValueError, match="frame transform"):
        decide(local.model_copy(update={"specimen": "unrelated"}))
    with pytest.raises(ValueError, match="half-sets"):
        decide(local, 2)
    with pytest.raises(ValueError, match="changed half"):
        selections.decide(
            {"a" * 32: common},
            selections.Edit(reason="test", halves={next(iter(common.rows)): 2}),
        )


def test_operator_copies_survive():
    parent = observed(picks("first", [0], half=1))
    rev = "a" * 32
    pid = next(iter(parent.rows))
    siblings = {
        p.identity("copy", pid, str(k)): p.Copy(parent=pid, operator=str(k))
        for k in range(3)
    }
    selection = p.Selection(
        population=parent.population,
        parents=(rev,),
        ids=tuple(siblings),
        inherited=dict.fromkeys(siblings, rev),
        copies=siblings,
        reason="operators",
    )
    group = selections.resolve(
        "e" * 32, selections.Population(selection=selection), {rev: parent}
    )
    result = selections.decide(
        {"e" * 32: group},
        selections.Edit(reason="coincident", distance_A=1.0, precedence=("first",)),
    )
    assert set(result.selection.ids) == set(siblings)
    assert {r.root for r in group.rows.values()} == {pid}
