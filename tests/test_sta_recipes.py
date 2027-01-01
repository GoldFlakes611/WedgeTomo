"""Use a real small project to exercise tutorial restart without native software."""

import argparse
from pathlib import Path

import pytest

from wedgetomo import jobs, operations, sta_assets, sta_jobs, storage


def test_shared_recipe_driver(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/stage7"))
    from recipe_steps import options, play

    root = tmp_path / "project"
    storage.initialize(root, "local")
    parser = argparse.ArgumentParser()
    options(parser, "Demo")
    first = 130.0

    def build(root, label, ids):
        return sta_jobs.request(
            "map-sphere",
            "map",
            {},
            sta_assets.Sphere(
                frame="shell",
                box=64,
                pixel_A=4.0,
                diameter_A=first if label == "one" else 80.0,
            ),
        )

    def run(*args):
        return play(root, ("one", "two"), build, {}, parser.parse_args(args))

    assert run("--compare") == {}
    assert not operations.listing(root)
    original = run("--compare", "--one", "--interface", "cli")
    assert list(original) == ["one"]
    assert run("--execute", "--through", "one") == original
    result = run("--execute", "--compare")
    assert result["one"] == original["one"] and result["two"] != original["one"]
    assert run("--execute") == result
    assert len(operations.listing(root)) == 2
    first = 112.0
    with pytest.raises(ValueError, match="different inputs or settings"):
        run("--execute")
    first = 130.0
    assert run() == result
    # An interrupted operator may have saved but not started the next job.
    saved = sta_jobs.submit(root, build(root, "one", {}), output="Other/one", save=True)
    with pytest.raises(ValueError, match="is new"):
        run("--group", "Other", "--execute")
    assert jobs.status(root, saved["job"])["attempts"] == []
    assert len(operations.listing(root)) == 3
    with pytest.raises(ValueError, match="choose a step"):
        run("--execute", "--through", "later")
    with pytest.raises(ValueError, match="duplicate recipe step"):
        play(root, ("one", "one"), build, {}, parser.parse_args(["--execute"]))


def test_tutorial_branches_and_effective_options(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/stage7"))
    import m_refinement as m

    pins = {
        key: f"{n:032x}"
        for n, key in enumerate(("fit", "binary", "recon", *m.ROUTES["all"]), start=1)
    }
    for step in (*m.TUTORIAL, "same", "rigid", "updated", "fresh"):
        rec = m.recipe(tmp_path, step, pins)
        assert rec.parameters["series"] == "TS_1"
        assert rec.kind == "sta"
    assert m.recipe(tmp_path, "same", pins).pins == {"population": pins["check"]}
    assert m.recipe(tmp_path, "updated", pins).pins == {"population": pins["rigid"]}
    final = m.recipe(tmp_path, "final", pins)
    assert final.pins == {"population": pins["samples"]}
    settings = final.parameters["settings"]
    assert settings["image_warp"] == [6, 4] and settings["ctf_batch"] == 4
    assert all(
        settings[k]
        for k in (
            "stage_angles",
            "magnification",
            "particles",
            "defocus",
            "cs",
            "zernike3",
        )
    )
    assert not settings["exhaustive"]
    assert m.recipe(tmp_path, "first", pins).parameters["settings"]["exhaustive"]


@pytest.mark.parametrize(
    "route, count, final, accession, series",
    [
        ("relion", 45, "handoff", "10164", "TS_01"),
        ("warp", 34, "final", "10491", "TS_1"),
    ],
)
def test_raw_routes(route, count, final, accession, series, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/stage7"))
    import tutorial

    plan = tutorial.load(route)
    assert plan.series == series
    assert len(set(plan.order)) == len(plan.order) == count
    assert plan.order[-1] == final
    ids = {}
    for j, label in enumerate(plan.order, start=1):
        if label in plan.steps:
            assert set(plan.steps[label].pins.values()) <= ids.keys()
        else:
            built = tutorial.recipe(tmp_path, plan, label, ids, tmp_path, None)
            assert set(built.pins.values()) <= set(ids.values())
        ids[label] = f"{j:032x}"
    raw = tmp_path / "raw inputs"
    first = tutorial.recipe(tmp_path, plan, plan.order[0], {}, raw, None)
    settings = first.parameters["settings"]
    data = settings.get("acquisition", settings)
    assert len(data["movies"]) == 41
    assert bool(data["gain"]) == (route == "warp")
    paths = [data["mdoc"], *data["movies"]]
    if data["gain"]:
        paths.append(data["gain"])
    assert len(set(x["sha256"] for x in paths)) == len(paths)
    for x in paths:
        assert Path(x["path"]).is_relative_to(raw / accession)
        assert len(x["sha256"]) == 64
    assert first == tutorial.recipe(tmp_path, plan, plan.order[0], {}, raw, None)
    assert first != tutorial.recipe(tmp_path, plan, plan.order[0], {}, tmp_path, None)
    dependent = "handoff" if route == "relion" else "template"
    with pytest.raises(ValueError, match="supply --asset"):
        tutorial.recipe(tmp_path, plan, dependent, ids, raw, None)
    asset = tmp_path / "example"
    rec = tutorial.recipe(tmp_path, plan, dependent, ids, raw, asset)
    item = rec.parameters["settings"]
    assert item.get("protein", item)["path"] == str(asset)
    assert len(item.get("protein", item)["sha256"]) == 64
    if route == "warp":
        assert plan.steps["frame-motion"].operation == "warp-frames"
        assert (
            tutorial.recipe(tmp_path, plan, "frames", ids, raw, asset).parameters[
                "operation"
            ]
            == "m-weights"
        )
    else:
        assert plan.steps["review"].settings["excluded"].keys() == {
            "frames/TS_01_039_-60.0.mrc"
        }
        assert plan.steps["renew"].pins["data"] == "reextract"


def test_shell_replay_rejects_incompatible_landmarks(monkeypatch, tmp_path):
    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts/stage7"))
    import tutorial_choices as choices

    from wedgetomo.recipes import Recipe

    z, y, x = np.ogrid[:48, :58, :95]
    center = (23.5, 30.5, 22)
    radius = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
    display = -((abs(radius - 15.5) <= 2).astype(np.float32))
    job = Recipe(
        kind="sta",
        pins={"series": "1" * 32},
        parameters={
            "operation": "spheres",
            "series": "TS_01",
            "settings": {"display": "verified.mrc", "sha256": "2" * 64},
        },
    )
    for image, valid in (
        (display, True),
        (display[:, :, ::-1], False),
        (display * 0, False),
        (-display, False),
    ):
        pair = choices.shell_profile(image, center, 15.5)
        monkeypatch.setattr(choices, "shells", lambda *args, band=pair: {"shell": band})
        if valid:
            choices.review(tmp_path, "spheres", job)
        else:
            with pytest.raises(ValueError, match="review shell centres"):
                choices.review(tmp_path, "spheres", job)
