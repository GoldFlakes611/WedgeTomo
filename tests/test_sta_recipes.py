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
