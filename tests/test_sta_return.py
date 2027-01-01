"""An explicit RELION classification, tracked return, refinement and second handoff."""

import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import mrcfile
import numpy as np
import pytest
from test_sta_extraction import native, preview, submit
from test_sta_refine import case, new, restart, same

from wedgetomo import (
    relion_star,
    selections,
    sta_assets,
    sta_average,
    sta_files,
    sta_import,
    sta_jobs,
    sta_particles,
    sta_relion,
    storage,
)


def direct(directory, source, reference, output):
    program = Path(os.environ["WEDGE_STA_CUDA"]) / "relion_refine"
    command = [
        str(program),
        "--ios",
        source,
        "--o",
        output,
        "--ref",
        str(reference),
        "--iter",
        "2",
        "--K",
        "2",
        "--sym",
        "C1",
        "--ini_high",
        "24",
        "--skip_align",
        "--ctf",
        "--tau2_fudge",
        "4",
        "--flatten_solvent",
        "--zero_mask",
        "--j",
        "1",
        "--pad",
        "1",
        "--dont_combine_weights_via_disc",
        "--particle_diameter",
        "100",
        "--pool",
        "1",
        "--random_seed",
        "741",
    ]
    print("external job", command)
    (directory / output).parent.mkdir()
    subprocess.run(
        command,
        cwd=directory,
        check=True,
        timeout=120,
        env=dict(
            os.environ,
            HOME=str(directory),
            CUDA_VISIBLE_DEVICES="",
            LD_LIBRARY_PATH=os.environ["WEDGE_STA_GPU_LIB"],
        ),
    )


def imported(
    directory, data=None, settings="Class/run_it002_optimiser.star", relink=None
):
    spec = sta_import.Import(
        directory=str(directory),
        entry="Class/run_it002_optimisation_set.star",
        settings=(settings, "Class/run_it002_model.star"),
        kind="classification",
        source="external-comparison",
        population="unit",
        relink=relink or {},
    )
    return sta_jobs.request("relion-result", "A", {"data": data} if data else {}, spec)


def native_rows(directory, name):
    rows = relion_star.read(directory / name)["particles"]
    by_name = {r["TomoParticleName"]: r for r in rows}
    assert len(by_name) == len(rows)
    return by_name


def check(project, revision, directory, name, labels=True):
    data = sta_relion.load(project, revision)
    table = native_rows(directory, name)
    population = sta_particles.load(project, revision)
    assert set(data.native_ids.values()) == table.keys()
    for uid, particle in population.rows.items():
        row = table[data.native_ids[uid]]
        assert int(row["RandomSubset"]) == particle.half
        if labels:
            assert int(row["ClassNumber"]) == particle.class_id
        pose = sta_relion.pose(row)
        xyz, _ = sta_relion.coordinates(row)
        assert np.max(abs(pose.matrix() - particle.pose.matrix())) < 1e-6
        assert (
            np.linalg.norm(np.subtract(pose.position(xyz), particle.position()))
            <= 0.001
        )
        assert data.tree.need(row["ImageName"]).sha256 == particle.image.identity


def cli(*args):
    return json.loads(subprocess.check_output(["wedge", "sta", *args], timeout=300))


@native
@pytest.mark.integration
@pytest.mark.parametrize("interface", ["python", "cli"])
def test_native_return_selection_and_next_job(tmp_path, monkeypatch, interface):
    def run(root, recipe):
        if interface == "python":
            return submit(root, recipe)
        step = recipe.parameters["operation"]
        path = tmp_path / f"{step}.json"
        with path.open("x") as output:
            output.write(recipe.model_dump_json(indent=2))
        expected = sta_jobs.preview(root, recipe)
        previewed = cli("preview", root, path)
        for key in ("product", "storage", "commands"):
            assert previewed[key] == json.loads(json.dumps(expected[key]))
        result = cli("run", root, path)
        assert result["state"] == "succeeded", result["detail"]
        revision = result["revision"]
        print(step, revision, previewed["storage"])
        assert cli("inspect", root, revision) == sta_jobs.inspect(
            root, revision
        ).model_dump(mode="json")
        return revision

    def export(root, revision, target):
        if interface == "python":
            record = sta_files.export(root, revision, target)
        else:
            record = cli("export", root, revision, target)
        assert record["revision"] == revision
        assert record["bytes"] == sum(
            (target / name).stat().st_size for name in record["files"]
        )

    for key in list(os.environ):
        if key.startswith(
            (
                "WEDGE_WARP",
                "WEDGE_M_",
                "WEDGE_PYTOM",
                "WEDGE_STA_PYTOM",
                "WEDGE_STA_WARP",
                "WEDGE_STA_M_",
            )
        ):
            monkeypatch.delenv(key)
    root, data, reference = case(tmp_path, dont_apply_offsets=True)
    first = sta_relion.load(root, data)
    folder = tmp_path / "outside"
    export(root, data, folder)
    check(root, data, folder, first.particle_file, False)
    asset = sta_assets.load(root, reference)
    export(root, reference, folder / "Reference")
    direct(folder, first.optimisation_set, "Reference/" + asset.name, "Class/run")
    broken = folder / "Other/job998"
    broken.mkdir(parents=True)
    (broken / "run_optimiser.star").write_text(
        "data_optimiser_general\n_rlnExperimentalDataStarFile absent.star\n"
    )
    assert not (folder / "default_pipeline.star").exists()
    original = sta_particles.load(root, data).rows
    uid = next(iter(original))
    image = folder / first.entries[uid].image
    held = image.rename(image.with_suffix(".hold"))
    plan = imported(folder)
    assert (
        preview(root, plan)["required_for_processing"][first.entries[uid].image]
        == "image"
    )
    offline = submit(root, plan)
    assert len(sta_particles.load(root, offline).rows) == 24
    assert len(sta_relion.load(root, offline).entries) == 23
    with pytest.raises(ValueError, match="missing extracted"):
        preview(root, new(offline, reference, mode="auto"))
    kept = tuple(k for k in sta_relion.load(root, offline).entries)
    subset = submit(
        root,
        sta_jobs.request(
            "select",
            "A",
            {"particles": offline},
            selections.Edit(ids=kept, reason="Keep linked images only"),
        ),
    )
    assert (
        preview(root, new(offline, reference, mode="auto", pins={"particles": subset}))[
            "reuse"
        ]["shared"]
        == 23
    )
    held.rename(image)
    outside = submit(root, plan)
    external = sta_relion.load(root, outside)
    assert external.provenance["effective"]["optimiser"]["CurrentIteration"] == "2"
    assert "relion-refine" in external.next_operations
    check(root, outside, folder, external.particle_file)
    with pytest.raises(ValueError, match="mismatched optimiser"):
        preview(root, imported(folder, data, "Class/run_it001_optimiser.star"))
    with pytest.raises(ValueError, match="no complete refinement checkpoint"):
        preview(root, restart(outside))
    wrong = next(
        other
        for other in first.entries.values()
        if other.image != first.entries[uid].image
    )
    confused = imported(
        folder, data, relink={first.entries[uid].image: str(folder / wrong.image)}
    )
    failure = sta_jobs.submit(root, confused)
    assert (
        failure["state"] == "failed"
        and "differs from its pinned export" in failure["detail"]
    )
    linked = run(root, imported(folder, data))
    if interface == "cli":
        assert cli("particles", root, linked) == sta_particles.export(root, linked)
    returned = same(root, data, linked, fixed=True)
    check(root, linked, folder, external.particle_file)
    assert returned.native_ids == first.native_ids
    assert returned.provenance["effective"]["optimiser"]["DoSkipAlign"] == "1"
    assert returned.tree.need(first.entries[uid].image) == first.tree.need(
        first.entries[uid].image
    )
    counts = Counter(
        (v.class_id, v.half) for v in sta_particles.load(root, linked).rows.values()
    )
    print("external classes", counts)
    k = max((1, 2), key=lambda k: min(counts[k, 1], counts[k, 2]))
    assert min(counts[k, 1], counts[k, 2]) > 0
    decision = sta_jobs.request(
        "select",
        "A",
        {"particles": linked},
        selections.Edit(
            classes=(k,),
            reason="Select populated class with observations from both independent halves",
        ),
    )
    chosen = run(root, decision)
    selected = sta_particles.load(root, chosen).rows
    assert len(selected) == counts[k, 1] + counts[k, 2] and all(
        p.class_id == k for p in selected.values()
    )
    relocated = tmp_path / "relocated"
    root.rename(relocated)
    # The pinned return is usable with the native export offline.
    moved = folder.rename(tmp_path / "external-offline")
    first_fit = run(
        relocated, new(linked, reference, mode="auto", pins={"particles": chosen})
    )
    first_model = sta_relion.load(relocated, first_fit)
    split = first_model.provenance["checkpoint"]
    assert first_model.provenance["restartable"]
    assert len(first_model.maps) == 2
    with pytest.raises(ValueError, match="mismatched checkpoint"):
        preview(
            relocated,
            restart(first_fit, ranks=3, checkpoint="Class/run_it002_optimiser.star"),
        )
    last = run(
        relocated,
        restart(first_fit, ranks=3, checkpoint=split["path"], force_converge=True),
    )
    fit = same(relocated, chosen, last)
    a, b = sta_average.pair(fit.maps)
    assert (fit.curves[0].half1, fit.curves[0].half2) == (a.file.sha256, b.file.sha256)
    assert len(fit.maps) == 3
    for name, item in fit.maps.items():
        pixels = mrcfile.read(item.file.locate(relocated, name, verify=True))
        assert pixels.shape == (32, 32, 32) and item.grid().angpix == 4
        assert np.all(np.isfinite(pixels)) and pixels.std() > 0
        print(
            "map",
            name,
            item.registration.half,
            pixels.shape,
            item.grid().angpix,
            item.file.sha256,
        )
    tracked = next(iter(selected))
    history = sta_particles.load(relocated, last).trace(tracked)
    if interface == "cli":
        assert cli("trace", relocated, last, tracked) == json.loads(json.dumps(history))
    print(
        "particle",
        tracked,
        "original",
        first.native_ids[tracked],
        "history",
        list(history["history"]),
    )
    assert {data, linked, chosen, first_fit, last} <= history["history"].keys()
    assert len(history["sources"]) == 1
    final = tmp_path / "next"
    export(relocated, last, final)
    check(relocated, last, final, fit.particle_file)
    reference = next(name for name in fit.maps if name.endswith("_class001.mrc"))
    direct(final, fit.optimisation_set, reference, "Next/run")
    check(relocated, last, final, "Next/run_it002_data.star", False)
    assert (
        storage.digest(moved / external.particle_file)
        == returned.tree.need(external.particle_file).sha256
    )
