"""Generate from known coordinates, no WedgeTomo processing dependency."""

import math
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mrcfile
import numpy as np
import pytest

from wedgetomo import particles as particle
from wedgetomo import (
    selections,
    sta_builds,
    sta_extraction,
    sta_files,
    sta_import,
    sta_jobs,
    sta_particles,
    sta_pixels,
    sta_relion,
    storage,
)

points = [
    (-19, 10, 4),
    (13, -16, -6),
    (10, 15, 9),
    (-14, -14, 0),
    (40, 0, 0),
    (0, 36, 0),
]
tilts = range(-60, 61, 15)


def table(name, rows):
    cols = list(rows[0])
    assert all(list(i) == cols for i in rows)
    return (
        "data_"
        + name
        + "\n\nloop_\n"
        + "".join("_rln" + k + " #" + str(i + 1) + "\n" for i, k in enumerate(cols))
        + "".join(" ".join(str(v) for v in r.values()) + "\n" for r in rows)
        + "\n"
    )


def project(x, y, z, degree):
    a = math.radians(degree)
    return 48 + x * math.cos(a) + z * math.sin(a), 48 + y


def seen(r):
    return [int(all(12 < x < 84 for x in project(*r, t))) for t in tilts]


def create(root, *, tilted_motifs=False):
    optics = dict(
        OpticsGroupName="group1",
        OpticsGroup=1,
        Voltage=300,
        SphericalAberration=2.7,
        AmplitudeContrast=0.1,
        TomoTiltSeriesPixelSize=3,
    )
    (root / "global.star").write_text(
        table(
            "global",
            [
                dict(
                    TomoName="A",
                    TomoTiltSeriesStarFile="views.star",
                    TomoSizeX=96,
                    TomoSizeY=96,
                    TomoSizeZ=64,
                    TomoTomogramBinning=1,
                    TomoHand=-1,
                    TomoImportFractionalDose=2,
                    **optics,
                )
            ],
        )
    )
    frames = []
    yy, xx = np.indices((96, 96))
    for i, angle in enumerate(tilts):
        k = [8, 6, 4, 2, 0, 1, 3, 5, 7][i]
        path = f"frame{i}.mrc"
        frame = np.cos((3 * xx + yy * 5) / 6 + i) * 0.02
        for p in points:
            for delta, amp, width in [
                ((0, 0, 0), -1.0, 2.1),
                ((4, 2, -1), -0.6, 1.1),
                ((-2, -3, 3), -0.75, 1.45),
            ]:
                if tilted_motifs:
                    dx, dy, dz = delta
                    if p == (13, -16, -6):
                        delta = (-dy, dx, dz)
                    elif p == (10, 15, 9):
                        delta = (-dy, -dz, dx)
                x, y = project(*(u + v for u, v in zip(p, delta, strict=True)), angle)
                frame += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * width**2))
        with mrcfile.new(root / path) as f:
            f.set_data(frame.astype("<f4"))
            f.voxel_size = 3
            f.header.label[:] = b""
            f.header.nlabl = 0
        frames.append(
            dict(
                MicrographName=path,
                MicrographPreExposure=2 * k,
                TomoNominalStageTiltAngle=angle,
                TomoNominalTiltAxisAngle=0,
                TomoNominalDefocus=-1.5,
                DefocusU=14500 + 100 * k,
                DefocusV=14500 + 100 * k,
                DefocusAngle=15,
                PhaseShift=0,
                TomoXTilt=0,
                TomoYTilt=angle,
                TomoZRot=0,
                TomoXShiftAngst=0,
                TomoYShiftAngst=0,
                OpticsGroup=1,
            )
        )
    (root / "views.star").write_text(table("A", frames))
    rows = [
        dict(
            TomoName="A",
            TomoParticleName=f"A/p{i}",
            OpticsGroup=1,
            RandomSubset=1 + i % 2,
            CenteredCoordinateXAngst=3 * x,
            CenteredCoordinateYAngst=3 * y,
            CenteredCoordinateZAngst=3 * z,
            OriginXAngst=0,
            OriginYAngst=0,
            OriginZAngst=0,
            AngleRot=0,
            AngleTilt=0,
            AnglePsi=0,
            TomoSubtomogramRot=0,
            TomoSubtomogramTilt=0,
            TomoSubtomogramPsi=0,
        )
        for i, (x, y, z) in enumerate(points)
    ]
    (root / "particles.star").write_text(
        "data_general\n\n_rlnTomoSubTomosAre2DStacks 0\n\n"
        + table("optics", [optics])
        + table("particles", rows)
    )
    (root / "set.star").write_text(
        "data_\n\n_rlnTomoParticlesFile particles.star\n_rlnTomoTomogramsFile global.star\n\n"
    )


def run(root, stack):
    out = "flat" if stack else "vol"
    exe = Path(os.environ["WEDGE_STA_RELION"]) / "relion_tomo_subtomo"
    args = [
        str(exe),
        "--i",
        "set.star",
        "--o",
        out + "/",
        "--b",
        "32",
        "--crop",
        "24",
        "--bin",
        "1",
        "--min_frames",
        "2",
        "--j",
        "1",
    ]
    if stack:
        args.append("--stack2d")
    print(args, flush=True)
    subprocess.run(
        args,
        cwd=root,
        check=True,
        env=dict(os.environ, LD_LIBRARY_PATH=os.environ["WEDGE_STA_RELION_LIB"]),
    )
    return root / out


def submit(project, recipe):
    reply = sta_jobs.submit(project, recipe)
    assert reply["state"] == "succeeded", reply["detail"]
    return reply["revision"]


def selected(root, entry="set.star", **extra):
    extra.setdefault(
        "detector",
        sta_relion.Detector(
            prior_dose_weighted=False,
            ctf_corrected=False,
            evidence="unweighted synthetic detector planes before CTF treatment",
        ),
    )
    spec = sta_import.Import(
        directory=str(root),
        entry=entry,
        source="session-1",
        population="unit",
        kind="optimisation-set",
        history=("global motion", "per-tilt CTF estimation", "rigid alignment"),
        **extra,
    )
    return sta_jobs.request("relion-result", "A", {}, spec)


def extract(revision, settings, picks=None):
    return sta_jobs.request(
        "relion-extract",
        "A",
        {"series": revision, **({"particles": picks} if picks else {})},
        settings,
    )


def control(temp):
    source = temp / "inputs"
    source.mkdir()
    create(source)
    project = temp / "project"
    storage.initialize(project, "small")
    return source, project


def compare(first, second):
    with mrcfile.open(first) as actual, mrcfile.open(second) as reference:
        a, b = actual.data.astype(float), reference.data.astype(float)
        assert a.shape == b.shape
        assert np.isfinite(a).all()
        scaled = np.max(np.abs(a - b)) / max(1.0, np.max(np.abs(b)))
        relative = np.linalg.norm(a - b) / np.linalg.norm(b)
        print(
            second.name, "shape", a.shape, "scaled max", scaled, "relative L2", relative
        )
        assert scaled <= 2e-5
        assert relative <= 1e-5
        assert np.allclose(
            [float(actual.voxel_size[k]) for k in "xyz"],
            [float(reference.voxel_size[k]) for k in "xyz"],
            atol=1.0e-6,
            rtol=0,
        )


def preview(project, recipe):
    return sta_jobs.preview(project, recipe)["product"]["metadata"]["preview"]


def test_selected_import_metadata_links_and_reordering(tmp_path):
    source, project = control(tmp_path)
    path = source / "particles.star"
    text = path.read_text().replace(
        "_rlnTomoSubtomogramPsi #16", "_rlnTomoSubtomogramPsi #16\n_rlnLabCustom #17"
    )
    lines = [
        a + " 'two words'" if a.startswith("A A/") else a for a in text.splitlines()
    ]
    path.write_text("\n".join(lines) + "\n")
    (source / "set.star").write_text(
        (source / "set.star").read_text()
        + "_rlnTomoReferenceMaskFile missing-mask.mrc\n"
    )
    (source / "frame3.mrc").rename(source / "other.mrc")
    before = {p: storage.digest(p) for p in source.iterdir()}
    recipe = selected(source)
    flags = preview(project, recipe)
    assert flags["optional"] == {"missing-mask.mrc": "mask"}
    assert flags["required_for_processing"] == {"frame3.mrc": "view"}
    first = submit(project, recipe)
    assert "relion-extract" not in sta_relion.load(project, first).next_operations
    one = sta_particles.load(project, first)
    assert all(
        o.observation.native["LabCustom"] == "two words" for o in one.sources.values()
    )
    assert {p: storage.digest(p) for p in source.iterdir()} == before
    indexes = [i for i, line in enumerate(lines) if line.startswith("A A/")]
    assert len(indexes) == len(points)
    for i, row in zip(indexes, [lines[j] for j in reversed(indexes)], strict=True):
        lines[i] = row
    path.write_text("\n".join(lines) + "\n")
    fixed = selected(source, relink={"frame3.mrc": str(source / "other.mrc")})
    second = submit(project, fixed)
    two = sta_particles.load(project, second)
    assert list(two.rows) == list(reversed(one.rows)) and two.rows == one.rows
    assert "relion-extract" in sta_relion.load(project, second).next_operations
    bad = tmp_path / "invalid"
    bad.mkdir()
    create(bad)
    m = bad / "particles.star"
    raw = m.read_text()
    m.write_text(raw.replace("group1 1 300 2.7 0.1 3", "group1 1 300 2.7 0.1 5"))
    with pytest.raises(ValueError, match="PixelSize"):
        preview(project, selected(bad))
    m.write_text(raw.replace("_rlnCenteredCoordinateXAngst", "_rlnCoordinateX"))
    with pytest.raises(ValueError, match="vector|ambiguous"):
        preview(project, selected(bad))
    assert (
        storage.digest(
            sta_files.tree(project, first)
            .need("particles.star")
            .locate(project, "particles.star")
        )
        == before[path]
    )


@pytest.mark.parametrize(
    "options", [{}, {"dont_apply_offsets": True}, {"apply_orientations": True}]
)
@pytest.mark.parametrize(
    "pose",
    [
        None,
        particle.Pose(angles_deg=(45.0, 5.850267, 0.0)),
        particle.Pose(
            angles_deg=(41.0, 70.0, -9.0),
            subtomogram_deg=(6.0, 13.0, 22.0),
            origin_A=(2.0, -5.0, 3.0),
        ),
    ],
)
def test_decimal_star_does_not_redefine_the_extraction_centre(options, pose):
    parent = particle.Particle(
        id="a" * 32,
        root="a" * 32,
        series="A",
        specimen="A",
        population="shells",
        xyz_A=(1362.6154784080302, 301.35509250458017, 114.79004024970999),
        observations=("b" * 32,),
        centre_from="b" * 32,
        pose=pose,
        pose_from="b" * 32 if pose else None,
    )
    spec = sta_pixels.Extract(
        representation="relion-pseudo3d", box=64, crop=32, binning=2.0, options=options
    )
    image = particle.Image(
        revision="c" * 32,
        role="one",
        identity="d" * 64,
        representation=spec.representation,
        weights="pair",
    )
    native = sta_extraction.update({"TomoName": "A"}, parent, extract=spec)
    delta = sta_extraction.particle_change(native, parent, image, spec)
    child = selections._updated(parent, delta)
    assert parent.position() == child.position()
    assert child.image == image and child.observations == parent.observations
    if (
        not pose
        or not pose.origin_A
        and not options.get("apply_orientations")
        or not spec.applied
    ):
        assert child.pose == pose and child.pose_from == parent.pose_from
        assert delta.pose is None and delta.xyz_A is None
    if pose:
        np.testing.assert_allclose(
            child.pose.matrix(), parent.pose.matrix(), atol=1e-10, rtol=0
        )

    def basis(row):
        return sta_pixels.dependencies({}, spec, row, None, {})

    assert basis(parent) == basis(child)
    assert basis(parent) != basis(
        parent.model_copy(update={"xyz_A": (1362.0, 301.0, 114.0)})
    )


def test_trajectory_and_effective_settings():

    for angles in ((-42.0, 83.0, 52.0), (14.0, 0.0, -92.0), (92.0, 180.0, 0.0)):
        matrix = particle.rotation(angles)
        mapped = particle.eulers(matrix)
        np.testing.assert_allclose(particle.rotation(mapped), matrix, rtol=0, atol=1e-7)

    def spec(rep, cutoff):
        return sta_pixels.Extract(
            representation=rep,
            box=32,
            crop=24,
            binning=1.0,
            options={"cutoff_fract": cutoff},
        )

    assert (
        spec("relion-stack2d", 0.3).effective()
        == spec("relion-stack2d", 0.001).effective()
    )
    assert (
        spec("relion-pseudo3d", 0.3).effective()
        != spec("relion-pseudo3d", 0.001).effective()
    )
    with pytest.raises(ValueError, match="even"):
        sta_pixels.Extract(
            representation="relion-pseudo3d", box=33, crop=24, binning=1.0
        )


native = pytest.mark.skipif(
    os.environ.get("WEDGE_INTEGRATION") != "1", reason="pinned RELION native extraction"
)


@native
@pytest.mark.integration
@pytest.mark.parametrize("flat", [True, False])
def test_native_paired_pixels_and_reuse(tmp_path, flat):
    source, project = control(tmp_path)
    direct = run(source, flat)
    first = submit(project, selected(source))
    rep = "relion-stack2d" if flat else "relion-pseudo3d"
    spec = sta_pixels.Extract(
        representation=rep, box=32, crop=24, binning=1.0, min_frames=2
    )
    recipe = extract(first, spec)
    predicted = preview(project, recipe)
    assert predicted["accepted"] == 5 and len(predicted["excluded"]) == 1
    assert predicted["reuse"]["write"] == 5 and len(predicted["commands"]) == 1
    branch = submit(project, recipe)
    original = sta_relion.load(project, branch)
    assert original.representation == rep
    base = sta_particles.load(project, first)
    found = sta_particles.load(project, branch)
    assert list(found.rows) == list(base.rows)[:5]
    assert set(original.entries) == set(found.rows)
    for k, uid in enumerate(found.rows):
        record = original.entries[uid]
        assert record.native_id == f"A/p{k}"
        assert found.rows[uid].half == 1 + k % 2
        assert tuple(map(int, record.visible)) == tuple(seen(points[k]))
        for name in record.names():
            compare(
                original.tree.need(name).locate(project, name),
                direct / "Subtomograms" / "A" / Path(name).name,
            )
    assert len(original.particles.selection.excluded) == 1
    print(rep, "native pixels, weights, membership and visibility pass", original.reuse)
    moved = tmp_path / "moved"
    shutil.move(project, moved)
    pair = (list(found.rows)[3], list(found.rows)[0])
    edit = selections.Edit(reason="reorder", ids=pair, labels={pair[0]: 3})
    chosen = submit(moved, sta_jobs.request("select", "A", {"selected": branch}, edit))
    reused = extract(first, spec, chosen)
    plan = preview(moved, reused)
    assert not plan["commands"] and plan["reuse"]["incremental_image_bytes"] == 0
    second = submit(moved, reused)
    after = sta_relion.load(moved, second)
    assert list(sta_particles.load(moved, second).rows) == list(pair)
    assert set(after.entries) == set(pair)
    assert plan["partial_fields_kept_in_project"] == ["ClassNumber"]
    assert all("ClassNumber" not in x.row for x in after.entries.values())
    revised = sta_particles.load(moved, second)
    assert [r.class_id for r in revised.rows.values()] == [3, None]
    assert after.reuse["incremental_image_bytes"] == 0
    assert (
        sta_particles.load(moved, second).rows[pair[0]].image
        == found.rows[pair[0]].image
    )
    store = tmp_path / "export"
    sta_files.export(moved, second, store)
    for row in after.entries.values():
        for name in row.names():
            assert storage.digest(store / name) == original.tree.need(name).sha256
    changed = spec.model_copy(update={"box": 40})
    assert preview(moved, extract(first, changed, chosen))["reuse"]["write"] == 2
    # Reuse after import requires evidence of the extractor and settings.
    linked = selected(
        source,
        (direct / "optimisation_set.star").relative_to(source).as_posix(),
        extraction=spec,
        producer_sha256=sta_builds.PINNED["relion_tomo_subtomo"],
    )
    imported = submit(moved, linked)
    assert preview(moved, extract(imported, spec))["reuse"]["shared"] == 5
    seven = spec.model_copy(update={"min_frames": 7})
    strict = extract(imported, seven)
    info = preview(moved, strict)
    assert info["accepted"] == 4
    assert info["reuse"]["shared"] == 4
    assert info["reuse"]["write"] == 0 and not info["commands"]
    only = sta_relion.load(moved, submit(moved, strict))
    by_name = {e.native_id: e for e in only.entries.values()}
    assert set(by_name) == {f"A/p{i}" for i in range(4)}
    assert all(sum(e.visible) == 9 for e in by_name.values())
    excluded = list(info["excluded"].values())
    assert len(excluded) == 1 and "only 6 of 9" in excluded[0]
    assert only.reuse["incremental_image_bytes"] == 0
    assert set(only.reuse["shared_from"]) == set(only.entries)
    assert set(only.entries) == set(
        sta_particles.load(moved, only.particles.selection.parents[0]).rows
    ) - set(info["excluded"])
    # The original selection remains available at the smaller minimum.
    relaxed = extract(imported, spec.model_copy(update={"min_frames": 6}))
    assert preview(moved, relaxed)["reuse"]["shared"] == 5
    damaged = Path(
        direct
        / "Subtomograms"
        / "A"
        / ("p0_stack2d.mrcs" if flat else "p0_weights.mrc")
    )
    damaged.write_bytes(damaged.read_bytes()[:-4])
    check = preview(moved, extract(imported, spec))
    assert check["reuse"]["write"] == 1 and check["reuse"]["shared"] == 4
    repaired = submit(moved, extract(imported, spec))
    assert sta_relion.load(moved, repaired).reuse["write"] == 1
    assert sta_relion.load(moved, branch) == original


@native
@pytest.mark.integration
def test_simultaneous_identical_extraction(tmp_path):
    source, project = control(tmp_path)
    inputs = submit(project, selected(source))
    recipe = extract(
        inputs,
        sta_pixels.Extract(
            representation="relion-stack2d", box=32, crop=24, binning=1.0, min_frames=2
        ),
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        revs = list(pool.map(lambda _: submit(project, recipe), range(2)))
    datasets = [sta_relion.load(project, x) for x in revs]
    assert sorted(d.reuse["write"] for d in datasets) == [0, 5]
    assert (
        len(
            {
                next(iter(sta_particles.load(project, x).rows.values())).image.revision
                for x in revs
            }
        )
        == 1
    )


@native
@pytest.mark.integration
def test_cancel_extraction_after_native_write_then_retry(tmp_path, monkeypatch):
    """Cancel in the real private output tree, before scientific publication."""
    from threading import Event

    from wedgetomo import jobs, runner, sta_cleanup, sta_native

    source, root = control(tmp_path)
    inputs = submit(root, selected(source))
    spec = sta_pixels.Extract(
        representation="relion-stack2d", box=32, crop=24, binning=1.0, min_frames=2
    )
    first = submit(root, extract(inputs, spec))
    view = sta_relion.load(root, first)
    files = [item.image for item in view.entries.values()]
    before = view.tree.inputs(root, files, verify=True)
    assert not sta_cleanup.cleanup(root, first)["files"]
    export = tmp_path / "external"
    sta_files.export(root, first, export, files)
    other = spec.model_copy(update={"representation": "relion-pseudo3d"})
    job = sta_jobs.submit(root, extract(inputs, other), save=True)["job"]
    completed = Event()
    go = Event()
    run_native = sta_native.Call.run

    def checkpoint(call, work):
        execution = run_native(call, work)
        assert list(work.path.rglob("*_weights.mrc"))
        completed.set()
        assert go.wait(12)
        work.ctx.check()
        return execution

    with monkeypatch.context() as hook, ThreadPoolExecutor(max_workers=1) as pool:
        hook.setattr(sta_native.Call, "run", checkpoint)
        result = pool.submit(runner.run, root, job)
        try:
            assert completed.wait(12)
            attempt = jobs.status(root, job)["attempts"][-1]
            temp = root / "runs" / attempt["id"] / "sta-work"
            assert temp.exists()
            jobs.cancel(root, job)
            assert temp.exists()
        finally:
            go.set()
        assert result.result(timeout=10)["state"] == "cancelled"
    assert not temp.exists()
    assert preview(root, extract(inputs, other))["reuse"]["shared"] == 0
    assert view.tree.inputs(root, files, verify=True) == before
    retry = runner.run(root, job, retry=True)
    assert retry["state"] == "succeeded", retry
    pair = sta_relion.load(root, retry["revision"])
    assert all(x.weights for x in pair.entries.values()) and pair.reuse["write"] == 5
    with pytest.raises(FileExistsError):
        sta_files.export(root, retry["revision"], export, [pair.particle_file])
    assert all(
        storage.digest(export / name) == view.tree.need(name).sha256 for name in files
    )
    assert preview(root, extract(inputs, spec))["reuse"]["shared"] == 5
    assert sta_relion.load(root, first) == view


def motion_file(folder, *, short=False, wrong_name=False):
    path = folder / "shifts.star"
    blocks = []
    for i in range(len(points)):
        rows = []
        for j in range(len(tilts)):
            rows.append(
                dict(
                    OriginXAngst=0,
                    OriginYAngst=(-6 if j % 2 == 0 else 3) if i == 5 else 0,
                    OriginZAngst=0,
                )
            )
        name = "A/missing" if wrong_name and i == 5 else f"A/p{i}"
        blocks.append(table(name, rows[:-1] if short and i == 5 else rows))
    path.write_text("data_general\n\n_rlnParticleNumber 6\n\n" + "".join(blocks[::-1]))
    return path


@native
@pytest.mark.integration
def test_reordered_trajectory_visibility_and_linked_references(tmp_path):
    from test_sta_assets import density

    source, root = control(tmp_path)
    track = motion_file(source)
    chosen = source / "set.star"
    chosen.write_text(chosen.read_text() + "_rlnTomoTrajectoriesFile shifts.star\n")
    direct = run(source, True)
    # Select one job. Keep additional references and settings and move the
    # external trajectory independently of the project.
    density(source / "half1.mrc")
    density(source / "half2.mrc", mirror=True)
    (source / "settings.txt").write_text("motion correction and named trajectories\n")
    chosen.write_text(
        chosen.read_text()
        + "_rlnTomoReferenceMap1File half1.mrc\n_rlnTomoReferenceMap2File half2.mrc\n"
    )
    path = source / "particles.star"
    lines = path.read_text().splitlines()
    particle_rows = [v for v in lines if v.startswith("A A/")]
    path.write_text(
        "\n".join([v for v in lines if v not in particle_rows] + particle_rows[::-1])
        + "\n"
    )
    moved = tmp_path / "motion.star"
    track.rename(moved)
    broken = submit(root, selected(source))
    assert sta_relion.load(root, broken).missing["shifts.star"] == "trajectory"
    spec = sta_pixels.Extract(
        representation="relion-stack2d", box=32, crop=24, binning=1.0, min_frames=2
    )
    assert len(sta_particles.load(root, broken).rows) == 6
    with pytest.raises(ValueError, match="relink|restore"):
        preview(root, extract(broken, spec))
    good = submit(
        root,
        selected(
            source, settings=("settings.txt",), relink={"shifts.star": str(moved)}
        ),
    )
    relocated = tmp_path / "relocated"
    root.rename(relocated)
    inputs = sta_relion.load(relocated, good)
    assert inputs.motion == "shifts.star"
    for name in ("half1.mrc", "half2.mrc", "settings.txt", "shifts.star"):
        assert inputs.tree.need(name).sha256 == storage.digest(
            moved if name == "shifts.star" else source / name
        )
    branch = submit(relocated, extract(good, spec))
    dataset = sta_relion.load(relocated, branch)
    assert len(dataset.entries) == 6 and dataset.motion == "shifts.star"
    assert dataset.tree.need(dataset.motion) == inputs.tree.need(inputs.motion)
    uid = next(k for k, item in dataset.entries.items() if item.native_id == "A/p5")
    visible = dataset.entries[uid].visible
    assert visible == (True, False, True, False, True, False, True, False, True)
    assert not any(seen(points[5]))
    for entry in dataset.entries.values():
        compare(
            dataset.tree.need(entry.image).locate(relocated, entry.image),
            direct / "Subtomograms" / (entry.native_id + "_stack2d.mrcs"),
        )
    assert preview(relocated, extract(good, spec, branch))["reuse"]["shared"] == 6
    assert storage.digest(moved) == inputs.tree.need(dataset.motion).sha256


@pytest.mark.parametrize("fault", ["short", "missing", "unnamed"])
def test_incomplete_tracks_block_extraction_before_dispatch(tmp_path, fault):
    source, root = control(tmp_path)
    manifest = source / "set.star"
    manifest.write_text(manifest.read_text() + "_rlnTomoTrajectoriesFile shifts.star\n")
    path = motion_file(source, short=fault == "short", wrong_name=fault == "missing")
    if fault == "unnamed":
        path.write_text(path.read_text().replace("data_A/p5", "data_0"))
    with pytest.raises(ValueError, match="trajectory|trajectories"):
        first = submit(root, selected(source))
        spec = sta_pixels.Extract(
            representation="relion-stack2d", box=32, crop=24, binning=1.0, min_frames=2
        )
        preview(root, extract(first, spec))


@pytest.mark.parametrize("pitch", [(6.0, 6.0, 6.0), (3.0, 6.0, 3.0)])
def test_detector_relink_requires_matching_physical_grid(tmp_path, pitch):
    source, root = control(tmp_path)
    reduced = tmp_path / "reduced.mrc"
    with mrcfile.open(source / "frame4.mrc") as f, mrcfile.new(reduced) as out:
        plane = f.data.reshape(48, 2, 48, 2).mean(axis=(1, 3))
        out.set_data(np.pad(plane, 24))
        out.voxel_size = pitch
    moved = selected(source, relink={"frame4.mrc": str(reduced)})
    problems = preview(root, moved)["detector_issues"]
    assert "frame4.mrc" in problems[0] and "sampling" in problems[0]
    parent = submit(root, moved)
    assert len(sta_particles.load(root, parent).rows) == 6
    assert "relion-extract" not in sta_relion.load(root, parent).next_operations
    spec = sta_pixels.Extract(
        representation="relion-stack2d", box=32, crop=24, binning=1.0
    )
    with pytest.raises(ValueError, match="frame4.mrc.*sampling.*relink"):
        preview(root, extract(parent, spec))


@pytest.mark.parametrize("applied", ["prior_dose_weighted", "ctf_corrected", "unknown"])
def test_projection_corrections_are_explicit_before_relion_dispatch(tmp_path, applied):
    source, root = control(tmp_path)
    detector = None
    if applied != "unknown":
        detector = sta_relion.Detector(
            prior_dose_weighted=applied == "prior_dose_weighted",
            ctf_corrected=applied == "ctf_corrected",
            evidence="external detector processing record",
        )
    recipe = selected(source, detector=detector)
    reason = "unknown detector" if detector is None else "already has"
    assert reason in preview(root, recipe)["detector_issues"][0]
    parent = submit(root, recipe)
    result = sta_relion.load(root, parent)
    assert result.detector == detector and "select" in result.next_operations
    assert "relion-extract" not in result.next_operations
    spec = sta_pixels.Extract(
        representation="relion-pseudo3d", box=32, crop=24, binning=1.0
    )
    with pytest.raises(ValueError, match=reason):
        preview(root, extract(parent, spec))
