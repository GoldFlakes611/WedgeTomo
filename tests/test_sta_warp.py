"""Physical landmarks in centered Å, Warp normalized picks and output pixels."""

import os
from concurrent.futures import ThreadPoolExecutor

import mrcfile
import numpy as np
import pytest

from wedgetomo import (
    local_queue,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_movies,
    sta_warp_frames,
    sta_warp_tilt,
    sta_warp_views,
    storage,
    warp_geometry,
    warp_management,
)
from wedgetomo import particles as p
from wedgetomo import sta_warp as w
from wedgetomo import sta_warp_export as export
from wedgetomo import sta_warp_particles as pick


def source(tmp_path, native=False):
    raw = tmp_path / "raw"
    raw.mkdir()

    def link(path):
        return sta_movies.Input(path=str(path), sha256=storage.digest(path))

    movies = []
    width, height = (1024, 1088) if native else (128, 96)
    mdoc = f"PixelSpacing = 2.0\nImageFile = TS_1.mrc\nImageSize = {width} {height}\nDataMode = 1\n\n"
    rng = np.random.default_rng(47)
    gain = raw / "gain.mrc"
    with mrcfile.new(gain) as out:
        ramp = (
            1
            + np.linspace(-0.04, 0.04, height)[:, None]
            + np.linspace(-0.01, 0.01, width)[None, :]
        ).astype("f4")
        out.set_data(ramp)
        out.voxel_size = 2.0
    for k, order in enumerate((1, 2, 0)):
        path = raw / f"TS_1_{order:03d}.mrc"
        with mrcfile.new(path) as out:
            base = rng.normal(0.0, 1.0, (height, width))
            if native:
                y, x = np.fft.fftfreq(height, 2.0), np.fft.rfftfreq(width, 2.0)
                power = x**2 + y[:, None] ** 2
                # Weak-phase rings, different nominal defocus for each exposure.
                transfer = np.sin(np.pi * 0.019687 * (20000.0 + 500 * k) * power)
                base = np.fft.irfft2(np.fft.rfft2(base) * transfer)
            data = np.array(
                [
                    (20.0 + np.roll(base, i, axis=1) + rng.normal(0, 0.4, base.shape))
                    / ramp[::-1]
                    for i in range(4)
                ],
                "f4",
            )
            out.set_data(data)
            out.voxel_size = 2.0
        movies.append(link(path))
        mdoc += (
            f"[ZValue = {k}]\nTiltAngle = {3 - k * 3}\n"
            f"SubFramePath = C:\\Data\\{path.name}\nNumSubFrames = 4\nDateTime = 30-Nov-15  15:00:0{order}\n"
            "StagePosition = 1.5 -2.7\nTargetDefocus = -2.0\nExposureDose = 3\n\n"
        )
    doc = raw / "TS_1.mrc.mdoc"
    doc.write_text(mdoc)
    return sta_movies.Acquisition(
        mdoc=link(doc),
        movies=tuple(movies),
        gain=link(gain),
        gain_flip_y=True,
        calibration=sta_movies.Calibration(
            pitch_A=2.0,
            axis_deg=0.0,
            dose_e_A2=3.0,
            voltage_kV=300.0,
            spherical_aberration_mm=2.7,
            amplitude_contrast=0.07,
            defocus_hand=None,
            evidence="known detector and Y flip for synthetic rings",
        ),
    )


def fixture(tmp_path):
    series = sta_movies.read(source(tmp_path), "TS_1")
    frame = p.Frame.relion(
        "TS_1", "a" * 32, "TS_1", (128, 96, 48), 2.0, evidence="native grid"
    )
    rows = []
    for i, (movie, tilt) in enumerate(
        zip(series.exposures, [0.0, 30.0, -30.0], strict=True)
    ):
        binding = warp_geometry.Binding(
            id=movie.name,
            name=movie.name,
            source_section=movie.section,
            acquisition=i,
            nominal_deg=tilt,
            axis_deg=0.0,
            prior_e_A2=3.0 * i,
            dose_e_A2=3.0,
            plane_sha256="e" * 64,
        )
        rows.append(
            warp_geometry.Row(
                source=binding,
                tilt_deg=tilt,
                axis_deg=0.0,
                offset_A=(0.0, 0.0),
                enabled=i != 1,
            )
        )
    geom = warp_geometry.Geometry(
        pitch_A=2.0, level_deg=(0.0, 0.0), inverted=False, rows=tuple(rows)
    )
    return w.State(
        series="TS_1",
        acquisition=series,
        tree=sta_files.Tree(files={}),
        grid_xyz=frame.grid_crs,
        history=("fit",),
        order=tuple(series.by_movie()),
        geometry=geom,
        frame=frame,
        next_operations=("warp-extract",),
    )


def peak():
    return dict(
        MicrographName="TS_1.tomostar",
        CoordinateX=".25",
        CoordinateY=".75",
        CoordinateZ=".125",
        AngleRot="27.5",
        AngleTilt="81",
        AnglePsi="-16",
        AutopickFigureOfMerit="3.18",
    )


def test_warp_fractions_angles_and_output_sampling(tmp_path):
    state = fixture(tmp_path)
    picks, scores = pick.observations(
        [peak()], state.frame, "shell", "b" * 32, "c" * 32, "d" * 64
    )
    assert scores == [3.18]
    (particle,) = p.from_picks(picks)
    assert particle.xyz_A == (-64.5, 46.5, -36.25)
    np.testing.assert_allclose(
        particle.pose.angles_deg, [27.5, 81.0, -16.0], rtol=0, atol=1e-10
    )
    # Upper face of detector at Y=96 Å, particle radius 12 Å. Disabled middle tilt.
    spec = export.Export(
        representation="warp-stack2d", box=16, pitch_A=4.0, diameter_A=24
    )
    assert export.visibility(state, particle, spec) == (True, False, True)
    assert (
        export.visibility(
            state, particle.model_copy(update={"xyz_A": (0.0, 84.0, 4.0)}), spec
        )
        == (False,) * 3
    )
    assert export.visibility(
        state, particle.model_copy(update={"xyz_A": (110.0, 0.0, 44.0)}), spec
    ) == (True, False, False)
    row = export.coordinate(state, particle)
    expected = dict(
        peak(),
        CoordinateX="15.875",
        CoordinateY="35.625",
        CoordinateZ="2.938",
        TomoName="TS_1.tomostar",
    )
    export.check_row(expected, row, particle.id, state, spec)
    export.check_row({**expected, "AnglePsi": "344"}, row, particle.id, state, spec)
    for k, v in {
        "CoordinateX": "16",
        "AngleTilt": "-81",
        "TomoName": "TS_2.tomostar",
    }.items():
        with pytest.raises(ValueError):
            export.check_row({**expected, k: v}, row, particle.id, state, spec)
    with pytest.raises(ValueError, match="another tilt series"):
        pick.observations(
            [{**peak(), "MicrographName": "other.tomostar"}],
            state.frame,
            "shell",
            "b" * 32,
            "c" * 32,
            "d" * 64,
        )
    with pytest.raises(ValueError, match="register"):
        export.coordinate(state, particle.model_copy(update={"specimen": "other"}))
    assert sta_warp_tilt.dimensions((4400, 6000, 1000), 0.7894, 10.0) == (348, 474, 78)


@pytest.mark.parametrize("flip", [False, True])
def test_detector_views_use_rigid_shifts_and_depth_not_the_virtual_stack(
    tmp_path, flip
):
    state = fixture(tmp_path)
    with pytest.raises(ValueError, match="reconstruction"):
        sta_warp_views.tables(state)
    links = {}
    views = []
    for i, row in enumerate(state.geometry.rows):
        ref = sta_files.File(
            revision="b" * 32,
            role=f"tilt{i}",
            kind="view",
            size=7000,
            sha256=row.source.plane_sha256,
        )
        links[w.frame_paths(row.source.id, image=True)[1]] = ref
        views.append(
            row.model_copy(
                update=dict(
                    mean_um=2.0 + i / 10,
                    split_um=0.1,
                    azimuth_deg=15.0,
                    phase_pi=0.25,
                    axis_deg=21.0,
                    offset_A=(4.5, -2.25),
                )
            )
        )
    model = state.geometry.model_copy(
        update=dict(rows=tuple(views), level_deg=(8.0, -1.0), inverted=flip)
    )
    series = state.model_copy(
        update=dict(tree=sta_files.Tree(files=links), map="result.mrc", geometry=model)
    )
    head, rows, paths = sta_warp_views.tables(series)
    assert list(paths) == list(links)[::2]
    assert [float(row["MicrographPreExposure"]) for row in rows] == [0.0, 6.0]
    assert [int(head["TomoSize" + a]) for a in "XYZ"] == [64, 48, 24]
    assert float(head["TomoTiltSeriesPixelSize"]) == 4.0
    assert tuple(row["MicrographName"] for row in rows) == tuple(paths.values())
    row = rows[1]
    assert [
        float(row[k]) for k in ("DefocusU", "DefocusV", "DefocusAngle", "PhaseShift")
    ] == [22500, 21500, 15, 45]
    # Independent elemental rotations from the fitted angles, with a
    # noncentral point in Å and a translation in the camera plane.
    x, y, z = -64.5, 46.5, -36.25
    a, b, c = np.deg2rad([8.0, 31.0, 21.0])
    y, z = y * np.cos(a) - z * np.sin(a), z * np.cos(a) + y * np.sin(a)
    x, z = x * np.cos(b) + z * np.sin(b), z * np.cos(b) - x * np.sin(b)
    u, v = x * np.cos(c) - y * np.sin(c) + 4.5, y * np.cos(c) + x * np.sin(c) - 2.25
    # Rodrigues' rotation formula in the order consumed by RELION.
    point = np.array([-64.5, 46.5, -36.25])

    def rotate(vector, axis, angle):
        a = np.deg2rad(angle)
        return (
            vector * np.cos(a)
            + np.cross(axis, vector) * np.sin(a)
            + axis * (axis @ vector) * (1 - np.cos(a))
        )

    rotations = list(
        zip(
            np.eye(3),
            [float(row[k]) for k in ("TomoXTilt", "TomoYTilt", "TomoZRot")],
            strict=True,
        )
    )
    actual = wrong = point
    for axis, angle in rotations:
        actual = rotate(actual, axis, angle)
    for axis, angle in reversed(rotations):
        wrong = rotate(wrong, axis, angle)
    assert np.linalg.norm(wrong - actual) > 1
    detector = actual[:2] + [float(row["Tomo" + axis + "ShiftAngst"]) for axis in "XY"]
    assert np.max(abs(detector - [u, v])) <= 1e-8
    expected = 22500 + (-z if flip else z)
    assert (
        abs(float(row["DefocusU"]) + int(head["TomoHand"]) * actual[2] - expected)
        <= 1e-8
    )
    assert (
        abs(float(row["DefocusU"]) - int(head["TomoHand"]) * actual[2] - expected) > 1
    )
    with pytest.raises(ValueError, match="even"):
        sta_warp_views.tables(series.model_copy(update=dict(grid_xyz=(127, 96, 48))))
    with pytest.raises(ValueError, match="order"):
        sta_warp_views.tables(series.model_copy(update=dict(order=series.order[::-1])))


def test_matcher_requires_the_first_tomostar_detector_header(tmp_path):
    state = fixture(tmp_path)
    state = state.model_copy(update={"order": state.order[::-1]})
    first = "proc/average/TS_1_002.mrc"
    match = sta_warp_tilt.source(state, first_average=True)
    assert [n for n in match if n.startswith("proc/average/")] == [first]
    assert first not in sta_warp_tilt.source(state)
    assert set(match) <= set(sta_warp_tilt.source(state, images=True))


def test_warp_integer_tilt_cutoff():
    default = sta_warp_frames.Import(reason="keep the full exposure series")
    saved = sta_warp_frames.Import.model_validate_json(default.model_dump_json())
    assert type(saved.max_tilt_deg) is int and saved.max_tilt_deg == 90
    with pytest.raises(ValueError, match="max_tilt_deg"):
        sta_warp_frames.Import(reason="unsupported", max_tilt_deg=43.7)


def test_native_float32_dose_on_printed_boundary():
    target = [-26.0, -93.5, 27 * 2.64, 3.7, 0.0]
    printed = float(str(np.float32(27) * np.float32(2.64)))
    assert printed == 71.28001
    warp_management.check_measurements(
        "28.tif", target, [*target[:2], printed, *target[3:]]
    )
    for wrong in (71.280011, 71.279989, 28 * 2.64):
        with pytest.raises(ValueError, match="prior dose"):
            warp_management.check_measurements(
                "28.tif", target, [*target[:2], wrong, *target[3:]]
            )


def test_warp_export_choices_and_boundaries(tmp_path):
    state = fixture(tmp_path)
    spec = export.Export(
        representation="warp-stack2d", box=16, pitch_A=4.0, diameter_A=24
    )
    assert (
        spec.effective() == spec.model_copy(update={"max_missing_tilts": 3}).effective()
    )
    for update, reason in [
        ({"box": 17}, "even"),
        ({"pitch_A": 1.0}, "even"),
        ({"diameter_A": 64}, "even"),
        ({"normalize_3d": False}, "volume normalization"),
    ]:
        with pytest.raises(ValueError, match=reason):
            export.plan_inputs(state, spec.model_copy(update=update))
    with pytest.raises(ValueError, match="GPU assignment"):
        export.invocation(spec)


def test_warp_limited_dose_then_visibility_in_tomogram_order(tmp_path, monkeypatch):
    state = fixture(tmp_path)
    first = state
    original = state.geometry.rows
    # First two exposures by dose are at positions 2 and 0 in this order.
    rows = tuple(
        row.model_copy(
            update={"source": row.source.model_copy(update={"prior_e_A2": prior})}
        )
        for row, prior in zip(original, (3.0, 6.0, 0.0), strict=True)
    )
    state = state.model_copy(
        update={"geometry": state.geometry.model_copy(update={"rows": rows})}
    )
    spec = export.Export(
        representation="warp-stack2d",
        box=16,
        pitch_A=4.0,
        diameter_A=24,
        n_tilts=2,
        devices=sta_devices.Request(),
    )
    assert export.selected_views(state, spec) == (rows[0], rows[2])
    assert spec.effective() != spec.model_copy(update={"n_tilts": None}).effective()
    assert (
        spec.effective(views=2) == spec.model_copy(update={"n_tilts": None}).effective()
    )
    picks, _ = pick.observations(
        [peak()], state.frame, "shell", "b" * 32, "c" * 32, "d" * 64
    )
    (particle,) = p.from_picks(picks)
    edge = particle.model_copy(update={"xyz_A": (110.0, 0.0, 44.0)})
    assert export.visibility(state, edge, spec) == (True, False)
    assert export.visibility(first, particle, spec) == (True, False)
    monkeypatch.setattr(w, "call", lambda arguments, devices: arguments)
    argv = export.invocation(spec)
    assert argv[argv.index("--n_tilts") + 1] == "2"
    with pytest.raises(ValueError, match="all tilts enabled"):
        export.selected_views(
            state, spec.model_copy(update={"representation": "warp-volume3d"})
        )
    with pytest.raises(ValueError, match="more tilts"):
        export.selected_views(state, spec.model_copy(update={"n_tilts": 4}))
    tied = state.geometry.model_copy(update={"rows": (rows[0], original[1], rows[2])})
    with pytest.raises(ValueError, match="ambiguous dose"):
        export.selected_views(state.model_copy(update={"geometry": tied}), spec)


def test_join_subsets_and_reordered_warp_exports_by_stable_id():
    a, b = "a" * 32, "b" * 32
    rows = [
        {"ParticleName": b, "ImageName": "one.mrcs"},
        {"ParticleName": a, "ImageName": "two.mrcs"},
    ]
    inputs = {a: {}, b: {}}
    assert export.associate(inputs, rows, {})[a]["ImageName"] == "two.mrcs"
    untitled = [{"ImageName": x["ImageName"]} for x in rows]
    links = {"one.mrcs": b, "two.mrcs": a}
    assert export.associate(inputs, untitled, links)[b]["ImageName"] == "one.mrcs"
    for bad, names in ((untitled, {}), (rows[:1] * 2, {}), (untitled, {"one.mrcs": a})):
        with pytest.raises(ValueError, match="particle_ids"):
            export.associate(inputs, bad, names)
    with pytest.raises(ValueError, match="count"):
        export.associate(inputs, rows[1:], {})


def test_virtual_stack_requires_matching_camera_dose_and_ctf(tmp_path):
    view = (
        fixture(tmp_path)
        .geometry.rows[2]
        .model_copy(
            update={
                "mean_um": 2.0,
                "split_um": 0.1,
                "azimuth_deg": 15.0,
                "phase_pi": 0.25,
            }
        )
    )
    row = dict(
        TomoProjX="[0.8660254,0,0.5,0]",
        TomoProjY="[0,1,0,0]",
        TomoProjZ="[-0.5,0,0.8660254,0]",
        TomoProjW="[0,0,0,1]",
        MicrographPreExposure="6.000",
        DefocusU="20500.0",
        DefocusV="19500.0",
        DefocusAngle="15.000",
        PhaseShift="45.000",
        CtfScalefactor="0.866",
    )
    export.check_view(row, view, (0.0, 0.0))
    for key, wrong in {
        "TomoProjX": "[0.8660254,0,-0.5,0]",
        "DefocusU": "19500.0",
        "MicrographPreExposure": "3.000",
        "CtfScalefactor": "1",
        "PhaseShift": "0.25",
    }.items():
        with pytest.raises(ValueError):
            export.check_view({**row, key: wrong}, view, (0.0, 0.0))


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("WEDGE_STA_WARP_CONTROL") != "1",
    reason="pinned Warp worker and physical GPU",
)
def test_warp_queue(tmp_path):
    data = source(tmp_path, native=True)
    root = tmp_path / "project"
    storage.initialize(root, "tomography")

    def run(job):
        plan = sta_jobs.preview(root, job)
        print("preview", job.parameters["operation"], plan.get("blocked"))
        if "sta_gpu" in plan:
            number = sta_jobs.submit(root, job, save=True)["job"]
            limits = local_queue.Limits(memory_mib=4096, gpus=1)
            with local_queue.own(root), ThreadPoolExecutor(max_workers=1) as pool:
                queue = local_queue.Coordinator(root, limits, pool, paused=False)
                (ticket,) = queue.submit([number], 3072, False)
                queue.tick()
                task, memory, gpus = queue.work[ticket]
                assert (memory, gpus) == (3072, 1)
                assert task.result(timeout=265) is None
                queue.tick()
                assert not queue.work
                result = local_queue.entries(root)[-1]
                assert result["state"] == "succeeded", result
        else:
            result = sta_jobs.submit(root, job)
        if result["state"] != "succeeded":
            with storage.transaction(root, reading=True) as db:
                print(
                    storage.one(
                        db,
                        "SELECT content FROM logs WHERE attempt=?",
                        result["attempt"],
                    )[0][-5500:]
                )
        assert result["state"] == "succeeded", result
        return result["revision"]

    setup = run(
        sta_jobs.request(
            "warp-settings",
            "TS_1",
            {},
            w.Setup(acquisition=data, grid_xyz=(1024, 1088, 128)),
        )
    )
    state = w.open_series(root, setup)
    assert len(state.acquisition.exposures) == 3 and state.acquisition.gain_flip_y
    devices = sta_devices.Request(layout=((0,),), vram_mib=4096)
    request = sta_warp_frames.Frames(devices=devices)
    films = run(
        sta_jobs.request(
            "warp-frames", "TS_1", {"series": setup}, request, timeout_s=240
        )
    )
    after = w.open_series(root, films)
    assert len(after.quality) == 3 and all(
        after.tree.files[n] == ref for n, ref in state.tree.files.items()
    )
    assert all(
        data["ctf_source"] == "aligned_average" for data in after.quality.values()
    )
    assert len([n for n in after.tree.files if n.endswith(".cuda.gz")]) >= 1
    print("measured fit", [(n, q["fit"]) for n, q in after.quality.items()])
    means = np.array([q["fit"]["mean_um"] for _, q in sorted(after.quality.items())])
    truth = np.array([2.10, 2.00, 2.05])
    assert max(abs(means - truth)) <= 0.02 < max(abs(means - np.roll(truth, 1)))
    with pytest.raises(ValueError, match="repeated"):
        sta_jobs.preview(
            root, sta_jobs.request("warp-frames", "TS_1", {"series": films}, request)
        )
    quality = run(
        sta_jobs.request(
            "warp-quality", "TS_1", {"series": films}, sta_warp_frames.Quality()
        )
    )
    assert w.open_series(root, quality).quality == after.quality
    imported = run(
        sta_jobs.request(
            "warp-import",
            "TS_1",
            {"series": quality},
            sta_warp_frames.Import(reason="three valid tilts", axis_override_deg=0.0),
        )
    )
    series = w.open_series(root, imported)
    assert [series.acquisition.by_movie()[n].angle_deg for n in series.order] == [
        -3.0,
        0.0,
        3.0,
    ]
    assert [series.acquisition.by_movie()[n].prior_e_A2 for n in series.order] == [
        0.0,
        6.0,
        3.0,
    ]
