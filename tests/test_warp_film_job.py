"""One genuine intake ledger plus a small, simulated Warp result archive."""

import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from entry_fixtures import PITCH, mrc, sha, write
from test_intake import publish
from test_warp_frames import fake_motion

from wedgetomo import metadata, native_results, pixelio, processing, science, storage
from wedgetomo import warp_film_job as job


@pytest.mark.parametrize("command", ["fs_motion", "fs_ctf", "fs_motion_and_ctf"])
def test_profile_defaults_have_a_flat_round_trip(command):
    options = job.Film(view_id="b", command=command)
    raw = options.model_dump(mode="json")
    assert job.Film.model_validate(raw) == options
    assert {v.name for v in processing._values(raw)} == set(raw)
    assert (raw["grid"] is None) == (command == "fs_ctf")
    assert (raw["c_grid"] is None) == (command == "fs_motion")


@pytest.mark.parametrize(
    "options",
    [
        dict(command="fs_motion", c_window=256),
        dict(command="fs_ctf", grid=[1, 1, 3]),
        dict(command="fs_ctf", exposure="movie"),
        dict(command="fs_motion_and_ctf", c_grid=[1, 2, 2]),
        dict(range_min=10, range_max=10),
        dict(grid=[1, 1, 1]),
        dict(averages=False, average_halves=False, skip_first=1),
        dict(skip_first=True),
        dict(settings="other"),
    ],
)
def test_inactive_or_ambiguous_parameters(options):
    with pytest.raises(ValueError):
        job.Film(view_id="b", **options)


@pytest.fixture
def calibrated(project, tmp_path):
    folder = tmp_path / "intake"
    folder.mkdir()
    y, x = np.indices((512, 512))
    unit = (1 + (0.3 * x + 0.1 * y) / 512).astype("<f4")
    declared = unit.T[:, ::-1]
    reference = dict(
        file=mrc(folder / "gain.mrc", unit),
        operation="divide",
        transpose=True,
        flip_x=True,
        flip_y=False,
        oriented_sha256=sha(declared.tobytes()),
    )
    views = []
    movies = []
    expected = {}
    for i, (name, idx, angle) in enumerate(
        [("a", 2, -12.0), ("b", 3, 11.0), ("c", 1, 1.0)]
    ):
        views.append(
            dict(
                id=name,
                section=i,
                acquisition=idx,
                tilt_deg=angle,
                exposure_e_A2=2.0,
                prior_e_A2=2.0 * (idx - 1),
                exclusion="obscured" if name == "c" else None,
            )
        )
        raw = np.stack([2 * i + j + 0.1 * y + 0.01 * x + 30 for j in range(5)]).astype(
            "<f4"
        )
        expected[name] = (raw.astype("f8") / declared.astype("f8")).astype("<f4")
        dose = (
            dict(uniform_e_A2=0.4)
            if name != "a"
            else dict(doses_e_A2=[0.1, 0.2, 0.3, 0.6, 0.8])
        )
        movies.append(
            dict(view=name, file=mrc(folder / (name + ".mrc"), raw), frames=5, **dose)
        )
    source = dict(
        kind="movies",
        encoding="mrc2014-f32",
        xy=[512, 512],
        pitch_A=PITCH,
        sampling_note="known",
        axis_deg=22.0,
        views=views,
        movies=movies,
        gain=reference,
        optics=dict(voltage_kV=300.0, cs_mm=2.7, amplitude_contrast=0.07),
    )
    rid = publish(
        project,
        write(folder, dict(format="wedge.intake/1", series="test", source=source)),
    )
    with storage.transaction(project, reading=True) as db:
        member = metadata.load(db, rid, "test").members["test"]
    return member, expected


def fake_context(root, d):
    d.mkdir()
    expected = {}

    def bind(path, stack):
        expected[path.relative_to(d).as_posix()] = stack

    def control(name, raw):
        (d / name).write_bytes(raw)
        expected[name] = sha(raw)

    return SimpleNamespace(
        root=root,
        directory=d,
        check=lambda: None,
        bind_stack=bind,
        control=control,
        expected=expected,
    )


def test_immutable_calibrated_film_staging(project, tmp_path, calibrated):
    member, expected = calibrated
    for policy, setting in (("movie", 2.0), ("frame", -0.4), ("unweighted", 0.0)):
        request = dict(view_id="b", exposure=policy)
        p = job.plan(project, member, job.FILM, request)
        assert set(p.inputs) == {"movie-0001.mrc", "gain.mrc", "intake.json"}
        assert p.setup[0][0] == "create_settings" and "--gain_path" not in p.setup[0]
        assert float(p.setup[0][p.setup[0].index("--exposure") + 1]) == setting
        assert p.request.ledger[0].prior_e_A2 == 4.0
        assert p.request.ledger[0].bfactor_A2 == pytest.approx(-0.6 if setting else 0.0)
        assert p.manager[0] == "fs_motion" and "--external_provisioner" in p.manager
        ctx = fake_context(project, tmp_path / policy)
        assert p.stage(ctx) == {job.MOVIE}
        target = ctx.directory / job.MOVIE
        assert ctx.expected[job.MOVIE].digest(target) == storage.digest(target)
        with target.open("rb") as stream:
            cube = np.stack(list(pixelio.mrc_planes(stream, (512, 512), 5, PITCH)))
        assert np.array_equal(cube, expected["b"])
        retained, scratch = job.space(member, job.FILM, request)
        assert scratch >= retained + target.stat().st_size


def test_reject_wrong_view_and_incompatible_film(project, calibrated):
    member, _ = calibrated
    for params in (
        dict(view_id="missing"),
        dict(view_id="c"),
        dict(view_id="b", grid=[2, 2, 3]),
        dict(view_id="a", exposure="movie"),
        dict(view_id="b", command="fs_ctf"),
        dict(view_id="b", skip_last=4),
    ):
        with pytest.raises(ValueError):
            job.plan(project, member, job.FILM, params)
    with pytest.raises(ValueError):
        job.plan(project, member, job.EXPORT, dict(view_id="b"))
    p = job.plan(
        project,
        member,
        job.FILM,
        dict(view_id="a", command="fs_motion_and_ctf", c_window=256),
    )
    assert p.manager[0] == "fs_motion_and_ctf"
    assert "--c_voltage" in p.manager and "--m_grid" in p.manager
    assert [t.exposure_e_A2 for t in p.request.ledger] == [0.1, 0.2, 0.3, 0.6, 0.8]
    assert p.request.fit.settings.voltage_kv == 300


def test_export_uses_own_prior_archive_and_same_staged_pixels(
    project, tmp_path, calibrated, monkeypatch
):
    member, _ = calibrated
    p = job.plan(project, member, job.FILM, dict(view_id="b"))
    ctx = fake_context(project, tmp_path / "film")
    p.stage(ctx)
    fake_motion(ctx.directory, pitch=PITCH)
    fit = p.read(ctx.directory)
    assert job.FilmResult.model_validate_json(fit.model_dump_json()) == fit
    inputs = (fit.report.xml, fit.report.motion.samples)
    archive = project / "prior.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for item in inputs:
            z.write(ctx.directory / item.path, item.path)
    path = project / "prior.json"
    path.write_text(fit.model_dump_json())
    parent = member.model_copy(
        update=dict(
            assets=member.assets
            + tuple(
                science.Resource(
                    role=role, path=f.name, sha256=storage.digest(f), kind=kind
                )
                for role, f, kind in (
                    ("warp-film.zip", archive, "native"),
                    ("warp-film.json", path, "metadata"),
                )
            )
        )
    )
    from wedgetomo import warp_jobs

    # Only the already read science report is needed to test re-export.
    saved = SimpleNamespace(
        report=warp_jobs.Result.model_construct(details=fit),
        inputs=p.inputs,
        included=list(member.included),
        processed=["b"],
    )
    monkeypatch.setattr(native_results, "read", lambda root, m, key: saved)
    with pytest.raises(ValueError):
        job.plan(project, parent, job.EXPORT, dict(view_id="a"))
    q = job.plan(project, parent, job.EXPORT, dict(view_id="b"))
    out = fake_context(project, tmp_path / "export")
    assert q.stage(out) == {job.MOVIE, *("prior/" + item.path for item in inputs)}
    for item in inputs:
        assert storage.digest(out.directory / "prior" / item.path) == item.sha256
        assert not (out.directory / item.path).exists()
    fake_motion(out.directory, pitch=PITCH)
    exported = q.read(out.directory)
    assert (
        exported.operation == job.EXPORT and exported.report.motion == fit.report.motion
    )
    assert exported.calibrated_sha256 == fit.calibrated_sha256
    assert exported.report.plan.prior_xml == fit.report.xml.sha256
