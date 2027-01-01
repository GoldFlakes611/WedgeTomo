"""Independent synthetic ledgers and paired CTF reports, without Warp."""

import json
import math

import numpy as np
import pytest
from entry_fixtures import PITCH, mrc, sha
from test_warp_film_job import fake_context

from wedgetomo import (
    entry,
    image_steps,
    intake_pixels,
    intake_records,
    pixelio,
    processing,
    science,
    storage,
    warp_frames,
    warp_plan,
)
from wedgetomo import warp_optics as wo
from wedgetomo import warp_tilt_ctf as job
from wedgetomo.measured import Asset

RANKS = (9, 7, 5, 4, 2, 1, 3, 6, 8, 10)
ANGLES = (-52, -38, -20, -14, -8, 0, 11, 25, 40, 50)
AXES = (30, 32, 34, 36, 37, 38, 40, 42, 43)
ACTIVE = [f"img{x}" for x in RANKS if x != 4]
PARAMS = dict(hand="positive", view_ids=ACTIVE, axes_deg=list(AXES))


def member(root, *, pixels=False):
    """Metadata only unless a small real film and gain are requested."""
    xy = [12, 10] if pixels else [2304, 2304]
    y, x = np.indices((10, 12))
    scale = (1 + 0.02 * x + 0.01 * y).astype("<f4")

    def asset(path, data):
        if pixels:
            return mrc(root / path, data)
        return dict(path=path, sha256=sha(path.encode()))

    views = []
    movies = []
    for section, (rank, angle) in enumerate(zip(RANKS, ANGLES, strict=True)):
        name = f"img{rank}"
        dose = 2.25 if rank == 4 else 1.0
        prior = float(rank - 1) + (1.25 if rank > 4 else 0)
        views.append(
            dict(
                id=name,
                section=section,
                acquisition=rank,
                tilt_deg=float(angle),
                exposure_e_A2=dose,
                prior_e_A2=prior,
                exclusion="partly blocked" if rank == 4 else None,
            )
        )
        movies.append(
            dict(
                view=name,
                frames=1,
                uniform_e_A2=dose,
                file=asset(f"detector{rank}.mrc", 10 * x + y + rank),
            )
        )
    source = dict(
        kind="movies",
        encoding="mrc2014-f32",
        xy=xy,
        pitch_A=PITCH if pixels else 2.0,
        sampling_note="test pitch",
        axis_deg=37.0,
        views=views,
        movies=movies,
        optics=dict(
            voltage_kV=300.0,
            cs_mm=2.7,
            amplitude_contrast=0.07,
            defocus_hand="positive",
        ),
        gain=dict(
            operation="divide",
            transpose=False,
            flip_x=True,
            flip_y=False,
            file=asset("gain.mrc", scale),
            oriented_sha256=sha(scale[:, ::-1].tobytes()) if pixels else "1" * 64,
        ),
    )
    document = root / "source.json"
    document.write_text(
        json.dumps(dict(format="wedge.intake/1", series="cal", source=source))
    )
    doc = entry.Request.model_validate_json(document.read_bytes())
    manifest = science.Resource(
        role="intake.json",
        kind="metadata",
        path=document.name,
        size=document.stat().st_size,
        sha256=storage.digest(document),
    )
    return intake_records.regular(
        doc, (manifest, *intake_pixels.files(doc).values()), None
    )


@pytest.mark.parametrize("high", [8, 10])
def test_roles_axes_order_and_excluded_prior(tmp_path, high):
    m = member(tmp_path)
    raw = job.Options.model_validate({**PARAMS, "range_high": high}).model_dump(
        mode="json"
    )
    assert {s.name for s in processing._values(raw)} == set(raw)
    p = job.plan(tmp_path, m, job.KEY, raw)
    assert set(p.inputs) == {
        "gain.mrc",
        "intake.json",
        *(f"movie-{i:04}.mrc" for i in range(10) if i != 3),
    }
    rows = p.request.spec.rows
    assert tuple(r.acquisition for r in rows) == (9, 7, 5, 2, 1, 3, 6, 8, 10)
    assert [r.id for r in rows] == ACTIVE
    assert tuple(r.axis for r in rows) == AXES
    assert rows[2].prior == 5.25 and rows[2].angle == -20
    assert p.seed_plans[2].ledger[0].prior_e_A2 == 5.25
    assert p.seed_plans[2].fit.effective == (2, 2, 1)
    assert p.request.passes == 1 and not p.request.requires_local
    assert (
        "v0002.mrc -20 34 5.25" in job._tomostar(p.request.spec).decode().splitlines()
    )
    assert "2304x2304x128" in p.setup[0] and "movies" in p.seed_setup[0]
    assert "data" in p.setup[0] and "tilt.settings" in p.setup[0]
    for argv, cmd, option in (
        (p.manager, "ts_ctf", "--range_high"),
        (p.seed_manager, "fs_ctf", "--range_max"),
    ):
        assert argv[0] == cmd and "--external_provisioner" in argv
        assert float(argv[argv.index(option) + 1]) == high
        assert "--auto_hand" not in argv and "--fit_phase" in argv
    retained, scratch = job.space(m, job.KEY, raw)
    assert scratch >= retained + 27 * (1024 + 2304**2 * 4)


@pytest.mark.parametrize(
    "override",
    [
        {"hand": "negative"},
        {"auto_hand": 1},
        {"hand": None},
        {"range_high": 9.0},
        {"window": 256},
        {"fit_phase": False},
        {"axes_deg": [37.0] * 8},
        {"axes_deg": [181.0] * 9},
        {"view_ids": [ACTIVE[0]] * 9},
    ],
)
def test_unsupported_estimation_and_invalid_axis_options(override):
    with pytest.raises(ValueError):
        job.Options.model_validate(PARAMS | override)


def test_wrong_order_lost_exposure_and_conflicting_hand(tmp_path):
    m = member(tmp_path)
    with pytest.raises(ValueError, match="ordered axis IDs"):
        job.plan(tmp_path, m, job.KEY, PARAMS | {"view_ids": ACTIVE[::-1]})
    bad = m.views[2].model_copy(update={"prior_e_A2": 3.0})
    changed = m.model_copy(update={"views": (*m.views[:2], bad, *m.views[3:])})
    with pytest.raises(ValueError, match="lost earlier exposure"):
        job.plan(tmp_path, changed, job.KEY, PARAMS)
    negative = m.optics.model_copy(update={"defocus_hand": "negative"})
    with pytest.raises(ValueError, match="hand"):
        job.plan(tmp_path, m.model_copy(update={"optics": negative}), job.KEY, PARAMS)
    with pytest.raises(ValueError, match="calibrated"):
        job.plan(tmp_path, m.model_copy(update={"gain": None}), job.KEY, PARAMS)


def test_stage_each_source_once_with_calibration(tmp_path):
    m = member(tmp_path, pixels=True)
    ctx = fake_context(tmp_path, tmp_path / "stage")
    for folder in ("seeds/movies", "tilt/data/average"):
        (ctx.directory / folder).mkdir(parents=True)
    _, scale = image_steps.calibration(tmp_path, m)
    v = m.views[2]
    run = warp_plan.Run("motion", (12, 10), PITCH, (v,))
    names = job._stage_movie(ctx, run, m, v, scale, "v0002.mrc")
    assert len(names) == 3 and names == ctx.expected.keys()
    assert len({storage.digest(ctx.directory / name) for name in names}) == 1
    y, x = np.indices((10, 12))
    expected = (
        (10 * x + y + 5) / (1 + 0.02 * (11 - x) + 0.01 * y).astype("<f4").astype("f8")
    ).astype("<f4")
    for name in names:
        p = ctx.directory / name
        assert ctx.expected[name].digest(p) == storage.digest(p)
        with p.open("rb") as stream:
            (frame,) = pixelio.mrc_planes(stream, (12, 10), 1, PITCH)
            np.testing.assert_array_equal(frame, expected)


def paired_reports(p, ctx):
    """Use synthetic models for the reader boundary. No Warp processing."""
    focus = wo.Focus(mean_um=2.1, delta_um=0.4, angle_deg=72.0, phase_pi=0.12)
    profile = p.request.fit
    radial = tuple((i / 512, float(i)) for i in range(256))
    scale = ((0.0, 1.0), (0.5, 2.0))

    def spectrum(sources):
        display = next(s for s in sources if s.path.startswith("proc/powerspectrum/"))
        return wo.Spectrum(
            radial=radial, simulated_scale=scale, resolution_A=8.0, display=display
        )

    def placeholders(paths):
        return tuple(Asset(path=path, sha256=sha(path.encode())) for path in paths)

    def field(value):
        return wo.Grid(xyz=(1, 1, 9), values=(value,) * 9)

    folder = ctx.directory
    for prefix in ("seeds/proc", "seeds/movies", "tilt/data/average"):
        (folder / prefix).mkdir(parents=True)
    (folder / "seeds/proc/ctf_movies.settings").write_bytes(b"test")
    frame_reports = []
    seeds = []
    for row, plan in zip(p.request.spec.rows, p.seed_plans, strict=True):
        # Distinct payloads to detect copy and ordering mistakes.
        for root in ("seeds/movies", "tilt/data", "tilt/data/average"):
            (folder / root / row.name).write_text(row.id)
        grid = wo.Grid(xyz=(2, 2, 1), values=(2.0, 2.05, 2.15, 2.2))
        sources = placeholders(plan.products)
        frame = warp_frames.Report(
            plan=plan,
            motion=None,
            exports=None,
            sources=sources,
            optics=wo.FrameModel(
                estimate=focus,
                settings=profile,
                pitch_A=2.0,
                defocus_um=grid,
                phase_pi=wo.Grid(xyz=(1, 1, 1), values=(focus.phase_pi,)),
                spectrum=spectrum(sources),
                input_kind="individual",
            ),
        )
        (folder / "seeds" / frame.xml.path).write_text(frame.xml.path)
        xml = Asset(path=f"data/{plan.spec.stem}.xml", sha256=frame.xml.sha256)
        seeds.append(
            wo.Seed(id=row.id, mean_um=focus.mean_um, defocus_um=grid, xml=xml)
        )
        frame_reports.append(frame)
    products = placeholders(p.request.products)
    fit = wo.TiltModel(
        settings=profile,
        inverted=False,
        plane_normal=(0.0, 0.0, 1.0),
        global_estimate=focus,
        means_um=field(focus.mean_um),
        deltas_um=field(focus.delta_um),
        azimuth_deg=field(focus.angle_deg),
        phase_pi=field(focus.phase_pi),
        fitted_phase_knots_pi=(focus.phase_pi,) * 3,
        views=tuple(
            wo.TiltView(id=r.id, center=focus, radial=radial, simulated_scale=scale)
            for r in p.request.spec.rows
        ),
        spectrum=spectrum(products),
    )
    tilt = wo.TiltReport(
        plan=p.request,
        inverted=False,
        seeds=tuple(seeds),
        hand=None,
        fit=fit,
        sources=(*products, *(s.xml for s in seeds)),
    )
    return tuple(frame_reports), tilt


def test_two_pass_handoff_and_reloaded_labels(tmp_path, monkeypatch):
    p = job.plan(tmp_path, member(tmp_path), job.KEY, PARAMS)
    ctx = fake_context(tmp_path, tmp_path / "work")
    frames, tilt = paired_reports(p, ctx)
    monkeypatch.setattr(job.Plan, "_frames", lambda self, folder: frames)

    def read(folder, *, settings, spec):
        assert (folder, settings, spec) == (
            ctx.directory / "tilt",
            p.request.settings,
            p.request.spec,
        )
        return tilt

    monkeypatch.setattr(wo, "read_tilt", read)
    names = p.between(ctx)
    assert len(names) == 9 and ctx.expected.keys() == names
    for s, t in zip(frames, tilt.seeds, strict=True):
        assert ctx.expected["tilt/" + t.xml.path] == s.xml.sha256
    result = p.read(ctx.directory)
    loaded = job.TiltResult.model_validate_json(result.model_dump_json())
    assert loaded == result
    assert loaded.source_sections == (0, 1, 2, 4, 5, 6, 7, 8, 9)
    assert loaded.view_ids == tuple(ACTIVE)
    assert loaded.source_labels[2] == "detector5.mrc"
    (omitted,) = loaded.omitted
    assert (omitted.id, omitted.section, omitted.acquisition, omitted.dose_e_A2) == (
        "img4",
        3,
        4,
        2.25,
    )
    assert len({a.path for a in result.sources if a.path.endswith(".xml")}) == 19
    # Positive optical hand at negative tilt on an off-axis detector ray.
    dz = 4608 * 0.25 * math.cos(math.radians(34)) * math.tan(math.radians(-20))
    assert loaded.report.at("img5", 0.75, 0.5).mean_um == pytest.approx(2.1 + dz * 1e-4)
    with pytest.raises(ValueError, match="unknown tilt"):
        loaded.report.at("img4")
    with pytest.raises(ValueError, match="seed application"):
        job.TiltResult.model_validate({**result.model_dump(), "seeds": frames[::-1]})
    (ctx.directory / "tilt/data/average/v0003.mrc").write_bytes(b"other")
    with pytest.raises(ValueError, match="calibrated frame"):
        p.read(ctx.directory)
    (ctx.directory / "seeds" / frames[0].xml.path).write_bytes(b"partial")
    with pytest.raises(ValueError, match="seed CTF XML"):
        p.between(ctx)
