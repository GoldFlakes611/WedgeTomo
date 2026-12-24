"""Independent controls for the two-series demonstration."""

import runpy
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts/stage4"
checks = runpy.run_path(str(SCRIPTS / "mixed_checks.py"))


def test_native_aln_to_detector_positions_and_angle_order(tmp_path):
    theta = np.arange(-50, 51, 10)
    angle = np.deg2rad(-3.1)
    c, s = np.cos(angle), np.sin(angle)
    matrix = (c, s, -s, c)
    # All native shifts are the projection of the same origin displacement.
    # Each canonical shift must therefore vanish, including at nonzero Z.
    t = np.radians(theta)
    u = 6 * np.cos(t) - 4 * np.sin(t)
    v = 3
    native = np.column_stack(
        (
            np.arange(len(theta)) + 1,
            np.full(len(theta), -3.1),
            np.ones(len(theta)),
            -c * u + s * v,
            -s * u - c * v,
            np.ones((len(theta), 3)),
            np.zeros(len(theta)),
            theta,
        )
    )
    path = tmp_path / "global.aln"
    np.savetxt(path, native)
    views = [
        SimpleNamespace(
            id=f"v{i}",
            effective_deg=tilt,
            transform=SimpleNamespace(
                rigid=SimpleNamespace(matrix=matrix, shift_px=(0.0, 0.0))
            ),
        )
        for i, tilt in enumerate(theta)
    ]
    m = SimpleNamespace(
        axis_deg=-3.1,
        included=[v.id for v in views],
        views=views[::-1],
        fit=SimpleNamespace(transforms=path.name),
        resources=lambda: {path.name: SimpleNamespace(path=path.name)},
    )
    data = SimpleNamespace(members={"test": m})
    result = checks["mappings"](tmp_path, data, "test")
    assert result["mapping_peak_px"] < 1e-10
    views[0].transform.rigid.shift_px = (1.0, 0.0)
    with pytest.raises(ValueError, match="mappings disagree"):
        checks["mappings"](tmp_path, data, "test")
    np.savetxt(path, native[::-1])
    with pytest.raises(ValueError, match="wrong ALN"):
        checks["mappings"](tmp_path, data, "test")


def test_reconstruction_rays_reject_depth_reversal():
    angles = np.deg2rad([-54, -12, 4, 48])
    slopes = np.array([1.0, 2.0, 1.0, 4.0])
    x = np.arange(512) - 255.5
    stack = np.broadcast_to((slopes[:, None] * x)[:, None], (len(angles), 512, 512))
    z = np.arange(128) - 63.5
    plane = x * np.mean(slopes * np.cos(angles)) + z[:, None] * np.mean(
        slopes * np.sin(angles)
    )
    volume = np.broadcast_to(plane[:, None, :], (128, 512, 512))
    result = checks["rays"](stack, volume, angles)
    assert result["forward"]["peak"] < 1e-10
    with pytest.raises(ValueError, match="ray prediction"):
        checks["rays"](stack, volume[::-1], angles)


def test_held_out_image_has_no_influence_on_its_prediction():
    angles = np.radians([-54, -20, 0, 35, 52])
    rng = np.random.default_rng(192)
    stack = rng.normal(size=(len(angles), 512, 512)).astype("f4")
    before = checks["reprojection"](stack, angles)
    stack[0] *= -1
    after = checks["reprojection"](stack, angles)
    np.testing.assert_allclose(
        before["per_view"][0], -np.array(after["per_view"][0]), atol=1e-12
    )
    assert after["held_out"]["count"] == len(angles)


def test_grouped_selection_loads_only_requested_blocks_and_restores_choice_order(
    tmp_path, monkeypatch
):
    import science_fixtures

    from wedgetomo import links, metadata, requests, services, storage

    branch = runpy.run_path(str(SCRIPTS / "branch_scale.py"))["branch"]
    # Use the public transfer route to create two multi-member sources.
    base = tmp_path / "branch"
    base.mkdir()
    project = base / "project"
    storage.initialize(project, "Mixed selection")
    names = ["a", "b", "c", "d"]
    left, right = [branch(base, names, vars(science_fixtures), i) for i in range(2)]
    choices = [
        requests.Choice(series=s, revision=r, reason="chosen fit")
        for s, r in [("c", left), ("b", right), ("a", left)]
    ]
    group = requests.Gather(purpose="selection", name="fits", choices=choices)
    with storage.transaction(project, reading=True) as db:
        part = metadata.load(db, left, frozenset({"c", "a"}))
        assert list(part.members) == ["a", "c"]
        assert len(part.blocks) == 4
        assert len(metadata.load(db, left, "c").blocks) == 3
        for bad in (frozenset(), frozenset({"a", "missing"})):
            with pytest.raises(ValueError, match="incomplete snapshot membership"):
                metadata.load(db, left, bad)
        calls = []
        original = metadata.load

        def watch(db, revision, series):
            calls.append((revision, series))
            return original(db, revision, series)

        with monkeypatch.context() as patch:
            patch.setattr(metadata, "load", watch)
            payload = links.gather(db, group)
        assert calls == [(left, frozenset({"a", "c"})), (right, frozenset({"b"}))]
        assert [m.series for m in payload.members] == ["c", "b", "a"]
        assert len(payload.blocks) == 5
    selection = requests.Selection(
        format="wedge.science-selection/1", name="fits", choices=choices
    )
    published = services.select(project, selection)
    with storage.transaction(project, reading=True) as db:
        restored = metadata.load(db, published["revision"])
        assert list(restored.members) == ["c", "b", "a"]
        assert restored.blocks == payload.blocks
        assert tuple(restored.members.values()) == payload.members


def test_binomial_dc_width_frequency_and_zero_exterior():
    from wedgetomo.projections import _binomial

    impulse = np.zeros((64, 80), dtype="<f4")
    impulse[21, 51] = 1
    kernel = _binomial(impulse)
    y, x = np.indices(kernel.shape)
    for coord, center in ((x, 51), (y, 21)):
        assert kernel.sum() == 1
        assert np.sum(kernel * coord) == center
        assert np.sum(kernel * (coord - center) ** 2) == 4
    sub = kernel[13:30, 43:60]
    np.testing.assert_array_equal(sub, sub[::-1, ::-1])
    # Analytical 2D amplitude, including DC, Nyquist and oblique frequencies.
    u = np.cos(np.pi * np.fft.fftfreq(80)) ** 16
    v = np.cos(np.pi * np.fft.fftfreq(64)) ** 16
    spectrum = np.abs(np.fft.fft2(kernel))
    np.testing.assert_allclose(spectrum, np.outer(v, u), rtol=0, atol=3e-15)
    assert spectrum[0, 20] == pytest.approx(1 / 256)
    corner = _binomial(np.roll(impulse, (-21, -51), axis=(0, 1)))
    np.testing.assert_array_equal(corner[:9, :9], sub[8:, 8:])
    assert not corner[9:].any() and not corner[:, 9:].any()


def test_lowpass_is_explicit_and_replays_on_a_receiver(project, tmp_path, monkeypatch):
    import entry_fixtures
    from test_image_steps import blocked, load, request
    from test_intake import publish

    from wedgetomo import image_steps, metadata, services, storage, transfer

    monkeypatch.setattr(entry_fixtures, "XY", (512, 512))
    # Retain acquisition order, fractional shifts, repeated angle and exclusion.
    src = tmp_path / "input"
    doc = entry_fixtures.document(src, "fitted")
    doc["source"]["target_xy"] = [512, 512]
    a = np.deg2rad(17)
    for row in doc["source"]["transforms"]:
        row["rigid"]["matrix"] = [np.cos(a), -np.sin(a), np.sin(a), np.cos(a)]
    rid = publish(project, entry_fixtures.write(src, doc))
    parent = load(project, rid)
    query = request(rid, "wedge.lowpass")
    preview = services.preview(project, query)
    assert preview.eligible == ["setB"]
    assert preview.effective["source_edge_px"] == 32
    assert preview.effective["target_edge_px"] == 64
    assert preview.effective["filter"] == "binomial-16-xy"
    result = services.execute(project, query, expected=preview.receipt)
    assert result.state == "succeeded", result
    aligned = load(project, result.publication)
    assert aligned == load(project, result.tasks[0].revision)
    assert image_steps.lowpass_applied(aligned)
    assert aligned.views == parent.views
    assert aligned.history[:-3] == parent.history
    assert image_steps.alignment_profile(parent) == "wedge.resample"
    assert not image_steps.lowpass_applied(parent)
    assert image_steps.alignment_profile(aligned) == "wedge.lowpass"
    assert aligned.aligned_ids == parent.included
    measurements = checks["check_lowpass"](project, aligned)
    assert measurements["peak_fraction"]["count"] == 3
    assert min(measurements["wrong_peak_fraction"].values()) > 2e-6
    assert load(project, rid) == parent
    for profile in ("wedge.lowpass", "wedge.apodize", "wedge.resample"):
        blocked(project, result.publication, profile)

    # A receiver with the original stack but no aligned image must be able
    # to replay its digest without claiming the absent file was supplied.
    partial = tmp_path / "partial"
    with storage.transaction(project, reading=True) as db:
        publication = metadata.load(db, result.publication)
    for name in publication.locations():
        if name != aligned.resources()[aligned.aligned].path:
            copy = partial / name
            copy.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(project / name, copy)
    for num, (revision, assets) in enumerate(
        (
            (result.tasks[0].revision, project),
            (result.publication, project),
            (result.publication, partial),
        )
    ):
        dest = tmp_path / f"copy{num}"
        storage.initialize(dest, "Reader")
        with storage.transaction(project, reading=True) as db:
            row = storage.one(
                db, "SELECT * FROM publications WHERE revision=?", revision
            )
            path = metadata.location(project, db, row)
        receipt = transfer.ingest(dest, path, assets=assets, expected=row["sha256"])
        assert receipt["state"] == "succeeded"
        restored = load(dest, receipt["revision"])
        assert restored.history == aligned.history
        assert restored.views == aligned.views
        if assets == partial:
            assert restored.resources()[aligned.aligned].locator == "unresolved"
        else:
            assert checks["check_lowpass"](dest, restored) == measurements


def test_lowpass_rejects_unqualified_grid(project, tmp_path):
    from test_image_steps import blocked, start

    rid = start(project, tmp_path, "fitted")
    blocked(project, rid, "wedge.lowpass")
