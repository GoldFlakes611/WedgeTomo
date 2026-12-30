"""Small, asymmetric detector stack and its native alignment companions."""

import json
from types import SimpleNamespace

import mrcfile
import numpy as np
import pytest
from entry_fixtures import asset, document, sha
from pydantic import TypeAdapter
from test_warp_film_job import fake_context

from wedgetomo import (
    entry,
    intake_pixels,
    intake_records,
    measured,
    native_profiles,
    pixelio,
    science,
    storage,
    warp_contract,
    warp_jobs,
    warp_series,
)


@pytest.fixture
def stack(tmp_path):
    data = document(tmp_path, "unaligned")
    series = data["source"]
    series.update(xy=[512, 512], pitch_A=4.0, axis_deg=11.0)
    for view, angle in zip(series["views"], (-18.0, 0.0, -18.0, 18.0), strict=True):
        view["tilt_deg"] = angle
    y, x = np.indices((512, 512))
    frames = np.stack(
        [7 + i + (i + 1) * np.sin(0.03 * x - y * 0.12) for i in range(4)]
    ).astype("<f4")
    source = tmp_path / "source.mrc"
    pixelio.write_stack(source, (512, 512), 4, 4.0, frames)
    series["file"] = asset(source)
    for row, pixels in zip(series["planes"], frames, strict=True):
        row["sha256"] = sha(pixels.tobytes())
    raw = json.dumps(data).encode()
    (tmp_path / "intake.json").write_bytes(raw)
    doc = entry.Request.model_validate_json(raw)
    manifest = science.Resource(
        role="intake.json",
        path="intake.json",
        sha256=sha(raw),
        size=len(raw),
        kind="metadata",
    )
    return intake_records.regular(
        doc, (manifest, *intake_pixels.files(doc).values()), None
    )


def test_unweighted_staging_keeps_real_exposure_labels(tmp_path, stack):
    cfg = warp_jobs.plan(tmp_path, stack, "warp.stack", {})
    p = cfg.job
    assert p.view_ids == ("plus", "minus", "center")
    assert [r.source_section for r in p.sources] == [0, 1, 3]
    assert [r.acquisition for r in p.sources] == [3, 1, 4]
    assert p.star.endswith(
        "v0000.mrc -18 11 2.25\nv0001.mrc 0 11 0\nv0003.mrc 18 11 3.75\n\n"
    )
    assert cfg.controls[warp_series.TOMOSTAR] == p.star
    job = fake_context(tmp_path, tmp_path / "work")
    names = p.stage(job)
    assert not any("v0002" in n for n in names)
    assert (job.directory / warp_series.TOMOSTAR).read_text() == p.star
    with mrcfile.mmap(tmp_path / "source.mrc", mode="r") as original:
        for s in p.sources:
            native = job.directory / "data" / s.name
            average = native.with_name("average") / s.name
            assert not native.samefile(average)
            assert storage.digest(native) == storage.digest(average)
            assert np.array_equal(
                mrcfile.read(native).reshape(512, 512), original.data[s.source_section]
            )
    assert storage.digest(tmp_path / "source.mrc") == cfg.inputs[stack.stack]


@pytest.mark.parametrize(
    ("operation", "parameters"),
    [
        ("warp.stack", {"angpix": 2.0}),
        ("warp.stack", {"angpix": 6.0}),
        ("warp.level", {"patch_size": 0}),
        ("warp.etomo-patches", {"min_fov": 1.01}),
        ("warp.etomo-fiducials", {"fiducial_size": 0}),
        ("warp.aretomo3", {"patches": [2, 0]}),
        ("warp.aretomo3", {"alignz": 0}),
        ("warp.aretomo3", {"angpix": 8}),
        ("warp.aretomo3", {"axis": 1}),
        ("warp.aretomo3", {"exe": "custom"}),
    ],
)
def test_unsupported_alignment_receipts(tmp_path, stack, operation, parameters):
    with pytest.raises(ValueError):
        warp_jobs.plan(tmp_path, stack, operation, parameters)


@pytest.mark.parametrize("key", sorted(native_profiles.WARP))
def test_disclosures_fit_preview_and_status_summary(key):
    note = warp_jobs.explanation(key)
    field = TypeAdapter(measured.Name)
    for prefix in (
        f"1000 of 1000 eligible for {key}. Scientific verdict unsupported.",
        "1000 of 1000 succeeded. 1000 omitted by explicit request.",
    ):
        text = f"{prefix} {note}"
        assert field.validate_python(text) == text


def test_comparison_labels_implicit_wrapper_overrides(tmp_path, stack):
    cfg = warp_jobs.plan(tmp_path, stack, "warp.aretomo3", {"patches": [2, 2]})
    setup, manager, worker, child = cfg.commands
    assert (setup.program, manager.program, worker.program, child.program) == (
        "WarpTools",
        "WarpTools",
        "WarpWorker2",
        "AreTomo3",
    )
    assert warp_jobs.wrappers(cfg.commands) == ("WarpTools ts_aretomo3",)
    args = child.arguments
    assert "-PixSize" not in args and "-kV" not in args
    assert args[args.index("-AtPatch") + 1 : args.index("-AtPatch") + 3] == ("2", "2")
    assert args[-7:] == ("-CorrCTF", "0", "0", "-DarkTol", "0", "-Gpu", "0")
    note = cfg.controls["warp-disclosure.txt"]
    for phrase in (
        "-CorrCTF 0 0",
        "-DarkTol 0",
        "No CTF estimation or correction",
        "Stack retains 4 Å",
        "global transform only",
        "unaligned",
        "0 kV",
        "1 Å",
        "order CSV",
        "mass normalization",
    ):
        assert phrase in note
    b = warp_jobs.builds(cfg.key)
    assert b[-1].name == "AreTomo3" and b[-1].version == "2.2.2"
    keep, work = warp_jobs.space(stack, cfg.key, {})
    assert work >= keep + (tmp_path / "source.mrc").stat().st_size


def test_no_delegation_with_unknown_or_nonmonotone_series(tmp_path, stack):
    for m in (
        stack.model_copy(update={"axis_deg": None}),
        stack.model_copy(update={"axis_deg": 0.0}),
        stack.model_copy(update={"projection_ids": stack.included[::-1]}),
    ):
        with pytest.raises(ValueError):
            warp_series.plan(tmp_path, m, "warp.aretomo3", {})
    bad = stack.views[1].model_copy(update={"prior_e_A2": None})
    with pytest.raises(ValueError, match="chronology"):
        warp_series.plan(
            tmp_path,
            stack.model_copy(update={"views": (stack.views[0], bad, *stack.views[2:])}),
            "warp.stack",
            {},
        )


def test_partner_order_and_calibration(tmp_path, stack):
    p = warp_series.plan(tmp_path, stack, "warp.stack", {})
    d = tmp_path / "run" / warp_series.STAGE
    d.mkdir(parents=True)
    t = d / "S4.rawtlt"
    t.write_text("-18\n0\n18\n")
    pixels = mrcfile.read(tmp_path / "source.mrc")[[0, 1, 3]]
    path = d / "S4.st"

    def render(frames, pitch):
        with mrcfile.new(path, overwrite=True) as image:
            image.set_data(frames)
            image.set_image_stack()
            image.voxel_size = pitch

    render(pixels, 4.0)
    result = warp_series._stack(d, p.sources, 4.0)
    assert result.hashes == tuple(v.plane_sha256 for v in p.sources)
    assert result.angles_deg == (-18.0, 0.0, 18.0)
    for q, pitch in [(pixels[:2], 4.0), (pixels[::-1], 4.0), (pixels, 8.0)]:
        render(q, pitch)
        with pytest.raises(ValueError):
            warp_series._stack(d, p.sources, 4.0)
    t.write_text("0\n-18\n18\n")
    with pytest.raises(ValueError, match="section order"):
        warp_series._stack(d, p.sources, 4.0)


def test_archive_includes_only_completed_step_logs(tmp_path, stack):
    cfg = warp_jobs.plan(tmp_path, stack, "warp.stack", {})
    ctx = SimpleNamespace(directory=tmp_path, receipts={}, expected={})
    for f in [
        "run.log",
        "manager.log",
        "worker.log",
        "setup-0.log",
        "other.log",
        "proc/logs/operation.log",
        "data/v0000.mrc",
    ]:
        path = tmp_path / f
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"data")
    ctx.seal = lambda name: name
    names = warp_jobs._native_files(ctx, cfg)
    assert {
        "manager.log",
        "worker.log",
        "setup-0.log",
        "proc/logs/operation.log",
    } <= names
    assert names.isdisjoint({"run.log", "other.log", "data/v0000.mrc"})


def _companions(key):
    report, _ = native_profiles.products(key)
    return tuple(
        science.Resource(
            role=r,
            sha256=sha(r.encode()),
            size=1,
            kind="metadata" if r == report else "native",
            path=r,
        )
        for r in native_profiles.roles(key)
    )


@pytest.mark.parametrize("key", sorted(native_profiles.WARP))
def test_native_companions_are_not_detector_corrections(tmp_path, stack, key):
    native = _companions(key)
    complete = stack.model_copy(update={"assets": (*stack.assets, *native)})
    assert warp_contract.ledger(complete) == ()
    with pytest.raises(ValueError, match="missing native report or archive"):
        warp_contract.ledger(
            stack.model_copy(update={"assets": (*stack.assets, *native[:-1])})
        )
    unknown = native[1].model_copy(
        update={"role": "warp-misplaced.zip", "path": "warp-misplaced.zip"}
    )
    with pytest.raises(ValueError, match="unexpected Warp"):
        warp_contract.ledger(
            stack.model_copy(update={"assets": (*stack.assets, *native, unknown)})
        )
