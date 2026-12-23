"""Independent pixel calculations from detector through stack and aligned projections."""

import math

import mrcfile
import numpy as np
import pytest
from entry_fixtures import (
    IDS,
    INCLUDED,
    PITCH,
    SHIFTS,
    XY,
    document,
    frame,
    gain,
    projection,
    write,
)

from wedgetomo import intake, metadata, profiles, requests, services, storage


def load(project, rid):
    with storage.transaction(project, reading=True) as db:
        return metadata.load(db, rid, "setB").members["setB"]


def start(project, tmp_path, kind, *, tiff=False, rotate=False):
    source = tmp_path / "input"
    if tiff:
        pytest.importorskip("imagecodecs")
        pytest.importorskip("tifffile")
    doc = document(source, kind, tiff=tiff)
    if rotate:
        a = math.radians(17.0)
        for row in doc["source"]["transforms"]:
            row["rigid"]["matrix"] = [
                math.cos(a),
                -math.sin(a),
                math.sin(a),
                math.cos(a),
            ]
    file = write(source, doc)
    p = intake.preview(project, file)
    result = intake.ingest(project, file, expected=p["receipt"])
    assert result["state"] == "succeeded", result
    return result["revision"]


def request(rid, key, **settings):
    return requests.Request(
        format="wedge.science-request/1",
        profile=key,
        inputs=[requests.Target(series="setB", pins={profiles.get(key).role: rid})],
        parameters=settings,
    )


def process(project, rid, key, **settings):
    req = request(rid, key, **settings)
    preview = services.preview(project, req)
    assert preview.eligible == ["setB"], preview.members[0].findings
    result = services.execute(project, req, expected=preview.receipt)
    assert result.state == "succeeded", result
    assert result.tasks[0].state == "succeeded"
    assert result.tasks[0].checks == {
        "VALIDATE_PRODUCTS": "passed",
        "RECHECK_INPUTS": "passed",
    }
    assert load(project, result.publication) == load(project, result.tasks[0].revision)
    return result.publication


def blocked(project, rid, key, **settings):
    req = request(rid, key, **settings)
    with storage.transaction(project, reading=True) as db:
        before = db.execute("SELECT count(*) FROM attempts").fetchone()[0]
    preview = services.preview(project, req)
    assert preview.status in ("unsupported", "unverified") and not preview.eligible
    with pytest.raises(requests.Refused):
        services.execute(project, req, expected=preview.receipt)
    with storage.transaction(project, reading=True) as db:
        assert db.execute("SELECT count(*) FROM attempts").fetchone()[0] == before
    return {v.code for v in preview.members[0].findings}


def independent_sum(view, divide, binning):
    scale = gain()
    w, h = XY
    result = np.zeros((h // binning, w // binning))
    for t in range(3):
        image = frame(view, t)
        for y in range(h):
            for x in range(w):
                correction = float(scale[w - 1 - x, y])
                value = float(image[y, x])
                result[y // binning, x // binning] += (
                    value / correction if divide else value * correction
                )
    return result


def check_pixels(observed, expected):
    assert observed.shape == expected.shape
    peak = np.max(np.abs(expected))
    np.testing.assert_allclose(
        observed, expected, rtol=0.0, atol=max(0.0001, 2.0e-5 * peak)
    )


@pytest.mark.parametrize("factor", [1, 2])
@pytest.mark.parametrize("tiff", [False, True])
def test_gain_and_area_sums_include_complete_frames(project, tmp_path, tiff, factor):
    original = start(project, tmp_path, "movies", tiff=tiff)
    views = process(project, original, "wedge.integrate", binning=factor)
    member = load(project, views)
    assert member.stage == "views" and member.included == INCLUDED
    assert (
        member.acquisition.binning == factor and member.frame.angpix == PITCH * factor
    )
    assert member.frame.xy == (XY[0] // factor, XY[1] // factor)
    assert member.applied("unweighted") == ("gain", "integrate") + (
        ("bin",) if factor > 1 else ()
    )
    assert member.views[-1].prior_e_A2 == 3.75
    for i, v in enumerate(member.views):
        with mrcfile.open(project / member.resources()[v.image].path) as f:
            check_pixels(f.data, independent_sum(i, tiff, factor))
            assert f.voxel_size.x == PITCH * factor and f.voxel_size.y == PITCH * factor
        assert v.frames.count == 3 and v.motion_state == "absent"
    assert "PIXEL_REQUIREMENTS" in blocked(project, views, "wedge.integrate")
    stacked = process(project, views, "wedge.stack")
    assembled = load(project, stacked)
    assert (
        assembled.stack_ids == INCLUDED and tuple(v.id for v in assembled.views) == IDS
    )
    with mrcfile.open(project / assembled.resources()[assembled.stack].path) as f:
        assert f.is_image_stack()
        check_pixels(
            f.data, np.stack([independent_sum(i, tiff, factor) for i in (0, 1, 3)])
        )
    assert load(project, original).stage == "movies"
    assert load(project, views) == member


def test_assembly_after_exclusion_retains_prior_dose(project, tmp_path):
    raw = start(project, tmp_path, "views")
    edited = process(project, raw, "wedge.exclude", ids=["minus"], reason="drift")
    rid = process(project, edited, "wedge.stack")
    m = load(project, rid)
    assert m.included == m.stack_ids == ("plus", "center")
    assert m.views[0].prior_e_A2 == 2.25 and m.views[3].prior_e_A2 == 3.75
    with mrcfile.open(project / m.resources()[m.stack].path) as f:
        assert np.array_equal(f.data, np.stack([projection(0), projection(3)]))
    assert load(project, raw).included == INCLUDED
    blocked(project, rid, "wedge.stack")


def scalar_resample(index, deg):
    target = np.zeros((9, 13))
    image = projection(index)
    dx, dy = SHIFTS[index]
    a = math.radians(deg)
    for row in range(9):
        for col in range(13):
            z = complex(col - 6 - dx, row - 4 - dy) * complex(
                math.cos(a), -math.sin(a)
            ) + complex(5.5, 4.5)
            for (y, x), pixel in np.ndenumerate(image):
                target[row, col] += (
                    float(pixel)
                    * max(1 - abs(x - z.real), 0)
                    * max(1 - abs(y - z.imag), 0)
                )
    return target


@pytest.mark.parametrize("rotate", [False, True])
def test_forward_rigid_applied_once_with_odd_target(project, tmp_path, rotate):
    fitted = start(project, tmp_path, "fitted", rotate=rotate)
    before = load(project, fitted)
    result = process(project, fitted, "wedge.resample")
    member = load(project, result)
    assert (
        member.stage == "fitted"
        and member.stack == before.stack
        and member.aligned_ids == INCLUDED
    )
    assert member.applied("unweighted").count("alignment") == 1
    assert member.views == before.views
    with mrcfile.open(project / member.resources()[member.aligned].path) as f:
        expected = np.stack(
            [scalar_resample(i, 17 if rotate else 0) for i in (0, 1, 3)]
        )
        check_pixels(f.data, expected)
        assert float(f.voxel_size.x) == PITCH
    assert "ALREADY_ALIGNED" in blocked(project, result, "wedge.resample")
    assert load(project, fitted) == before


def test_no_automatic_reversal_or_implicit_crop(project, tmp_path):
    raw = start(project, tmp_path, "movies")
    assert "PIXEL_REQUIREMENTS" in blocked(project, raw, "wedge.integrate", binning=3)
    assert "ORIGINALS_REQUIRED" in blocked(project, raw, "wedge.resample")
    with pytest.raises(ValueError):
        request(raw, "wedge.integrate", gain="none")
    other = start(project, tmp_path, "resampled")
    assert {"ORIGINALS_REQUIRED", "ALREADY_ALIGNED"} <= blocked(
        project, other, "wedge.resample"
    )


@pytest.mark.parametrize("damage", ["pixel", "header", "order"])
def test_staged_pixels_and_consumption_are_rechecked(
    project, tmp_path, damage, monkeypatch
):
    from wedgetomo import image_steps

    rid = start(project, tmp_path, "fitted")
    req = request(rid, "wedge.resample")
    initial = services.preview(project, req)
    original = image_steps.produce

    def change(*args):
        m = original(*args)
        writer = args[-1]
        if not writer.verify:
            path = writer.files["aligned.mrc"]
            if damage == "order":
                return m.model_copy(
                    update={"aligned_ids": tuple(reversed(m.aligned_ids))}
                )
            raw = bytearray(path.read_bytes())
            raw[-1 if damage == "pixel" else 120] ^= 1
            path.write_bytes(raw)
        return m

    monkeypatch.setattr(image_steps, "produce", change)
    result = services.execute(project, req, expected=initial.receipt)
    assert (
        result.state == "failed"
        and not result.publication
        and not result.tasks[0].revision
    )
    monkeypatch.setattr(image_steps, "produce", original)
    result = services.retry(project, result.batch, ["setB"])
    assert result.state == "succeeded" and result.tasks[0].number == 2
