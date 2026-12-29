"""Portable contracts for seeded IMOD plans, section identity and local geometry."""

import math
from pathlib import Path
from typing import Any

import mrcfile
import numpy as np
import pytest

from wedgetomo import imod_beads as b
from wedgetomo.measured import Transform

SEEDS = [20.5, 21.5, 50.5, 31.5, 61.5, 82.5]
GEOMETRY = ((128, 128), 4.0, (-60.0, -30.0, 0.0, 30.0, 60.0), 90.0, (1,))


def options(**kwargs: Any) -> b.Options:
    return b.Options.model_validate({"seed_xy_px": SEEDS, "seed_section": 2, **kwargs})


def local_options(**kwargs: Any) -> b.Options:
    return options(local=True, min_fids=3, min_per_surface=1, **kwargs)


def grid() -> b.Local:
    # One view-independent stretch, additive Z term and varying local shifts.
    return b.Local(
        grid_xy=(2, 2),
        start_xy=(33, 33),
        step_xy=(64, 64),
        areas=tuple(
            b.Area(
                transforms=((1.02, 0.0, 0.0, 1.0, d, 0.0),) * 5,
                z_factors=((0.01, 0.0),) * 5,
            )
            for d in (0.0, 2.0, 4.0, 6.0)
        ),
    )


def model(**kwargs: Any) -> b.Model:
    values = dict(
        xy=(128, 128),
        pitch_A=4.0,
        angles=GEOMETRY[2],
        axis_deg=90.0,
        excluded=(1,),
        source_sha256="0" * 64,
        printed_angles_deg=GEOMETRY[2],
        transforms=(Transform(matrix=(0.0, 1.0, -1.0, 0.0), shift_px=(0.5, -1.0)),) * 5,
        local=grid(),
    )
    return b.Model.model_validate({**values, **kwargs})


def test_sections_sampling_and_seeds_survive_round_trip() -> None:
    p = options(
        extra_sections=[3, 4],
        extra_xy_px=[x + 1 for x in SEEDS] + [x + 2 for x in SEEDS],
        robust=True,
        robust_k=1.1,
        rounds=2,
        light_beads=True,
        fill_gaps=True,
        sobel=True,
        local_tracking=True,
        min_beads=3,
        min_overlap=1,
    )
    steps, controls = b.plan(*GEOMETRY, p)
    assert b.plan(*GEOMETRY, b.Options.model_validate_json(p.model_dump_json())) == (
        steps,
        controls,
    )
    assert [step.argv[0] for step in steps] == [
        "point2model",
        "beadtrack",
        "model2point",
        "tiltalign",
    ]
    assert controls["seeds.txt"].splitlines()[:3] == [
        "1 20.5 21.5 2",
        "1 21.5 22.5 3",
        "1 22.5 23.5 4",
    ]
    assert controls["angles.tlt"].splitlines() == [
        "-60.0",
        "-30.0",
        "0.0",
        "30.0",
        "60.0",
    ]
    track = controls["track.in"].splitlines()
    fit = controls["fit.in"].splitlines()
    assert {
        "SkipViews 2",
        "PixelSize 0.4",
        "ImagesAreBinned 1",
        "LightBeads 1",
        "LocalAreaTracking 1",
        "SobelFilterCentering 1",
        "FillGaps 1",
        "RoundsOfTracking 2",
    } <= set(track)
    assert {
        "ExcludeList 2",
        "UnbinnedPixelSize 0.4",
        "MagReferenceView 3",
        "RobustFitting 1",
        "KFactorScaling 1.1",
        "LocalAlignments 0",
    } <= set(fit)
    assert "fit.local" not in steps[-1].outputs


def test_local_fit_is_independent_of_local_tracking() -> None:
    steps, controls = b.plan(*GEOMETRY[:-1], (), local_options())
    assert "fit.local" in steps[-1].outputs
    assert "LocalAreaTracking 0" in controls["track.in"]
    assert "SkipViews" not in controls["track.in"]
    assert "ExcludeList" not in controls["fit.in"]
    assert {
        "LocalAlignments 1",
        "LocalXStretchOption 1",
        "FixXYZCoordinates 1",
        "NumberOfLocalPatchesXandY 2,2",
        "MinFidsTotalAndEachSurface 3,1",
    } <= set(controls["fit.in"].splitlines())


@pytest.mark.parametrize(
    "changes",
    [
        {"seed_xy_px": [1, 2, 3, 4, 5, 6, 7]},
        {"seed_xy_px": [1, 2, 1, 2, 4, 5]},
        {"seed_xy_px": [1, 2, 4, 5, 128, 2]},
        {"seed_section": 1},
        {"extra_sections": [3], "extra_xy_px": SEEDS[:-1]},
        {"extra_sections": [4], "extra_xy_px": SEEDS},
        {"extra_sections": [1], "extra_xy_px": SEEDS},
        {"diameter_px": 32},
        {"diameter_px": float("nan")},
        {"box_px": 130},
        {"rounds": 0},
        {"light_beads": "1"},
        {"min_beads": 2},
        {"local_tracking": True},
        {"grid_x": 3},
        {"local": True},
        {"local": True, "grid_y": 1},
        {"robust_k": 1.2},
        {"surfaces": 3},
        {"arbitrary_arguments": "--bad"},
    ],
)
def test_reject_unsuitable_seed_or_controls(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        b.plan(*GEOMETRY, options(**changes))


@pytest.mark.parametrize("excluded", [(7,), (-1,), (0, 0), (0, 3, 4)])
def test_original_view_map_is_not_compacted(excluded: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        b.plan(*GEOMETRY[:-1], excluded, options())


def test_detector_frame_depth_sign_and_bilinear_local_interpolation() -> None:
    m = model()
    r = b.Model.model_validate_json(m.model_dump_json())
    assert r == m
    # Pixel position (.5,.5) centered is exactly halfway across both
    # intervals. Mean local shift is 3 pixels. Depth of 20 Å means 5 px.
    x = 0.5
    z = 5
    expected = 1.02 * (x * 0.5 + z * math.sqrt(3) / 2 + 0.01 * z) + 3
    assert r.sample_A(4, 2.0, 2.0, 20.0) == pytest.approx((4 * expected, 2.0))
    assert r.project_A(4, 2.0, 2.0, 20.0) == pytest.approx((-6.0, 4 * (expected - 0.5)))
    # Clamp outside both edges. The top-right corner has a shift of 6.
    assert r.sample_A(2, -200.0, -200.0, 0.0) == pytest.approx((-204.0, -200.0))
    assert r.sample_A(2, 200.0, 200.0, 0.0) == pytest.approx((228.0, 200.0))
    assert model(local=None).sample_A(0, 2.0, 2.0, 20.0) == pytest.approx(
        (1.0 - 10 * math.sqrt(3), 2.0)
    )
    with pytest.raises(ValueError, match="excluded"):
        r.project_A(1, 2.0, 2.0, 20.0)
    with pytest.raises(ValueError, match="fixed angle"):
        model(printed_angles_deg=GEOMETRY[2][::-1])
    with pytest.raises(ValueError, match="fixed rotation"):
        model(axis_deg=-90.0)
    with pytest.raises(ValueError, match="sections"):
        model(transforms=r.transforms[:-1])


def test_local_blocks_validate_pitch_count_and_fixed_angles(tmp_path: Path) -> None:
    path = tmp_path / "fit.local"
    text = b._local_text(grid(), 4.0, 5)
    path.write_text(text)
    assert b._local(path, model(), local_options()) == grid()
    for bad in (
        text.replace("4.0 1\n", "8.0 1\n", 1),
        text.replace("\n0\n", "\n1\n", 1),
        text.rsplit("\n", 2)[0],
    ):
        path.write_text(bad)
        with pytest.raises(ValueError):
            b._local(path, model(), local_options())


def test_observation_identity_and_missing_points(tmp_path: Path) -> None:
    found = tmp_path / "found.txt"
    residuals = tmp_path / "fit.resid"
    rows = [(i, k) for i in range(1, 4) for k in (0, 2, 3, 4) if (i, k) != (3, 4)]
    text = "".join(f"1 {i} {20 + i} {30 + i} {k}.00\n" for i, k in rows)
    found.write_text(text)
    residuals.write_text(
        "11 residuals\n"
        + "".join(f"{20 + i} {30 + i} {k} 0.03 -0.11\n" for i, k in rows)
    )
    points = b._observations(tmp_path, model(), options())
    assert len(points) == 11 and points[0].residual_px == (0.03, -0.11)
    for wrong in (
        text.replace(" 0.00", " 1.00", 1),
        text.replace(" 2.00", " 0.00", 1),
        text.replace(" 21 31", " 22 31", 1),
    ):
        found.write_text(wrong)
        with pytest.raises(ValueError):
            b._observations(tmp_path, model(), options())


def test_mrc_input_sampling_and_complete_sections(tmp_path: Path) -> None:
    path = tmp_path / "source.mrc"
    shape = (5, 128, 128)
    with mrcfile.new(path) as f:
        f.set_data(np.zeros(shape, dtype=np.float32))
        f.set_image_stack()
        f.voxel_size = 4.0
    assert len(b._image(path, shape, 4.0)) == 64
    with pytest.raises(ValueError, match="sampling"):
        b._image(path, shape, 8.0)
    with pytest.raises(ValueError, match="complete"):
        b._image(path, (4, 128, 128), 4.0)
