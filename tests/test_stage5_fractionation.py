"""Frame IDs and illumination survive exclusions, incomplete groups and grouping changes."""

import math

import pytest

from wedgetomo import falcon
from wedgetomo.fractionation import Balanced, Exposure, Fixed, Selection


def header(n=1148):
    return falcon.Acquisition(
        identifier="test",
        gain_basename="test.gain",
        sensor_pitch_m=14e-6,
        timestamp="2026-10-01T10:00:00+00:00",
        exposure_s=2.0,
        total_e_pixel=19.212914993462093,
        mean_rate_e_pixel_s=9.606457496731046,
        frame_count=n,
    )


@pytest.mark.parametrize(
    "policy,sizes",
    [
        (Fixed(frames=40), [40] * 28 + [28]),
        (Balanced(max_frames=40), [39] * 12 + [40] * 17),
        (Balanced(groups=40), [28] * 12 + [29] * 28),
        (Fixed(frames=1148, tail="require-full"), [1148]),
        (Balanced(groups=1148), [1] * 1148),
    ],
)
def test_same_integer_different_coverage(policy, sizes):
    selection = Selection(
        grouping=policy, nominal_e_A2=60.0, allocation="uniform-header"
    )
    timeline = selection.plan(header(), 0.735)
    assert [g.stop - g.start for g in timeline.groups] == sizes
    assert [i for g in timeline.groups for i in range(g.start, g.stop)] == list(
        range(1148)
    )
    assert all(
        g.partial == (isinstance(policy, Fixed) and g.stop - g.start != policy.frames)
        for g in timeline.groups
    )
    total = 19.212914993462093 / 0.735**2
    assert total != 60.0 and timeline.nominal_e_A2 == 60.0
    assert math.fsum(g.exposure_e_A2 for g in timeline.groups) == pytest.approx(
        total, rel=0, abs=1e-10
    )
    for g in timeline.groups:
        assert g.prior_in_movie_e_A2 == pytest.approx(
            total * g.start / 1148, rel=0, abs=1e-10
        )
        assert g.exposure_e_A2 == pytest.approx(
            total * (g.stop - g.start) / 1148, rel=0, abs=1e-10
        )
    assert timeline.before_e_A2 == timeline.after_e_A2 == 0


def test_nonuniform_exposure_boundary_and_skips():
    spec = Selection(
        start=1,
        stop=7,
        grouping=Exposure(target_e_A2=1.0),
        allocation="explicit",
        frame_doses_e_A2=(0.25, 0.5, 0.375, 0.25, 1.125, 0.125, 0.75, 0.625),
    )
    t = spec.plan(header(8), 1.0)
    # One 1.125 exposure over three frames, one single bright frame, then the partial group.
    assert [
        (g.start, g.stop, g.partial, g.exposure_e_A2, g.prior_in_movie_e_A2)
        for g in t.groups
    ] == [
        (1, 4, False, 1.125, 0.25),
        (4, 5, False, 1.125, 1.375),
        (5, 7, True, 0.875, 2.5),
    ]
    assert (t.before_e_A2, t.selected_e_A2, t.after_e_A2) == (0.25, 3.125, 0.625)
    nominal = Selection(
        start=7,
        stop=8,
        grouping=Fixed(frames=7),
        allocation="uniform-nominal",
        nominal_e_A2=12.0,
    ).plan(header(8), 0.8)
    assert nominal.selected_e_A2 == 1.5 and nominal.before_e_A2 == 10.5
    unknown = Selection(start=2, grouping=Fixed(frames=8)).plan(header(3), 0.5)
    assert (
        unknown.selected_e_A2 is None and unknown.groups[0].prior_in_movie_e_A2 is None
    )


def test_refuse_incomplete_or_ambiguous_policy():
    with pytest.raises(ValueError, match="omit 28"):
        Selection(grouping=Fixed(frames=40, tail="require-full")).plan(header(), 0.735)
    for values in ({}, {"groups": 3, "max_frames": 2}):
        with pytest.raises(ValueError, match="either"):
            Balanced(**values)
    for bad in (
        dict(grouping=Exposure(target_e_A2=0.5)),
        dict(start=4, stop=4),
        dict(factor=3),
        dict(factor=True),
        dict(factor=2.0),
        dict(allocation="uniform-nominal"),
        dict(frame_doses_e_A2=(1.0,)),
        dict(allocation="explicit"),
        dict(frame_doses_e_A2=(1.0, -1.0), allocation="explicit"),
        dict(stop=7),
        dict(start=5),
        dict(grouping=Balanced(groups=6)),
    ):
        with pytest.raises(ValueError):
            Selection(**({"grouping": Fixed(frames=1)} | bad)).plan(header(5), 0.4)
