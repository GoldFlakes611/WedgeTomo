"""Independent signed two-bit positions, group sums and detector-frame bands."""

from collections import Counter

import numpy as np
import pytest
from sensor_fixtures import HITS, render
from sensor_fixtures import falcon as encode

from wedgetomo import events, falcon, streaming
from wedgetomo.fractionation import Fixed, Selection


@pytest.fixture
def movie(tmp_path):
    pytest.importorskip("imagecodecs")
    return encode(tmp_path / "movie.eer")


def read(path, selection, observe=None):
    with path.open("rb") as source:
        data = falcon.layout(source, 5)
        plan = events.plan(data, selection, 1.6)
        cost = streaming.estimate(path.stat().st_size, plan.scratch, 0, path.parent)
        monitor = streaming.Monitor(cost, lambda: None)
        with monitor.reserve():
            result = events.render(source, data, plan, monitor, observe=observe)
        assert monitor.scratch_size == monitor.output_size == 0
        return plan, result


@pytest.mark.parametrize("scale", (1, 2, 4))
def test_signed_offsets_all_codes_repeated_hits_and_sums(movie, scale, monkeypatch):
    if scale == 2:
        # Force the disk-backed path, including an empty frame.
        monkeypatch.setattr(events, "ADDRESS_BUDGET", 100)
    actual = {}
    rows = []

    def record(group, row, band):
        assert group == 0 and band.dtype.str == "<u2"
        assert not band.flags.writeable
        assert band.shape[1] == 4096 * scale
        assert row == sum(rows)
        rows.append(len(band))
        for y, x in zip(*np.nonzero(band), strict=True):
            actual[int(x), row + int(y)] = int(band[y, x])

    selection = Selection(factor=scale, grouping=Fixed(frames=5))
    plan, result = read(movie, selection, record)
    assert bool(plan.scratch) == (scale == 2)
    assert list(movie.parent.iterdir()) == [movie]
    assert sum(rows) == 4096 * scale
    assert plan.first_center_A == pytest.approx({1: 0.0, 2: -0.4, 4: -0.6}[scale])
    assert plan.rendered_pitch_A == {1: 1.6, 2: 0.8, 4: 0.4}[scale]
    assert plan.timeline.selected_e_A2 is None
    assert [f.events for f in result.frames] == list(map(len, HITS))
    assert result.events == result.selected_events == sum(map(len, HITS))
    assert len(result.groups) == 1 and result.payload_sha256 == result.groups[0].sha256
    expected = Counter(pixel for frame in HITS for pixel in render(frame, scale))
    assert actual == expected and max(actual.values()) >= 2
    assert actual != {(y, x): n for (x, y), n in expected.items()}
    assert actual != {(x, 4096 * scale - y - 1): n for (x, y), n in expected.items()}
    collapsed = Counter()
    for (x, y), count in actual.items():
        collapsed[x // scale, y // scale] += count
    assert collapsed == Counter(
        (i % 4096, i // 4096) for frame in HITS for i, _ in frame
    )


def test_empty_page_partial_tail_and_history(movie):
    spec = Selection(
        start=1,
        stop=4,
        grouping=Fixed(frames=2),
        frame_doses_e_A2=(0.25, 0.125, 0, 0.5, 0.75),
        allocation="explicit",
    )
    plan, result = read(movie, spec)
    assert [(g.start, g.stop, g.events, g.allocated_e_A2) for g in result.groups] == [
        (1, 3, 5, 0.125),
        (3, 4, 4, 0.5),
    ]
    assert plan.timeline.before_e_A2 == 0.25
    assert plan.timeline.after_e_A2 == 0.75
    assert [g.partial for g in plan.timeline.groups] == [False, True]
    assert result.selected_events == 9 < result.events
    assert result.frames[2].events == 0 and result.frames[4].events == 5


@pytest.mark.parametrize("damage", (0, 2, 4))
def test_truncated_page_inside_or_outside_selected_range(movie, damage):
    encode(movie, damaged=damage)
    with pytest.raises(ValueError, match="EER"):
        read(movie, Selection(start=1, stop=4, grouping=Fixed(frames=4)))


@pytest.mark.parametrize("other", (65000, 65002))
def test_other_encodings_refused(movie, other):
    encode(movie, compression=other)
    with pytest.raises(ValueError, match="compression"):
        read(movie, Selection(grouping=Fixed(frames=5)))


def test_wrong_page_dose_or_count(movie):
    spec = Selection(grouping=Fixed(frames=5))
    with movie.open("rb") as stream, pytest.raises(ValueError, match="frame count"):
        falcon.layout(stream, 4)
    raw = movie.read_bytes()
    old = str(len(HITS[0]) / 4096**2).encode()
    movie.write_bytes(raw.replace(old, b"0.01".ljust(len(old), b"0"), 1))
    with pytest.raises(ValueError, match="dose"):
        read(movie, spec)
