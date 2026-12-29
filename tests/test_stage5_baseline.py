"""Closed 0.4.0 example from the extracted G8 science_fixtures, no native pixels."""

import hashlib
import json
from pathlib import Path

import pytest

from wedgetomo import snapshot

FIXTURE = Path(__file__).parent / "fixtures/stage4-local.wtmd"
FILE = "814e2d157b9aee59377b5d4999d6631c28b78a0557f24b9f11e25a0d6290edc3"
EXPORT = "b5491f10a7f3086732528afadf40097ec40b2062bd63a29d2aefa97488159393"


def test_stage4_snapshot(tmp_path):
    source = tmp_path / "original.wtmd"
    source.write_bytes(FIXTURE.read_bytes())
    job = snapshot.read(source, expected=FILE)
    canonical = json.dumps(
        job.export(),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    assert hashlib.sha256(canonical.encode()).hexdigest() == EXPORT
    assert job.header.provenance.source.revision == "d" * 32
    assert job.header.provenance.missing[0].series == "s3"
    assert len(job.blocks) == 4
    for name, offset in (("s1", 0.0), ("s2", 0.17)):
        selected = snapshot.read(source, series=name)
        assert len(selected.blocks) == 3
        member = selected.members[name]
        assert [v.acquisition for v in member.views] == [1, 3, 2]
        assert member.views[1].prior_e_A2 == 2.5
        assert member.views[2].exclusion == "retake"
        assert [(h.operation, h.state) for h in member.history] == [
            ("gain", "applied"),
            ("motion", "applied"),
            ("ctf", "estimated"),
            ("dose", "requested"),
        ]
        model = member.views[0].transform
        field = selected.blocks[model.local.block]
        # Center (32,31.5). Rotation sends (-24.75,15) to (-28.8,-2.85) px.
        # Fractional grid indices (15/32,47/32). Over the first column
        # interval the linear interpolant of i² equals i. The displacement
        # is (ij + offset, i² - j) / 10 Å, in addition to the rigid shift.
        i, j = 15 / 32, 47 / 32
        expected = (3.325 + offset + (i * j + offset) / 25, 27.275 + (i - j) / 25)
        assert model.forward(7.25, 46.5, field) == pytest.approx(
            expected, abs=1e-10 / 2.5, rel=0
        )
        with pytest.raises(ValueError, match="inverse"):
            model.inverse(*expected)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == FILE
