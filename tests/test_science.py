import numpy as np
import pytest
from science_fixtures import fitted, provenance, resource

from wedgetomo import science as s
from wedgetomo.fields import Block, Detector


def test_local_record_without_backend():
    record, blocks = fitted()
    loaded = s.Member.model_validate_json(record.model_dump_json())
    loaded.check_blocks(blocks)
    assert loaded == record and set(loaded.block_ids()) == set(blocks)
    assert loaded.included == ("v0", "v1")
    assert [v.acquisition for v in loaded.views] == [1, 3, 2]
    assert loaded.applied("weighted") == ("gain", "motion")
    assert loaded.views[0].frames.identity(6) == ("movie0", 6)
    assert loaded.views[0].frames.group(1) == (4, 7)
    assert loaded.views[1].prior_e_A2 == 2.5
    h = provenance()
    assert s.Provenance.model_validate_json(h.model_dump_json()) == h
    with pytest.raises(ValueError, match="missing scientific"):
        loaded.check_blocks({})


def test_window_original_and_volume():
    detector = Detector(name="detector", xy=(513, 524), angpix=1.25)
    window = s.Window(
        detector=detector,
        start_xy=(4, 6),
        extent_xy=(500, 516),
        flip_x=True,
        flip_y=False,
        binning=2,
    )
    window.check(Detector(name="output", xy=(250, 258), angpix=2.5))
    assert window.original(0.5, 1.25) == (501.5, 9.0)
    with pytest.raises(ValueError):
        window.check(Detector(name="bad", xy=(251, 258), angpix=2.5))
    v = s.Volume(
        asset="map",
        shape_xyz=(17, 19, 32),
        voxel_A=(2, 3, 4),
        origin_A=(-1, -2, -3),
        axes_crs=(1, 3, -2),
        algorithm=None,
        filter=None,
        included=(),
        parents=(),
    )
    assert v.physical(3, 2, 4) == (5, -14, 5)
    m = s.Member(
        series="unknown", stage="volume", assets=(resource("map", "volume"),), volume=v
    )
    assert not m.views
    with pytest.raises(ValueError, match="unknown volume origin"):
        v.model_copy(update={"origin_A": None}).physical(3, 2, 4)


@pytest.mark.parametrize(
    "edit",
    [
        lambda r: r.update(views=()),
        lambda r: r["views"][1].update(acquisition=2),
        lambda r: r["views"][2].update(exclusion=None),
        lambda r: r["views"][0].update(section=1),
        lambda r: r["views"][0].update(tilt_order=1),
        lambda r: r["views"][1].update(prior_e_A2=1.0),
        lambda r: r["views"][1].update(nominal_deg=91),
        lambda r: r["views"][1].update(effective_deg=7),
        lambda r: r["views"][1]["frames"].update(count=4),
        lambda r: r["views"][0].update(motion_state="absent"),
        lambda r: r["views"][1].update(transform_state="unknown"),
        lambda r: r["assets"][1].update(path="a/../b"),
        lambda r: r["assets"][1].update(path="D:/evil"),
        lambda r: r.update(projection_ids=("v1", "v2")),
        lambda r: r.update(stack_ids=("v1", "v2")),
        lambda r: r.update(history=r["history"] * 2),
        lambda r: r.update(history=tuple(reversed(r["history"]))),
        lambda r: r.update(stage="resampled"),
        lambda r: r["frame"].update(angpix=4.0),
    ],
)
def test_reject_contradictions(edit):
    record, _ = fitted()
    obj = record.model_dump()
    edit(obj)
    with pytest.raises(ValueError):
        s.Member.model_validate(obj)


def test_tracks_reject_duplicate_pairs():
    member, _ = fitted()
    track = member.tracks[0]
    block = Block.pack(
        np.array([[0.0, 0.0, 1.0, 1.0, 0.5], [0.0, 0.0, 2.0, 3.0, 0.4]]),
        ("observation", "column"),
        "index,index,px,px,fraction",
    )
    with pytest.raises(ValueError, match="indices"):
        track.model_copy(update={"block": block.spec.id}).check(block)


def test_forbid_pin_cycles_and_conflated_identities():
    job = provenance()
    with pytest.raises(ValueError, match="self-reference"):
        s.Provenance.model_validate(
            {
                **job.model_dump(),
                "pins": (
                    dict(role="stack", revision=job.source.revision, sha256="7" * 64),
                ),
            }
        )
    with pytest.raises(ValueError, match="identity"):
        provenance(attempt="d" * 32)
