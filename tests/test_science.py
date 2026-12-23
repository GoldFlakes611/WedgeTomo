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


def test_read_only_transferred_commands_and_settings():
    with pytest.raises(ValueError, match="private"):
        s.Setting(name="password", value="synthetic")
    with pytest.raises(ValueError, match="private"):
        s.Command(program="fit", arguments=("--api-key=hidden",))
    with pytest.raises(ValueError, match="machine"):
        s.Setting(name="argument", value=("-i", "/private/path"))
    with pytest.raises(ValueError, match="machine"):
        s.Command(program="fit", arguments=("--in=/nonexistent/absolute/path",))


def test_historical_edges_cannot_refer_to_current_or_future_revisions():
    original = provenance()
    current = provenance("1" * 32, "2" * 32)
    complete = {
        **current.model_dump(),
        "transferred_from": (original.source,),
        "upstream": (original.execution,),
        "upstream_pins": (original.pins,),
        "upstream_outputs": (original.outputs,),
    }
    s.Provenance.model_validate(complete)
    for invalid, expected in (
        ({"upstream_outputs": ()}, "incomplete"),
        ({"upstream_pins": (2 * original.pins,)}, "duplicate input role"),
        ({"upstream_outputs": (2 * original.outputs,)}, "duplicate output role"),
        (
            {
                "upstream_pins": (
                    (
                        original.pins[0].model_copy(
                            update={"revision": original.source.revision}
                        ),
                    ),
                )
            },
            "self-reference",
        ),
        (
            {
                "pins": (
                    current.pins[0].model_copy(
                        update={"revision": original.source.revision}
                    ),
                ),
                "upstream_pins": (
                    (
                        original.pins[0].model_copy(
                            update={"revision": current.source.revision}
                        ),
                    ),
                ),
            },
            "cycle",
        ),
        (
            {
                "upstream_pins": (
                    (original.pins[0].model_copy(update={"sha256": "6" * 64}),),
                )
            },
            "inconsistent input digests",
        ),
    ):
        with pytest.raises(ValueError, match=expected):
            s.Provenance.model_validate({**complete, **invalid})


def test_members_must_retain_raw_ledger_and_weighted_branches():
    original, _ = fitted()
    obj = original.model_dump()
    obj["assets"][0]["branch"] = "unweighted"
    obj["history"][-1].update(branch="all", state="applied")
    with pytest.raises(ValueError, match="unweighted branch"):
        s.Member.model_validate(obj)
    obj["history"][-1].update(branch="weighted")
    with pytest.raises(ValueError, match="separate weighted"):
        s.Member.model_validate(obj)
    weighted = resource("weighted", "stack").model_copy(update={"branch": "weighted"})
    obj.update(assets=(*obj["assets"], weighted))
    assert "dose" in s.Member.model_validate(obj).applied("weighted")
    assert "dose" not in s.Member.model_validate(obj).applied("unweighted")
    obj.update(
        stage="acquisition",
        stack=None,
        stack_ids=(),
        tracks=(),
        gain=None,
        assets=(),
        history=(),
    )
    for v in obj["views"]:
        v.update(
            transform=None,
            transform_state="absent",
            motion=None,
            motion_state="absent",
            focus=None,
            frames=None,
        )
    with pytest.raises(ValueError, match="movie ledger"):
        s.Member.model_validate(obj)
    obj["views"][0].update(frames=s.Frames(movie="orig", count=5))
    obj.update(assets=original.assets)
    with pytest.raises(ValueError, match="wrong movie asset"):
        s.Member.model_validate(obj)


@pytest.mark.parametrize(
    "key", ["accessToken", "REFRESH_TOKEN", "PrivateKey", "Authorization"]
)
def test_reject_nonportable_frozen_parameters(key):
    with pytest.raises(ValueError, match="private"):
        s.Setting(name=key, value="synthetic")
    with pytest.raises(ValueError, match="machine"):
        s.Command(program="fit", arguments=("--input=file:///nonexistent/demo",))


def test_volume_parent_is_the_actual_aligned_stack():
    member, _ = fitted()
    data = member.model_dump()
    aligned = resource("corrected", "aligned")
    volume = resource("map", "volume")
    data.update(
        stage="volume",
        aligned=aligned.role,
        aligned_ids=member.included,
        assets=(*member.assets, aligned, volume),
        history=(
            *member.history,
            s.Treatment(operation="alignment", state="applied", model="synthetic"),
        ),
        volume=dict(
            asset=volume.role,
            shape_xyz=(65, 64, 32),
            voxel_A=(2.5, 2.5, 2.5),
            origin_A=(-80, -78.75, -38.75),
            algorithm="test",
            filter=None,
            included=member.included,
            parents=(aligned.sha256,),
        ),
    )
    s.Member.model_validate(data)
    for parents in (
        (),
        (volume.sha256,),
        (member.assets[0].sha256,),
        (aligned.sha256, volume.sha256),
    ):
        with pytest.raises(ValueError, match="parent|input projection pixels"):
            s.Member.model_validate(
                {**data, "volume": {**data["volume"], "parents": parents}}
            )
    data.update(aligned=None, aligned_ids=(), assets=(*member.assets, volume))
    with pytest.raises(ValueError, match="aligned stack"):
        s.Member.model_validate(data)


def test_applied_weighted_alignment_needs_corresponding_pixels():
    member, _ = fitted()
    data = member.model_dump()
    data.update(
        history=(
            *member.history,
            s.Treatment(
                operation="alignment",
                state="applied",
                branch="weighted",
                model="missing",
            ),
        )
    )
    with pytest.raises(ValueError, match="weighted"):
        s.Member.model_validate(data)


def test_mask_density_range():
    from wedgetomo.maps import Density, Grid

    valid = Density(
        mrc_version=20141,
        grid=Grid(shape_xyz=(9, 7, 4), angpix=2.5),
        values="binary",
        minimum=0,
        maximum=1,
        sampling_source="header",
    )
    for bad in (
        {"minimum": 2.0, "maximum": -1.0},
        {"maximum": 1.25},
        {"minimum": 0.1},
        {"maximum": 2.5, "values": "soft"},
    ):
        with pytest.raises(ValueError):
            Density.model_validate({**valid.model_dump(), **bad})


def test_linked_volume_requires_all_included_view_parents():
    member, _ = fitted()
    data = member.model_dump()
    one, two = resource("first", "view"), resource("second", "view")
    data.update(
        stage="volume",
        stack=None,
        stack_ids=(),
        assets=(*member.assets[1:], one, two, resource("map", "volume")),
        volume=dict(
            asset="map",
            shape_xyz=(65, 64, 32),
            voxel_A=(2.5,) * 3,
            origin_A=None,
            algorithm=None,
            filter=None,
            included=member.included,
            parents=(one.sha256,),
        ),
    )
    data["views"][0]["image"] = one.role
    with pytest.raises(ValueError, match="missing projection pixels"):
        s.Member.model_validate(data)
    data["views"][1]["image"] = two.role
    with pytest.raises(ValueError, match="input projection pixels"):
        s.Member.model_validate(data)
    data["volume"]["parents"] = (one.sha256, two.sha256)
    s.Member.model_validate(data)


def test_slash_in_collection_names_and_exclusion_notes():
    for field in ("name", "reason", "reasons"):
        assert (
            s.Setting(name=field, value="ice / low contrast").value
            == "ice / low contrast"
        )
        for text in ("metadata /home/user/private", "path=/machine/project", "/"):
            with pytest.raises(ValueError, match="machine path"):
                s.Setting(name=field, value=text)
