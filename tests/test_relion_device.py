"""CPU checks using measured kernel counts, without a driver or profiler.

The counts are the relevant entries in activity[pid].symbols from the named
evidence/stage-6/6E/align-runs/<run>/manager-result.json controls.
"""

from io import BytesIO

import pytest

from wedgetomo import cuda_events, gpu_record, profiles, relion_device


@pytest.mark.parametrize(
    "key,stem",
    [
        ("relion.aretomo2", "relion-aretomo2"),
        ("relion.aretomo2-wbp", "relion-aretomo2-wbp"),
    ],
)
def test_one_report_and_trace_for_the_alignment_delegate(key, stem):
    profile = profiles.get(key)
    assert profile.hardware == profiles.GPU and key in profiles.LOCAL_GPU
    assert profile.binaries[0].name == "relion_align_tiltseries"
    assert (profile.producer, profile.worker_version) == ("AreTomo2", "1.1.2")
    assert profile.products[-2:] == cuda_events.artifacts(key, 1)
    assert key in gpu_record.Report.model_json_schema()["properties"]["profile"]["enum"]
    assert cuda_events.artifacts(key, 1) == (
        stem + "-gpu.json",
        stem + "-kernels.cuda.gz",
    )
    for other_key, step in ((key, 2), ("relion.imod-patches", 1)):
        with pytest.raises(ValueError, match="step"):
            cuda_events.artifacts(other_key, step)
    with pytest.raises(ValueError, match="Field required"):
        gpu_record.verify({}, BytesIO(), 31, None, profile=key)


def test_independent_control_does_not_establish_delegation():
    # cgbal1, measured parent, worker, session leader and guardian PIDs in
    # manager-result.json and independent-result.json, respectively.
    relion_device.check_parent(392744, 392746, 392741, 392738)
    with pytest.raises(ValueError, match="nested"):
        relion_device.check_parent(394705, 394709, 394709, 394705)


@pytest.mark.parametrize(
    "views,pairs",
    [
        pytest.param(21, 61440, id="cgshort1"),
        pytest.param(31, 92160, id="cgbal1"),
    ],
)
def test_alignment_requires_per_view_matching_on_the_requested_grid(views, pairs):
    # Both 512-square controls made six complete passes on the nonseed views.
    counts = {
        "_Z10mGBackProjPfS_fiiS_": pairs,
        "_Z14mGMediumFilterPfiiiS_": views,
        "_Z6mGCropP6float2iifS0_i": views,
        "_Z9mGForProjPfiffS_": pairs,
    }
    relion_device.check_counts(counts, views)
    with pytest.raises(ValueError, match="AreTomo2 alignment"):
        relion_device.check_counts(counts, views + 1 if views == 21 else views - 1)
    with pytest.raises(ValueError, match="view count|weighted backprojection"):
        relion_device.check_counts(counts, views, profile=relion_device.WBP)


def test_smaller_grid_does_not_establish_requested_work():
    # cga1, 21 views measured at 160 square cannot establish 512-square work.
    small = {
        "_Z10mGBackProjPfS_fiiS_": 19200,
        "_Z14mGMediumFilterPfiiiS_": 21,
        "_Z6mGCropP6float2iifS0_i": 21,
        "_Z9mGForProjPfiffS_": 19200,
    }
    with pytest.raises(ValueError, match="AreTomo2 alignment"):
        relion_device.check_counts(small, 21)


def test_reconstruction_is_distinct_from_alignment_only():
    # cgw1 and cgw2, WBP at bin 2 after six matching passes.
    counts = {
        "_Z10mGBackProjPfS_fiiS_": 92160,
        "_Z10mGBackProjPfS_iibfS_": 256,
        "_Z14mGMediumFilterPfiiiS_": 31,
        "_Z16mGWeightMeaProjsPfiiiS_": 256,
        "_Z6mGCropP6float2iifS0_i": 31,
        "_Z9mGForProjPfiffS_": 92160,
        "_Z9mGRWeightP6float2i": 442,
    }
    relion_device.check_counts(counts, 31, profile=relion_device.WBP)
    with pytest.raises(ValueError, match="unexpected reconstruction"):
        relion_device.check_counts(counts, 31)
    with pytest.raises(ValueError, match="view count"):
        relion_device.check_counts(counts, 25, profile=relion_device.WBP)


@pytest.mark.parametrize("profile", [relion_device.PROFILE, relion_device.WBP])
def test_alignment_excludes_ctf_estimation(profile):
    # cgt1, the estimated CTF was embedded in each view's diagnostic spectrum.
    counts = {
        "_Z10mGBackProjPfS_fiiS_": 92160,
        "_Z10mGEmbedCtfPfiffffS_": 31,
        "_Z14mGMediumFilterPfiiiS_": 31,
        "_Z6mGCropP6float2iifS0_i": 31,
        "_Z9mGForProjPfiffS_": 92160,
    }
    with pytest.raises(ValueError, match="CTF fit"):
        relion_device.check_counts(counts, 31, profile=profile)
