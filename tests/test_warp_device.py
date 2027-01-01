"""CPU checks of Warp work counts. No profiler, worker or device is opened.

The count dictionaries are the relevant symbol counts from the named original
6D trials. Negative controls vary the requested operation or its input sizes.
"""

import pytest

from wedgetomo import cuda_events, gpu_record, profiles, warp_device
from wedgetomo.warp_device import Operation


def test_matrix_distinguishes_choices_sequential_steps_and_delegates():
    rows = {
        row.split("|")[1].strip(" `"): row.split("|")[2]
        for row in profiles.matrix().splitlines()
        if row.startswith("| `warp.")
    }
    assert "fs_motion or fs_ctf or fs_motion_and_ctf" in rows["warp.film"]
    assert rows["warp.film"].count("WarpWorker2") == 1
    two = rows["warp.tilt-ctf"]
    assert two.count("WarpWorker2") == 2
    assert two.index("fs_ctf") < two.index("then") < two.index("ts_ctf")
    for key in ("warp.etomo-fiducials", "warp.etomo-patches"):
        assert "IMOD Etomo 5.1.12 (CPU)" in rows[key]
    assert "AreTomo3 2.2.2 (CUDA)" in rows["warp.aretomo3"]


def test_shared_reservation_uses_concurrent_allocations():
    # A planning example in abstract units. At equal times the earlier
    # process's allocation is charged until its release has been applied.
    worker = [(1, 1, 8), (3, 2, 8)]
    assert cuda_events._joint_peak(worker, [(2, 1, 4), (4, 2, 4)]) == 12
    assert cuda_events._joint_peak(worker, [(3, 1, 4), (4, 2, 4)]) == 12
    assert cuda_events._joint_peak(worker, [(4, 1, 4), (5, 2, 4)]) == 8


def test_warp_gpu_roles_are_separate_for_each_step():
    files = {
        cuda_events.TRACE,
        cuda_events.REPORT,
        *cuda_events.artifacts("warp.motion", 1),
        *cuda_events.artifacts("warp.motion", 2),
        *cuda_events.artifacts("warp.ctf", 1),
        *cuda_events.artifacts("warp.reconstruct", 1),
        warp_device.delegated_trace_name(1),
    }
    assert len(warp_device.PROFILES) == 9
    accepted = gpu_record.Report.model_json_schema()["properties"]["profile"]["enum"]
    for profile, step in warp_device.STEPS:
        assert profile in accepted
        report, trace = cuda_events.artifacts(profile, step)
        assert report.endswith("-gpu.json") and trace.endswith("-kernels.cuda.gz")
        assert not {report, trace} & files
        files.update([report, trace])
        with pytest.raises(ValueError, match="step"):
            cuda_events.artifacts(profile, 3 if profile == "warp.tilt-ctf" else 2)
    with pytest.raises(ValueError, match="step"):
        warp_device.delegated_trace_name(2)


def test_plan_checks_each_native_frame_count_and_retained_subset():
    op = Operation(verb="fs_motion", frames=(7,), retained=(5,))
    op.check("warp.film", 1, 1)
    assert Operation.model_validate_json(op.model_dump_json()) == op
    Operation(verb="fs_motion", frames=(7,)).check("warp.film", 1, 1)
    Operation(verb="fs_ctf", frames=(1,) * 9).check("warp.tilt-ctf", 1, 9)
    Operation(verb="ts_ctf", auto_hand=True).check("warp.tilt-ctf", 2, 9)
    Operation(verb="ts_stack", input_views=31).check("warp.stack", 1, 30)


@pytest.mark.parametrize(
    "settings,profile,step,count",
    [
        (dict(verb="fs_ctf", frames=(1,)), "warp.tilt-ctf", 1, 9),
        (dict(verb="ts_ctf"), "warp.tilt-ctf", 1, 9),
        (dict(verb="fs_ctf", frames=(1,) * 9), "warp.tilt-ctf", 2, 9),
        (dict(verb="fs_ctf", frames=(1,), retained=(1,)), "warp.film", 1, 1),
        (dict(verb="fs_motion", frames=(7,), retained=(8,)), "warp.film", 1, 1),
        (dict(verb="fs_motion", frames=(5, 7), retained=(6, 6)), "warp.film", 1, 2),
        (dict(verb="fs_motion", frames=(True,)), "warp.film", 1, 1),
        (dict(verb="fs_motion", frames=(7,), use_sum=True), "warp.film", 1, 1),
        (dict(verb="fs_export_micrographs", frames=(7,)), "warp.export", 1, 1),
        (dict(verb="ts_autolevel", frames=(1,)), "warp.level", 1, 1),
        (dict(verb="ts_stack", input_views=30), "warp.stack", 1, 31),
        (dict(verb="ts_aretomo3", auto_hand=True), "warp.aretomo3", 1, 31),
        (dict(verb="ts_etomo_patches"), "warp.etomo-fiducials", 1, 31),
        (dict(verb="ts_reconstruct"), "warp.tomogram", 1, 31),
        (dict(verb="ts_reconstruct", split="both", tiles=1), "warp.tomogram", 1, 31),
        (dict(verb="ts_stack", split="frames"), "warp.stack", 1, 31),
        (dict(verb="ts_stack"), "warp.stack", 1, 0),
    ],
)
def test_inconsistent_requests(settings, profile, step, count):
    with pytest.raises(ValueError):
        Operation(**settings).check(profile, step, count)


def test_motion_uses_all_frames_before_export_skips():
    # dose1, seven fit inputs and five outputs.
    counts = {
        "_ZN4gtom17ExtractManyKernelIfEEvPT_S2_4int3S3_mPS3_b": 7,
        "_Z21ShiftGetAverageKernelP6float2S0_S0_S0_jjjj": 90,
        "_Z18ShiftGetGradKernelP6float2S0_S0_jjS0_S0_": 91,
        "_Z18ShiftGetDiffKernelP6float2S0_S0_jjS0_Pf": 92,
        "_ZN4gtom10WarpKernelEyPf4int2S1_yy": 5,
        "_ZN4gtom17CTFSimulateKernelILb0ELb0EEEvPfP6float2S1_iPNS_13CTFParamsLeanE": 5,
    }

    def check(frames, retained):
        op = Operation(verb="fs_motion", frames=(frames,), retained=(retained,))
        warp_device._movie(counts, op, 1)

    check(7, 5)
    for wrong in ((5, 5), (7, 6)):
        with pytest.raises(ValueError, match="per-frame"):
            check(*wrong)


def test_reexport_does_not_fit_motion_again():
    # export8, re-export of the same seven inputs at 2x.
    counts = {
        "_ZN4gtom13FFTCropKernelI6float2EEvPT_S3_4int3S4_": 7,
        "_ZN4gtom10WarpKernelEyPf4int2S1_yy": 7,
        "_ZN4gtom17CTFSimulateKernelILb0ELb0EEEvPfP6float2S1_iPNS_13CTFParamsLeanE": 7,
    }
    options = dict(verb="fs_export_micrographs", frames=(7,), retained=(7,))
    warp_device._movie(counts, Operation(**options, resampled=True), 1)
    with pytest.raises(ValueError, match="resampling"):
        warp_device._movie(counts, Operation(**options), 1)
    with pytest.raises(ValueError, match="per-frame"):
        warp_device._movie(
            counts, Operation(verb="fs_motion", frames=(7,), retained=(7,)), 1
        )


def test_tilt_ctf_counts_both_auto_hand_passes():
    # tilt-tsflip-auto, nine input projections.
    counts = {
        "_ZN4gtom17ExtractManyKernelIfEEvPT_S2_4int3S3_mPS3_b": 18,
        "_ZN4gtom34CTFRotationalAverageToTargetKernelIfEEvPT_P6float2PfS5_jjtttPNS_13CTFParamsLeanENS_7tfloat2ES8_S8_S8_S8_": 98,
        "_ZN4gtom19Cart2PolarFFTKernelILb0EEEvPyPf4int2S3_j": 2,
        "_Z22ScaleNormCorrSumKernelP6float2PfS1_S1_PN4gtom13CTFParamsLeanES1_j": 1402,
    }
    warp_device._fit(counts, 2, 9)
    with pytest.raises(ValueError, match="optical fit"):
        warp_device._fit(counts, 1, 9)
    with pytest.raises(ValueError, match="extraction"):
        warp_device._fit(counts, 2, 10)


def test_alignment_child_has_independent_matching_work():
    # wat3, 31 thumbnails and a separate AreTomo3 process.
    stack = {"_ZN4gtom14PadValueKernelIfEEvPT_S2_4int3S3_S3_S1_j": 31}
    child = {
        "_Z14mGMediumFilterPfiiiS_": 31,
        "_Z10mGBackProjPfS_fiiS_": 15360,
        "_Z9mGForProjPfiffS_": 15360,
    }
    op = Operation(verb="ts_aretomo3", match_height=512)
    warp_device._stack(stack, op, 31)
    warp_device._child(child, op, 31)
    with pytest.raises(ValueError, match="AreTomo3"):
        warp_device._child(stack, op, 31)
    with pytest.raises(ValueError, match="AreTomo3"):
        warp_device._child(child, op, 32)
    with pytest.raises(ValueError, match="stack preparation"):
        warp_device._stack(child, op, 31)


def test_level_uses_preparation_and_pair_optimization():
    # level8. 288 evaluations on 15 relevant tilts give 4032 adjacent pairs.
    counts = {
        "_ZN4gtom13FFTCropKernelI6float2EEvPT_S3_4int3S4_": 31,
        "_ZN4gtom18PadClampSoftKernelIfEEvPT_S2_4int3S3_S3_ij": 31,
        "_ZN4gtom22BandpassNonCubicKernelEP6float2S1_4int3fff": 4351,
        "_ZN4gtom14PadValueKernelIfEEvPT_S2_4int3S3_S3_S1_j": 31,
        "_ZN4gtom17ExtractManyKernelIfEEvPT_S2_4int3S3_mPS3_b": 4320,
        "_ZN4gtom18ShiftFourierKernelILi2ELb0EEEvP6float2S2_4int3PNS_7tfloat3E": 4320,
        "_ZN4gtom24NormMeanStdDevMonoKernelILb0EEEvPfS1_PNS_7tfloat2Em": 4320,
        "_ZN4gtom19SumMonolithicKernelIfEEvPT_S2_i": 4032,
    }
    warp_device._stack(counts, Operation(verb="ts_autolevel", resampled=True), 31)
    with pytest.raises(ValueError, match="unexpected processing"):
        warp_device._stack(counts, Operation(verb="ts_stack", resampled=True), 31)


# Selected counts in order from the original tomo1, tinvert, tnonorm, tbin2,
# ttile32, tframes, ttilts, tdeconv, tfrmdec and ttltdec trials.
_TOMO = (
    "_ZN4gtom28ExtractManyMultisourceKernelIfEEvPPT_S2_4int3S4_mPS4_j",
    "_ZN4gtom18ShiftFourierKernelILi2ELb0EEEvP6float2S2_4int3PNS_7tfloat3E",
    "_ZN4gtom17CTFSimulateKernelILb0ELb0EEEvPfP6float2S1_iPNS_13CTFParamsLeanE",
    "_ZN4gtom23Backproject3DtoNDKernelILj2ELb0ELb0EEEvP6float2PfjS2_S3_jmPN3glm7tmat3x3IfLNS4_9precisionE0EEEPiNS4_7tmat2x2IfLS6_0EEEfji",
    "_ZN4gtom18ShiftFourierKernelILi3ELb0EEEvP6float2S2_4int3PNS_7tfloat3E",
    "_ZN4gtom21CorrectGriddingKernelEPfii",
    "_ZN4gtom22BandpassNonCubicKernelEP6float2S1_4int3fff",
    "_ZN4gtom24NormMeanStdDevMonoKernelILb0EEEvPfS1_PNS_7tfloat2Em",
    "_ZN4gtom22MultiplyByScalarKernelIfEEvPT_S2_mS1_",
    "_ZN4gtom22MultiplyByScalarKernelIfEEvPT_S2_S2_m",
    "_ZN4gtom13FFTCropKernelI6float2EEvPT_S3_4int3S4_",
    "_Z19DeconvolveCTFKernelP6float2S0_4int3N4gtom13CTFParamsLeanEfff",
)


@pytest.mark.parametrize(
    "opts,actual",
    [
        ({}, (128, 128, 256, 256, 128, 128, 31, 31, 287, 0, 0, 0)),
        (dict(invert=True), (128, 128, 256, 256, 128, 128, 31, 31, 318, 0, 0, 0)),
        (dict(normalize=False), (128, 128, 256, 256, 128, 128, 0, 0, 256, 0, 0, 0)),
        (
            dict(tiles=16, resampled=True),
            (16, 16, 32, 32, 16, 16, 31, 31, 94, 0, 31, 0),
        ),
        (dict(tiles=1024), (1024, 1024, 2048, 2048, 1024, 1024, 31, 31, 2079, 0, 0, 0)),
        (dict(split="frames"), (384, 384, 514, 770, 385, 385, 93, 93, 863, 0, 0, 0)),
        (dict(split="tilts"), (128, 128, 258, 770, 385, 385, 31, 31, 545, 768, 0, 0)),
        (dict(deconvolve=True), (128, 128, 256, 256, 128, 128, 31, 31, 287, 0, 0, 1)),
        (
            dict(split="frames", deconvolve=True),
            (384, 384, 514, 770, 385, 385, 93, 93, 863, 0, 0, 3),
        ),
        (
            dict(split="tilts", deconvolve=True),
            (128, 128, 258, 770, 385, 385, 31, 31, 545, 768, 0, 3),
        ),
    ],
)
def test_tomogram_branches(opts, actual):
    counts = dict(zip(_TOMO, actual, strict=True))
    base = dict(verb="ts_reconstruct", tiles=128, invert=False) | opts
    op = Operation(**base)
    op.check("warp.tomogram", 1, 31)
    warp_device._tomogram(counts, op, 31)
    for wrong in (
        dict(normalize=not op.normalize),
        dict(invert=not op.invert),
        dict(deconvolve=not op.deconvolve),
        dict(split="tilts" if op.split == "frames" else "frames"),
        dict(tiles=op.tiles + 1),
        dict(resampled=not op.resampled),
    ):
        with pytest.raises(ValueError):
            warp_device._tomogram(counts, Operation(**(base | wrong)), 31)
