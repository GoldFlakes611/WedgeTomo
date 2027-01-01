"""Physical work expected from the pinned, single-queue Warp operations.

These checks consume the native profiler's symbol counts. They establish which
GPU work ran. The product readers separately establish units, signs, projected
geometry, numerical results, and the association with each input.
"""

from typing import Literal

from pydantic import PositiveInt

from .geometry import require
from .measured import Record as Schema
from .storage import Record

DELEGATED = "warp.aretomo3"
# A step has one WarpWorker2 process, even when that process serves many items.
STEPS = {
    ("warp.film", 1): ("fs_motion", "fs_ctf", "fs_motion_and_ctf"),
    ("warp.export", 1): ("fs_export_micrographs",),
    ("warp.stack", 1): ("ts_stack",),
    ("warp.level", 1): ("ts_autolevel",),
    ("warp.tilt-ctf", 1): ("fs_ctf",),
    ("warp.tilt-ctf", 2): ("ts_ctf",),
    ("warp.etomo-patches", 1): ("ts_etomo_patches",),
    ("warp.etomo-fiducials", 1): ("ts_etomo_fiducials",),
    (DELEGATED, 1): ("ts_aretomo3",),
    ("warp.tomogram", 1): ("ts_reconstruct",),
}
PROFILES = frozenset(profile for profile, _ in STEPS)


def delegated_trace_name(step: int) -> str:
    require(step == 1, "unexpected delegated GPU step")
    return "warp-aretomo3-child-kernels.cuda.gz"


class Operation(Schema):
    """Expected work derived from the input and the effective plan for this step."""

    verb: str
    frames: tuple[PositiveInt, ...] = ()
    retained: tuple[PositiveInt, ...] = ()
    input_views: PositiveInt | None = None
    resampled: bool = False
    use_sum: bool = False
    auto_hand: bool = False
    match_height: PositiveInt = 512
    tiles: PositiveInt | None = None
    split: Literal["none", "frames", "tilts"] = "none"
    normalize: bool = True
    invert: bool = True
    deconvolve: bool = False

    def check(self, profile: str, step: int, count: int) -> None:
        require(
            type(count) is int
            and count > 0
            and self.verb in STEPS.get((profile, step), ())
            and (not self.auto_hand or self.verb == "ts_ctf")
            and (not self.use_sum or self.verb in ("fs_ctf", "fs_motion_and_ctf"))
            and (self.match_height == 512 or profile == DELEGATED),
            "unexpected Warp GPU operation or input count",
        )
        if self.input_views is not None:
            require(
                self.input_views >= count
                and (
                    self.input_views == count
                    or self.verb
                    in (
                        "ts_stack",
                        "ts_etomo_patches",
                        "ts_etomo_fiducials",
                        "ts_aretomo3",
                    )
                )
                and self.verb.startswith("ts_"),
                "invalid preselection Warp tilt count",
            )
        if self.verb == "ts_reconstruct":
            require(self.tiles is not None, "missing Warp reconstruction grid")
        else:
            require(
                self.tiles is None
                and self.split == "none"
                and self.normalize
                and self.invert
                and not self.deconvolve,
                "unexpected Warp reconstruction settings",
            )
        if self.verb.startswith("fs_"):
            require(
                len(self.frames) == count
                and (self.verb != "fs_export_micrographs" or self.retained)
                and (self.verb != "fs_ctf" or not self.retained),
                "missing or inconsistent native frame counts",
            )
            if self.retained:
                require(
                    len(self.retained) == count
                    and all(
                        n <= m for n, m in zip(self.retained, self.frames, strict=True)
                    ),
                    "retained frame counts disagree with the native films",
                )
        else:
            require(
                not self.frames and not self.retained, "unexpected movie frame counts"
            )


def _movie(s: dict[str, int], op: Operation, count: int) -> None:
    motion = op.verb in ("fs_motion", "fs_motion_and_ctf")
    fit = op.verb in ("fs_ctf", "fs_motion_and_ctf")
    exported = sum(op.retained)
    frames = sum(op.frames)
    fit_frames = (count if op.use_sum else frames) if fit else 0
    # ProcessMovement and ProcessCTF extract all input frames independently.
    # ExportMovie warps and constructs the dose array only for retained frames.
    require(
        s.get("_ZN4gtom17ExtractManyKernelIfEEvPT_S2_4int3S3_mPS3_b", 0)
        == (frames if motion else 0) + fit_frames
        and s.get("_ZN4gtom10WarpKernelEyPf4int2S1_yy", 0)
        == s.get(
            "_ZN4gtom17CTFSimulateKernelILb0ELb0EEEvPfP6float2S1_iPNS_13CTFParamsLeanE",
            0,
        )
        == exported,
        "missing per-frame extraction, Warp correction or dose activity",
    )
    shifts = (
        s.get("_Z21ShiftGetAverageKernelP6float2S0_S0_S0_jjjj", 0),
        s.get("_Z18ShiftGetDiffKernelP6float2S0_S0_jjS0_Pf", 0),
        s.get("_Z18ShiftGetGradKernelP6float2S0_S0_jjS0_S0_", 0),
    )
    require(
        min(shifts) >= count if motion else max(shifts) == 0,
        "missing or unexpected Warp motion fit",
    )
    _fit(s, count if fit else 0, 0)
    if op.verb == "fs_export_micrographs":
        _sampling(s, frames, op.resampled)


def _fit(s: dict[str, int], passes: int, views: int) -> None:
    polar = s.get("_ZN4gtom19Cart2PolarFFTKernelILb0EEEvPyPf4int2S3_j", 0)
    rings = s.get(
        "_ZN4gtom34CTFRotationalAverageToTargetKernelIfEEvPT_P6float2PfS5_jjtttPNS_13CTFParamsLeanENS_7tfloat2ES8_S8_S8_S8_",
        0,
    )
    comparisons = s.get(
        "_Z22ScaleNormCorrSumKernelP6float2PfS1_S1_PN4gtom13CTFParamsLeanES1_j", 0
    )
    require(
        polar == passes
        and (comparisons >= passes if passes else comparisons == 0)
        and (rings >= passes * views if views else rings == 3 * passes),
        "missing or unexpected Warp optical fit",
    )
    if views:
        require(
            s.get("_ZN4gtom17ExtractManyKernelIfEEvPT_S2_4int3S3_mPS3_b")
            == passes * views,
            "incomplete simultaneous tilt-series CTF extraction",
        )


def _sampling(s: dict[str, int], inputs: int, resampled: bool) -> None:
    require(
        s.get("_ZN4gtom13FFTCropKernelI6float2EEvPT_S3_4int3S4_", 0)
        == (inputs if resampled else 0),
        "Warp Fourier resampling differs from requested sampling",
    )


def _stack(s: dict[str, int], op: Operation, views: int) -> None:
    # For native sampling only the per-view padding is credited to Warp.
    # No alignment by a delegated engine is inferred from those kernels.
    # LoadMovieData sees all XML rows. StackTilts subsequently selects
    # UseTilt for both output planes and the padded thumbnail centres.
    _sampling(s, op.input_views or views, op.resampled)
    require(
        s.get("_ZN4gtom14PadValueKernelIfEEvPT_S2_4int3S3_S3_S1_j") == views,
        "missing Warp per-view stack preparation",
    )
    extracted = s.get("_ZN4gtom17ExtractManyKernelIfEEvPT_S2_4int3S3_mPS3_b", 0)
    if op.verb == "ts_autolevel":
        # AutoLevel optimizes only the |angle| < 30 degree subset. Each
        # objective evaluation reduces one fewer pair than it extracts views.
        pairs = s.get("_ZN4gtom19SumMonolithicKernelIfEEvPT_S2_i", 0)
        evaluations = extracted - pairs
        require(
            s.get("_ZN4gtom18PadClampSoftKernelIfEEvPT_S2_4int3S3_S3_ij") == views
            and s.get("_ZN4gtom22BandpassNonCubicKernelEP6float2S1_4int3fff")
            == views + extracted
            and s.get(
                "_ZN4gtom18ShiftFourierKernelILi2ELb0EEEvP6float2S2_4int3PNS_7tfloat3E"
            )
            == s.get("_ZN4gtom24NormMeanStdDevMonoKernelILb0EEEvPfS1_PNS_7tfloat2Em")
            == extracted
            and evaluations > 0
            and extracted % evaluations == 0
            and 2 <= extracted // evaluations <= views,
            "missing Warp level optimization",
        )
    else:
        require(extracted == 0, "unexpected processing during stack preparation")


def _child(s: dict[str, int], op: Operation, views: int) -> None:
    # The Warp wrapper requests alignment only. Projection matching is distinct
    # from the worker's stack preparation and from the native WBP route.
    require(
        views > 1
        and s.get("_Z14mGMediumFilterPfiiiS_") == views
        and s.get("_Z9mGForProjPfiffS_", 0)
        == s.get("_Z10mGBackProjPfS_fiiS_", 0)
        >= op.match_height * (views - 1)
        and not any(name.startswith("_ZN4gtom") for name in s),
        "incomplete delegated AreTomo3 alignment",
    )


def _tomogram(s: dict[str, int], op: Operation, views: int) -> None:
    """Check ReconstructFull for every requested tile and half-volume."""
    assert op.tiles is not None
    tiles = op.tiles
    halves = op.split != "none"
    volumes = 3 if halves else 1
    inputs = 3 if op.split == "frames" else 1
    reconstructions = volumes * tiles + int(halves)

    def calls(prefix: str) -> int:
        return sum(n for name, n in s.items() if name.startswith(prefix))

    # Odd/even tilt inputs reuse full-series FFTs. Frame halves require
    # independent loading, conditioning, extraction and CTF simulation.
    # Both modes also form the 3D CTF at the volume centre.
    _sampling(s, inputs * views, op.resampled)
    require(
        calls("_ZN4gtom28ExtractManyMultisourceKernel") == inputs * tiles
        and calls("_ZN4gtom18ShiftFourierKernelILi2") == inputs * tiles
        and calls("_ZN4gtom17CTFSimulateKernelILb0ELb0")
        == (1 + inputs) * tiles + 2 * halves
        and calls("_ZN4gtom23Backproject3DtoNDKernelILj2") == 2 * reconstructions
        and calls("_ZN4gtom18ShiftFourierKernelILi3") == reconstructions
        and calls("_ZN4gtom21CorrectGriddingKernel") == reconstructions
        and s.get("_ZN4gtom22MultiplyByScalarKernelIfEEvPT_S2_S2_m", 0)
        == (6 * tiles if op.split == "tilts" else 0),
        "incomplete Warp tomogram extraction, CTF, projection or reconstruction",
    )
    # One scale for each extracted image stack and each reconstruction.
    # The centre CTF also needs an additional scale. Conditioning adds one
    # scale per input for each of resampling, normalization and inversion.
    # Multipliers are not in the trace. Contrast sign needs a product check.
    scales = inputs * tiles + reconstructions + int(halves)
    scales += inputs * views * (op.resampled + op.normalize + op.invert)
    require(
        calls("_ZN4gtom22BandpassNonCubicKernel")
        == calls("_ZN4gtom24NormMeanStdDevMonoKernel")
        == views * inputs * op.normalize
        and s.get("_ZN4gtom22MultiplyByScalarKernelIfEEvPT_S2_mS1_", 0) == scales,
        "Warp tomogram conditioning differs from the requested options",
    )
    # The full Fourier transforms and optional voxel trimming run on CPU.
    # Deconvolution itself runs on GPU once per volume, including both halves.
    require(
        s.get("_Z19DeconvolveCTFKernelP6float2S0_4int3N4gtom13CTFParamsLeanEfff", 0)
        == (volumes if op.deconvolve else 0),
        "missing or unexpected Warp volume deconvolution",
    )


def verify(
    details: Record,
    profile: str,
    step: int,
    count: int,
    operation: Operation,
    delegated: Record | None = None,
) -> None:
    """Check the separate, attributed worker traces against the requested work."""
    operation.check(profile, step, count)
    s = details["symbols"]
    require(
        details["final_flush"] is True
        and (delegated is not None) == (profile == DELEGATED)
        and "_Z9mGForProjPfiffS_" not in s
        and "_Z10mGBackProjPfS_fiiS_" not in s,
        "missing or misassigned native GPU work",
    )
    if operation.verb.startswith("fs_"):
        _movie(s, operation, count)
    elif operation.verb == "ts_ctf":
        _fit(s, 2 if operation.auto_hand else 1, count)
    elif operation.verb == "ts_reconstruct":
        _tomogram(s, operation, count)
    else:
        _stack(s, operation, count)
    if delegated is not None:
        require(delegated["final_flush"] is True, "missing AreTomo3 profiler flush")
        _child(delegated["symbols"], operation, count)
