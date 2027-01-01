"""Physical work of AreTomo2 1.1.2 operations delegated by RELION 5.1.1."""

from .geometry import require

PROFILE = "relion.aretomo2"
WBP = "relion.aretomo2-wbp"
PROFILES = frozenset((PROFILE, WBP))


def check_parent(parent: int, worker: int, actor: int, guardian: int) -> None:
    """AreTomo2 runs under the manager's private child alias in the actor session."""
    require(
        parent > 0 and parent not in (worker, actor, guardian),
        "expected a nested RELION alignment worker",
    )


def check_counts(
    symbols: dict[str, int], views: int, *, profile: str = PROFILE
) -> None:
    """Verify global matching and, for the coupled profile, one WBP volume."""
    require(profile in PROFILES, "unknown RELION GPU operation")
    require(
        type(views) is int and 21 <= views <= 31 and (profile != WBP or views == 31),
        "invalid AreTomo2 view count",
    )
    # AreTomo2 241c54d, CProcessThread::mAlign and mProjAlign. With default
    # axis refinement there are three calls, each doing two to ten passes.
    # CProjAlignMain::mDoAll visits every view except the zero-tilt seed.
    # At 512 square the 2048 target gives bin one. CCalcReproj::DoIt calls
    # GReproj::DoIt once per row, launching one back and one forward kernel.
    pairs = symbols.get("_Z10mGBackProjPfS_fiiS_", 0)
    passes, remainder = divmod(pairs, 512 * (views - 1))
    require(
        symbols.get("_Z14mGMediumFilterPfiiiS_") == views
        and symbols.get("_Z6mGCropP6float2iifS0_i") == views
        and symbols.get("_Z9mGForProjPfiffS_") == pairs
        and remainder == 0
        and 6 <= passes <= 30,
        "incomplete or mismatched AreTomo2 alignment for the requested views",
    )
    require(
        "_Z10mGEmbedCtfPfiffffS_" not in symbols
        and "_Z10mGForProjsPfS_iiS_" not in symbols
        and "_Z10mGDiffProjPfS_S_ii" not in symbols,
        "unexpected CTF fit or iterative reconstruction by AreTomo2",
    )
    # Recon::GBackProj has a different signature from ProjAlign::GReproj.
    weight = "_Z16mGWeightMeaProjsPfiiiS_"
    backproject = "_Z10mGBackProjPfS_iibfS_"
    if profile == PROFILE:
        require(
            weight not in symbols and backproject not in symbols,
            "unexpected reconstruction during AreTomo2 alignment",
        )
        return

    # CDoWbpRecon assigns one XZ slice per binned detector row, regardless
    # of output depth. CTomoWbp::DoIt weights, ramp-filters and backprojects
    # each sinogram. Each alignment pass also ramp-filters every input view.
    rows = 512 // 2
    require(
        symbols.get(weight) == symbols.get(backproject) == rows
        and symbols.get("_Z9mGRWeightP6float2i") == passes * views + rows,
        "incomplete AreTomo2 weighted backprojection after alignment",
    )
