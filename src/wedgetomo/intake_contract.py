"""Source-specific checks for portable records from the two earlier intake profiles."""

from pathlib import PureWindowsPath
from typing import TYPE_CHECKING

from . import mdoc
from .geometry import require

if TYPE_CHECKING:
    from .science import Member

SERIALEM = "wedge.serialem-mdoc/1"
MEASURED = "wedge.measured/1"


def check(member: "Member") -> None:
    acq = member.acquisition
    if acq is None or acq.profile is None:
        return
    raw = acq.profile == SERIALEM
    ledger = member.views
    files = member.resources()
    n = len(ledger)
    require(
        n and member.axis_deg == acq.nominal_axis_deg and member.axis_deg is not None,
        "nominal acquisition axis mismatch",
    )
    require(
        {v.acquisition for v in ledger} == set(range(1, n + 1)),
        "source requires a complete acquisition permutation starting at one",
    )
    require(
        all(v.id == v.exposure and v.nominal_deg == v.effective_deg for v in ledger),
        "changed acquisition identity or tilt",
    )
    require(
        member.included == tuple(v.id for v in ledger if v.exclusion is None),
        "intake profile preserves section order",
    )
    require(
        member.window is None and member.gain is None,
        "legacy source does not specify a detector window or gain orientation",
    )
    movies = []
    for v in ledger:
        frames = v.frames
        if frames is None or not v.source_label or frames.movie not in files:
            raise ValueError("missing original movie evidence")
        require(files[frames.movie].kind == "movie", "incorrect movie role")
        require(
            frames.group_size == 1
            and frames.dose_e_A2 is None
            and v.motion is None
            and v.image is None
            and files[frames.movie].branch in ("unknown", "original"),
            "invalid original frame identity or processing",
        )
        movies.append(files[frames.movie].sha256)
        if acq.serialem:
            require(
                v.acquisition
                and v.id == f"v{v.acquisition:02}"
                and PureWindowsPath(v.source_label).name == v.source_label
                and ":" not in v.source_label
                and v.source_label.lower().endswith((".tiff", ".tif")),
                "invalid MDOC view identity or filename",
            )
            assert v.acquisition is not None
            mdoc.check_movie_name(v.source_label, v.acquisition, v.nominal_deg)
            if v.acquired_local is not None:
                require(
                    2000 <= int(v.acquired_local[:4]) < 2070
                    and len(v.acquired_local) == 19,
                    "unexpected SerialEM local timestamp",
                )
            require(
                v.dose_e_A2 is None or v.dose_e_A2 > 0,
                "MDOC zero dose denotes missing data",
            )
        if raw:
            require(
                frames.movie == f"movie-{v.section:04}.tif"
                and (v.prior_e_A2 is None or v.dose_e_A2 is not None)
                and v.acquired_local is not None
                and (v.dose_e_A2 is None or v.dose_evidence == acq.metadata)
                and v.plane_sha256 is None
                and v.projection_A is None,
                "inconsistent original SerialEM exposure",
            )
        else:
            require(
                v.plane_sha256 and (v.prior_e_A2 is None or v.dose_evidence),
                "missing measured plane or dose evidence",
            )
    if acq.serialem:
        require(
            len({v.source_label.casefold() for v in ledger if v.source_label}) == n,
            "duplicate MDOC movie basename",
        )
        require(
            len({v.acquired_local is None for v in ledger}) == 1,
            "incomplete MDOC timestamps",
        )
    require(len(set(movies)) == len(movies), "duplicate movie content")
    if raw:
        require(
            acq.serialem
            and n >= 2
            and acq.binning == 1
            and acq.prepared == acq.sampling
            and acq.sampling.origin in ("MDOC", "supplied")
            and acq.metadata == "source.mdoc"
            and (
                acq.sampling.evidence == acq.metadata
                if acq.sampling.origin == "MDOC"
                else acq.sampling.evidence is None
            )
            and member.stage == "acquisition"
            and not member.history
            and not member.fit
            and not member.gain
            and all(not v.focus and not v.motion for v in ledger)
            and len({(v.dose_e_A2 is None, v.prior_e_A2 is None) for v in ledger}) == 1,
            "inconsistent raw SerialEM source profile",
        )
        if "gain.mrc" in files:
            require(files["gain.mrc"].sha256 not in movies, "gain aliases movie")
        return
    require(
        member.stage in ("unaligned", "fitted", "resampled", "volume")
        and acq.binning.is_integer()
        and acq.sampling.evidence
        and acq.prepared.evidence,
        "inconsistent measured preparation",
    )
    pixels = member.aligned or member.stack
    require(
        pixels
        and files[pixels].sha256 not in movies
        and files[pixels].branch == "unweighted",
        "measured preparation requires distinct unweighted stack",
    )
    require(
        (member.aligned_ids or member.stack_ids) == tuple(v.id for v in ledger),
        "measured stack order disagrees with section identities",
    )
    applied = member.applied("unweighted")
    require(
        ("bin" in applied) == (acq.binning != 1)
        and (
            "motion" in applied or all(v.frames and v.frames.count == 1 for v in ledger)
        )
        and applied
        == tuple(
            op
            for op in ("gain", "motion", "bin", "resample", "alignment")
            if op in applied
        ),
        "inconsistent measured correction order or binning",
    )
    assert pixels
    sources = {*movies, files[pixels].sha256}
    for step in member.history:
        if step.branch == "volume":
            # Earlier measured readers add only a documented filter.
            require(
                step.operation == "filter"
                and step.state == "applied"
                and member.volume
                and member.volume.filter,
                "unsupported measured volume treatment",
            )
            continue
        require(
            step.branch == "all"
            and (
                step.state == "applied"
                or (
                    step.state == "estimated"
                    and step.operation == "alignment"
                    and member.fit
                )
            ),
            "unsupported measured treatment",
        )
        if step.operation in ("gain", "motion") and step.evidence is None:
            require(
                f"historical {step.operation} evidence role unavailable" in member.gaps,
                "missing measured correction evidence",
            )
        if step.operation == "gain" and step.evidence:
            gain = files[step.evidence]
            require(
                gain.kind == "gain" and gain.sha256 not in sources,
                "measured gain source mismatch",
            )
            sources.add(gain.sha256)
    if member.fit:
        fit = member.fit
        require(
            fit.model == "global-rigid-fixed-tilts"
            and fit.tracks
            and fit.transforms
            and fit.diagnostics
            and all(
                v.projection_A and (v.transform or member.unlocated) for v in ledger
            )
            and any(
                t.state == "estimated"
                and t.operation == "alignment"
                and t.model == fit.model
                and t.evidence == fit.transforms
                for t in member.history
            )
            and any(
                m.name == "mean residual" and m.unit == "nm" and m.method == fit.method
                for m in member.metrics
            ),
            "incomplete measured fit or diagnostics",
        )
    else:
        require(
            not member.aligned
            and not any(v.transform or v.projection_A for v in ledger),
            "measured alignment requires a fitted model",
        )
    for vol in (*member.associated, *((member.volume,) if member.volume else ())):
        target = next((v.transform.target for v in ledger if v.transform), member.frame)
        require(
            member.aligned
            and target
            and vol.shape_xyz[:2] == target.xy
            and vol.voxel_A == (target.angpix,) * 3
            and vol.axes_crs == (1, 2, 3)
            and vol.parents == (files[member.aligned].sha256,)
            and files[vol.asset].sha256 not in sources
            and vol.producer
            and vol.weighting,
            "measured associated volume grid or linkage mismatch",
        )
