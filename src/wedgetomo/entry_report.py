"""Scientific entry decisions. Engine-specific preflight still owns execution."""

from typing import Literal

from . import entry, science
from .measured import Record


class Blocked(Record):
    operation: str
    reason: str


class Report(Record):
    format: Literal["wedge.entry-report/1"] = "wedge.entry-report/1"
    status: Literal["incomplete", "contradictory", "verified", "unavailable"]
    series: str | None = None
    submitted: entry.Request | None = None
    stage: str | None = None
    selected: tuple[str, ...] = ()
    views: tuple[science.Exposure, ...] = ()
    applied: tuple[str, ...] = ()
    estimated: tuple[str, ...] = ()
    eligible: tuple[str, ...] = ()
    blocked: tuple[Blocked, ...] = ()
    missing: tuple[str, ...] = ()
    issues: tuple[str, ...] = ()
    history: tuple[science.Treatment, ...] = ()
    volume: science.Volume | None = None
    fit: science.Fit | None = None
    optics: science.Optics | None = None
    tracks: tuple[science.Tracks, ...] = ()
    metrics: tuple[science.Metric, ...] = ()
    native_profile: str | None = None
    scope: Literal["scientific-entry-only"] = "scientific-entry-only"


def assess(member: science.Member) -> Report:
    """Separate historical treatment, estimates and future operations."""
    applied = member.applied("unweighted")
    estimated = tuple(t.operation for t in member.history if t.state == "estimated")
    eligible = []
    blocked = []

    def refuse(operation: str, reason: str) -> None:
        blocked.append(Blocked(operation=operation, reason=reason))

    if member.stage == "movies":
        if member.gain is None:
            refuse("motion", "Supply a matching gain and its orientation.")
        elif any(
            not v.frames
            or (v.frames.uniform_e_A2 is None and v.frames.dose_e_A2 is None)
            for v in member.views
            if not v.exclusion
        ):
            refuse("motion", "Supply frame doses for all selected movies.")
        else:
            eligible.append("motion")
    elif member.stage == "views":
        eligible.append("assemble")
        if "ctf" in estimated:
            refuse(
                "apply-ctf",
                "The estimates alone do not specify correction geometry or hand.",
            )
        elif any(v.dose_e_A2 is None for v in member.views if not v.exclusion):
            refuse(
                "estimate-ctf", "Supply the exposure in e⁻/Å² for each selected view."
            )
        elif None not in (
            member.optics.voltage_kV,
            member.optics.cs_mm,
            member.optics.amplitude_contrast,
        ):
            eligible.append("estimate-ctf")
        else:
            refuse(
                "estimate-ctf",
                "Supply voltage, spherical aberration and amplitude contrast.",
            )
        refuse("motion", "Use original movies to fit motion again.")
    elif member.stage == "unaligned":
        eligible.append("fit")
        refuse("reconstruct", "Fit or import a source-bound alignment first.")
    elif member.stage == "fitted":
        eligible.append("apply-geometry")
        refuse("fit", "Select the original unaligned stack for a new fit.")
    elif member.stage == "resampled":
        if "ctf" in applied:
            refuse(
                "reconstruct",
                "The available linear profiles require projections without CTF correction.",
            )
        elif any(
            v.transform and v.transform.local for v in member.views if not v.exclusion
        ):
            refuse(
                "reconstruct",
                "A local mapping is retained. The fixed global profiles cannot consume it.",
            )
        else:
            eligible.append("reconstruct")
        refuse("apply-geometry", "Alignment is already applied to the stored samples.")
        refuse(
            "fit", "Supply original unaligned pixels. Inversion cannot restore them."
        )
    elif member.stage == "volume":
        eligible.append("inspect-volume")
        refuse(
            "reconstruct",
            "Start from linked projections and verified settings, not density samples.",
        )
    return Report(
        status="verified",
        series=member.series,
        stage=member.stage,
        fit=member.fit,
        optics=member.optics,
        tracks=member.tracks,
        metrics=member.metrics,
        native_profile=next(
            (a.role[7:-5] for a in member.assets if a.role.startswith("native-")), None
        ),
        views=member.views,
        selected=member.included,
        eligible=tuple(eligible),
        applied=applied,
        estimated=estimated,
        history=member.history,
        blocked=tuple(blocked),
        issues=member.gaps,
        volume=member.volume,
    )
