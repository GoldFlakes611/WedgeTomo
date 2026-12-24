"""Static detector integration, stack assembly and a single rigid resampling."""

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from . import entry, intake, intake_pixels, intake_records, pixelio, snapshot
from . import science as s
from .fields import Detector
from .geometry import require
from .projections import (
    Stack,
    Writer,
    apodized_plane,
    image,
    lowpass_plane,
    rigid_plane,
    view_order,
)
from .storage import Record

if TYPE_CHECKING:
    from .checks import Conversion


INTEGRATE = "wedge.integrate"
ASSEMBLE = "wedge.stack"
RESAMPLE = "wedge.resample"
APODIZE = "wedge.apodize"
LOWPASS = "wedge.lowpass"
SAMPLERS = {RESAMPLE: rigid_plane, APODIZE: apodized_plane, LOWPASS: lowpass_plane}
RESAMPLERS = frozenset(SAMPLERS)
PROFILES = frozenset({INTEGRATE, ASSEMBLE}) | RESAMPLERS


def _movie_source(root: Path, m: s.Member) -> tuple[s.MovieAcquisition, s.Gain, str]:
    acq = m.acquisition
    if (
        not isinstance(acq, s.MovieAcquisition)
        or not acq.oriented_gain_sha256
        or not m.gain
    ):
        raise ValueError(
            "expected intake movies with an independently verified gain map"
        )
    files = m.resources()
    ledger = files[acq.metadata]
    with snapshot.open_asset(root, ledger) as stream:
        raw = stream.read(intake.MAX_MANIFEST + 1)
    require(len(raw) <= intake.MAX_MANIFEST, "oversized movie ledger")
    doc = entry.Request.model_validate_json(raw)
    require(
        isinstance(doc.source, entry.Movies) and m.series == doc.series,
        "movie record differs from supplied series",
    )
    expected = intake_pixels.files(doc)
    require(
        all(
            name in files
            and (files[name].sha256, files[name].kind, files[name].branch)
            == (a.sha256, a.kind, a.branch)
            for name, a in expected.items()
        ),
        "stored movie bindings differ from the intake ledger",
    )
    reference = intake_records.regular(doc, m.assets, None)
    require(
        acq == reference.acquisition
        and m.gain == reference.gain
        and m.frame == reference.frame
        and m.optics == reference.optics
        and m.axis_deg == reference.axis_deg
        and all(
            v.model_copy(update={"exclusion": base.exclusion}) == base
            and (base.exclusion is None or v.exclusion == base.exclusion)
            for v, base in zip(m.views, reference.views, strict=True)
        ),
        "detector convention or frame and exposure identity differs from intake",
    )
    return acq, m.gain, acq.oriented_gain_sha256


def calibration(root: Path, m: s.Member) -> tuple[s.MovieAcquisition, pixelio.Scale]:
    acq, gain, stamp = _movie_source(root, m)
    with snapshot.open_asset(root, m.resources()[gain.asset]) as f:
        scale = intake_pixels.calibration(
            f, acq.detector_xy, acq.sampling.angpix, gain, stamp
        )
    return acq, scale


def separate_views(m: s.Member) -> tuple[s.Exposure, ...]:
    """The assembly source has a distinct pixel binding for each recorded view."""
    files = m.resources()
    require(
        m.stage == "views"
        and "stack.mrc" not in files
        and m.views
        and all(
            v.image
            and v.plane_sha256
            and files[v.image].kind == "view"
            and files[v.image].branch == "unweighted"
            for v in m.views
        ),
        "expected separate views with unweighted image identities",
    )
    return view_order(m)


def fitted_source(m: s.Member, *, apodize: bool = False) -> Stack:
    """Check the fixed transform prerequisites without requiring local pixel access."""
    require(
        m.stage == "fitted"
        and m.stack
        and not m.aligned
        and "aligned.mrc" not in m.resources(),
        "require an unapplied fit and the original stack",
    )
    src = Stack.from_member(m, aligned=False)
    require(
        all(
            v.transform
            and not v.transform.local
            and v.projection_A
            and v.transform.source.angpix == v.transform.target.angpix
            for v in src.views
        ),
        "expected equal-pitch global rigid transforms with fixed tilt geometry",
    )
    first = src.views[0].transform
    assert first
    if apodize:
        require(
            "normalization" not in m.applied("unweighted")
            and src.frame.xy == first.target.xy == (512, 512),
            "apodization needs the original unnormalized 512-square projections and target",
        )
    pixelio.bounds(first.target.xy, len(src.views))
    return src


def available(root: Path, m: s.Member, key: str, p: Record) -> tuple[s.Build, ...]:
    """Verify the physical profile and selected section-to-view links."""
    files = m.resources()
    if not m.frame:
        raise ValueError("a detector frame is required")
    if key == INTEGRATE:
        require(
            m.stage == "movies" and not m.history,
            "integration requires unprocessed movies",
        )
        acq, _ = calibration(root, m)
        factor = p["binning"]
        require(
            all(n % factor == 0 and n // factor > 1 for n in acq.detector_xy),
            "binning must exactly tile the detector without cropping",
        )
        require(
            all(f"sum-{i:04}.mrc" not in files for i in range(len(m.views))),
            "an integrated view output is already present",
        )
        return intake.readers(acq.encoding)
    if key == ASSEMBLE:
        for v in separate_views(m):
            image(root, m, v)
        return ()
    if key in RESAMPLERS:
        src = fitted_source(m, apodize=key != RESAMPLE)
        for plane in src.planes(root):
            require(plane.size, "missing original projection")
        return ()
    raise ValueError("unknown projection operation")


def assess(test: "Conversion", root: Path, p: Record, ready: bool) -> None:
    m = test.member
    key = test.profile.key
    if key in RESAMPLERS:
        if m.aligned or "alignment" in m.applied("unweighted"):
            test.add(
                "ALREADY_ALIGNED",
                "unsupported",
                "aligned",
                "The alignment has already been applied.",
                "Use the aligned projections directly or select the original fitted revision.",
            )
        if not m.stack:
            test.add(
                "ORIGINALS_REQUIRED",
                "unsupported",
                "stack",
                "The original projection stack is unavailable.",
                "Provide unresampled images linked to their transforms.",
            )
        local = [v.id for v in view_order(m) if v.transform and v.transform.local]
        if local:
            test.add(
                "LOCAL_INVERSE_UNDEFINED",
                "unsupported",
                "transform.local",
                "The forward displacement field has no defined inverse.",
                "Evaluate it in the forward direction.",
                ids=local,
            )
    if not ready:
        return
    try:
        readers = available(root, m, key, p)
    except (OSError, ValueError) as error:
        test.add(
            "PIXEL_REQUIREMENTS",
            "unsupported",
            "pixels",
            str(error)[:500],
            "Use the declared pixel profile with verified images, calibration and order.",
        )
        return
    test.add(
        "PIXEL_REQUIREMENTS",
        "fully-supported",
        "pixels",
        "The selected input and its ordered ledger match the operation.",
        "Retain the original pixel and exposure evidence.",
        values={"readers": [b.model_dump(mode="json") for b in readers]},
        change=test.profile.scope,
    )


def _member(m: s.Member, **updates: object) -> s.Member:
    return s.Member.model_validate({**m.model_dump(), **updates})


def integration_history(
    gain: s.Gain, acq: s.MovieAcquisition, factor: int
) -> tuple[s.Treatment, ...]:
    history = [
        s.Treatment(
            operation="gain",
            state="applied",
            model=gain.operation,
            evidence=gain.asset,
        ),
        s.Treatment(
            operation="integrate",
            state="applied",
            model="static frame sum",
            evidence=acq.metadata,
        ),
    ]
    if factor > 1:
        history.append(
            s.Treatment(
                operation="bin",
                state="applied",
                model="integer area sum",
                settings=(s.Setting(name="factor", value=factor),),
            )
        )
    return tuple(history)


def integrate(root: Path, m: s.Member, factor: int, out: Writer) -> s.Member:
    acq, scale = calibration(root, m)
    assert m.gain
    pitch = acq.sampling.angpix
    w, h = acq.detector_xy
    target = Detector(
        name="integrated", xy=(w // factor, h // factor), angpix=pitch * factor
    )
    files = m.resources()
    assets = list(m.assets)
    rows = []
    for i, v in enumerate(m.views):
        out.check()
        if not v.frames:
            raise ValueError("missing movie")
        role = f"sum-{i:04}.mrc"
        cnt = v.frames.count
        with snapshot.open_asset(root, files[v.frames.movie]) as stream:
            planes = intake_pixels.frames(
                stream, acq.encoding, acq.detector_xy, cnt, pitch
            )
            result = pixelio.integrate(planes, scale, cnt, factor)
        assets.append(out.stack(role, "view", target, 1, (result,)))
        rows.append(
            v.model_copy(update={"image": role, "plane_sha256": out.hashes[role][0]})
        )
    history = integration_history(m.gain, acq, factor)
    revised = acq.model_copy(
        update={
            "binning": float(factor),
            "prepared": s.Sampling(
                angpix=target.angpix,
                origin="derived",
                evidence=acq.metadata,
                reason="Detector sampling times integer binning",
            ),
        }
    )
    return _member(
        m,
        stage="views",
        assets=tuple(assets),
        views=tuple(rows),
        frame=target,
        acquisition=revised,
        history=tuple(history),
        gaps=(*m.gaps, "Static integration without motion correction"),
    )


def assemble(root: Path, m: s.Member, out: Writer) -> s.Member:
    assert m.frame

    def pixels() -> Iterator[pixelio.Plane]:
        for view in view_order(m):
            out.check()
            yield image(root, m, view)

    result = out.stack("stack.mrc", "stack", m.frame, len(m.included), pixels())
    return _member(
        m,
        stage="unaligned",
        stack=result.role,
        stack_ids=m.included,
        assets=(*m.assets, result),
    )


def resampling_history() -> s.Treatment:
    return s.Treatment(
        operation="alignment",
        state="applied",
        model="global rigid",
        branch="unweighted",
        settings=(
            s.Setting(name="kernel", value="bilinear"),
            s.Setting(name="boundary", value="zero extension"),
        ),
    )


def alignment_history(key: str) -> tuple[s.Treatment, ...]:
    require(key in RESAMPLERS, "unknown alignment treatment")
    rigid = resampling_history()
    if key == RESAMPLE:
        return (rigid,)
    taper = (
        s.Setting(name="window", value="raised cosine"),
        s.Setting(name="edge_px", value=32),
    )
    before = s.Treatment(
        operation="normalization",
        state="applied",
        branch="unweighted",
        model="subtract per-view mean and taper source",
        settings=taper,
    )
    if key == LOWPASS:
        filtered = s.Treatment(
            operation="filter",
            state="applied",
            branch="unweighted",
            model="separable binomial then taper target",
            settings=(
                s.Setting(name="order", value=16),
                s.Setting(name="axes", value="X then Y"),
                s.Setting(name="boundary", value="zero extension"),
                s.Setting(name="window", value="raised cosine"),
                s.Setting(name="edge_px", value=64),
            ),
        )
        return before, rigid, filtered
    after = rigid.model_copy(
        update=dict(
            model="global rigid then taper target",
            settings=(*rigid.settings, *taper),
        )
    )
    return before, after


def lowpass_applied(m: s.Member) -> bool:
    """Recognize only a complete treatment after fitting, before reconstruction."""
    steps = alignment_history(LOWPASS)
    prior = m.history[:-1] if m.volume else m.history
    return (
        m.fit is not None
        and m.aligned == "aligned.mrc"
        and m.frame is not None
        and m.frame.xy == (512, 512)
        and prior[-len(steps) :] == steps
    )


def alignment_profile(m: s.Member) -> str:
    """Identify the resampler even when a later volume has its own filter."""
    if lowpass_applied(m):
        return LOWPASS
    if alignment_history(APODIZE)[0] in m.history:
        return APODIZE
    return RESAMPLE


def resample(
    root: Path,
    m: s.Member,
    out: Writer,
    *,
    role: str = "aligned.mrc",
    key: str = RESAMPLE,
) -> s.Member:
    original = (
        fitted_source(m, apodize=True)
        if key != RESAMPLE
        else Stack.from_member(m, aligned=False)
    )
    sample = SAMPLERS[key]
    first = original.views[0].transform
    assert first

    def pixels() -> Iterator[pixelio.Plane]:
        for row, plane in zip(
            original.views, original.planes(root, out.check), strict=True
        ):
            assert row.transform
            yield sample(plane, row.transform)

    result = out.stack(role, "aligned", first.target, len(m.included), pixels())
    return _member(
        m,
        aligned=result.role,
        aligned_ids=m.included,
        assets=(*m.assets, result),
        history=(*m.history, *alignment_history(key)),
    )


def produce(root: Path, m: s.Member, key: str, p: Record, out: Writer) -> s.Member:
    if key == INTEGRATE:
        return integrate(root, m, p["binning"], out)
    if key == ASSEMBLE:
        return assemble(root, m, out)
    if key in RESAMPLERS:
        return resample(root, m, out, key=key)
    raise ValueError("unknown projection operation")
