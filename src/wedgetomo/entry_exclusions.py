"""Replay per-job removals without attributing earlier omissions to a new request."""

import hashlib
from pathlib import Path
from typing import Literal

from . import profiles, snapshot
from . import science as s
from .geometry import require
from .intake_pixels import MANIFEST
from .measured import Name, Record, Sha
from .storage import encode

PREFIX = "exclusion-"


class Change(Record):
    format: Literal["wedge.exclusion/2"] = "wedge.exclusion/2"
    series: Name
    intake_sha256: Sha
    parent: s.Identity
    previous_sha256: Sha | None
    before_sha256: Sha
    request: profiles.Exclusions

    def text(self) -> str:
        return encode(self.model_dump(mode="json")) + "\n"


def _name(n: int) -> str:
    return f"{PREFIX}{n:06}.json"


def records(m: s.Member) -> tuple[s.Resource, ...]:
    rows = tuple(a for a in m.assets if a.role.startswith(PREFIX))
    require(
        (not rows or len(rows) < len(m.views) and bool(m.included))
        and all(
            a.role == _name(i) and a.kind == "metadata" and a.branch == "unknown"
            for i, a in enumerate(rows, 1)
        ),
        "invalid exclusion record order or role",
    )
    return rows


def _ledger(m: s.Member, rows: dict[str, str | None]) -> str:
    # An integration can add images to a detector ledger. The original movie
    # identity and frame assignment remain fixed across that operation.
    return snapshot.fingerprint(
        encode(
            [
                (
                    v.id,
                    v.exposure,
                    v.acquisition,
                    v.section,
                    v.tilt_order,
                    v.nominal_deg,
                    v.source_label,
                    v.acquired_local,
                    v.prior_e_A2,
                    v.dose_e_A2,
                    rows[v.id],
                    v.frames.model_dump(mode="json")
                    if v.frames
                    else (v.image, v.plane_sha256),
                )
                for v in m.views
            ]
        )
    )


def _change(
    member: s.Member,
    parent: str,
    previous: tuple[s.Resource, ...],
    before: dict[str, str | None],
    request: profiles.Exclusions,
) -> Change:
    return Change(
        series=member.series,
        intake_sha256=member.resources()[MANIFEST].sha256,
        parent=parent,
        previous_sha256=previous[-1].sha256 if previous else None,
        before_sha256=_ledger(member, before),
        request=request,
    )


def attach(
    source: s.Member, result: s.Member, parent: str, request: profiles.Exclusions
) -> tuple[s.Member, dict[str, str]]:
    if MANIFEST not in source.resources():
        return result, {}
    previous = records(source)
    before = {v.id: v.exclusion for v in source.views}
    text = _change(source, parent, previous, before, request).text()
    role = _name(len(previous) + 1)
    asset = s.Resource(
        role=role,
        kind="metadata",
        path=f"staged/{role}",
        sha256=snapshot.fingerprint(text),
        size=len(text.encode()),
    )
    updated = s.Member.model_validate(
        {**result.model_dump(), "assets": (*result.assets, asset)}
    )
    return updated, {role: text}


def check(
    m: s.Member,
    request: profiles.Exclusions,
    pins: tuple[s.Pin, ...],
    outputs: dict[str, s.Resource],
) -> None:
    """Check the latest transition using only the portable job and its output digest."""
    chain = records(m)
    if not chain or len(pins) != 1 or pins[0].role != "series":
        raise ValueError("missing exclusion record or parent")
    evidence = chain[-1]
    ids = set(request.ids)
    before = {v.id: None if v.id in ids else v.exclusion for v in m.views}
    expected = _change(m, pins[0].revision, chain[:-1], before, request).text()
    output = outputs.get(evidence.role)
    require(
        output
        and outputs.keys() == {evidence.role, "record.json"}
        and output.kind == "metadata"
        and evidence.path == output.path
        and evidence.locator == output.locator
        and evidence.sha256 == output.sha256 == snapshot.fingerprint(expected)
        and evidence.size == output.size == len(expected.encode()),
        "exclusion job differs from the recorded change to the view ledger",
    )


def derived_selections(m: s.Member) -> set[tuple[str, ...]]:
    """A stored source stack can span all views, even those excluded at intake."""
    from . import fit_plan

    generated = set()
    if fit_plan.stored(m):
        generated.add(tuple(v.id for v in m.views if v.transform))
    if m.stack and any(v.image for v in m.views):
        generated.add(m.stack_ids)
    if "warp-ctf.zip" in m.resources():
        generated.add(tuple(v.id for v in m.views if v.focus))
    if m.aligned and m.fit:
        generated.add(m.aligned_ids)
        if m.stack:
            require(
                set(m.aligned_ids).issubset(m.stack_ids),
                "resampled views absent from their source stack",
            )
    return generated


def _successors(m: s.Member, provenance: s.Provenance) -> set[str]:
    """Revisions that already contain all changes to this member."""
    p = provenance
    unavailable = {source.revision for source in (*p.transferred_from, p.source)}
    job = (*p.upstream, p.execution)[0]
    pins = {item.role: item.revision for item in (*p.upstream_pins, p.pins)[0]}
    if job.operation in ("wedge.selection", "wedge.results"):
        settings = {v.name: v.value for v in job.requested}
        names = settings.get("series")
        choices = settings.get("revisions")
        if (
            not isinstance(names, tuple)
            or not isinstance(choices, tuple)
            or len(names) != len(choices)
            or names.count(m.series) != 1
        ):
            raise ValueError("missing revision for exclusion history")
        selected = choices[names.index(m.series)]
        if not isinstance(selected, str) or selected not in pins.values():
            raise ValueError("unbound revision for exclusion history")
        unavailable.add(selected)
    elif job.operation != "wedge.exclude":
        # The input of any later job already carries the current ledger.
        # Its role depends on the operation (movies, views, alignment, …).
        role = profiles.get(job.operation).role
        require(pins.keys() == {role}, "unexpected inherited exclusion input")
        unavailable.add(pins[role])
    return unavailable


def replay(
    root: Path,
    m: s.Member,
    available: set[str],
    original: s.Member | None,
    provenance: s.Provenance,
) -> None:
    """Walk back each exactly specified removal, even in collected or later results."""
    chain = records(m)
    pending = derived_selections(m)
    if original:
        if m.stack and not original.stack:
            pending.add(m.stack_ids)
        if m.aligned and not original.aligned:
            pending.add(m.aligned_ids)
    pending.discard(m.included)
    seen = _successors(m, provenance) if chain else set()
    if any(item.path not in available for item in chain):
        require(
            not any(a.path in available for a in m.assets if a.kind != "metadata"),
            "series pixels supplied without their exclusion records",
        )
        return
    rows = {v.id: v.exclusion for v in m.views}
    intake = m.resources()[MANIFEST].sha256
    for index in reversed(range(len(chain))):
        item = chain[index]
        with snapshot.open_asset(root, item) as stream:
            raw = stream.read(snapshot.MAX_DOCS + 1)
        require(
            len(raw) <= snapshot.MAX_DOCS
            and hashlib.sha256(raw).hexdigest() == item.sha256,
            "missing or changed exclusion record",
        )
        change = Change.model_validate_json(raw)
        require(change.parent not in seen, "repeated or cyclic exclusion parent")
        seen.add(change.parent)
        require(
            raw == change.text().encode()
            and change.series == m.series
            and change.intake_sha256 == intake
            and change.previous_sha256 == (chain[index - 1].sha256 if index else None)
            and all(rows.get(i) == change.request.reason for i in change.request.ids),
            "exclusion evidence disagrees with the series or prior changes",
        )
        for uid in change.request.ids:
            rows[uid] = None
        # One request is atomic. Do not accept a stack built from a subset
        # of the removals in a single job, or from views absent at intake.
        pending.discard(tuple(uid for uid, reason in rows.items() if reason is None))
        require(
            change.before_sha256 == _ledger(m, rows),
            "exclusion changed unrequested views or prior reasons",
        )
    require(not pending, "derived stack has no matching selection in exclusion history")
    if original is not None:
        require(
            rows == {v.id: v.exclusion for v in original.views},
            "exclusion history disagrees with original intake",
        )
