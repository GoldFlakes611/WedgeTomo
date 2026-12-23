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
    format: Literal["wedge.exclusion/1"] = "wedge.exclusion/1"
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


def _ledger(rows: dict[str, str | None]) -> str:
    # Preserve even the IDs and reasons that were excluded before the first job.
    return snapshot.fingerprint(encode(list(rows.items())))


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
        before_sha256=_ledger(before),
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


def replay(
    root: Path, m: s.Member, available: set[str], original: s.Member | None
) -> None:
    """Walk back each exactly specified removal, even in collected or later results."""
    chain = records(m)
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
        require(
            change.before_sha256 == _ledger(rows),
            "exclusion changed unrequested views or prior reasons",
        )
    if original is not None:
        require(
            rows == {v.id: v.exclusion for v in original.views},
            "exclusion history disagrees with original intake",
        )
