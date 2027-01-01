"""Stable particle joins and physical duplicate decisions, independent of storage."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Literal, Self

from pydantic import model_validator

from . import particles as p
from . import science as s
from .geometry import require
from .measured import Name, Record, Size


class Source(Record):
    frame: p.Frame
    observation: p.Observation
    revision: s.Identity


class Population(Record):
    """Either new observations, or an inheritance graph over published particles."""

    format: Literal["wedge.particles/1"] = "wedge.particles/1"
    picks: p.Picks | None = None
    images: dict[s.Identity, p.Image] = {}
    selection: p.Selection | None = None

    @model_validator(mode="after")
    def one_source(self) -> Self:
        require(
            (self.picks is None) != (self.selection is None),
            "expected one observation set or selection revision",
        )
        if self.images:
            require(
                self.picks
                and self.images.keys() <= {r.id for r in p.from_picks(self.picks)},
                "image without source particle",
            )
        return self


class Edit(Record):
    reason: Name
    ids: tuple[s.Identity, ...] | None = None
    classes: tuple[Size, ...] | None = None
    poses: dict[s.Identity, p.Pose] = {}
    labels: dict[s.Identity, Size] = {}
    halves: dict[s.Identity, p.Half] = {}
    distance_A: s.Nonnegative | None = None
    precedence: tuple[Name, ...] = ()
    inherit_orientation: bool = False

    @model_validator(mode="after")
    def distinct(self) -> Self:
        require(
            (self.distance_A is None) == (not self.precedence)
            and (not self.inherit_orientation or self.precedence),
            "duplicate removal needs a physical threshold and explicit source precedence",
        )
        for values in (self.ids, self.classes, self.precedence):
            require(
                values is None or len(set(values)) == len(values),
                "repeated selection key",
            )
        return self


@dataclass
class Resolved:
    population: str
    rows: dict[str, p.Particle]
    sources: dict[str, Source]
    revisions: dict[str, dict[str, p.Particle]] = field(default_factory=dict)
    # Latest M population supplying each particle's source model. Rebuild
    # through the ordinary selection graph, including symmetry copies.
    m_sources: dict[str, str] = field(default_factory=dict)

    def trace(self, uid: str) -> dict[str, object]:
        require(uid in self.rows, "particle is absent from the selected revision")
        row = self.rows[uid]
        ids = set(row.observations)
        return {
            "particle": row.model_dump(mode="json"),
            "sources": {
                k: self.sources[k].model_dump(mode="json") for k in row.observations
            },
            "history": {
                rev: [
                    r.model_dump(mode="json")
                    for r in states.values()
                    if r.id == uid
                    or r.root == row.root
                    or ids.intersection(r.observations)
                ]
                for rev, states in self.revisions.items()
                if any(
                    r.id == uid
                    or r.root == row.root
                    or ids.intersection(r.observations)
                    for r in states.values()
                )
            },
        }


def _sources(parents: dict[str, Resolved]) -> dict[str, Source]:
    out: dict[str, Source] = {}
    for parent in parents.values():
        for key, value in parent.sources.items():
            old = out.setdefault(key, value)
            # Table offsets and local frame labels have no physical significance.
            require(
                old.frame == value.frame
                and old.observation
                == value.observation.model_copy(
                    update={"row": old.observation.row, "frame": old.observation.frame}
                ),
                f"conflicting measurements for observation {key}",
            )
    return out


def _updated(row: p.Particle, delta: p.Delta) -> p.Particle:
    fields = delta.model_dump(exclude_none=True)
    if delta.class_id == "unassigned":
        fields["class_id"] = None
    if delta.image == "invalidated":
        fields["image"] = None
    if delta.pose is not None:
        # A refined pose is supplied by this revision. It need not represent
        # the picker's angle or have an observation as its supplier.
        fields["pose_from"] = delta.pose_from
    return p.Particle.model_validate({**row.model_dump(), **fields})


def resolve(revision: str, data: Population, parents: dict[str, Resolved]) -> Resolved:
    rows: dict[str, p.Particle] = {}
    m_sources: dict[str, str] = {}
    if data.picks:
        picks = data.picks
        name = picks.population
        sources: dict[str, Source] = {}
        for obs, row in zip(picks.observations, p.from_picks(picks), strict=True):
            sources[row.centre_from] = Source(
                revision=revision, frame=picks.frames[obs.frame], observation=obs
            )
            rows[row.id] = row.model_copy(update={"image": data.images.get(row.id)})
    else:
        selection = data.selection
        if selection is None or set(selection.parents) != parents.keys():
            raise ValueError("unresolved selection ancestry")
        name = selection.population
        sources = _sources(parents)
        for uid in selection.ids:
            parent = parents[selection.inherited[uid]]
            copy = selection.copies.get(uid)
            key = copy.parent if copy else uid
            require(
                key in parent.rows and parent.population == name,
                "invalid particle inheritance",
            )
            base = parent.rows[key]
            if key in parent.m_sources:
                m_sources[uid] = parent.m_sources[key]
            if copy:
                base = base.model_copy(update={"id": uid, "operator": copy.operator})
            updated = (
                _updated(base, selection.changes[uid])
                if uid in selection.changes
                else base
            )
            require(
                base.half is None or updated.half == base.half,
                f"particle {uid} changed half-set",
            )
            require(
                all(
                    k in sources
                    and sources[k].frame.series == base.series
                    and sources[k].frame.specimen == base.specimen
                    for k in updated.observations
                ),
                f"unresolved source or conflicting frame for {uid}",
            )
            rows[uid] = updated
    p.halves(rows.values())
    history = {k: v for group in parents.values() for k, v in group.revisions.items()}
    history[revision] = rows
    return Resolved(name, rows, sources, history, m_sources)


class Decision(Record):
    inputs: dict[s.Identity, int]
    union: int
    ambiguous: tuple[tuple[s.Identity, ...], ...] = ()
    selection: p.Selection | None
    blocked: tuple[Name, ...] = ()


def _groups(rows: list[p.Particle], threshold: float) -> list[list[p.Particle]]:
    """Connected components of an inclusive distance graph, using spatial bins."""
    cells: dict[tuple[str, int, int, int], list[int]] = defaultdict(list)
    parents = list(range(len(rows)))

    def find(i: int) -> int:
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    positions = [r.position() for r in rows]
    width = max(threshold, 1e-9)
    for i, (row, xyz) in enumerate(zip(rows, positions, strict=True)):
        # Expanded copies encode operator identity even at coincident centres.
        if row.operator is not None:
            continue
        x, y, z = (math.floor(v / width) for v in xyz)
        for a, b, c in itertools.product((-1, 0, 1), repeat=3):
            for j in cells.get((row.series, x + a, y + b, z + c), ()):
                if math.dist(xyz, positions[j]) <= threshold:
                    parents[find(i)] = find(j)
        cells[row.series, x, y, z].append(i)
    groups: dict[int, list[p.Particle]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    return list(groups.values())


def decide(parents: dict[str, Resolved], edit: Edit) -> Decision:
    require(parents, "pin one or more particle revisions")
    population = next(iter(parents.values())).population
    sources = _sources(parents)
    rows: dict[str, p.Particle] = {}
    owners: dict[str, str] = {}
    for rev, group in parents.items():
        require(group.population == population, "different target populations")
        for uid, row in group.rows.items():
            prior = rows.setdefault(uid, row)
            require(
                prior == row
                and (
                    uid not in owners
                    or parents[owners[uid]].m_sources.get(uid)
                    == group.m_sources.get(uid)
                ),
                f"conflicting revisions of particle {uid}, choose a branch",
            )
            owners.setdefault(uid, rev)
    p.halves(rows.values())
    counts = {rev: len(group.rows) for rev, group in parents.items()}
    chosen = tuple(rows) if edit.ids is None else edit.ids
    require(set(chosen) <= rows.keys(), "unknown particle ID")
    if edit.classes is not None:
        chosen = tuple(uid for uid in chosen if rows[uid].class_id in edit.classes)
    selected = set(chosen)
    require(
        (edit.poses.keys() | edit.labels.keys() | edit.halves.keys()) <= selected,
        "changes outside particle selection",
    )
    lost = [
        p.Exclusion(id=key, reason=edit.reason) for key in rows if key not in selected
    ]
    changes: dict[str, p.Delta] = {}
    for uid in chosen:
        change = p.Delta(
            pose=edit.poses.get(uid),
            class_id=edit.labels.get(uid),
            half=edit.halves.get(uid),
        )
        if change != p.Delta():
            changes[uid] = change
            rows[uid] = _updated(rows[uid], change)
    baseline = {
        r.id: r.half for parent in parents.values() for r in parent.rows.values()
    }
    p.halves(rows.values(), baseline)
    if edit.distance_A is not None:
        frames: dict[str, str] = {}
        hands: dict[str, str] = {}
        ranks = {name: i for i, name in enumerate(edit.precedence)}

        def rank(item: p.Particle) -> tuple[int, str]:
            return ranks[sources[item.centre_from].observation.source], item.id

        for uid in chosen:
            row = rows[uid]
            require(
                frames.setdefault(row.series, row.specimen) == row.specimen,
                "ambiguous frame transform within a series",
            )
            for oid in row.observations:
                hand = sources[oid].frame.specimen_hand
                if hand != "unknown":
                    require(
                        hands.setdefault(row.series, hand) == hand,
                        "conflicting specimen handedness",
                    )
            require(
                sources[row.centre_from].observation.source in ranks,
                "incomplete source precedence",
            )
        ambiguous = []
        for cluster in _groups([rows[k] for k in chosen], edit.distance_A):
            if len(cluster) < 2:
                continue
            cluster.sort(key=rank)
            if any(
                math.dist(a.position(), b.position()) > edit.distance_A
                for a, b in itertools.combinations(cluster, 2)
            ):
                ambiguous.append(tuple(r.id for r in cluster))
                continue
            assigned = {row.half for row in cluster if row.half is not None}
            require(len(assigned) <= 1, "conflicting half-sets in duplicate group")
            best = cluster[0]
            update = changes.get(best.id, p.Delta()).model_dump()
            update["observations"] = tuple(
                dict.fromkeys(k for row in cluster for k in row.observations)
            )
            if best.half is None and assigned:
                update["half"] = next(iter(assigned))
            if edit.inherit_orientation and best.pose is None:
                for other in cluster[1:]:
                    if other.pose and (
                        other.pose.angles_deg or other.pose.subtomogram_deg
                    ):
                        # Transfer just the orientation. Keep the chosen centre.
                        update["pose"] = other.pose.model_copy(
                            update={"origin_A": None}
                        )
                        update["pose_from"] = other.pose_from
                        break
            changes[best.id] = p.Delta.model_validate(update)
            for row in cluster[1:]:
                selected.remove(row.id)
                changes.pop(row.id, None)
                lost.append(
                    p.Exclusion(
                        id=row.id,
                        reason="physical duplicate",
                        retained=best.id,
                        distance_A=math.dist(best.position(), row.position()),
                    )
                )
        if ambiguous:
            return Decision(
                inputs=counts,
                union=len(rows),
                ambiguous=tuple(ambiguous),
                selection=None,
                blocked=("ambiguous duplicate group, select explicitly",),
            )
    keep = tuple(uid for uid in chosen if uid in selected)
    result = p.Selection(
        population=population,
        parents=tuple(parents),
        ids=keep,
        inherited={uid: owners[uid] for uid in keep},
        changes=changes,
        excluded=tuple(lost),
        reason=edit.reason,
    )
    resolve("0" * 32, Population(selection=result), parents)
    return Decision(inputs=counts, union=len(rows), selection=result)
