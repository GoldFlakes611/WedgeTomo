"""Find complete, compatible observations before committing to a native write."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import particles as p
from . import sta_files, sta_pixels, storage
from . import sta_relion as r
from .geometry import require


@dataclass
class Found:
    entries: dict[str, r.Entry] = field(default_factory=dict)
    files: dict[str, sta_files.File] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)

    def exclude(self, ids: Iterable[str]) -> None:
        for uid in ids:
            self.entries.pop(uid, None)
            self.sources.pop(uid, None)
            self.reasons.pop(uid, None)
        needed = {n for e in self.entries.values() for n in e.names()}
        self.files = {n: f for n, f in self.files.items() if n in needed}

    def report(self, new: list[str], estimated: int) -> storage.Record:
        return dict(
            shared=len(self.entries),
            write=len(new),
            shared_from=self.sources,
            incremental_image_bytes=estimated,
            reason=self.reasons,
            new=new,
        )

    def retain(self, work: sta_files.Work) -> None:
        # Do not copy or stage the reused payload. Validate identity while
        # pinned, including edits since scheduling. Keep the native indexing.
        tree = sta_files.Tree(files=self.files)
        for name, path in tree.inputs(work.ctx.root).items():
            ref = self.files[name]
            work._verify(path, ref, name)
            require(
                work.files.setdefault(name, ref) == ref,
                f"conflicting shared image {name}",
            )


def lookup(
    root: Path,
    dependencies: dict[str, dict[str, str]],
    representation: p.Representation,
) -> Found:
    result = Found()
    candidates: dict[str, list[tuple[str, bool]]] = {}
    with storage.transaction(root, reading=True) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sta_extractions'"
        ).fetchone():
            return result
        for uid, deps in dependencies.items():
            fingerprint = sta_pixels.signature(deps)
            candidates[uid] = [
                (row["revision"], bool(row["hit"]))
                for row in db.execute(
                    """SELECT revision,fingerprint=? AS hit FROM sta_extractions WHERE particle=?
                   ORDER BY hit DESC,rowid DESC""",
                    (fingerprint, uid),
                )
            ]
    cache: dict[str, r.Dataset] = {}
    for uid, options in candidates.items():
        result.reasons[uid] = "no verified extraction with this provenance"
        for rev, hit in options:
            if rev not in cache:
                cache[rev] = r.load(root, rev)
            candidate = cache[rev]
            existing = candidate.entries[uid]
            if not hit:
                if result.reasons[uid].startswith("no verified"):
                    old = existing.dependencies
                    fields = sorted(
                        k
                        for k in old.keys() | dependencies[uid].keys()
                        if old.get(k) != dependencies[uid].get(k)
                    )
                    result.reasons[uid] = "changed " + ", ".join(fields)
                break
            require(
                existing.dependencies == dependencies[uid]
                and candidate.representation == representation,
                "particle dependencies and index disagree",
            )
            names = existing.names()
            files = {name: candidate.tree.need(name) for name in names}
            try:
                paths = candidate.tree.inputs(root, names)
                group = r.optics_by_number(candidate.optics)[
                    existing.row.get("OpticsGroup", "1")
                ]
                sta_pixels.inspect(existing, paths, group, representation)
            except (OSError, ValueError) as exc:
                result.reasons[uid] = f"regenerate incomplete observation: {exc}"
                continue
            if any(result.files.get(k, v) != v for k, v in files.items()):
                result.reasons[uid] = (
                    "shared observations have conflicting native filenames"
                )
                continue
            result.entries[uid] = existing
            result.files.update(files)
            result.sources[uid] = rev
            result.reasons.pop(uid, None)
            break
    return result
