"""Resolve an explicit list of moved files without changing any source records."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from . import snapshot
from .bundle import parse_json
from .geometry import require
from .measured import Asset, Name, Record
from .science import Provenance, Resource, Source

MAX_LINKS_BYTES = 8 * 1024 * 1024


class Link(Asset):
    role: Name


class Links(Record):
    format: Literal["wedge.asset-links/1"]
    origin: Source
    files: tuple[Link, ...]


def _origin(provenance: Provenance) -> Source:
    return (
        provenance.transferred_from[0]
        if provenance.transferred_from
        else provenance.source
    )


def template(data: snapshot.Snapshot) -> Links:
    # An unresolved path records only the digest. Iterate all references so
    # equal samples from different logical roles keep their own identities.
    entries: dict[tuple[str, str], Link] = {}
    for asset in data.assets():
        key = asset.role, asset.sha256
        if key not in entries:
            entries[key] = Link(
                path=asset.source_path, role=asset.role, sha256=asset.sha256
            )
    return Links(
        format="wedge.asset-links/1",
        origin=_origin(data.header.provenance),
        files=tuple(entries.values()),
    )


@dataclass(frozen=True)
class Located:
    original: snapshot.Snapshot
    data: snapshot.Snapshot
    required: frozenset[str] = frozenset()
    sha256: str | None = None
    size: int = 0


def locate(data: snapshot.Snapshot, file: Path | None, expected: str | None) -> Located:
    if file is None:
        require(expected is None, "expected link digest requires a relink file")
        return Located(data, data)
    resource = Resource(path=file.name, role="links", kind="metadata", sha256="0" * 64)
    with snapshot.open_asset(file.parent, resource) as stream:
        raw = stream.read(MAX_LINKS_BYTES + 1)
    require(len(raw) <= MAX_LINKS_BYTES, "asset links exceed 8 MiB")
    checksum = hashlib.sha256(raw).hexdigest()
    require(expected is None or checksum == expected, "asset links changed")
    try:
        parse_json(raw.decode("utf8"))
        table = Links.model_validate_json(raw)
    except RecursionError as exc:
        raise ValueError("invalid asset link nesting") from exc
    p = data.header.provenance
    require(table.origin == _origin(p), "asset links belong to a different source")
    names = {(item.role, item.sha256): item.path for item in table.files}
    require(len(names) == len(table.files), "duplicate asset link for role and digest")
    require(
        names.keys() <= {(asset.role, asset.sha256) for asset in data.assets()},
        "unknown asset link role or digest",
    )

    def move(assets: tuple[Resource, ...]) -> tuple[Resource, ...]:
        result = []
        for a in assets:
            path = names.get((a.role, a.sha256))
            if path is not None:
                origin = a.origin or Asset(path=a.path, sha256=a.sha256)
                a = a.model_copy(
                    update={"path": path, "locator": "portable", "origin": origin}
                )
            result.append(a)
        return tuple(result)

    # Keep output and member references in step, including earlier transfers.
    # Freeze revalidates sizes, role separation and the original scientific joins.
    relocated = snapshot.Snapshot.freeze(
        p.model_copy(
            update={
                "outputs": move(p.outputs),
                "upstream_outputs": tuple(move(group) for group in p.upstream_outputs),
            }
        ),
        tuple(
            m.model_copy(update={"assets": move(m.assets)})
            for m in data.members.values()
        ),
        data.blocks,
    )
    return Located(data, relocated, frozenset(names.values()), checksum, len(raw))
