"""Explicit, inert job import. Imported command records are never recipes."""

import os
import shutil
from pathlib import Path

from . import catalog, jobs, runner, snapshot
from .execution import Execution, Payload, Product
from .geometry import require
from .measured import Asset
from .recipes import Recipe, Transfer
from .science import Member, Resource
from .storage import Record, digest, encode, transaction


def _bindings(data: snapshot.Snapshot, root: Path | None) -> dict[str, Record]:
    files = data.locations()
    bindings = {}
    for i, (path, asset) in enumerate(sorted(files.items())):
        state = snapshot.status(root, asset)
        require(
            state in ("verified", "missing", "unresolved"),
            f"invalid transfer asset {path}",
        )
        bindings[path] = {
            "sha256": asset.sha256,
            "state": state,
            "role": f"asset-{i:06}.data" if state == "verified" else None,
        }
    return bindings


def _intake(
    data: snapshot.Snapshot, root: Path | None, bound: dict[str, Record]
) -> None:
    if root is not None:
        from . import (
            entry_contract,
            entry_derived,
            entry_images,
            fit_contract,
            gpu_record,
            ts_job,
            warp_contract,
        )

        p = data.header.provenance
        present = {name for name, info in bound.items() if info["state"] == "verified"}
        measurements = entry_images.verify_record(root, data, present)
        for member in data.members.values():
            entry_contract.verify_assets(
                root, member, present, provenance=p, measurements=measurements
            )
        entry_derived.check_record(root, data, present)
        gpu_record.check(root, data, present)
        warp_contract.check(root, data, present, measurements)
        fit_contract.check(root, data, present, measurements)
        ts_job.check(root, data, present, measurements)


def _read(c: Recipe) -> tuple[snapshot.Snapshot, dict[str, Record]]:
    options = Transfer.model_validate(c.parameters)
    source = Path(options.source)
    root = Path(options.assets) if options.assets else None
    require(
        source.is_absolute() and (root is None or root.is_absolute()),
        "expected absolute transfer source",
    )
    data = snapshot.read(source, expected=options.sha256)
    bindings = _bindings(data, root)
    require(
        snapshot.fingerprint(encode(bindings)) == options.inventory_sha256,
        "transfer asset inventory changed",
    )
    return data, bindings


def plan(c: Recipe) -> Record:
    data, bindings = _read(c)
    directory = Transfer.model_validate(c.parameters).assets
    _intake(data, Path(directory) if directory else None, bindings)
    provenance = data.header.provenance
    return {
        "kind": "metadata-import",
        "metadata": {
            "source_profile": data.header.format,
            "origin": provenance.source.model_dump(mode="json"),
            "source_sha256": c.parameters["sha256"],
            "members": [
                {
                    **m.model_dump(mode="json"),
                    "ordered_ids": list(data.members[m.series].included),
                }
                for m in data.header.members
            ],
            "missing": [item.model_dump(mode="json") for item in provenance.missing],
            "bindings": bindings,
            "eligibility": {
                "inspect": "available",
                "process": "requires full asset and compatibility checks",
            },
        },
    }


def _remap(resource: Resource, bindings: dict[str, Record]) -> Resource:
    role = bindings[resource.path]["role"]
    # Never interpret a source project's object locator as a local one.
    return Resource.model_validate(
        {
            **resource.model_dump(),
            "path": f"staged/{role}" if role else f"unresolved/{resource.sha256}",
            "locator": "portable" if role else "unresolved",
            "origin": resource.origin
            or Asset(path=resource.path, sha256=resource.sha256),
        }
    )


def _member(member: Member, bindings: dict[str, Record]) -> Member:
    resources = tuple(_remap(a, bindings) for a in member.assets)
    return Member.model_validate({**member.model_dump(), "assets": resources})


def _payload(data: snapshot.Snapshot, bindings: dict[str, Record]) -> Payload:
    origin = data.header.provenance
    return Payload(
        tuple(
            _member(data.members[entry.series], bindings)
            for entry in data.header.members
        ),
        dict(data.blocks),
        missing=origin.missing,
        transferred_from=(*origin.transferred_from, origin.source),
        upstream=(*origin.upstream, origin.execution),
        upstream_pins=(*origin.upstream_pins, origin.pins),
        upstream_outputs=tuple(
            tuple(_remap(a, bindings) for a in group)
            for group in (*origin.upstream_outputs, origin.outputs)
        ),
    )


def _copy(root: Path, asset: Resource, dest: Path) -> None:
    with snapshot.open_asset(root, asset) as inp, dest.open("xb") as out:
        shutil.copyfileobj(inp, out)
        out.flush()
        os.fsync(out.fileno())
    require(digest(dest) == asset.sha256, "changed transfer asset")


def execute(ctx: Execution, c: Recipe) -> Product:
    data, bindings = _read(c)
    files = {}
    for asset in data.locations().values():
        name = bindings[asset.path]["role"]
        if name is None or name in files:
            continue
        ctx.check()
        target = ctx.directory / name
        _copy(Path(str(c.parameters["assets"])), asset, target)
        files[name] = target
    p = ctx.plan["product"]
    record = ctx.directory / "record.json"
    record.write_text(
        encode({"format": catalog.PROFILE, **p, "pins": c.pins}) + "\n", encoding="utf8"
    )
    files["record.json"] = record
    ctx.append(
        (
            encode(
                {
                    "operation": c.kind,
                    "origin": p["metadata"]["origin"],
                    "verified": sorted(files),
                }
            )
            + "\n"
        ).encode()
    )
    return Product(p["kind"], p["metadata"], files, _payload(data, bindings))


def validate(ctx: Execution, c: Recipe, product: Product) -> None:
    data, bindings = _read(c)
    p = ctx.plan["product"]
    expected = {
        item["role"]: item["sha256"] for item in bindings.values() if item["role"]
    }
    expected["record.json"] = snapshot.fingerprint(
        encode({"format": catalog.PROFILE, **p, "pins": c.pins}) + "\n"
    )
    require(
        product.payload == _payload(data, bindings)
        and product.metadata == p["metadata"]
        and product.kind == p["kind"]
        and product.hashes == expected,
        "metadata import changed",
    )


def ingest(
    project: Path,
    file: Path,
    *,
    assets: Path | None = None,
    expected: str | None = None,
    preview: bool = False,
) -> Record:
    file = file.absolute()
    root = assets.absolute() if assets is not None else None
    data = snapshot.read(file, expected=expected)
    receipt = digest(file)
    require(expected is None or expected == receipt, "source changed after validation")
    bound = _bindings(data, root)
    _intake(data, root, bound)
    inventory = snapshot.fingerprint(encode(bound))
    options = Transfer(
        source=str(file),
        sha256=receipt,
        trusted_digest=expected is not None,
        assets=str(root) if root is not None else None,
        inventory_sha256=inventory,
    )
    recipe = Recipe(kind="metadata-import", parameters=options.model_dump(mode="json"))
    if preview:
        with transaction(project, reading=True):
            return {"state": "preview", **plan(recipe)}
    job = jobs.create(project, recipe)
    result = runner.run(project, job["job"])
    require(
        result["state"] == "succeeded",
        f"metadata import failed for job {job['job']}: {result['detail']}",
    )
    return result
