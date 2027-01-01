"""Explicit, inert job import. Imported command records are never recipes."""

import os
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from . import asset_links, capacity, catalog, jobs, metadata, runner, snapshot
from .execution import Execution, Payload, Product
from .geometry import require
from .measured import Asset
from .recipes import Recipe, Transfer, checked
from .science import Member, Resource
from .storage import (
    Record,
    artifact_path,
    digest,
    encode,
    regular,
    sync_dir,
    transaction,
    uid,
)


def _bindings(located: asset_links.Located, root: Path | None) -> dict[str, Record]:
    files = located.data.locations()
    bindings: dict[str, Record] = {}
    for i, (path, asset) in enumerate(sorted(files.items())):
        state = snapshot.status(root, asset)
        require(
            path not in located.required or state == "verified",
            f"relinked asset {path} is {state}, expected {asset.sha256}",
        )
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


def _shared(data: snapshot.Snapshot, bindings: dict[str, Record]) -> dict[str, Record]:
    """Group verified aliases only, preserving the origin of each reference."""
    # Equal pixels alone cannot merge weighted and unweighted branches or
    # two views in a single member. Keep distinct logical locators there.
    separate: set[str] = set()
    for member in data.members.values():
        seen: set[str] = set()
        for asset in member.assets:
            if asset.sha256 in seen:
                separate.add(asset.sha256)
            seen.add(asset.sha256)
    names: dict[tuple[str, str, str, str], str] = {}
    locations = data.locations()
    result = {}
    for path, item in bindings.items():
        asset = locations[path]
        if item["role"] and asset.sha256 not in separate:
            key = (asset.sha256, asset.role, asset.kind, asset.branch)
            item = {**item, "role": names.setdefault(key, item["role"])}
        result[path] = item
    return result


def _budget(
    file: Path,
    root: Path | None,
    located: asset_links.Located,
    bindings: dict[str, Record],
) -> capacity.ImportBudget:
    sizes: dict[str, int] = {}
    references = []
    for asset in located.data.assets():
        role = bindings[asset.path]["role"]
        if role:
            references.append(role)
            if role not in sizes:
                if asset.size is None:
                    assert root is not None
                    with snapshot.open_asset(root, asset) as stream:
                        sizes[role] = os.fstat(stream.fileno()).st_size
                else:
                    sizes[role] = asset.size
    return capacity.ImportBudget.estimate(
        file.stat().st_size + located.size, sizes, references
    )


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


def _source(path: Path, source_format: str, expected: str | None) -> snapshot.Snapshot:
    if source_format == "json":
        return snapshot.read_json(path, expected=expected)
    require(source_format == "wtmd", "unsupported metadata input format")
    return snapshot.read(path, expected=expected)


def links(
    file: Path,
    *,
    expected: str | None = None,
    source_format: Literal["wtmd", "json"] = "wtmd",
) -> asset_links.Links:
    """List the explicit file partners of a complete snapshot, without opening them."""
    return asset_links.template(_source(file, source_format, expected))


def _locate(options: Transfer) -> asset_links.Located:
    return asset_links.locate(
        _source(Path(options.source), options.source_format, options.sha256),
        Path(options.relink) if options.relink else None,
        options.relink_sha256,
    )


def _read(c: Recipe) -> tuple[asset_links.Located, dict[str, Record]]:
    options = Transfer.model_validate(c.parameters)
    source = Path(options.source)
    root = Path(options.assets) if options.assets else None
    require(
        source.is_absolute() and (root is None or root.is_absolute()),
        "expected absolute transfer source",
    )
    located = _locate(options)
    bindings = _bindings(located, root)
    # Pre-0.5 saved requests keep their original assignment of roles.
    shared = _shared(located.data, bindings)
    if snapshot.fingerprint(encode(shared)) == options.inventory_sha256:
        return located, shared
    require(
        snapshot.fingerprint(encode(bindings)) == options.inventory_sha256,
        "transfer asset inventory changed",
    )
    return located, bindings


def plan(c: Recipe, *, budget: Record | None = None) -> Record:
    located, bindings = _read(c)
    options = Transfer.model_validate(c.parameters)
    directory = options.assets
    root = Path(directory) if directory else None
    if budget is not None:
        budget.update(asdict(_budget(Path(options.source), root, located, bindings)))
    _intake(located.data, root, bindings)
    return _product(located, bindings, options.sha256)


def _product(
    located: asset_links.Located, bindings: dict[str, Record], receipt: str
) -> Record:
    data = located.original
    provenance = data.header.provenance
    return {
        "kind": "metadata-import",
        "metadata": {
            "source_profile": data.header.format,
            **(
                {"requires_models": True}
                if any(m.models for m in data.members.values())
                else {}
            ),
            "origin": provenance.source.model_dump(mode="json"),
            "source_sha256": receipt,
            **({"relink_sha256": located.sha256} if located.sha256 else {}),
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


def copy_asset(
    ctx: Execution,
    root: Path,
    asset: Resource,
    dest: Path,
    budget: capacity.ImportBudget,
    remaining: int,
) -> int:
    """Charge one staged copy to the reservation and check during large writes."""
    ctx.check()
    with snapshot.open_asset(root, asset) as inp, dest.open("xb") as out:
        budget.check(ctx.root, remaining)
        since_check = 0
        while chunk := inp.read(capacity.CHUNK):
            require(len(chunk) <= remaining, "transfer asset exceeds reservation")
            out.write(chunk)
            remaining -= len(chunk)
            since_check += len(chunk)
            if since_check >= capacity.CHECK_BYTES:
                ctx.check()
                budget.check(ctx.root, remaining)
                since_check = 0
        out.flush()
        os.fsync(out.fileno())
    return remaining


def _pending(root: Path, revision: str) -> tuple[Path, Path]:
    stage = metadata._stage(root, revision)
    return stage, stage.with_name(stage.name + "-journal")


def ready(db: sqlite3.Connection) -> None:
    previous = db.execute("""SELECT a.job FROM attempts a JOIN jobs j ON j.id=a.job
        WHERE a.state IN ('running','cancelling') AND j.kind IN ('metadata-import','intake') LIMIT 1""").fetchone()
    if previous:
        raise ValueError(
            f"import job {previous[0]} outstanding, check status and reconcile before starting another import"
        )


def prepare(root: Path, directory: Path) -> Record:
    """Persist ownership before the first payload write."""
    stage = directory / "incoming"
    revision = uid()
    require(
        not any(os.path.lexists(p) for p in _pending(root, revision)),
        "snapshot stage exists",
    )
    stage.mkdir(mode=0o700)
    require(not (root / "objects" / revision).exists(), "import target exists")
    info = stage.stat()
    return dict(revision=revision, device=info.st_dev, inode=info.st_ino)


def _owned(folder: Path, owner: Record) -> None:
    info = folder.lstat()
    require(
        folder.is_dir()
        and not folder.is_symlink()
        and (info.st_dev, info.st_ino) == (owner["device"], owner["inode"]),
        f"changed import directory, preserve {folder}",
    )


def publish(ctx: Execution, db: sqlite3.Connection, product: Product) -> None:
    """Install the private staging directory once on the project filesystem."""
    owner = ctx.plan.get("work_owner") or ctx.plan["import_owner"]
    revision = owner["revision"]
    stage = ctx.directory / "incoming"
    _owned(stage, owner)
    target = artifact_path(ctx.root, revision, "record.json").parent
    require(not target.exists(), "import target exists")
    require(
        set(stage.iterdir()) == set(product.files.values()), "unexpected import file"
    )
    sync_dir(stage)
    stage.rename(target)
    sync_dir(stage.parent)
    sync_dir(target.parent)
    for role, checksum in product.hashes.items():
        path = artifact_path(ctx.root, revision, role)
        require(regular(path), "missing staged import asset")
        db.execute(
            "INSERT INTO artifacts(revision,role,path,sha256,size) VALUES(?,?,?,?,?)",
            (
                revision,
                role,
                path.relative_to(ctx.root).as_posix(),
                checksum,
                path.stat().st_size,
            ),
        )
    # workflow.validate reads each published object against its original digest.


def discard(root: Path, db: sqlite3.Connection, directory: Path, plan: Record) -> None:
    """Called only after the live writer has stopped and no commit was found."""
    owner = plan.get("work_owner") or plan["import_owner"]
    revision = owner["revision"]
    require(
        not db.execute("SELECT 1 FROM revisions WHERE id=?", (revision,)).fetchone(),
        "cannot remove a published import",
    )
    product = plan["product"]
    info = product["metadata"]
    if "work_owner" in plan:
        roles = set(plan["working_files"])
    elif product["kind"] == "intake":
        roles = {"record.json", "intake.json", *info["inputs"]}
        if info["profile"] == "eer":
            roles.add("counts.mrc")
    else:
        roles = {"record.json"} | {
            v["role"] for v in info["bindings"].values() if v["role"]
        }
    for path in _pending(root, revision):
        if path.exists():
            require(regular(path), f"unexpected pending import file, preserve {path}")
            _remove(path)
            sync_dir(path.parent)
    for folder in (
        directory / "incoming",
        artifact_path(root, revision, "record.json").parent,
    ):
        if not folder.exists():
            continue
        _owned(folder, owner)
        for path in folder.iterdir():
            require(
                (
                    path.name in roles
                    or plan.get("sta_workspace")
                    and path.name.startswith("asset-")
                )
                and regular(path),
                f"unexpected file in import staging, preserve {path}",
            )
            _remove(path)
        folder.rmdir()
        sync_dir(folder.parent)


def _remove(path: Path, *, empty_directory: bool = False) -> None:
    try:
        if empty_directory:
            path.rmdir()
        else:
            path.unlink()
    except OSError as exc:
        # Preserve normal paths and escape raw native bytes for the UTF-8 job record.
        label = os.fsencode(path).decode("utf-8", errors="backslashreplace")
        raise ValueError(
            f"retry reconciliation for {label} ({path.stat().st_size} bytes): {exc}"
        ) from exc


def execute(ctx: Execution, c: Recipe) -> Product:
    # Planning verified the current inputs. Reuse the fixed assignment during
    # copying. Compare the staged hashes with the source again at publication.
    options = Transfer.model_validate(c.parameters)
    data = _locate(options).data
    bindings = ctx.plan["product"]["metadata"]["bindings"]
    stage = ctx.directory / "incoming"
    _owned(stage, ctx.plan["import_owner"])
    require(not any(stage.iterdir()), "stale import files")
    budget = capacity.ImportBudget(**ctx.plan["import_budget"])
    remaining = budget.asset_bytes
    files = {}
    for asset in data.locations().values():
        name = bindings[asset.path]["role"]
        if name is None or name in files:
            continue
        target = stage / name
        remaining = copy_asset(
            ctx, Path(str(c.parameters["assets"])), asset, target, budget, remaining
        )
        files[name] = target
    p = ctx.plan["product"]
    require(remaining == 0, "incomplete transfer")
    budget.check(ctx.root, 0)
    record = stage / "record.json"
    record.write_text(
        encode({"format": catalog.PROFILE, **p, "pins": c.pins}) + "\n", encoding="utf8"
    )
    with record.open("rb") as f:
        os.fsync(f.fileno())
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
    located, bindings = _read(c)
    p = ctx.plan["product"]
    expected = {
        item["role"]: item["sha256"] for item in bindings.values() if item["role"]
    }
    expected["record.json"] = snapshot.fingerprint(
        encode({"format": catalog.PROFILE, **p, "pins": c.pins}) + "\n"
    )
    require(
        product.payload == _payload(located.data, bindings)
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
    relink: Path | None = None,
    relink_sha256: str | None = None,
    preview: bool = False,
    source_format: Literal["wtmd", "json"] = "wtmd",
) -> Record:
    file = file.absolute()
    root = assets.absolute() if assets is not None else None
    require(
        relink is None or root is not None, "relink requires an explicit asset root"
    )
    if relink is not None:
        relink = relink.absolute()
    data = _source(file, source_format, expected)
    receipt = expected if expected is not None else digest(file)
    located = asset_links.locate(data, relink, relink_sha256)
    bound = _shared(located.data, _bindings(located, root))
    budget = _budget(file, root, located, bound)
    if not preview:
        with transaction(project, reading=True) as db:
            ready(db)
        budget.check(project, budget.asset_bytes)
    _intake(located.data, root, bound)
    if preview:
        with transaction(project, reading=True):
            return {
                "state": "preview",
                "storage": budget.report(project),
                **_product(located, bound, receipt),
            }
    inventory = snapshot.fingerprint(encode(bound))
    options = Transfer(
        source=str(file),
        source_format=source_format,
        sha256=receipt,
        trusted_digest=expected is not None,
        assets=str(root) if root is not None else None,
        inventory_sha256=inventory,
        relink=str(relink) if relink is not None else None,
        relink_sha256=located.sha256,
    )
    recipe = Recipe(
        kind="metadata-import",
        parameters=options.model_dump(
            mode="json",
            exclude={"relink", "relink_sha256"} if relink is None else set(),
        ),
    )
    # This direct service has already validated the snapshot, every binding
    # and the scientific contract. The runner rechecks them at launch for
    # both saved and immediate jobs. There are no project input pins.
    recipe = checked(recipe)
    project = project.resolve(strict=True)
    with transaction(project) as db:
        ready(db)
        job = jobs.register_recipe(project, db, recipe)
    result = runner.run(project, job["job"])
    require(
        result["state"] == "succeeded",
        f"metadata import failed for job {job['job']}: {result['detail']}",
    )
    return result
