"""Scientific project services. Plans are inspected before saving and again before execution."""

import sqlite3
from copy import deepcopy
from pathlib import Path

from . import __version__, catalog, imports, maps
from .execution import Execution, Product
from .geometry import require
from .recipes import MEASURED, SCIENTIFIC, Recipe
from .storage import Record, artifact_path, encode, one, transaction, verified


def _exclude(c: Recipe, parent: Record) -> Record:
    data: Record = deepcopy(parent["metadata"])
    p = c.effective()
    ids = set(p["ids"])
    prior = data["ordered_ids"]
    require(
        ids < set(prior),
        "exclusions must be a proper subset of currently selected views",
    )
    data["ordered_ids"] = [x for x in prior if x not in ids]
    for view in data["views"]:
        if view["id"] in ids:
            view["exclusion"] = p["reason"]
            data["excluded"][view["id"]] = p["reason"]
    data["override"] = {
        "source": parent["revision"],
        "prior": prior,
        "excluded": p["ids"],
        "reason": p["reason"],
    }
    # A change in membership cannot inherit volumes computed from a different set.
    for key in ("volumes", "assets", "revision_of"):
        data.pop(key, None)
    data["eligibility"] = {
        "exclude": "available",
        "collect": "available",
        "reconstruct": "selection has no qualified reconstruction recipe",
    }
    return data


def _collect(c: Recipe, inherited: Record) -> Record:
    name = c.effective()["name"]
    if "previous" in inherited:
        require(
            inherited["previous"]["metadata"]["name"] == name,
            "collection name differs from previous revision",
        )
    members = [
        {
            "series_id": entry["metadata"]["series_id"],
            "revision": entry["revision"],
            "ordered_ids": entry["metadata"]["ordered_ids"],
        }
        for role, entry in inherited.items()
        if role.startswith("member.")
    ]
    require(
        len({m["series_id"] for m in members}) == len(members),
        "ambiguous repeated series in collection",
    )
    return {"name": name, "members": members, "previous": c.pins.get("previous")}


def retained_grid(root: Path, rid: str, role: str, metadata: Record) -> maps.Grid:
    """Current-use check on the stored pixels, independent of the historical verdict."""
    declared = maps.Grid.model_validate_json(encode(metadata["grid"]))
    sample = declared.angpix if metadata.get("sampling_source") == "supplied" else None
    current = maps.inspect(
        artifact_path(root, rid, role), mask=role == "mask.mrc", angpix=sample
    )
    maps.compatible(declared, current.grid)
    return declared


def _link(root: Path, c: Recipe, inherited: Record) -> Record:
    require(
        inherited["mask"]["pins"]["reference"] == c.pins["reference"],
        "mask belongs to another reference revision",
    )
    grids = {
        name: retained_grid(root, item["revision"], name + ".mrc", item["metadata"])
        for name, item in inherited.items()
    }
    maps.compatible(grids["reference"], grids["mask"])
    maps.compatible(grids["reference"], grids["volume"], same_shape=False)
    require(
        all(
            a <= b
            for a, b in zip(
                grids["reference"].shape_xyz, grids["volume"].shape_xyz, strict=True
            )
        ),
        "reference exceeds volume dimensions",
    )
    return {
        "roles": c.pins,
        "grid": grids["reference"].model_dump(mode="json"),
        "eligibility": {"inspect": "available", "pick": "no qualified particle picker"},
    }


def attached_grid(root: Path, rid: str, data: Record, index: int) -> maps.Grid:
    """An older import can be readable even when today it cannot supply a map."""
    volumes = data["volumes"]
    require(0 <= index < len(volumes), "no such associated volume")
    volume = volumes[index]
    role = data["assets"][volume["file"]["path"]]
    return retained_grid(
        root,
        rid,
        role,
        {"grid": {"shape_xyz": volume["shape_xyz"], "angpix": volume["angpix"]}},
    )


def _extract(root: Path, c: Recipe, parent: Record) -> Record:
    index = c.effective()["index"]
    grid = attached_grid(root, parent["revision"], parent["metadata"], index)
    volumes = parent["metadata"]["volumes"]
    volume = volumes[index]
    role = parent["metadata"]["assets"][volume["file"]["path"]]
    path = artifact_path(root, parent["revision"], role)
    return {
        "kind": "tomogram",
        "metadata": {
            "volume": volume,
            "grid": grid.model_dump(mode="json"),
            "source_role": role,
            "eligibility": {"link": "available"},
        },
        "files": {"volume.mrc": str(path)},
        "sha256": {"volume.mrc": volume["file"]["sha256"]},
    }


def plan(root: Path, c: Recipe, *, launch: bool = False) -> Record:
    if c.kind == "sta":
        from . import sta_jobs

        return sta_jobs.plan(root, c)
    if c.kind == "intake":
        from .intake import plan as intake_plan

        return intake_plan(root, c)
    with transaction(root, reading=True) as db:
        inherited = catalog.inherit(root, db, c)
        if c.kind in SCIENTIFIC:
            from .processing import plan as process_plan

            return process_plan(db, c, inherited, launch=launch)
    if c.kind in MEASURED:
        from .adapters import resolve

        adapter = resolve(c)
        if "alignment" in inherited:
            from .measured_comparison import recheck_alignment

            parent = inherited["alignment"]
            recheck_alignment(root, parent, adapter.series(root, parent))
        return adapter.plan(root, inherited, launch=launch)
    if c.kind == "metadata-import":
        from .transfer import plan as transfer_plan

        budget: Record = {}
        result = transfer_plan(c, budget=budget)
    elif c.kind == "import":
        if "reference" in inherited:
            ref = inherited["reference"]
            retained_grid(root, ref["revision"], "reference.mrc", ref["metadata"])
        result = imports.inspect(c, inherited)
    elif c.kind == "extract-volume":
        result = _extract(root, c, inherited["alignment"])
    elif c.kind == "exclude":
        result = {"kind": "selection", "metadata": _exclude(c, inherited["series"])}
    elif c.kind == "collect":
        result = {"kind": "collection", "metadata": _collect(c, inherited)}
    else:
        result = {"kind": "association", "metadata": _link(root, c, inherited)}
    return {
        "commands": [],
        "outputs": [],
        "software": {"wedgetomo": __version__},
        "inherited": inherited,
        "product": result,
        **({"import_budget": budget} if c.kind == "metadata-import" else {}),
    }


def execute(ctx: Execution, c: Recipe) -> Product:
    ctx.check()
    if c.kind == "sta":
        from . import sta_jobs

        return sta_jobs.execute(ctx, c)
    if c.kind in SCIENTIFIC:
        from .processing import execute as run_process

        return run_process(ctx, c)
    if c.kind in MEASURED:
        from .adapters import resolve

        return resolve(c).execute(ctx)
    if c.kind == "intake":
        from .intake import execute as run_intake

        return run_intake(ctx, c)
    if c.kind == "metadata-import":
        from .transfer import execute as import_metadata

        return import_metadata(ctx, c)
    p = ctx.plan["product"]
    files = {key: Path(value) for key, value in p.get("files", {}).items()}
    for role, path in files.items():
        imports.source(path, p["sha256"][role])
    if "record.json" not in files:
        path = ctx.directory / "record.json"
        with path.open("x", encoding="utf8") as f:
            f.write(
                encode(
                    {
                        "format": catalog.PROFILE,
                        "kind": p["kind"],
                        "metadata": p["metadata"],
                        "pins": c.pins,
                    }
                )
                + "\n"
            )
        files["record.json"] = path
    ctx.append(
        (
            encode(
                {
                    "operation": c.kind,
                    "pins": c.pins,
                    "kind": p["kind"],
                    "verified": sorted(files),
                }
            )
            + "\n"
        ).encode()
    )
    return Product(p["kind"], p["metadata"], files)


def _ordinary(
    ctx: Execution, db: sqlite3.Connection, rev: str, c: Recipe, product: Product
) -> None:
    """Validate a deterministic catalog operation."""
    p = ctx.plan["product"]
    require(
        p["kind"] == product.kind and p["metadata"] == product.metadata,
        "unexpected scientific result",
    )
    for role, path in p.get("files", {}).items():
        expected = p["sha256"][role]
        require(product.hashes[role] == expected, f"changed {role} at publication")
        imports.source(Path(path), expected)
        if c.kind == "import" and c.effective()["track_source"]:
            db.execute("INSERT INTO external_refs VALUES(?,?,?)", (rev, path, expected))
    if "record.json" not in p.get("files", {}):
        require(
            artifact_path(ctx.root, rev, "record.json").read_bytes()
            == (
                encode(
                    {
                        "format": catalog.PROFILE,
                        "kind": p["kind"],
                        "metadata": p["metadata"],
                        "pins": c.pins,
                    }
                )
                + "\n"
            ).encode(),
            "derived record changed",
        )
    require(
        set(product.files) == {*p.get("files", {}), "record.json"},
        "unexpected catalog file inventory",
    )


def validate(
    ctx: Execution, db: sqlite3.Connection, rev: str, c: Recipe, product: Product
) -> None:
    """Run inside the provisional success transaction, after the last managed copy."""
    if c.kind == "sta":
        from . import sta_jobs

        sta_jobs.validate(ctx, c, product)
        from . import sta_files

        sta_files.register(ctx, db, rev, product)
    elif c.kind in SCIENTIFIC:
        from .processing import validate as check_product

        check_product(ctx, db, c, product)
    elif c.kind == "intake":
        from .intake import validate as validate_intake

        validate_intake(ctx, c, product)
    elif c.kind == "metadata-import":
        from .transfer import validate as validate_transfer

        validate_transfer(ctx, c, product)
    elif c.kind in MEASURED:
        from .adapter_io import verify_proof

        verify_proof(ctx, product)
    else:
        _ordinary(ctx, db, rev, c, product)
    catalog.seal(db, rev)
    actual = catalog.history(db, rev)
    require(
        actual["pins"] == c.pins and actual["digests"] == product.hashes,
        "inconsistent publication",
    )
    for role in product.hashes:
        verified(ctx.root, db, rev, role)
    require(
        one(db, "SELECT snapshot FROM attempts WHERE id=?", ctx.attempt)[0]
        == encode(ctx.plan),
        "unexpected execution plan",
    )
