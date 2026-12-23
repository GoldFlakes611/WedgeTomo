"""Inspect external sources before creating a job or accepting a revision."""

from pathlib import Path

from . import acquisition, catalog, maps, ts1
from .geometry import require
from .measured import Series, read_series
from .measured_audit import audit
from .recipes import Import, Recipe
from .storage import Record, digest, encode, regular


def source(path: Path, expected: str) -> Path:
    require(
        path.is_absolute() and path.resolve() == path and regular(path),
        f"missing or unsafe source {path}",
    )
    require(digest(path) == expected, f"source digest mismatch {path.name}")
    return path


def series_summary(series: Series) -> Record:
    return {
        "series_id": series.series_id,
        "coordinates": series.coordinates,
        "acquisition": series.acquisition.model_dump(mode="json"),
        "sampling": series.sampling.model_dump(mode="json"),
        "angpix": series.sampling.angpix,
        "stack_xy": list(series.stack_xy),
        "stack_sha256": series.stack.sha256,
        "binning": series.binning,
        "applied": list(series.applied),
        "ctf_corrected": series.ctf_corrected,
        "dose_weighted": series.dose_weighted,
        "views": [v.model_dump(mode="json") for v in series.views],
        "ordered_ids": list(series.included),
        "excluded": {v.id: v.exclusion for v in series.views if v.exclusion},
        "fit": series.fit.model_dump(mode="json") if series.fit else None,
        "physical_hand": series.physical_hand.model_dump(mode="json")
        if series.physical_hand
        else None,
        "defocus_hand": series.defocus_hand.model_dump(mode="json")
        if series.defocus_hand
        else None,
    }


def _measured(p: Import, path: Path) -> tuple[str, Record, dict[str, Path]]:
    series = read_series(path, p.sha256)
    aligned = "alignment" in series.applied
    require(
        (p.type == "alignment") == aligned,
        "measured record and applied alignment disagree",
    )
    base = Path(str(p.assets)).resolve(strict=True)
    audit(series, base)
    if series.fit and series.fit.transforms.path.lower().endswith(".xf"):
        xf = base / series.fit.transforms.path
        require(xf.stat().st_size <= 16_000_000, "oversized global XF")
        lines = xf.read_text().splitlines()
        require(
            len(lines) == len(series.views),
            "XF length differs from declared section count",
        )
        for line, view in zip(lines, series.views, strict=True):
            transform = view.transform
            require(
                transform is not None
                and list(map(float, line.split()))
                == [*transform.matrix, *transform.shift_px],
                f"XF contradicts declared transform at {view.id}",
            )
    files = {"record.json": path}
    volumes = {
        v.file.path: f"tomogram-{i:04}.mrc" for i, v in enumerate(series.volumes)
    }
    mapping: dict[str, str] = {}
    for i, asset in enumerate(series.assets()):
        role = "aligned.mrc" if aligned else "stack.mrc"
        if asset != series.stack:
            role = volumes.get(asset.path, f"asset-{i:04}")
        mapping[asset.path] = role
        file = base / asset.path
        require(regular(file), f"unsafe asset {asset.path}")
        files[role] = file
    meta = {
        "source_profile": series.profile,
        **series_summary(series),
        "prepared_xy": list(series.prepared_xy),
        "assets": mapping,
        "volumes": [v.model_dump(mode="json") for v in series.volumes],
        "eligibility": {
            "collect": "available",
            "exclude": "available",
            "extract-volume": "available" if volumes else "no associated volumes",
            "reconstruct": "requires qualified alignment evidence",
            "align": "already aligned"
            if aligned
            else "requires qualified prepared pixels",
        },
    }
    profile = ts1.profile(series)
    if profile:
        meta["native_profile"] = profile
        if aligned:
            meta["eligibility"]["reconstruct"] = ts1.READERS
        else:
            meta["eligibility"]["align"] = (
                "IMOD 5.1.12 CPU global patch tracking, fixed measured tilts"
            )
    return ("measured-alignment" if aligned else "tilt-series"), meta, files


def inspect(c: Recipe, inherited: Record) -> Record:
    p = Import.model_validate(c.parameters)
    path = source(Path(p.source), p.sha256)
    if p.type == "acquisition":
        kind = "acquisition"
        meta, files = acquisition.inspect(p, path)
    elif p.type in ("tilt-series", "alignment"):
        kind, meta, files = _measured(p, path)
    else:
        kind = p.type
        m = maps.inspect(path, mask=kind == "mask", angpix=p.angpix)
        if kind == "mask":
            reference = inherited["reference"]
            maps.compatible(
                m.grid,
                maps.Grid.model_validate_json(encode(reference["metadata"]["grid"])),
            )
            require(
                p.sha256 != reference["digests"]["reference.mrc"],
                "mask duplicates reference",
            )
        meta = {
            "source_profile": "MRC2014",
            **m.model_dump(mode="json"),
            "eligibility": {
                "inspect": "available",
                "link": "available",
                "reconstruct": "no source projections or alignment",
                "refine": "no particle and half-set evidence",
            },
        }
        files = {("volume" if kind == "tomogram" else kind) + ".mrc": path}
    if kind in catalog.MEASURED:
        meta["verified_by"] = catalog.INTAKE
    if "previous" in inherited:
        old = inherited["previous"]
        require(
            old["metadata"].get("series_id") == meta.get("series_id"),
            "revised series has a different identity",
        )
        meta["revision_of"] = {
            "revision": old["revision"],
            "record_sha256": old["record_sha256"],
            "reason": p.reason,
        }
    hashes = {role: digest(file) for role, file in files.items()}
    require(hashes[next(iter(files))] == p.sha256, "changed import source")
    if p.type == "acquisition":
        require(
            {
                ("gain" if role == "gain.mrc" else file.name): hashes[role]
                for role, file in files.items()
                if role != "source.mdoc"
            }
            == p.dependencies,
            "acquisition dependencies changed after inspection",
        )
    if p.type in ("tilt-series", "alignment"):
        parsed = read_series(path, p.sha256)
        if "acquisition" in inherited:
            acquisition.match(parsed, inherited["acquisition"])
            meta["raw_revision"] = c.pins["acquisition"]
        for asset in parsed.assets():
            require(
                hashes[meta["assets"][asset.path]] == asset.sha256,
                "source changed after audit",
            )
    sources = {role: str(file) for role, file in files.items()}
    require(
        p.source_files is None or p.source_files == sources,
        "import dependencies differ from frozen source paths",
    )
    return {
        "kind": kind,
        "metadata": meta,
        "files": sources,
        "sha256": hashes,
    }
