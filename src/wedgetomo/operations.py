"""Resolve user references once and inspect or submit the resulting definition."""

import json
import os
import shutil
from pathlib import Path

from . import catalog, diagnostics, folders, jobs, native, runner, workflow
from .geometry import require
from .measured import read_series
from .provenance import alignment_input
from .recipes import FOLDERS, MEASURED, Recipe, Resources
from .series import source_data
from .storage import Record, digest, one, regular, transaction


def job_number(root: Path, token: str) -> int:
    with transaction(root, reading=True) as db:
        return folders.number(db, root.resolve(), token)


def pin(root: Path, token: str) -> str:
    with transaction(root, reading=True) as db:
        return folders.revision(db, root.resolve(), token)


def _source(name: str, options: Record) -> Record:
    source = Path(name)
    require(not source.is_symlink(), "unsafe source link")
    if source.is_dir():
        candidates = [
            source / "series.json",
            *source.glob("*.mdoc"),
            *(source / "metadata").glob("*.mdoc"),
        ]
        existing = [p for p in candidates if p.exists() or p.is_symlink()]
        require(
            len(existing) == 1,
            "missing or ambiguous series.json or MDOC, select an exact file",
        )
        source = existing[0]
        require(not source.parent.is_symlink(), "unsafe metadata directory")
    require(
        regular(source),
        f"expected a regular MRC, MDOC or measured JSON file at {source}",
    )
    source = source.resolve(strict=True)
    kind = options.get("type")
    sha = options["sha256"] if "sha256" in options else digest(source)
    if kind == "acquisition" or (kind is None and source.suffix.lower() == ".mdoc"):
        from .acquisition import freeze

        kind = "acquisition"
        options = freeze(source, options)
    if kind is None:
        require(source.suffix.lower() == ".json", "specify --type for an MRC map")
        kind = (
            "alignment"
            if "alignment" in read_series(source, sha).applied
            else "tilt-series"
        )
    if kind in ("tilt-series", "alignment"):
        options["assets"] = str(
            Path(options.get("assets", source.parent)).resolve(strict=True)
        )
    return {**options, "type": kind, "source": str(source), "sha256": sha}


def definition(
    root: Path,
    operation: str,
    inputs: list[str],
    roles: dict[str, str],
    parameters: Record,
    resources: Resources,
    backend: str | None = None,
) -> jobs.Definition:
    """Resolve all connections under the same project lock, then keep only revision IDs."""
    root = root.resolve(strict=True)
    require(all(s.strip() for s in inputs), "empty input")
    options = parameters.copy()
    require(operation == "collect" or len(inputs) == 1, "provide exactly one --input")
    links = dict(roles)
    if operation == "collect":
        require(inputs, "provide at least one --input")
        require(
            not any(key.startswith("member.") for key in links), "duplicate member role"
        )
        links.update({f"member.{i:04}": ref for i, ref in enumerate(inputs)})
    elif operation == "import":
        options = _source(inputs[0], options)
    else:
        role = {
            "exclude": "series",
            "align": "series",
            "reconstruct": "alignment",
            "extract-volume": "alignment",
            "link": "volume",
        }.get(operation)
        if role is None:
            raise ValueError("unsupported operation")
        require(role not in links, "duplicate primary input role")
        links[role] = inputs[0]
    with transaction(root, reading=True) as db:
        pins = {k: folders.revision(db, root, v) for k, v in links.items()}
        if operation in ("align", "reconstruct"):
            require(len(pins) == 1, "unexpected native operation inputs")
            rid = next(iter(pins.values()))
            kind = one(db, "SELECT kind FROM revisions WHERE id=?", rid)[0]
            require(
                backend in (("imod",) if operation == "align" else ("imod", "relion")),
                f"unsupported {operation} backend",
            )
            if kind == (
                "tilt-series" if operation == "align" else "measured-alignment"
            ):
                return Recipe.model_validate(
                    {
                        "kind": "measured-align"
                        if operation == "align"
                        else f"measured-{backend}",
                        "pins": pins,
                        "parameters": options,
                        "resources": resources,
                    }
                )
            if operation == "align" and kind in ("measured-alignment", "alignment"):
                raise ValueError(
                    "alignment already applied, refusing double correction"
                )
            require(
                kind == ("prepared" if operation == "align" else "alignment"),
                f"{kind} is not eligible for the {operation} profile",
            )
            return jobs.Config.model_validate(
                {
                    "kind": "align" if operation == "align" else backend,
                    "input": rid,
                    "parameters": options,
                    "resources": resources,
                }
            )
    require(backend in (None, "wedge"), "unsupported backend")
    return Recipe.model_validate(
        {"kind": operation, "pins": pins, "parameters": options, "resources": resources}
    )


def _p1(root: Path, c: jobs.Config) -> Record:
    if not c.input or c.kind == "probe":
        raise ValueError("expected a connected alignment or reconstruction")
    with transaction(root, reading=True) as db:
        jobs.check_pin(db, c)
        if c.kind == "align":
            b, path = source_data(root, db, c.input)
            b.verify(path)
        else:
            _, b, _, _ = alignment_input(root, db, c.input)
    return {
        "source_profile": "P1 synthetic",
        "ordered_ids": list(b.selection),
        "excluded": {v.id: v.exclusion for v in b.views if v.exclusion},
        "series_id": b.series,
        "angpix": b.pixel_A,
        "stack_xy": [160, 160],
        "applied": list(b.history)
        + ([] if c.kind == "align" else ["global_translation"]),
        "acquisition": {"voltage_kv": b.optics.voltage_kV},
        "ctf_corrected": False,
        "dose_weighted": False,
        "coordinates": b.frame,
        "dose_records": len(b.selection),
        "ctf_records": len(b.selection),
        "output_xyz": [
            160,
            160,
            len(b.selection) if c.kind == "align" else c.effective()["thickness_px"],
        ],
    }


def backend_name(c: jobs.Definition) -> str:
    if isinstance(c, Recipe):
        return MEASURED.get(c.kind, "wedge")
    return "imod" if c.kind == "align" else c.kind


def _preview_tools(backend: str) -> str:
    if backend == "wedge":
        return "Built in"
    if backend == "imod":
        root = os.environ.get("IMOD_DIR")
        if not root:
            return "Missing IMOD_DIR"
        version = Path(root) / "VERSION"
        if not version.is_file() or version.read_text().strip() != "5.1.12":
            return "Expected IMOD 5.1.12"
    if backend == "relion" and not shutil.which(diagnostics.RELION):
        return "Missing RELION reconstruction program"
    return "Runtime version and identity checked before launch"


def preview(root: Path, c: jobs.Definition, output: str | None = None) -> Record:
    """A read-only scientific preview. No backend probes, allocation or filesystem exports."""
    root = root.resolve(strict=True)
    cost: Record = {}
    if isinstance(c, Recipe):
        plan = workflow.plan(root, c)
        if "import_budget" in plan:
            from .capacity import ImportBudget

            cost["storage"] = ImportBudget(**plan["import_budget"]).report(root)
        c = jobs.with_sources(c, plan)
        data = plan["product"]["metadata"]
        operation = FOLDERS[c.kind]
        pins = c.pins
        sources = {role: item["kind"] for role, item in plan["inherited"].items()}
        scope = data.get("source_profile", plan["product"]["kind"])
    else:
        data = _p1(root, c)
        operation = "AlignTiltSeries" if c.kind == "align" else "ReconstructTomograms"
        key = "series" if c.kind == "align" else "alignment"
        pins = {key: str(c.input)}
        sources = {key: "prepared" if c.kind == "align" else "alignment"}
        scope = "P1 synthetic"
    with transaction(root, reading=True) as db:
        number = int(
            one(
                db,
                "SELECT COALESCE((SELECT seq FROM sqlite_sequence WHERE name='jobs'),0)+1",
            )[0]
        )
        folder = folders.destination(root, db, operation, number, output)
    members = data.get("members", [])
    ids = data.get("ordered_ids", [])
    backend = backend_name(c)
    source_info = {
        key: data[key]
        for key in (
            "series_id",
            "frames",
            "unknown",
            "producer",
            "producer_version",
            "gain_sha256",
            "mdoc_sha256",
            "mrc_version",
            "raw_revision",
            "ctf_records",
            "dose_records",
            "output_xyz",
            "coordinates",
            "sampling",
            "angpix",
            "stack_xy",
            "binning",
            "applied",
            "dose_weighted",
            "ctf_corrected",
            "grid",
            "values",
            "minimum",
            "maximum",
            "override",
            "revision_of",
            "physical_hand",
            "defocus_hand",
            "sampling_source",
            "members",
            "eligibility",
        )
        if key in data
    }
    excluded = data.get("excluded", {})
    if members and c.kind == "collect":
        members_meta = [
            v["metadata"]
            for role, v in plan["inherited"].items()
            if role.startswith("member.")
        ]
        excluded = {m["series_id"]: m["excluded"] for m in members_meta}
        source_info["members"] = [
            {
                k: m[k]
                for k in ("series_id", "angpix", "applied", "ordered_ids", "excluded")
            }
            for m in members_meta
        ]
    if "views" in data:
        selected = [v for v in data["views"] if v["id"] in ids]
        source_info["ctf_records"] = sum(v.get("ctf") is not None for v in selected)
        source_info["dose_records"] = sum(
            v.get("pre_exposure_e_A2") is not None for v in selected
        )
        if any("exposure_e_A2" in v for v in selected):
            source_info["exposure_dose_records"] = sum(
                v.get("exposure_e_A2") is not None for v in selected
            )
    if "dose_records" in source_info:
        # Keep the original JSON key for clients that count pre-exposure values.
        source_info["prior_dose_records"] = source_info["dose_records"]
    if "acquisition" in data:
        source_info["voltage_kv"] = data["acquisition"]["voltage_kv"]
    if data.get("fit"):
        source_info["alignment"] = data["fit"]["method"]
    return {
        "state": "preview",
        **cost,
        "operation": operation,
        "backend": backend,
        "profile": scope,
        "config": c.model_dump(mode="json"),
        "effective": c.effective(),
        "resources": c.resources.model_dump(),
        "pins": pins,
        "sources": sources,
        "folder": folder,
        "next_job": number,
        "series_count": len(members) or int("series_id" in data),
        "included": len(ids) + sum(len(m["ordered_ids"]) for m in members),
        "ordered_ids": ids,
        "excluded": excluded,
        "metadata": source_info,
        "compatibility": "Conditional" if backend != "wedge" else "Verified",
        "runtime": _preview_tools(backend),
        "restrictions": plan["capability"]["limits"]
        if isinstance(c, Recipe) and c.kind in MEASURED
        else "CPU only. Valid for the declared profile and exact inputs. No implicit changes to pixels.",
        **(
            {
                "native_plan": {
                    k: plan[k] for k in ("commands", "outputs", "stdin", "capability")
                }
            }
            if isinstance(c, Recipe) and c.kind in MEASURED
            else {}
        ),
        "published": False,
        "launched": False,
    }


def submit(
    root: Path,
    c: jobs.Definition,
    *,
    output: str | None = None,
    dry_run: bool = False,
    save_only: bool = False,
) -> Record:
    require(not (dry_run and save_only), "preview and save-only are exclusive")
    if dry_run:
        return preview(root, c, output)
    if isinstance(c, jobs.Config):
        _p1(root, c)
        if not save_only:
            native.plan(root, c)
    elif c.kind in MEASURED and not save_only:
        # Refuse incompatible installations before allocating a job number.
        workflow.plan(root, c, launch=True)
    saved = jobs.create(root, c, output=output, browse=True)
    if save_only:
        return {"state": "new", **saved}
    return runner.run(root, saved["job"])


def listing(root: Path) -> list[Record]:
    with transaction(root, reading=True) as db:
        rows = db.execute("""SELECT j.id,j.kind,j.input,j.config,f.path AS folder,
              COALESCE(a.state,'new') AS state,a.number,r.id AS revision
              FROM jobs j LEFT JOIN job_folders f ON f.job=j.id
              LEFT JOIN attempts a ON a.job=j.id AND a.number=(SELECT MAX(number) FROM attempts WHERE job=j.id)
              LEFT JOIN revisions r ON r.attempt=a.id WHERE j.hidden=0 ORDER BY j.id""")
        result = []
        pending = jobs.queued(db)
        for row in rows:
            item = jobs.current(db, row)
            if item["id"] in pending:
                item.update(state="queued", queued=pending[item["id"]])
            config = json.loads(item.pop("config"))
            item["backend"] = (
                "imod"
                if item["kind"] == "align"
                else item["kind"]
                if item["kind"] in ("imod", "relion")
                else "wedge"
            )
            item["backend"] = MEASURED.get(item["kind"], item["backend"])
            item["pins"] = config.get(
                "pins", {"input": item["input"]} if item["input"] else {}
            )
            result.append(item)
        return result


def compatibility(root: Path, token: str | None, operation: str | None) -> Record:
    if token is None:
        from .adapters import ADAPTERS

        return {
            "measured": [a.capability() for a in ADAPTERS.values()],
            "scope": "CPU only",
            "paths": {
                "Wedge": "SerialEM MDOC/TIFF inventory, measured v1, selections, collections and MRC2014 maps",
                "IMOD 5.1.12": "P1 global fiducials or TS_1 patch tracking and weighted reconstruction",
                "RELION 5.1.1 double": "P1 or TS_1 unweighted reconstruction from aligned pixels",
                "Other backends and GPU": "Unverified",
            },
        }
    from .series import describe

    rid = pin(root, token)
    rev = describe(root, rid)
    eligibility = dict(rev["metadata"].get("eligibility", {}))
    if rev["kind"] == "prepared":
        eligibility = {"align": "P1 global fiducials with IMOD 5.1.12"}
    if rev["kind"] == "alignment":
        eligibility = {"reconstruct": "P1 IMOD 5.1.12 or RELION 5.1.1 double"}
    if any(a["status"] != "available" for a in rev["artifacts"]):
        eligibility = dict.fromkeys(eligibility, "missing or changed retained file")
    elif rev["kind"] in ("tomogram", "mask", "reference"):
        role = "volume" if rev["kind"] == "tomogram" else rev["kind"]
        try:
            workflow.retained_grid(root.resolve(), rid, role + ".mrc", rev["metadata"])
            if role == "mask":
                reference = describe(root, rev["pins"]["reference"])
                require(
                    all(
                        item["status"] == "available" for item in reference["artifacts"]
                    ),
                    "missing or changed reference",
                )
                workflow.retained_grid(
                    root.resolve(),
                    reference["revision"],
                    "reference.mrc",
                    reference["metadata"],
                )
        except (OSError, ValueError) as exc:
            eligibility["link"] = f"unsupported retained map ({exc})"
    elif rev["kind"] == "measured-alignment" and rev["metadata"].get("volumes"):
        blocked = []
        for index in range(len(rev["metadata"]["volumes"])):
            try:
                workflow.attached_grid(root.resolve(), rid, rev["metadata"], index)
            except (OSError, ValueError):
                blocked.append(index)
        if blocked:
            eligibility["extract-volume"] = (
                f"unsupported map indices {blocked}, check each requested index"
            )
    if not catalog.current_input(rev["kind"], rev["metadata"]):
        eligibility = dict.fromkeys(
            eligibility,
            "read-only historical input, re-import or recompute with current checks",
        )
    elif rev["metadata"].get("native_profile") and rev["kind"] in (
        "tilt-series",
        "measured-alignment",
    ):
        recipe = (
            Recipe(kind="measured-align", pins={"series": rid})
            if rev["kind"] == "tilt-series"
            else Recipe(kind="measured-imod", pins={"alignment": rid})
        )
        try:
            workflow.plan(root.resolve(), recipe)
        except (OSError, ValueError) as exc:
            eligibility[
                "align" if recipe.kind == "measured-align" else "reconstruct"
            ] = f"unavailable ({exc})"
    if operation:
        eligibility = {operation: eligibility.get(operation, "no qualified connection")}
    return {
        "revision": rid,
        "kind": rev["kind"],
        "eligibility": eligibility,
        "scope": "Input profile only. Use --check on the proposed job for all inputs.",
    }


def configuration(root: Path, job: int) -> Record:
    with transaction(root, reading=True) as db:
        return jobs.get(db, job, visible=False).model_dump(mode="json")


def info(root: Path, job: int) -> Record:
    from .series import describe

    result = jobs.status(root, job)
    assert isinstance(result, dict)
    with transaction(root, reading=True) as db:
        folder = db.execute(
            "SELECT path FROM job_folders WHERE job=?", (job,)
        ).fetchone()
        result["folder"] = folder[0] if folder else None
    result["results"] = [
        describe(root, r["revision"]) for r in result["attempts"] if r["revision"]
    ]
    return result
