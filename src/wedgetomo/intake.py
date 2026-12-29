"""Read-only intake checks and immutable publication of explicitly identified inputs."""

import hashlib
import os
import time
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path

from . import (
    __version__,
    capacity,
    catalog,
    entry,
    entry_contract,
    entry_report,
    falcon,
    intake_pixels,
    intake_records,
    jobs,
    maps,
    pixelio,
    profiles,
    runner,
    snapshot,
    transfer,
)
from . import science as s
from .bundle import parse_json
from .execution import Execution, Payload, Product
from .geometry import require
from .intake_pixels import HISTOGRAM, MANIFEST
from .measured import Asset
from .recipes import Intake, Recipe, Resources
from .requests import receipt
from .storage import Record, digest, encode, one, transaction

MAX_MANIFEST = 8 * 1024 * 1024


@dataclass(frozen=True)
class Inputs:
    options: Intake
    raw: bytes
    document: entry.Request
    files: dict[str, s.Resource]
    builds: tuple[s.Build, ...]

    def assets(self) -> tuple[s.Resource, ...]:
        manifest = s.Resource(
            path=f"staged/{MANIFEST}",
            role=MANIFEST,
            kind="metadata",
            size=len(self.raw),
            sha256=self.options.sha256,
        )
        return (
            manifest,
            *(
                a.model_copy(
                    update={
                        "path": f"staged/{a.role}",
                        "origin": Asset(path=a.path, sha256=a.sha256),
                    }
                )
                for a in self.files.values()
            ),
        )


def readers(encoding: str) -> tuple[s.Build, ...]:
    """Identify the invoked codec binary, including the compiled implementation."""
    result = []
    if encoding in ("falcon4-65001-native", "tiff-lzw-u16"):
        codec = pixelio.library("imagecodecs")
        require(
            codec.EER.available
            if encoding == "falcon4-65001-native"
            else codec.LZW.available,
            "required image decoder is unavailable",
        )
        modules = (
            "imagecodecs.imagecodecs",
            "imagecodecs._imcd",
            "imagecodecs._shared",
            "imagecodecs._shared_cython",
        )
        try:
            checks = [
                (name, digest(Path(str(import_module(name).__file__))))
                for name in modules
            ]
        except (OSError, ImportError) as exc:
            raise ValueError("incomplete imagecodecs installation") from exc
        result.append(
            s.Build(
                name="imagecodecs", version=codec.__version__, sha256=receipt(checks)
            )
        )
    if encoding == "tiff-lzw-u16":
        tf = pixelio.library("tifffile")
        impl = import_module("tifffile.tifffile")
        result.append(
            s.Build(
                name="tifffile",
                version=tf.__version__,
                sha256=digest(Path(str(impl.__file__))),
            )
        )
    return tuple(result)


def _builds(doc: entry.Request) -> tuple[s.Build, ...]:
    installed = profiles.installation()
    require(
        all(f.state == "verified" for f in installed),
        "restart worker after installation change",
    )
    entrypoint = s.Build(
        name="wedgetomo",
        version=__version__,
        sha256=receipt([item.model_dump(mode="json") for item in installed]),
    )
    return (entrypoint, *readers(getattr(doc.source, "encoding", "mrc2014-f32")))


def _load(source: Path) -> tuple[bytes, entry.Request]:
    resource = s.Resource(
        path=source.name, role=MANIFEST, kind="metadata", sha256="0" * 64
    )
    with snapshot.open_asset(source.parent, resource) as stream:
        raw = stream.read(MAX_MANIFEST + 1)
    require(len(raw) <= MAX_MANIFEST, "intake document exceeds 8 MiB")
    try:
        parse_json(raw.decode("utf8"))  # duplicate keys are ambiguous
        doc = entry.Request.model_validate_json(raw)
    except RecursionError as exc:
        raise ValueError("invalid intake document nesting") from exc
    return raw, doc


def _runtime(builds: tuple[s.Build, ...]) -> str:
    return receipt([b.model_dump(mode="json") for b in builds])


def _paths(file: Path, assets: Path, doc: entry.Request) -> dict[str, str]:
    return {
        MANIFEST: str(file),
        **{k: str(assets / a.path) for k, a in intake_pixels.files(doc).items()},
    }


def _contents(c: Recipe) -> Inputs:
    options = Intake.model_validate(c.parameters)
    raw, doc = _load(Path(options.source))
    require(
        hashlib.sha256(raw).hexdigest() == options.sha256, "intake document changed"
    )
    require(
        options.source_files == _paths(Path(options.source), Path(options.assets), doc),
        "intake path inventory changed",
    )
    builds = _builds(doc)
    require(_runtime(builds) == options.runtime, "intake runtime changed")
    return Inputs(options, raw, doc, intake_pixels.files(doc), builds)


def _definition(project: Path, source: Path, assets: Path | None) -> Recipe:
    source = source.absolute()
    raw, doc = _load(source)
    with transaction(project, reading=True) as db:
        project_id = one(db, "SELECT id FROM project")[0]
    root = assets.absolute() if assets else source.parent
    options = Intake(
        project=project_id,
        source_files=_paths(source, root, doc),
        source=str(source),
        assets=str(root),
        sha256=hashlib.sha256(raw).hexdigest(),
        runtime=_runtime(_builds(doc)),
    )
    return Recipe(
        kind="intake",
        parameters=options.model_dump(mode="json"),
        resources=Resources(timeout_s=3600),
    )


def _summary(c: Recipe, data: Inputs) -> Record:
    item = data.document.source
    selected = (
        item.selected
        if isinstance(item, entry.Series)
        else (item.included if isinstance(item, entry.Volume) else ())
    )
    return {
        "kind": "intake",
        "metadata": {
            "series_id": data.document.series,
            "profile": item.kind,
            "format": data.document.format,
            "ordered_ids": list(selected),
            "input_sha256": data.options.sha256,
            "receipt": receipt(c.model_dump(mode="json")),
            "readers": [b.model_dump(mode="json") for b in data.builds],
            "inputs": {k: a.sha256 for k, a in data.files.items()},
        },
    }


def _budget(data: Inputs) -> capacity.ImportBudget:
    sizes = {}
    for role, resource in data.files.items():
        with snapshot.open_asset(Path(data.options.assets), resource) as stream:
            sizes[role] = os.fstat(stream.fileno()).st_size
    item = data.document.source
    if isinstance(item, entry.Eer):
        groups = (item.expected_frames + item.group_size - 1) // item.group_size
        sizes[HISTOGRAM] = 1024 + 2 * falcon.PIXELS * groups
    return capacity.ImportBudget.estimate(len(data.raw), sizes, list(sizes))


def plan(c: Recipe) -> Record:
    data = _contents(c)
    budget = _budget(data)
    budget.check_memory()
    density = intake_pixels.inspect(
        Path(data.options.assets), data.document, data.files, pixels=True
    )
    if not isinstance(data.document.source, entry.Eer):
        entry_contract.chronology(
            intake_records.regular(data.document, data.assets(), density)
        )
    return {
        "commands": [],
        "outputs": [],
        "software": {"wedgetomo": __version__},
        "inherited": {},
        "product": _summary(c, data),
        "import_budget": asdict(budget),
    }


def preview(project: Path, file: Path, *, assets: Path | None = None) -> Record:
    """Read and verify the supplied ledger and its pixel relationships."""
    c = _definition(project, file, assets)
    prepared = plan(c)
    result = prepared["product"]
    cost = capacity.ImportBudget(**prepared["import_budget"]).report(project)
    cost["alternative"] = (
        "Use intake inspect without publishing or choose a project with more space."
    )
    return {
        "state": "preview",
        "storage": cost,
        "project": c.parameters["project"],
        **result["metadata"],
    }


def ingest(
    project: Path,
    file: Path,
    *,
    expected: str,
    assets: Path | None = None,
    save: bool = False,
) -> Record:
    c = _definition(project, file, assets)
    require(receipt(c.model_dump(mode="json")) == expected, "stale intake preview")
    saved = jobs.create(project, c)
    if save:
        return {"state": "new", "job": saved["job"], "receipt": expected}
    return runner.run(project, saved["job"])


def _execution(c: Recipe, data: Inputs) -> s.Execution:
    item = data.document.source
    settings: tuple[s.Setting, ...] = (
        s.Setting(name="profile", value=item.kind),
        s.Setting(name="intake_sha256", value=data.options.sha256),
        s.Setting(name="pitch", value=item.pitch_A, unit="Å/px"),
    )
    if isinstance(item, entry.Eer):
        settings += (
            s.Setting(name="group_size", value=item.group_size, unit="frames"),
            s.Setting(name="allocation", value=item.allocation),
            s.Setting(name="nominal", value=item.nominal_e_A2, unit="e/Å²"),
        )
    return s.Execution(
        operation="intake",
        adapter=data.document.format,
        producer="wedgetomo",
        builds=data.builds,
        environment_sha256=data.options.runtime,
        requested=settings,
        effective=settings,
        resources=tuple(
            s.Setting(name=k, value=v) for k, v in c.resources.model_dump().items()
        ),
        commands=(),
        verdict="fully-supported",
    )


def _body(
    c: Recipe,
    data: Inputs,
    density: maps.Density | None,
    counts: str | None,
    readout: falcon.Readout | None,
) -> tuple[Payload, Record, str]:
    doc = data.document
    item = doc.source
    assets = data.assets()
    if isinstance(item, entry.Eer):
        if readout is None or counts is None:
            raise ValueError("EER rendering is missing")
        result = s.Resource(
            path=f"staged/{HISTOGRAM}",
            role=HISTOGRAM,
            kind="stack",
            branch="original",
            size=1024 + 2 * falcon.PIXELS * len(readout.groups),
            sha256=counts,
        )
        member = intake_records.detector(doc.series, item, (*assets, result), readout)
    else:
        member = intake_records.regular(doc, assets, density)
    data_record = _summary(c, data)
    from . import entry_derived

    execution = _execution(c, data)
    text = (
        encode(
            {
                "format": catalog.PROFILE,
                **data_record,
                "pins": c.pins,
                **entry_derived.bind((member,), execution),
            }
        )
        + "\n"
    )
    return (
        Payload((member,), {}, execution=execution),
        data_record["metadata"],
        text,
    )


def execute(ctx: Execution, c: Recipe) -> Product:
    data = _contents(c)
    require(ctx.plan["product"] == _summary(c, data), "stale intake inputs")
    source = Path(data.options.assets)
    stage = ctx.directory / "incoming"
    budget = capacity.ImportBudget(**ctx.plan["import_budget"])
    remaining = budget.asset_bytes
    files = {MANIFEST: stage / MANIFEST}
    with files[MANIFEST].open("xb") as stream:
        stream.write(data.raw)
        stream.flush()
        os.fsync(stream.fileno())
    for name, asset in data.files.items():
        files[name] = stage / name
        remaining = transfer.copy_asset(
            ctx, source, asset, files[name], budget, remaining
        )
    budget.check(ctx.root, remaining)
    item = data.document.source
    density = None
    readout = None
    counts = None
    if isinstance(item, entry.Volume):
        with files["volume.mrc"].open("rb") as volume:
            density = maps.inspect_stream(
                volume,
                mask=False,
                preserve_pitch=True,
                angpix=item.pitch_A,
                origin_A=item.origin_A,
            )
    if isinstance(item, entry.Eer):
        files[HISTOGRAM] = stage / HISTOGRAM
        next_check = 0.0

        def check_render() -> None:
            nonlocal next_check
            ctx.check()
            now = time.monotonic()
            if now >= next_check:
                output = files[HISTOGRAM]
                written = output.stat().st_size if output.exists() else 0
                budget.check(ctx.root, max(0, remaining - written))
                next_check = now + 0.25

        with files["movie.eer"].open("rb") as f:
            readout = falcon.render(
                f,
                files[HISTOGRAM],
                item.expected_frames,
                item.group_size,
                item.pitch_A,
                item.nominal_e_A2,
                item.allocation,
                check=check_render,
            )
        remaining -= files[HISTOGRAM].stat().st_size
        counts = digest(files[HISTOGRAM])
        ctx.validated_output = receipt([counts, readout.model_dump(mode="json")])
    payload, meta, body = _body(c, data, density, counts, readout)
    require(remaining == 0, "incomplete intake")
    budget.check(ctx.root, 0)
    files["record.json"] = stage / "record.json"
    with files["record.json"].open("x", encoding="utf8") as stream_text:
        stream_text.write(body)
        stream_text.flush()
        os.fsync(stream_text.fileno())
    ctx.append(
        (
            encode(
                {
                    "intake": item.kind,
                    "series": data.document.series,
                    "files": sorted(files),
                    "ordered_ids": meta["ordered_ids"],
                }
            )
            + "\n"
        ).encode()
    )
    return Product("intake", meta, files, payload)


def _verify_eer(data: Inputs, item: entry.Eer, product: Product) -> falcon.Readout:
    if not product.payload or len(product.payload.members) != 1:
        raise ValueError("missing detector record")
    acq = product.payload.members[0].acquisition
    if not isinstance(acq, s.FalconAcquisition):
        raise ValueError("missing EER acquisition")
    info = falcon.Readout.model_validate(acq.readout.model_dump())
    with snapshot.open_asset(Path(data.options.assets), data.files["movie.eer"]) as f:
        entry_contract.check_frames(f, info)
    require(
        len(info.frames) == item.expected_frames
        and info.pitch_A == item.pitch_A
        and info.allocation == item.allocation
        and info.nominal_e_A2 == item.nominal_e_A2
        and info.group_size == item.group_size,
        "EER header or frames changed",
    )
    with product.files[HISTOGRAM].open("rb") as f:
        entry_contract.check_histogram(f, info)
    return info


def validate(ctx: Execution, c: Recipe, product: Product) -> None:
    data = _contents(c)
    item = data.document.source
    density = intake_pixels.inspect(
        Path(data.options.assets), data.document, data.files, pixels=False
    )
    expected = {k: a.sha256 for k, a in data.files.items()}
    readout = None
    counts = None
    if isinstance(item, entry.Eer):
        readout = _verify_eer(data, item, product)
        counts = digest(product.files[HISTOGRAM])
        require(
            ctx.validated_output == receipt([counts, readout.model_dump(mode="json")]),
            "changed detector readout after verified rendering",
        )
        expected[HISTOGRAM] = counts
    payload, meta, body = _body(c, data, density, counts, readout)
    expected[MANIFEST] = data.options.sha256
    expected["record.json"] = snapshot.fingerprint(body)
    require(
        ctx.plan["product"] == _summary(c, data)
        and product.kind == "intake"
        and product.metadata == meta
        and product.payload == payload
        and product.hashes == expected,
        "intake product disagrees with its source",
    )


def inspect(file: Path, *, assets: Path | None = None) -> entry_report.Report:
    """Return an offline assessment even when the researcher lacks some evidence."""
    from pydantic import ValidationError

    root = assets or file.parent
    series = None
    try:
        raw, doc = _load(file)
        series = doc.series
        sources = intake_pixels.files(doc)
        missing = []
        for resource in sources.values():
            try:
                with snapshot.open_asset(root, resource):
                    pass
            except FileNotFoundError:
                missing.append(resource.path)
        if missing:
            return entry_report.Report(
                status="incomplete",
                series=series,
                missing=tuple(missing),
                issues=(
                    "Locate the original files under the asset root and inspect again.",
                ),
            )
        if isinstance(doc.source, entry.Eer):
            return entry_report.Report(
                status="unavailable",
                series=series,
                issues=(
                    "Use detector inspect for events. Counts cannot establish tilt geometry.",
                ),
            )
        _builds(doc)
        density = intake_pixels.inspect(root, doc, sources, pixels=True)
        manifest = s.Resource(
            path=file.name,
            role=MANIFEST,
            kind="metadata",
            size=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
        )
        member = intake_records.regular(doc, (manifest, *sources.values()), density)
        entry_contract.chronology(member)
        return entry_report.assess(member)
    except ValidationError as exc:
        errors = exc.errors(include_url=False, include_input=False)
        problems = tuple(".".join(map(str, e["loc"])) + " " + e["msg"] for e in errors)
        return entry_report.Report(
            status="incomplete"
            if all(e["type"] == "missing" for e in errors)
            else "contradictory",
            series=series,
            issues=problems,
        )
    except FileNotFoundError:
        return entry_report.Report(
            status="incomplete",
            series=series,
            missing=(file.name,),
            issues=("Supply the manifest and its asset directory.",),
        )
    except (OSError, ImportError) as exc:
        return entry_report.Report(
            status="unavailable", series=series, issues=(str(exc),)
        )
    except ValueError as exc:
        return entry_report.Report(
            status="contradictory", series=series, issues=(str(exc),)
        )
