"""Stage external ModelAngelo inputs without invoking a model or downloading weights."""

from __future__ import annotations

import hashlib
import importlib.metadata
import re
import shutil
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, model_validator

from . import sta_assets, sta_files, sta_jobs, sta_native, sta_relion, storage
from .capacity import MIB
from .geometry import require
from .measured import Name, Record, Sha
from .recipes import AnalysisRequest, Recipe


class Protein(Record):
    path: Name
    sha256: Sha
    source: Name

    def read(self) -> tuple[bytes, list[int]]:
        src = Path(self.path)
        require(src.is_absolute() and storage.regular(src), "missing protein FASTA")
        data = src.read_bytes()
        require(
            hashlib.sha256(data).hexdigest() == self.sha256, "changed protein FASTA"
        )
        sizes: list[int] = []
        for line in data.decode("utf-8-sig").splitlines():
            text = line.strip()
            if not text:
                continue
            if text.startswith(">"):
                require(text[1:].strip(), "empty protein FASTA header")
                sizes.append(0)
                continue
            require(
                sizes and re.fullmatch("[a-zA-Z]+", text), "expected a protein FASTA"
            )
            sizes[-1] += len(text)
        require(sizes and min(sizes) > 0, "missing protein FASTA sequence")
        return data, sizes


class Handoff(Record):
    protein: Protein | None = None
    devices: tuple[Annotated[int, Field(ge=0)], ...] = (0,)
    executable: Literal["model_angelo", "relion_python_modelangelo"] = "model_angelo"
    weights: Name | None = None

    @model_validator(mode="after")
    def valid(self) -> Self:
        require(
            self.devices and len(set(self.devices)) == len(self.devices),
            "provide distinct ModelAngelo GPU indices",
        )
        return self

    def dependencies(self) -> storage.Record:
        try:
            version = importlib.metadata.version("model-angelo")
        except importlib.metadata.PackageNotFoundError:
            version = None
        program = shutil.which(self.executable)
        weights = Path(self.weights) if self.weights else None
        if weights:
            require(
                weights.is_absolute() and storage.regular(weights),
                "missing external model weights",
            )
        return dict(
            launcher=program,
            launcher_sha256=storage.digest(Path(program)) if program else None,
            package_in_current_environment=version,
            supplied_weights=self.weights,
            supplied_weights_sha256=storage.digest(weights) if weights else None,
            verified_for_inference=False,
        )


class Bundle(Record):
    format: Literal["wedge.modelangelo-input/1"] = "wedge.modelangelo-input/1"
    tree: sta_files.Tree
    handoff: dict[str, JsonValue]


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    spec = Handoff.model_validate_json(storage.encode(req.settings))
    require(c.pins.keys() == {"post"}, "select one masked postprocess revision")
    revision = c.pins["post"]
    data = sta_relion.load(root, revision)
    masked = data.provenance.get("masked")
    reference = data.provenance.get("reference")
    if (
        data.origin != "relion_postprocess"
        or not isinstance(masked, str)
        or not isinstance(reference, str)
    ):
        raise ValueError("select the masked RELION postprocess result")
    model = data.maps[masked]
    other = data.maps[reference]
    grid = model.grid()
    sta_assets.compatible(model, other)
    names = {masked: "postprocess_masked.mrc", reference: "postprocess.mrc"}
    data.tree.inputs(root, names)
    argv: list[str] = [spec.executable]
    size = 0
    sequence = None
    if spec.protein:
        raw, lengths = spec.protein.read()
        size = len(raw)
        sequence = dict(
            name="protein.fasta",
            sha256=spec.protein.sha256,
            source=spec.protein.source,
            residues=lengths,
        )
        argv.extend(["build", "-pf", "protein.fasta"])
    else:
        argv.append("build_no_seq")
    out = "ModelAngelo/job001"
    argv.extend(
        ["-v", names[masked], "-o", out, "-d", ",".join(map(str, spec.devices))]
    )
    report: storage.Record = dict(
        post=revision,
        map=names[masked],
        map_asset=model.id,
        map_sha256=model.file.sha256,
        comparison=names[reference],
        comparison_sha256=other.file.sha256,
        grid=grid.model_dump(mode="json"),
        registration=model.registration.model_dump(mode="json"),
        resolution_A=data.provenance.get("resolution_A"),
        fsc=data.tree.need(str(data.provenance["fsc"]), "fsc").sha256,
        inputs=data.provenance["assets"],
        protein=sequence,
        dependencies=spec.dependencies(),
        external_argv=argv,
        hmmer=False,
        expected_cif=out + "/job001.cif",
        executed=False,
        coordinates=None,
    )

    def run(work: sta_files.Work) -> Bundle:
        work.bind(data.tree, names, aliases=names)
        if spec.protein:
            (work.path / "protein.fasta").write_bytes(spec.protein.read()[0])
            work.collect("protein.fasta", "metadata")
        (work.path / "handoff.json").write_text(storage.encode(report) + "\n")
        work.collect("handoff.json", "metadata")
        return Bundle(tree=work.tree, handoff=report)

    return sta_native.step(
        report,
        [],
        run,
        retained=size + MIB,
        scratch=size + MIB,
        memory=256 * MIB + 6 * size,
    )
