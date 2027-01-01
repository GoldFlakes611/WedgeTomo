"""Project-native M snapshots and validation of relative population links."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Literal
from uuid import UUID
from xml.etree.ElementTree import Element

from pydantic import JsonValue

from . import (
    benchmark,
    maps,
    selections,
    sta_assets,
    sta_files,
    sta_jobs,
    sta_warp,
    storage,
)
from . import science as s
from . import sta_m_native as native
from . import sta_m_tables as tables
from . import warp_native as xml
from .geometry import require
from .measured import Name, Positive, Record, Size


class Source(Record):
    name: native.Label
    guid: Name
    version: Name
    key: Name
    warp: s.Identity
    revision: s.Identity
    corrections: tuple[Name, ...] = ()

    @property
    def path(self) -> str:
        return f"tilt/{self.name}.source"


class Species(Record):
    name: native.Label
    guid: Name
    version: Name
    revision: s.Identity
    fit: s.Identity
    mask: s.Identity
    selection: s.Identity
    symmetry: Name
    diameter_A: Size
    grid: maps.Grid
    frame: Name
    samples: Size
    resolution_A: Positive
    refinements: int = 0

    @property
    def prefix(self) -> str:
        return prefix(self.name, self.guid)

    @property
    def path(self) -> str:
        return self.prefix + ".species"


def prefix(label: str, guid: str) -> str:
    return f"m/species/{label}_{UUID(guid).hex[:8]}/{label}"


class State(Record):
    format: Literal["wedge.m-population/1"] = "wedge.m-population/1"
    series: Name
    name: native.Label
    tree: sta_files.Tree
    source: Source | None = None
    species: Species | None = None
    particles: selections.Population | None = None
    # A sampled pose cannot stand in for a rigid particle. Preserve all samples
    # and a separate link to the last static selection for IDs and lineage.
    static_parent: s.Identity | None = None
    trajectories: dict[s.Identity, tuple[tables.Sample, ...]] = {}
    dose_fraction_by_tilt: tuple[float, ...] = ()
    maps: dict[Name, sta_assets.Asset] = {}
    curves: tuple[benchmark.HalfMaps, ...] = ()
    provenance: dict[Name, JsonValue] = {}
    history: tuple[Name, ...]
    next_operations: tuple[Name, ...]

    @property
    def path(self) -> str:
        return f"m/{self.name}.population"

    def advance(
        self,
        work: sta_files.Work,
        operation: str,
        following: tuple[str, ...],
        **values: object,
    ) -> State:
        data = self.model_dump()
        data.update(
            tree=work.tree,
            history=(*self.history, operation),
            next_operations=following,
            **values,
        )
        return State.model_validate(data)


def load(root: Path, revision: str) -> State:
    data = sta_jobs.inspect(root, revision).result
    require(
        data.get("format") == "wedge.m-population/1",
        "select a completed M population revision",
    )
    return State.model_validate_json(storage.encode(data))


def parameters(doc: Element) -> dict[str, str]:
    values = {}
    for node in doc.findall("Param"):
        name = node.attrib["Name"]
        require(name not in values, f"duplicate M parameter {name}")
        values[name] = node.attrib["Value"]
    return values


def population(
    root: Path, state: State, source: str | None = None, species: str | None = None
) -> tuple[str, str]:
    """Resolve the named GUIDs only through the population's actual link table."""
    doc = xml.xml((root / state.path).read_bytes(), "Population")
    xml.expect(parameters(doc), Name=state.name)
    sources = list(xml.child(doc, "Sources"))
    members = list(xml.child(doc, "Species"))
    require(
        len(sources) == int(source is not None)
        and len(members) == int(species is not None),
        "unexpected M population membership",
    )
    data = member = ""
    if source:
        data = str(UUID(sources[0].attrib["GUID"]))
        require(
            sources[0].tag == "Source"
            and sources[0].get("Path") == f"../tilt/{source}.source"
            and (not state.source or state.source.guid == data),
            "M source is missing or linked to a different population",
        )
    if species:
        member = str(UUID(members[0].attrib["GUID"]))
        relative = prefix(species, member).removeprefix("m/") + ".species"
        require(
            members[0].tag == "Species"
            and members[0].get("Path") == relative
            and (not state.species or state.species.guid == member),
            "M species path or identity changed",
        )
    return data, member


def source_key(series: str, first: Path) -> str:
    # Native format identifier from TiltSeries.GetDataHash. File content
    # verification uses the independent whole-file SHA-256 in sta_files.
    with first.open("rb") as stream:
        key = hashlib.sha1(
            series.encode("utf-16le") + stream.read(1 << 19), usedforsecurity=False
        )
    return base64.b64encode(key.digest(), altchars=b"_-").decode().rstrip("=")


def source_info(
    root: Path, warp: sta_warp.State, label: str, guid: str, key: str
) -> str:
    doc = xml.xml((root / f"tilt/{label}.source").read_bytes(), "DataSource")
    acq = warp.acquisition
    params = parameters(doc)
    xml.expect(
        params,
        Name=label,
        GUID=guid,
        DontVersion=True,
        PixelSize=acq.calibration.pitch_A,
        FrameLimit=len(warp.order),
        DimensionsX=warp.grid_xyz[0],
        DimensionsY=warp.grid_xyz[1],
        DimensionsZ=warp.grid_xyz[2],
        GainFlipY=acq.gain_flip_y,
        GainTranspose=False,
        GainFlipX=False,
        DosePerAngstromFrame=-acq.calibration.dose_e_A2,
        GainPath=("../" + acq.gain) if acq.gain else "",
        DefectsPath="",
    )
    files = xml.child(doc, "Files")
    require(
        len(files) == 1
        and files[0].tag == "File"
        and files[0].get("Name") == Path(warp.tomostar).name
        and files[0].get("Hash") == key,
        "M source key or series identity differs from the attached Warp acquisition",
    )
    return params["Version"]


def species_info(root: Path, species: Species) -> dict[str, str]:
    params = parameters(xml.xml((root / species.path).read_bytes(), "Species"))
    xml.expect(
        params,
        Name=species.name,
        GUID=species.guid,
        Symmetry=species.symmetry,
        TemporalResolutionMovement=species.samples,
        TemporalResolutionRotation=species.samples,
        PixelSize=species.grid.angpix,
        DiameterAngstrom=species.diameter_A,
        ApplyDenoising=False,
        MaskUseManual=True,
        DontVersion=True,
        DoEwald=False,
        UseForAlignment=True,
    )
    require(xml.number(params["GlobalResolution"]) > 0, "invalid M species resolution")
    return params
