"""Typed links, conventions and tables shared by RELION particle jobs."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import JsonValue

from . import (
    benchmark,
    relion_star,
    selections,
    snapshot,
    sta_assets,
    sta_files,
    sta_jobs,
    storage,
)
from . import particles as p
from . import science as s
from .geometry import Point, require
from .measured import Name, Record, Sha

Row = dict[str, str]
XYZ = ("X", "Y", "Z")
EULER = ("Rot", "Tilt", "Psi")
COORD = tuple(f"CenteredCoordinate{k}Angst" for k in XYZ)
POSITION = tuple(f"Coordinate{k}" for k in XYZ)
ORIGIN = tuple(f"Origin{k}Angst" for k in XYZ)
LOCAL = tuple("TomoSubtomogram" + k for k in EULER)
ANGLES = tuple("Angle" + k for k in EULER)
TOMOGRAMS = "TomoTomogramsFile"
PARTICLES = "TomoParticlesFile"
MOTION = "TomoTrajectoriesFile"


def key(value: object) -> str:
    import json

    return snapshot.fingerprint(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    )


def scalar(value: str | int | float) -> str:
    """A value that round-trips through both the STAR lexer and the C++ readers."""
    if isinstance(value, float):
        require(math.isfinite(value), "non-finite RELION value")
    text = str(value)
    require(text and text.isprintable(), "empty or multiline STAR value")
    if any(ch in text for ch in " #'\"") or text.startswith(
        ("_", ";", "data_", "loop_")
    ):
        for quote in ("'", '"'):
            if quote not in text:
                return quote + text + quote
        raise ValueError("STAR value needs incompatible quoting")
    return text


def loop(name: str, rows: Sequence[Mapping[str, str | int | float]]) -> bytes:
    require(
        rows and rows[0] and relion_star._NAME.fullmatch(name),
        "expected named nonempty STAR loop",
    )
    keys = list(rows[0])
    require(all(relion_star._KEY.fullmatch(k) for k in keys), "invalid RELION label")
    lines = [
        f"data_{name}",
        "",
        "loop_",
        *(f"_rln{k} #{i}" for i, k in enumerate(keys, 1)),
    ]
    for row in rows:
        require(row.keys() == rows[0].keys(), "inconsistent RELION columns")
        lines.append(" ".join(scalar(row[k]) for k in keys))
    return ("\n".join(lines) + "\n\n").encode()


def fields(name: str, row: Mapping[str, str | int | float]) -> bytes:
    require(
        row
        and relion_star._NAME.fullmatch(name)
        and all(relion_star._KEY.fullmatch(k) for k in row),
        "invalid STAR field",
    )
    return (
        f"data_{name}\n\n"
        + "".join(f"_rln{k} {scalar(v)}\n" for k, v in row.items())
        + "\n"
    ).encode()


def write(path: Path, data: bytes) -> None:
    relion_star.parse(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def particle_table(rows: Sequence[Row], optics: Sequence[Row], general: Row) -> bytes:
    return (
        (fields("general", general) if general else b"")
        + (loop("optics", optics) if optics else b"")
        + loop("particles", rows)
    )


def single(data: relion_star.Tables) -> Row:
    rows = [r for frame in data.values() for r in frame]
    require(len(rows) == 1, "choose one unambiguous RELION result")
    return rows[0]


def triplet(row: Row, labels: tuple[str, ...]) -> Point | None:
    if not any(k in row for k in labels):
        return None
    require(
        all(k in row for k in labels), "incomplete RELION vector " + ",".join(labels)
    )
    return p.point(np.asarray([float(row[k]) for k in labels]))


def pose(row: Row) -> p.Pose | None:
    local, angles, shift = (
        triplet(row, LOCAL),
        triplet(row, ANGLES),
        triplet(row, ORIGIN),
    )
    require(
        not any("Origin" + k in row for k in XYZ),
        "choose physical origins in Angstroms",
    )
    if local or angles or shift:
        return p.Pose(subtomogram_deg=local, angles_deg=angles, origin_A=shift)
    return None


def coordinates(row: Row, legacy: bool = False) -> tuple[Point, p.Units]:
    centered = triplet(row, COORD)
    voxels = triplet(row, POSITION)
    require(
        (centered is None) != (voxels is None), "absent or ambiguous RELION coordinates"
    )
    if centered is not None:
        return centered, "centered-A"
    if not legacy or voxels is None:
        raise ValueError(
            "declare the unbinned voxel convention or supply RELION 5 centred coordinates"
        )
    return voxels, "voxel"


def visibility(text: str) -> tuple[bool, ...]:
    require(
        re.fullmatch(r"\[[01](?:,\s*[01])*\]", text), "invalid tilt visibility vector"
    )
    return tuple(bool(int(v)) for v in text[1:-1].split(","))


def index(text: str) -> tuple[int | None, str]:
    k, sep, path = text.partition("@")
    if not sep:
        return None, sta_files.relative(text)
    require(k.isdecimal() and int(k) > 0 and path, "expected a one-based image index")
    return int(k), sta_files.relative(path)


def optics_by_number(rows: Sequence[Row]) -> dict[str, Row]:
    selected = {o["OpticsGroup"]: o for o in rows}
    require(len(selected) == len(rows), "ambiguous RELION optics groups")
    return selected


def frame(row: Row, revision: str) -> p.Frame:
    grid = tuple(int(row["TomoSize" + k]) for k in XYZ)
    pitch = float(row["TomoTiltSeriesPixelSize"])
    name = row["TomoName"]
    return p.Frame.relion(
        name,
        revision,
        name,
        (grid[0], grid[1], grid[2]),
        pitch,
        evidence="linked tomogram set, XYZ base grid and tilt pitch",
    )


class Geometry(Record):
    frame: p.Frame
    global_row: dict[Name, str]
    views: tuple[dict[Name, str], ...]

    def images(self) -> list[str]:
        require(
            self.views and all(v.get("MicrographName") for v in self.views),
            f"{self.frame.series}: relink the calibrated detector planes",
        )
        return [index(v["MicrographName"])[1] for v in self.views]


class Detector(Record):
    """Treatment of the original projections, before particle extraction."""

    prior_dose_weighted: bool
    ctf_corrected: bool
    evidence: Name


def detector_issue(detector: Detector | None) -> str | None:
    if detector is None:
        return (
            "unknown detector treatment: reimport with detector.prior_dose_weighted, "
            "detector.ctf_corrected and detector.evidence"
        )
    if detector.prior_dose_weighted or detector.ctf_corrected:
        return (
            "detector already has prior tilt dose weighting or CTF correction: "
            "relink the unweighted, CTF-uncorrected projection averages"
        )
    return None


class Source(Record):
    tree: sta_files.Tree
    tomograms: Name
    geometry: dict[Name, Geometry]
    motion: Name | None = None
    history: tuple[Name, ...] = ()
    detector: Detector | None = None
    optics: tuple[dict[Name, str], ...] = ()

    def required(self, series: set[str], *, images: bool = True) -> list[str]:
        names = [self.tomograms]
        for name in sorted(series):
            require(name in self.geometry, f"no registered RELION geometry for {name}")
            g = self.geometry[name]
            names.append(g.global_row["TomoTiltSeriesStarFile"])
            if images:
                names.extend(g.images())
        if self.motion:
            names.append(self.motion)
        return sorted(set(names))


class Entry(Record):
    """A direct native image and optional Fourier weight companion."""

    particle: s.Identity
    fingerprint: Sha | None = None
    dependencies: dict[Name, Sha] = {}
    native_id: Name
    row: dict[Name, str]
    image: Name
    weights: Name | None = None
    index: int | None = None
    visible: tuple[bool, ...] | None = None

    def names(self) -> list[str]:
        return [self.image] + ([self.weights] if self.weights else [])

    def record(self, tree: sta_files.Tree, representation: p.Representation) -> p.Image:
        ref = tree.need(self.image, "image")
        weight = tree.need(self.weights, "weights") if self.weights else None
        require(not weight or weight.revision == ref.revision, "unpaired weights")
        return p.Image(
            revision=ref.revision,
            role=ref.role,
            index=self.index,
            identity=ref.sha256,
            representation=representation,
            weights=weight.role if weight else None,
            visibility=self.visible,
        )


class Dataset(Record):
    format: Literal["wedge.relion-data/1"] = "wedge.relion-data/1"
    tree: sta_files.Tree
    origin: Name
    tomograms: Name | None = None
    motion: Name | None = None
    frames: dict[Name, p.Frame] = {}
    history: tuple[Name, ...] = ()
    detector: Detector | None = None
    optimisation_set: Name | None = None
    particle_file: Name | None = None
    particles: selections.Population | None = None
    optics: tuple[dict[Name, str], ...] = ()
    general: dict[Name, str] = {}
    native_ids: dict[s.Identity, Name] = {}
    entries: dict[s.Identity, Entry] = {}
    maps: dict[Name, sta_assets.Asset] = {}
    curves: tuple[benchmark.HalfMaps, ...] = ()
    representation: p.Representation | None = None
    provenance: dict[Name, JsonValue] = {}
    missing: dict[Name, Name] = {}
    reuse: dict[Name, JsonValue] = {}
    next_operations: tuple[Name, ...] = ()


def load(root: Path, revision: str) -> Dataset:
    data = sta_jobs.inspect(root, revision).result
    return Dataset.model_validate_json(storage.encode(data))


def series_source(root: Path, revision: str) -> Source:
    data = sta_jobs.inspect(root, revision).result
    detector: Detector | None
    if data.get("format") == "wedge.relion-series/1":
        from . import sta_movies

        state = sta_movies.State.model_validate_json(storage.encode(data))
        if state.frame is None:
            raise ValueError("finish tomogram reconstruction before extraction")
        tree, table, history = state.tree, state.table, state.history
        detector = Detector(
            prior_dose_weighted=False,
            ctf_corrected=False,
            evidence="RELION unweighted motion sums with per-view CTF estimates",
        )
        frames = {state.series: state.frame}
        motion = None
        optical: tuple[Row, ...] = ()
    elif data.get("format") == "wedge.relion-data/1":
        dataset = Dataset.model_validate_json(storage.encode(data))
        require(
            dataset.representation not in ("warp-stack2d", "warp-volume3d"),
            "a Warp particle export has no detector planes, use warp-relion-views on the source reconstruction",
        )
        if not dataset.tomograms:
            raise ValueError("import or relink the tomogram set for RELION extraction")
        tree, table, history = dataset.tree, dataset.tomograms, dataset.history
        detector = dataset.detector
        # Early project extractions retained the original series pin only.
        if detector is None and dataset.origin == "RELION tomo_subtomo":
            parent = dataset.provenance.get("series")
            if isinstance(parent, str):
                detector = series_source(root, parent).detector
        if (
            detector is None
            and dataset.origin == "Warp motion averages and rigid tilt fit"
            and dataset.provenance.get("pending")
            == ["tilt CTF", "prior tilt dose weighting"]
        ):
            detector = Detector(
                prior_dose_weighted=False,
                ctf_corrected=False,
                evidence="Original Warp detector export recorded both tilt treatments pending",
            )
        frames = dataset.frames
        motion = dataset.motion
        optical = dataset.optics
    else:
        raise ValueError(
            "RELION extraction needs a RELION tomogram set, prepare warp-relion-views or use Warp export with a Warp project"
        )

    def read(name: str) -> relion_star.Tables:
        return relion_star.read(tree.need(name).locate(root, name, verify=True))

    geometry = {}
    for row in read(table)["global"]:
        name = row["TomoName"]
        require(
            name in frames and name not in geometry, "unregistered or repeated tomogram"
        )
        frame_row = frames[name]
        derived = frame(row, frame_row.reconstruction)
        require(
            frame_row.grid_crs == derived.grid_crs
            and frame_row.pitch_crs_A == derived.pitch_crs_A,
            f"sampling or grid mismatch for tomogram {name}",
        )
        local = row["TomoTiltSeriesStarFile"]
        views = read(local)[name]
        require(views, f"missing acquisition in {name}")
        geometry[name] = Geometry(frame=frame_row, global_row=row, views=tuple(views))
    return Source(
        tree=tree,
        tomograms=table,
        geometry=geometry,
        optics=optical,
        motion=motion,
        history=history,
        detector=detector,
    )
