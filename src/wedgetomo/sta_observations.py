"""Materialize particle tables for native refinement without re-extracting images."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import (
    maps,
    relion_movie,
    relion_star,
    selections,
    sta_average,
    sta_extraction,
    sta_files,
    sta_particles,
    sta_pixels,
    storage,
)
from . import particles as p
from . import sta_relion as r
from .geometry import require


def _warp_row(row: r.Row, particle: p.Particle, spa: bool) -> r.Row:
    """Warp sampled the effective centre without rotating its observations."""
    result = row.copy()
    current = particle.pose or p.Pose()
    angles = (
        p.eulers(current.matrix())
        if current.angles_deg or current.subtomogram_deg
        else sta_extraction.ZERO
    )
    sta_extraction._put(result, r.ANGLES, angles)
    sta_extraction._put(result, r.ORIGIN, sta_extraction.ZERO)
    if spa:
        for key in (
            "Voltage",
            "SphericalAberration",
            "DetectorPixelSize",
            "Magnification",
            "PixelSize",
        ):
            result.pop(key, None)
        result["OpticsGroup"] = "1"
    else:
        for key in r.POSITION:
            result.pop(key, None)
        sta_extraction._put(result, r.COORD, particle.position())
        sta_extraction._put(result, r.LOCAL, sta_extraction.ZERO)
    return result


def _virtual(data: r.Dataset, root: Path) -> bytes:
    """Resolve the CTF depth in the centred pre-M frame. Retain the raw STAR."""
    from . import sta_warp

    revision = data.provenance.get("series")
    if not isinstance(revision, str) or not data.tomograms:
        raise ValueError(
            "pin the Warp export with its original tilt series and fitted hand"
        )
    state = sta_warp.open_series(root, revision)
    if not state.geometry:
        raise ValueError("missing Warp projection geometry")
    table = data.tomograms
    tables = relion_star.read(data.tree.need(table).locate(root, table, verify=True))
    info = tables["global"]
    require(
        len(info) == 1 and info[0]["TomoName"] == state.series + ".tomostar",
        "mismatched Warp tomogram",
    )
    # RELION adds hand × projected_z to U and V. The pinned Warp
    # exporter writes the opposite hand to the one it used on these pixels.
    hand = -1 if state.geometry.inverted else 1
    require(float(info[0]["TomoHand"]) == -hand, "unexpected Warp defocus convention")
    info[0]["TomoHand"] = str(hand)
    name = info[0]["TomoName"]
    return r.loop("global", info) + r.loop(name, tables[name])


@dataclass(frozen=True)
class Batch:
    data: r.Dataset
    revision: str
    selected: selections.Resolved
    parent: str
    grid: maps.Grid
    halves: dict[str, int]
    names: list[str]
    rows: dict[str, r.Row]
    virtual: bytes | None

    @property
    def spa(self) -> bool:
        return self.data.representation == "warp-volume3d"

    @property
    def identifier(self) -> str:
        return "ParticleName" if self.spa else "TomoParticleName"

    @property
    def tomograms(self) -> str | None:
        return self.data.tomograms

    @property
    def reuse(self) -> storage.Record:
        names = {n for k in self.rows for n in self.data.entries[k].names()}
        return dict(
            shared=len(self.rows),
            write=0,
            incremental_image_bytes=0,
            shared_bytes=sum(self.data.tree.need(n).size for n in names),
            source=self.revision,
            reason="Use the selected original observations and any paired weights at their recorded centres",
        )

    def registration(self, table: str | None) -> storage.Record:
        data = self.data
        provenance: storage.Record = {}
        for key in ("dummy", "series", "warp_registration"):
            if key in data.provenance:
                provenance[key] = data.provenance[key]
        if self.virtual:
            provenance["warp_registration"] = dict(
                original=data.tomograms,
                virtual=table,
                origin="physical centre in Angstrom, extraction shift absorbed",
                hand="opposite of raw Warp export for RELION defocus at the extracted centre",
            )
        return provenance

    def carry(self, work: sta_files.Work) -> None:
        # A later tomography operation can request the original detector planes.
        # For 2D refinement only the first image header is needed.
        for name, ref in self.data.tree.files.items():
            if ref.kind in ("view", "odd", "even", "motion", "power", "ctf", "mdoc"):
                work.files.setdefault(name, ref)

    def inputs(self, work: sta_files.Work, folder: str) -> tuple[str, str, str | None]:
        work.bind(self.data.tree, self.names)
        self.carry(work)
        table = self.tomograms
        if self.virtual:
            table = folder + "/virtual.star"
            r.write(work.path / table, self.virtual)
        particles, opt = sta_average.write_set(
            work,
            folder,
            list(self.rows.values()),
            list(self.data.optics),
            self.data.general,
            table,
            self.data.motion,
        )
        return particles, opt, table

    def entries(self, rows: dict[str, r.Row]) -> dict[str, r.Entry]:
        # A fitted origin is a residual on the same stored observations.
        # Only their original producer can certify a fresh extraction key.
        return {
            k: self.data.entries[k].model_copy(
                update={"row": v, "fingerprint": None, "dependencies": {}}
            )
            for k, v in rows.items()
        }


def select(root: Path, pins: dict[str, str], *, spa: bool = False) -> Batch:
    require("data" in pins, "pin a selected extraction or linked job result as data")
    revision = pins["data"]
    data = r.load(root, revision)
    parent = pins.get("particles", revision)
    selected = sta_particles.load(root, parent)
    counts = sta_average.halves(selected)
    require(
        data.entries and selected.rows.keys() <= data.entries.keys(),
        "missing extracted observations, relink or extract this selection",
    )
    rep = data.representation
    if not rep:
        raise ValueError("choose an extracted image representation")
    require(
        (rep == "warp-volume3d") == spa,
        "use relion-spa-refine for Warp 3D volumes and relion-refine for tomography data",
    )
    require(data.optics, "link the particle optics")
    groups = r.optics_by_number(data.optics)
    used = {data.entries[uid].row.get("OpticsGroup", "1") for uid in selected.rows}
    require(used <= groups.keys(), "unknown optics group in extraction")
    g = groups[sorted(used)[0]]
    side = int(g["ImageSize"])
    grid = maps.Grid(shape_xyz=(side,) * 3, angpix=float(g["ImagePixelSize"]))
    stacked = rep in ("relion-stack2d", "warp-stack2d")
    require(
        stacked == (data.general.get("TomoSubTomosAre2DStacks") == "1"),
        "particle representation contradicts the selected STAR",
    )
    for number in used:
        optics = groups[number]
        relion_movie.check(
            optics,
            ImagePixelSize=grid.angpix,
            ImageSize=side,
            ImageDimensionality=2 if stacked else 3,
        )
        if not spa:
            relion_movie.check(
                optics,
                ImagePixelSize=float(optics["TomoTiltSeriesPixelSize"])
                * float(optics["TomoSubtomogramBinning"]),
            )
            require(
                optics.get("CtfDataAreCtfPremultiplied") in ("0", "1"),
                "link the CTF premultiplication state before refinement",
            )
    names = set()
    virtual = None
    if rep == "warp-stack2d":
        if not data.tomograms:
            raise ValueError("missing virtual Warp geometry")
        names.add(data.tomograms)
        placeholder = data.provenance.get("dummy")
        if isinstance(placeholder, str):
            names.add(placeholder)
        if data.motion:
            names.add(data.motion)
        if data.origin == "WarpTools ts_export_particles":
            virtual = _virtual(data, root)
    elif not spa:
        series = r.series_source(root, revision)
        if series.detector and not data.detector:
            # Extractions created before explicit detector propagation retain
            # an unambiguous pin to the original motion sums.
            data = data.model_copy(update={"detector": series.detector})
        active = {v.series for v in selected.rows.values()}
        names.update(series.required(active, images=False))
        # TomogramSet::loadTomogram(..., false) opens the first header for
        # stack dimensions even when RELION uses only the extracted pixels.
        if stacked:
            names.update(series.geometry[name].images()[0] for name in active)
    rows = {}
    for uid, row in selected.rows.items():
        entry = data.entries[uid]
        require(
            row.image and row.image == entry.record(data.tree, rep),
            f"{uid}: selected image does not match the extracted observation",
        )
        names.update(entry.names())
        if rep.startswith("warp-") and data.origin == "WarpTools ts_export_particles":
            source = _warp_row(entry.row, row, spa)
        elif spa:
            source = entry.row.copy()
            if row.pose:
                sta_extraction._put(
                    source, r.ORIGIN, row.pose.origin_A or sta_extraction.ZERO
                )
                sta_extraction._put(
                    source, r.ANGLES, row.pose.angles_deg or sta_extraction.ZERO
                )
        else:
            source = sta_extraction.update(entry.row, row)
            xyz, _ = r.coordinates(entry.row)
            require(
                max(abs(a - b) for a, b in zip(xyz, row.xyz_A, strict=True)) <= 0.001,
                f"{uid}: changed extraction centre, re-extract before refinement",
            )
        source["RandomSubset"] = str(row.half)
        if row.class_id:
            source["ClassNumber"] = str(row.class_id)
        rows[uid] = source
    if not all(row.class_id for row in selected.rows.values()):
        for item in rows.values():
            item.pop("ClassNumber", None)
    batch = Batch(
        data, revision, selected, parent, grid, counts, sorted(names), rows, virtual
    )
    require(
        len({x[batch.identifier] for x in rows.values()}) == len(rows),
        "non-unique particle names, select one registered source",
    )
    paths = data.tree.inputs(root, batch.names)
    for uid in rows:
        entry = data.entries[uid]
        sta_pixels.inspect(entry, paths, groups[entry.row.get("OpticsGroup", "1")], rep)
    return batch


def result_rows(
    batch: Batch, rows: list[r.Row], classes: int, *, gradient: bool = False
) -> tuple[dict[str, r.Row], dict[str, p.Delta]]:
    ids = {r0[batch.identifier]: uid for uid, r0 in batch.rows.items()}
    found = {}
    changes = {}
    for current in rows:
        name = current[batch.identifier]
        uid = ids.get(name)
        if not uid or uid in found:
            raise ValueError(f"unexpected or repeated refined particle {name}")
        old = batch.rows[uid]
        particle = batch.selected.rows[uid]
        require(
            all(
                old.get(k) == current.get(k)
                for k in (
                    "ImageName",
                    "CtfImage",
                    "TomoName",
                    "TomoVisibleFrames",
                    "OpticsGroup",
                )
            )
            and int(current.get("RandomSubset", "0")) == particle.half,
            f"{name}: native refinement changed image, visibility, optics or half-set",
        )
        if not batch.spa:
            for labels in (r.COORD, r.LOCAL):
                a, b = r.triplet(old, labels), r.triplet(current, labels)
                require(
                    a is not None
                    and b is not None
                    and np.allclose(a, b, atol=0.001, rtol=0),
                    f"{name}: refinement changed the stored centre or local frame",
                )
        pose = r.pose(current)
        require(pose and pose.angles_deg and pose.origin_A, "missing fitted pose")
        label = int(current["ClassNumber"])
        if gradient and label == 0:
            # exp_model.cpp initializes unassigned particles to zero. A
            # bounded gradient model need never visit every observation.
            for fields in (r.ORIGIN, r.ANGLES):
                a, b = r.triplet(old, fields), r.triplet(current, fields)
                require(
                    a is not None
                    and b is not None
                    and np.allclose(a, b, atol=0.001, rtol=0),
                    f"{name}: changed pose without a class assignment",
                )
            changes[uid] = p.Delta(class_id="unassigned")
            found[uid] = current
            continue
        require(1 <= label <= classes, "invalid class assignment")
        # Preserve precise centre and local axes on a decimal STAR write.
        if pose and particle.pose and not batch.virtual:
            pose = pose.model_copy(
                update={"subtomogram_deg": particle.pose.subtomogram_deg}
            )
        xyz = particle.position() if batch.virtual else particle.xyz_A
        changes[uid] = p.Delta(
            pose=pose, class_id=label, xyz_A=xyz if xyz != particle.xyz_A else None
        )
        found[uid] = current
    require(
        found.keys() == batch.rows.keys(),
        "native refinement omitted particles",
    )
    return found, changes
