"""Expand native RELION point groups without copying observations."""

from __future__ import annotations

from pathlib import Path
from typing import Self

import numpy as np
from pydantic import JsonValue, model_validator

from . import particles as p
from . import (
    relion_star,
    selections,
    sta_assets,
    sta_average,
    sta_files,
    sta_jobs,
    sta_native,
    sta_observations,
    sta_pixels,
    storage,
)
from . import sta_relion as r
from .capacity import MIB
from .geometry import require
from .measured import Name, Record
from .recipes import AnalysisRequest, Recipe


class Expand(Record):
    symmetry: Name

    @property
    def size(self) -> int:
        group = self.symmetry.upper()
        if group[0] in "CD":
            return int(group[1:]) * (2 if group.startswith("D") else 1)
        return {"T": 12, "O": 24, "I": 60}[group[0]]

    @model_validator(mode="after")
    def point_group(self) -> Self:
        sta_assets.symmetry(None, None, self.symmetry)
        require(self.size > 1, "select a nontrivial point group")
        return self


def orbits(
    batch: sta_observations.Batch, rows: list[r.Row], size: int
) -> dict[str, list[r.Row]]:
    """Associate native rows by parent name, then verify the common rotation order."""
    index = {row["TomoParticleName"]: uid for uid, row in batch.rows.items()}
    groups: dict[str, list[r.Row]] = {uid: [] for uid in batch.rows}
    for row in rows:
        uid = index.get(row["TomoParticleName"])
        if uid is None:
            raise ValueError("unexpected parent in symmetry expansion")
        source = batch.rows[uid]
        require(
            all(
                row.get(k) == source.get(k)
                for k in (
                    "ImageName",
                    "CtfImage",
                    "TomoName",
                    "TomoVisibleFrames",
                    "OpticsGroup",
                    "RandomSubset",
                    "ClassNumber",
                )
            ),
            "expansion changed half, observation, optics or class",
        )
        for labels in (r.LOCAL, r.COORD, r.ORIGIN):
            start, stop = r.triplet(source, labels), r.triplet(row, labels)
            require(
                start is not None
                and stop is not None
                and np.allclose(start, stop, atol=0.001, rtol=0),
                "expansion changed the particle centre or subtomogram frame",
            )
        groups[uid].append(row)
    operators = None
    for uid, group in groups.items():
        require(len(group) == size, "incomplete point group expansion")
        original = r.triplet(batch.rows[uid], r.ANGLES)
        if original is None:
            raise ValueError("missing parent rotation")
        relative = []
        for row in group:
            angles = r.triplet(row, r.ANGLES)
            if angles is None:
                raise ValueError("missing symmetry operator rotation")
            relative.append(p.rotation(original).T @ p.rotation(angles))
        if operators is None:
            operators = np.stack(relative)
            require(
                np.allclose(operators[0], np.eye(3), atol=1e-6, rtol=0)
                and len(np.unique(operators.round(5), axis=0)) == size,
                "missing identity or repeated symmetry operator",
            )
        else:
            require(
                np.allclose(relative, operators, atol=1e-6, rtol=0),
                "inconsistent symmetry operator order",
            )
    return groups


def expand(
    work: sta_files.Work, batch: sta_observations.Batch, spec: Expand, rows: list[r.Row]
) -> tuple[selections.Population, dict[str, r.Entry]]:
    groups = orbits(batch, rows, spec.size)
    copies = {}
    changes = {}
    entries = {}
    for parent, group in groups.items():
        original = batch.selected.rows[parent]
        entry = batch.data.entries[parent]
        current = batch.rows[parent]
        for index, row in enumerate(group):
            operator = f"{spec.symmetry.upper()}/{index}"
            uid = p.identity("point-group", parent, operator)
            copies[uid] = p.Copy(parent=parent, operator=operator)
            name = original.series + "/wt" + uid
            # RELION writes the same parent name once per mate. Retain
            # unrounded input coordinates and original native image links.
            derived = dict(current, TomoParticleName=name)
            for col in r.ANGLES:
                derived[col] = row[col]
            pose = r.pose(derived)
            if pose is None:
                raise ValueError("missing expanded pose")
            if original.pose and not batch.virtual:
                pose = original.pose.model_copy(update={"angles_deg": pose.angles_deg})
            changes[uid] = p.Delta(
                pose=pose, xyz_A=original.position() if batch.virtual else None
            )
            entries[uid] = entry.model_copy(
                update={
                    "particle": uid,
                    "native_id": name,
                    "row": derived,
                    "fingerprint": None,
                    "dependencies": {},
                }
            )
    selection = p.Selection(
        population=batch.selected.population,
        parents=(batch.parent,),
        ids=tuple(entries),
        inherited=dict.fromkeys(entries, batch.parent),
        copies=copies,
        changes=changes,
        reason=f"Apply {spec.symmetry.upper()} point group in the particle reference frame",
    )
    population = selections.Population(selection=selection)
    resolved = selections.resolve(
        work.revision, population, {batch.parent: batch.selected}
    )
    sta_average.halves(resolved)
    return population, entries


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    require(
        c.pins.keys() in ({"data"}, {"data", "particles"}),
        "select a tomography extraction and optional selection",
    )
    spec = Expand.model_validate_json(storage.encode(req.settings))
    batch = sta_observations.select(root, c.pins)
    data = batch.data
    require(
        all(
            v.pose and (v.pose.angles_deg or v.pose.subtomogram_deg)
            for v in batch.selected.rows.values()
        ),
        "symmetry expansion requires recorded orientations",
    )
    folder = "Expand/" + r.key([c.pins, req.settings])[:20]
    start = folder + "/Input"
    native = folder + "/native.star"
    settings: dict[str, JsonValue] = dict(
        i=start + "/particles.star", o=native, sym=spec.symmetry.upper()
    )
    launch = sta_native.relion(
        sta_native.command("particle_symmetry_expand", mpi=False, **settings)
    )

    def run(work: sta_files.Work) -> r.Dataset:
        source, opt, table = batch.inputs(work, start)
        launch.run(work)
        raw = relion_star.read(work.path / native)
        particles, entries = expand(work, batch, spec, raw["particles"])
        work.collect(native, "table")
        work.collect(source, "table")
        work.collect(opt, "table")
        if batch.virtual and table:
            work.collect(table, "table")
        motion = None
        if data.motion:
            traces = sta_pixels.tracks(work.path / data.motion)
            if not particles.selection:
                raise ValueError("missing copy lineage")
            copies = particles.selection.copies
            motion = folder + "/motion.star"
            tracks = r.fields("general", {"ParticleNumber": len(entries)})
            tracks += b"".join(
                r.loop(
                    v.native_id,
                    traces[batch.rows[copies[k].parent]["TomoParticleName"]],
                )
                for k, v in entries.items()
            )
            r.write(work.path / motion, tracks)
            work.collect(motion, "trajectory")
        particle_file, output = sta_average.write_set(
            work,
            folder,
            [v.row for v in entries.values()],
            list(data.optics),
            data.general,
            table,
            motion,
        )
        work.collect(particle_file, "table")
        work.collect(output, "table")
        provenance: dict[str, JsonValue] = dict(
            source=batch.revision,
            selection=batch.parent,
            settings=settings,
            operators=spec.size,
            half_counts={k: v * spec.size for k, v in batch.halves.items()},
        )
        provenance.update(batch.registration(table))
        return r.Dataset(
            tree=work.tree,
            origin=launch.command.program,
            tomograms=table,
            motion=motion,
            frames=data.frames,
            history=data.history,
            detector=data.detector,
            optimisation_set=output,
            particle_file=particle_file,
            particles=particles,
            optics=data.optics,
            general=data.general,
            native_ids={k: v.native_id for k, v in entries.items()},
            entries=entries,
            representation=data.representation,
            provenance=provenance,
            reuse=batch.reuse,
            next_operations=("select", "relion-refine"),
        )

    count = len(batch.rows) * spec.size
    storage_cost = count * 8192 + (
        spec.size * data.tree.need(data.motion).size if data.motion else 0
    )
    return sta_native.step(
        dict(
            settings=settings,
            parents=len(batch.rows),
            operators=spec.size,
            expanded=count,
            reuse=batch.reuse,
        ),
        [launch],
        run,
        retained=16 * MIB + storage_cost,
        scratch=32 * MIB + storage_cost,
        memory=256 * MIB + 4 * storage_cost,
    )
