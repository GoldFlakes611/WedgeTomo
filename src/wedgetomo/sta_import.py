"""Import one named RELION result. Never walk a pipeline or choose an iteration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import particles as p
from . import (
    relion_movie,
    relion_star,
    selections,
    sta_files,
    sta_jobs,
    sta_native,
    sta_pixels,
    storage,
)
from . import sta_relion as r
from .capacity import MIB
from .geometry import require
from .measured import Name, Record
from .recipes import AnalysisRequest, Recipe


class Import(Record):
    directory: Name
    entry: Name
    kind: Literal[
        "optimisation-set",
        "tomograms",
        "particles",
        "classification",
        "refinement",
        "polishing",
    ]
    source: Name
    population: Name
    tomograms: Name | None = None
    motion: Name | None = None
    settings: tuple[Name, ...] = ()
    relink: dict[Name, Name] = {}
    native_key: Name = "TomoParticleName"
    unbinned_voxels: bool = False
    history: tuple[Name, ...] = ()
    detector: r.Detector | None = None
    extraction: sta_pixels.Extract | None = None
    producer_sha256: str | None = None
    representation: p.Representation | None = None


@dataclass
class Selected:
    spec: Import
    paths: dict[str, Path] = field(default_factory=dict)
    kinds: dict[str, sta_files.Kind] = field(default_factory=dict)
    tables: dict[str, relion_star.Tables] = field(default_factory=dict)
    missing: dict[str, str] = field(default_factory=dict)
    used: set[str] = field(default_factory=set)

    def add(
        self,
        name: str,
        kind: sta_files.Kind,
        *,
        table: bool = False,
        required: bool = False,
    ) -> bool:
        sta_files.relative(name)
        root = Path(self.spec.directory)
        if name in self.spec.relink:
            path = Path(self.spec.relink[name])
            self.used.add(name)
            require(path.is_absolute(), f"provide an absolute relink for {name}")
        else:
            path = root / name
        if name in self.paths:
            require(
                self.paths[name] == path and self.kinds[name] == kind,
                f"conflicting RELION asset roles at {name}",
            )
            return True
        if not storage.version(path):
            if required:
                raise ValueError(
                    f"RELION import needs {kind} {name}, relink the selected file"
                )
            self.missing[name] = kind
            return False
        self.paths[name] = path
        self.kinds[name] = kind
        if table:
            self.tables[name] = relion_star.read(path)
        return True

    def record(self, work: sta_files.Work) -> None:
        from . import sta_io

        for name, path in self.paths.items():
            work.ctx.check()
            kind = self.kinds[name]
            if name in work.files:
                ref = work.files[name]
                require(
                    ref.kind == kind
                    and sta_io.verify(path, work.ctx.check) == ref.sha256,
                    f"{name}: returned input differs from its pinned export",
                )
                continue
            if name in self.tables or kind == "metadata":
                # Preserve the bytes of the selected STAR, even unknown
                # fields. The native branch is always a separate output.
                staged = work.stage(name, path, writable=True)
                if name in self.tables:
                    require(
                        relion_star.read(staged) == self.tables[name],
                        "selected STAR changed, inspect again",
                    )
                work.collect(name, kind)
            else:
                work.external(
                    name, path, kind, sta_io.verify(path, work.ctx.check), stage=False
                )


def links(record: Selected) -> tuple[str | None, str | None, str | None]:
    spec = record.spec
    record.add(spec.entry, "table", table=True, required=True)
    tomo = spec.tomograms
    motion = spec.motion
    particles = None
    selected = record.tables[spec.entry]
    if spec.kind == "tomograms":
        require(not tomo or tomo == spec.entry, "conflicting tomogram inputs")
        tomo = spec.entry
    elif "particles" in selected:
        particles = spec.entry
    else:
        top = r.single(selected)
        require(
            top.keys() & {r.PARTICLES, r.TOMOGRAMS, r.MOTION},
            "choose a particle result or an optimisation set",
        )
        require(
            (not tomo or top.get(r.TOMOGRAMS, tomo) == tomo)
            and (not motion or top.get(r.MOTION, motion) == motion),
            "conflicting native links, use an explicit relink of the selected file",
        )
        particles = top.get(r.PARTICLES)
        tomo = top.get(r.TOMOGRAMS, tomo)
        # The native refinement writer emits an empty quoted value
        # for a set without fitted trajectories.
        motion = top.get(r.MOTION, motion) or None
        references: list[tuple[str, sta_files.Kind]] = [
            ("TomoReferenceMap1File", "half"),
            ("TomoReferenceMap2File", "half"),
            ("TomoReferenceMaskFile", "mask"),
            ("TomoReferenceFscFile", "fsc"),
            ("TomoManifoldsFile", "metadata"),
        ]
        for key, kind in references:
            if top.get(key):
                record.add(top[key], kind)
    require(tomo, "pin the matching tomogram set for RELION coordinates")
    if particles:
        record.add(particles, "table", table=True, required=True)
    if motion and record.add(motion, "trajectory", table=True):
        sta_pixels.tracks(record.paths[motion])
    for name in spec.settings:
        record.add(name, "metadata")
    return tomo, particles, motion


def geometry(record: Selected, table: str, revision: str) -> dict[str, r.Geometry]:
    record.add(table, "table", table=True, required=True)
    out = {}
    for row in record.tables[table]["global"]:
        name = row["TomoName"]
        require(name not in out, "duplicate series in selected tomogram set")
        local = row["TomoTiltSeriesStarFile"]
        views = []
        if record.add(local, "table", table=True):
            require(name in record.tables[local], f"missing series {name} in {local}")
            views = record.tables[local][name]
            for v in views:
                if "MicrographName" in v:
                    record.add(r.index(v["MicrographName"])[1], "view")
                if v.get("MicrographMetadata"):
                    record.add(v["MicrographMetadata"], "motion")
        volumes: tuple[tuple[str, sta_files.Kind], ...] = (
            ("TomoReconstructedTomogramHalf1", "half"),
            ("TomoReconstructedTomogramHalf2", "half"),
            ("TomoReconstructedTomogramDenoised", "volume"),
            ("TomoReconstructedTomogram", "volume"),
        )
        for k, role in volumes:
            if row.get(k) and row[k] != "N/A":
                record.add(row[k], role)
        out[name] = r.Geometry(
            frame=r.frame(row, revision), global_row=row, views=tuple(views)
        )
    require(out, "missing tomogram geometry")
    return out


def _half(row: r.Row) -> p.Half | None:
    if not row.get("RandomSubset"):
        return None
    value = int(row["RandomSubset"])
    require(value in (1, 2), "invalid RELION random subset, expected 1 or 2")
    return 1 if value == 1 else 2


def picks(
    record: Selected, table: str, geometries: dict[str, r.Geometry]
) -> tuple[p.Picks, tuple[r.Row, ...], r.Row]:
    spec = record.spec
    data = record.tables[table]
    general = data.get("general", [{}])[0]
    optics = tuple(data.get("optics", []))
    groups = r.optics_by_number(optics)
    observations = []
    frames = {}
    for i, row in enumerate(data["particles"]):
        series = row["TomoName"]
        require(
            series in geometries, f"particle row {i} has no linked tomogram {series}"
        )
        frame = geometries[series].frame
        frames[series] = frame
        if optics:
            group = row.get("OpticsGroup", "1")
            require(group in groups, f"unknown optics group {group} in {table}")
            group_row = groups[group]
            if "TomoTiltSeriesPixelSize" in group_row:
                relion_movie.check(
                    group_row, TomoTiltSeriesPixelSize=frame.pitch_crs_A[0]
                )
            if "TomoSubtomogramBinning" in group_row and "ImagePixelSize" in group_row:
                relion_movie.check(
                    group_row,
                    ImagePixelSize=float(group_row["TomoSubtomogramBinning"])
                    * frame.pitch_crs_A[0],
                )
        identifier = row.get(spec.native_key)
        if identifier is None:
            raise ValueError(
                f"{table} row {i}: select a stable native key such as TomoParticleName or ImageName"
            )
        xyz, units = r.coordinates(row, spec.unbinned_voxels)
        observations.append(
            p.Observation(
                source=spec.source,
                row=i,
                native_id=identifier,
                frame=series,
                coordinates=xyz,
                units=units,
                pose=r.pose(row),
                half=_half(row),
                class_id=int(row["ClassNumber"]) if "ClassNumber" in row else None,
                native=dict(row),
            )
        )
        if row.get("ImageName"):
            record.add(r.index(row["ImageName"])[1], "image")
            if row.get("CtfImage"):
                record.add(r.index(row["CtfImage"])[1], "weights")
    return (
        p.Picks(
            population=spec.population,
            frames=frames,
            observations=tuple(observations),
            source_sha256=storage.digest(record.paths[table]),
        ),
        optics,
        general,
    )


def effective(
    record: Selected, particles: str | None, table: str, motion: str | None
) -> storage.Record:
    """When supplied, keep the selected optimiser settings with the matching iteration."""
    if record.spec.kind not in ("classification", "refinement"):
        return {}
    optimisers = [
        name
        for name in record.spec.settings
        if name.endswith("_optimiser.star") and name in record.paths
    ]
    require(len(optimisers) <= 1, "select the optimiser of a single iteration")
    if not optimisers:
        return {}
    name = optimisers[0]
    record.tables[name] = relion_star.read(record.paths[name])
    row = r.single(record.tables[name])
    require(
        row.get("ExperimentalDataStarFile") == particles
        and row.get(r.TOMOGRAMS) == table
        and (row.get(r.MOTION) or None) == motion,
        "mismatched optimiser settings, choose the selected iteration and tomography links",
    )
    return {"optimiser": row}


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    spec = Import.model_validate_json(storage.encode(req.settings))
    require(Path(spec.directory).is_absolute(), "provide the native project root")
    selected = Selected(spec)
    table, particles, motion = links(selected)
    if not table:
        raise ValueError("expected a tomogram set")
    settings = effective(selected, particles, table, motion)
    if c.pins:
        from . import sta_return

        return sta_return.prepare(
            root, c, req, selected, particles, table, motion, settings
        )
    initial = geometry(selected, table, "0" * 32)
    require(req.series in initial, "requested series missing from linked set")
    result = picks(selected, particles, initial) if particles else None
    require(
        selected.used == spec.relink.keys(), "unused relink, check the selected branch"
    )
    cert = spec.extraction
    if cert:
        from . import sta_builds, sta_options

        name = sta_options.executable("tomo_subtomo", cert.ranks > 1)
        require(
            spec.producer_sha256 == sta_builds.PINNED[name]
            and spec.history
            and spec.representation in (None, cert.representation),
            "reusable import needs matching pinned extraction build, history and representation",
        )
    retained = sum(
        path.stat().st_size
        for k, path in selected.paths.items()
        if k in selected.tables or selected.kinds[k] == "metadata"
    )
    count = len(result[0].observations) if result else 0
    optional = {
        k: v
        for k, v in selected.missing.items()
        if v in ("half", "mask", "fsc", "motion", "volume", "metadata")
    }
    missing = selected.missing.keys() - optional.keys()
    detector_issues = []
    issue = r.detector_issue(spec.detector)
    if issue:
        detector_issues.append(issue)
    for g in initial.values():
        try:
            if all(n in selected.paths for n in g.images()):
                sta_pixels.detector_shapes(g, selected.paths)
        except (ValueError, OSError) as exc:
            # The selected STAR and its class metadata remain inspectable.
            detector_issues.append(str(exc))

    def run(work: sta_files.Work) -> r.Dataset:
        geometries = geometry(selected, table, work.revision)
        selected.record(work)
        view = work.tree
        frames = {k: g.frame for k, g in geometries.items()}
        general: r.Row = {}
        optics: tuple[r.Row, ...] = ()
        entries = {}
        images = {}
        identifiers = {}
        population = None
        rep: p.Representation | None = None
        actions = []
        if particles and result:
            old, optics, general = result
            require(
                work.files[particles].sha256 == old.source_sha256,
                "selected particle table changed",
            )
            observations = old.model_copy(
                update={"frames": {k: frames[k] for k in old.frames}}
            )
            rows = p.from_picks(observations)
            identifiers = {
                x.id: y.native_id
                for x, y in zip(rows, observations.observations, strict=True)
            }
            actions.append("select")
            if any(
                "ImageName" in row for row in selected.tables[particles]["particles"]
            ):
                rep = spec.representation or (
                    "relion-stack2d"
                    if general.get("TomoSubTomosAre2DStacks") == "1"
                    else "relion-pseudo3d"
                )
                require(
                    cert is None or cert.representation == rep,
                    "declared representation and particle table differ",
                )
                require(
                    optics,
                    "relink the image optics before importing extracted particles",
                )
                by_group = r.optics_by_number(optics)
                source = r.Source(
                    tree=work.tree,
                    tomograms=table,
                    motion=motion,
                    geometry=geometries,
                    history=spec.history,
                    detector=spec.detector,
                    optics=optics,
                )
                track = (
                    sta_pixels.tracks(selected.paths[motion])
                    if motion and motion in selected.paths
                    else {}
                )
                common = {}
                for particle, row in zip(
                    rows, selected.tables[particles]["particles"], strict=True
                ):
                    if not row.get("ImageName"):
                        continue
                    group = by_group[row.get("OpticsGroup", "1")]
                    native = identifiers[particle.id]
                    if "TomoParticleName" not in row:
                        row = {**row, "TomoParticleName": native}
                    deps = None
                    g = geometries[particle.series]
                    if cert and not missing and not detector_issues and g.views:
                        if particle.series not in common:
                            common[particle.series] = sta_pixels.basis(
                                source, particle.series, cert
                            )
                        relion_movie.check(
                            group,
                            ImageSize=cert.crop,
                            TomoSubtomogramBinning=cert.binning,
                            CtfDataAreCtfPremultiplied=int(
                                not cert.flat or not cert.options.get("no_ctf")
                            ),
                        )
                        deps = sta_pixels.dependencies(
                            common[particle.series],
                            cert,
                            particle,
                            track[native] if motion else None,
                            group,
                        )
                    item = sta_pixels.entry(row, particle.id, deps)
                    if not all(n in selected.paths for n in item.names()):
                        continue
                    sta_pixels.inspect(
                        item, selected.paths, group, rep, frames=len(g.views) or None
                    )
                    entries[particle.id] = item
                    images[particle.id] = item.record(view, rep)
                if len(entries) == len(rows):
                    actions.append("inspect-images")
                    if (
                        all(x.half for x in rows)
                        and {x.half for x in rows} == {1, 2}
                        and not missing
                    ):
                        actions.append("relion-refine")
            population = selections.Population(picks=observations, images=images)
        if not detector_issues and not any(
            selected.missing[k] in ("view", "trajectory") for k in missing
        ):
            actions.append("relion-extract")
        return r.Dataset(
            tree=work.tree,
            origin=spec.source,
            tomograms=table,
            motion=motion,
            frames=frames,
            history=spec.history,
            detector=spec.detector,
            optimisation_set=spec.entry
            if spec.entry not in (particles, table)
            else None,
            particle_file=particles,
            particles=population,
            optics=optics,
            general=general,
            native_ids=identifiers,
            entries=entries,
            representation=rep,
            missing=selected.missing,
            provenance=dict(
                entry=spec.entry,
                kind=spec.kind,
                settings=list(spec.settings),
                effective=settings,
                producer_sha256=spec.producer_sha256,
                detector_issues=list(detector_issues),
                extraction=cert.model_dump(mode="json") if cert else None,
            ),
            next_operations=tuple(actions),
        )

    return sta_native.step(
        dict(
            entry=spec.entry,
            count=count,
            series=sorted(initial),
            optional=optional,
            required_for_processing={k: selected.missing[k] for k in sorted(missing)},
            detector_issues=detector_issues,
            assets=len(selected.paths),
            repair="supply relink by native path and import a linked result",
            complete_provenance=bool(cert and not missing and not detector_issues),
        ),
        [],
        run,
        retained=retained + 4 * MIB + count * 4096,
        memory=384 * MIB + count * 24576,
    )
