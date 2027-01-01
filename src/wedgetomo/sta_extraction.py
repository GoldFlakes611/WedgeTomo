"""Extract the unshared part of a particle selection on a verified RELION series."""

from __future__ import annotations

import math
import re
from pathlib import Path

from . import particles as p
from . import (
    relion_movie,
    relion_star,
    selections,
    sta_devices,
    sta_files,
    sta_jobs,
    sta_native,
    sta_options,
    sta_particles,
    sta_pixels,
    sta_reuse,
    storage,
)
from . import sta_relion as r
from .capacity import MIB
from .geometry import Point, require
from .recipes import AnalysisRequest, Recipe

ZERO = (0.0, 0.0, 0.0)


def _put(row: r.Row, labels: tuple[str, ...], values: Point) -> None:
    row.update({k: format(v, ".14g") for k, v in zip(labels, values, strict=True)})


def update(
    row: r.Row, particle: p.Particle, *, extract: sta_pixels.Extract | None = None
) -> r.Row:
    """Write only effective particle fields, preserving unmodified native labels."""
    result = row.copy()
    pos, current = (
        extract.transformed(particle) if extract else (particle.xyz_A, particle.pose)
    )
    pose = current or p.Pose()
    shift = pose.origin_A or ZERO
    local = pose.subtomogram_deg or ZERO
    angles = pose.angles_deg or ZERO
    for k in r.POSITION:
        result.pop(k, None)
    _put(result, r.COORD, pos)
    _put(result, r.ORIGIN, shift)
    _put(result, r.LOCAL, local)
    _put(result, r.ANGLES, angles)
    if particle.half:
        result["RandomSubset"] = str(particle.half)
    if particle.class_id:
        result["ClassNumber"] = str(particle.class_id)
    return result


def _optics(source: r.Source, series: set[str]) -> tuple[list[r.Row], dict[str, str]]:
    groups = r.optics_by_number(source.optics)
    chosen: list[r.Row] = []
    labels = {}
    for name in sorted(series):
        info = source.geometry[name].global_row
        group = info.get("OpticsGroup", "1")
        label = info.get("OpticsGroupName", name)
        if groups:
            by_name = [
                k for k, v in groups.items() if v.get("OpticsGroupName") == label
            ]
            if len(by_name) == 1:
                group = by_name[0]
            require(group in groups, "link each tilt series to its native optics group")
            row = groups[group].copy()
            relion_movie.check(
                row, TomoTiltSeriesPixelSize=float(info["TomoTiltSeriesPixelSize"])
            )
        else:
            group = next(
                (x["OpticsGroup"] for x in chosen if x["OpticsGroupName"] == label),
                str(len(chosen) + 1),
            )
            row = {
                k: info[k]
                for k in (
                    "Voltage",
                    "SphericalAberration",
                    "AmplitudeContrast",
                    "TomoTiltSeriesPixelSize",
                )
            }
            row.update(OpticsGroup=group, OpticsGroupName=label)
        for key in (
            "ImagePixelSize",
            "TomoSubtomogramBinning",
            "ImageSize",
            "ImageDimensionality",
            "CtfDataAreCtfPremultiplied",
        ):
            row.pop(key, None)
        if row not in chosen:
            chosen.append(row)
        labels[name] = group
    return (list(groups.values()) if groups else chosen), labels


def _native(snapshot: selections.Resolved, groups: dict[str, str]) -> dict[str, r.Row]:
    rows = {}
    prior = ("AngleRotPrior", "AngleTiltPrior", "AnglePsiPrior", "AnglePsiFlipRatio")
    for uid, particle in snapshot.rows.items():
        obs = snapshot.sources[particle.centre_from].observation
        native = obs.native
        name = native.get("TomoParticleName") if particle.id == particle.root else None
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_.+/-]+", name):
            name = particle.series + "/wt" + uid
        sta_files.relative(name)
        group = str(native.get("OpticsGroup", groups[particle.series]))
        row = {
            "TomoName": particle.series,
            "TomoParticleName": name,
            "OpticsGroup": group,
        }
        for key in prior:
            if key in native:
                row[key] = str(native[key])
        rows[uid] = update(row, particle)
    require(
        len({x["TomoParticleName"] for x in rows.values()}) == len(rows),
        "ambiguous native particle names",
    )
    require(
        len({row.half is None for row in snapshot.rows.values()}) <= 1,
        "complete the partial half-set assignment",
    )
    shared = set.intersection(*(set(row) for row in rows.values()))
    return {
        uid: {k: v for k, v in row.items() if k in shared} for uid, row in rows.items()
    }


def particle_change(
    row: r.Row, prior: p.Particle, image: p.Image, spec: sta_pixels.Extract
) -> p.Delta:
    xyz, unit = r.coordinates(row)
    require(
        unit == "centered-A" and row["TomoName"] == prior.series,
        "unexpected extracted coordinates",
    )
    pose = r.pose(row)
    match: dict[str, object] = {"image": image}
    # The STAR fields below are a serialization for native consumption.
    # Feeding their decimal roundoff back into the project would invalidate
    # an otherwise unchanged extraction key on the next selection.
    position, current = spec.transformed(prior)
    if current != prior.pose and current:
        match["pose"] = current
    if position != prior.xyz_A:
        match["xyz_A"] = position
    if prior.half is not None:
        require(
            int(row["RandomSubset"]) == prior.half, "native worker changed half-set"
        )
    require(
        math.dist((pose or p.Pose()).position(xyz), prior.position()) <= 0.001,
        "native worker shifted the physical particle centre",
    )
    return p.Delta.model_validate(match)


def _predictions(
    root: Path,
    source: r.Source,
    subset: dict[str, p.Particle],
    native: dict[str, r.Row],
    spec: sta_pixels.Extract,
    trajectories: dict[str, list[r.Row]],
) -> dict[str, tuple[bool, ...]]:
    out = {}
    for name in sorted({row.series for row in subset.values()}):
        group = source.geometry[name]
        require(
            not any(
                any(k.startswith("TomoDeformation") for k in v) for v in group.views
            ),
            "visibility of non-rigid projections requires a linked native deformation evaluation",
        )
        paths = source.tree.inputs(root, group.images())
        shapes = sta_pixels.detector_shapes(group, paths)
        for uid, particle in subset.items():
            if particle.series != name:
                continue
            point = particle.position() if spec.applied else particle.xyz_A
            out[uid] = sta_pixels.expected_visibility(
                group,
                point,
                shapes,
                spec,
                trajectories.get(native[uid]["TomoParticleName"]),
            )
    return out


def _output_optics(groups: list[r.Row], spec: sta_pixels.Extract) -> list[r.Row]:
    out = []
    for group in groups:
        pixel = float(group["TomoTiltSeriesPixelSize"]) * spec.binning
        out.append(
            {
                **group,
                "ImagePixelSize": str(pixel),
                "ImageSize": str(spec.crop),
                "ImageDimensionality": str(2 if spec.flat else 3),
                "TomoSubtomogramBinning": str(spec.binning),
                "CtfDataAreCtfPremultiplied": str(
                    int(not spec.flat or not spec.options.get("no_ctf"))
                ),
            }
        )
    return out


def _raw(
    work: sta_files.Work,
    launch: sta_native.Call,
    source: r.Source,
    folder: str,
    rows: dict[str, r.Row],
    groups: list[r.Row],
    spec: sta_pixels.Extract,
    predicted: dict[str, tuple[bool, ...]],
    deps: dict[str, dict[str, str]],
) -> dict[str, r.Entry]:
    particle_file = folder + "/Input/particles.star"
    opt = folder + "/Input/set.star"
    fields = {r.TOMOGRAMS: source.tomograms, r.PARTICLES: particle_file}
    if source.motion:
        fields[r.MOTION] = source.motion
    r.write(
        work.path / particle_file,
        r.particle_table(list(rows.values()), groups, {"TomoSubTomosAre2DStacks": "0"}),
    )
    r.write(work.path / opt, r.fields("", fields))
    launch.run(work)
    product = folder + "/Native/particles.star"
    output = folder + "/Native/optimisation_set.star"
    links = r.single(relion_star.read(work.path / output))
    relion_movie.check(
        links, TomoParticlesFile=product, TomoTomogramsFile=source.tomograms
    )
    data = relion_star.read(work.path / product)
    require(
        data["general"][0]["TomoSubTomosAre2DStacks"] == str(int(spec.flat)),
        "native representation changed",
    )
    optics = r.optics_by_number(data["optics"])
    names = {row["TomoParticleName"]: uid for uid, row in rows.items()}
    found = {}
    for row in data["particles"]:
        uid = names[row["TomoParticleName"]]
        require(uid not in found, "repeated particle in extraction")
        group = optics[row["OpticsGroup"]]
        relion_movie.check(
            group,
            ImageSize=spec.crop,
            TomoSubtomogramBinning=spec.binning,
            CtfDataAreCtfPremultiplied=int(
                not spec.flat or not spec.options.get("no_ctf")
            ),
            ImagePixelSize=float(group["TomoTiltSeriesPixelSize"]) * spec.binning,
        )
        entry = sta_pixels.entry(row, uid, deps[uid], predicted[uid])
        paths = {n: work.path / n for n in entry.names()}
        sta_pixels.inspect(
            entry, paths, group, spec.representation, frames=len(predicted[uid])
        )
        for name in entry.names():
            work.collect(name, "weights" if name == entry.weights else "image")
        found[uid] = entry
    require(
        found.keys() == {uid for uid in rows if sum(predicted[uid]) >= spec.min_frames},
        "native exclusions differ from projected visibility",
    )
    for item in (particle_file, opt, product, output):
        work.collect(item, "table")
    return found


def prepare(root: Path, c: Recipe, req: AnalysisRequest) -> sta_jobs.Step:
    require(
        c.pins.keys() in ({"series"}, {"series", "particles"}),
        "pin a tomogram set and its embedded or separate particle selection",
    )
    spec = sta_pixels.Extract.model_validate_json(storage.encode(req.settings))
    source = r.series_source(root, c.pins["series"])
    issue = r.detector_issue(source.detector)
    if issue:
        raise ValueError(f"RELION extraction: {issue}")
    parent = c.pins.get("particles", c.pins["series"])
    population = sta_particles.load(root, parent)
    require(population.rows, "empty extraction selection")
    if population.m_sources:
        from . import sta_m_return

        sta_m_return.check_extraction(
            root,
            population,
            {k: v.frame.reconstruction for k, v in source.geometry.items()},
        )
    series = {particle.series for particle in population.rows.values()}
    require(
        req.series in series and series <= source.geometry.keys(),
        "selection includes series outside this tomogram set",
    )
    groups, group_for = _optics(source, series)
    available = r.optics_by_number(groups)
    native = _native(population, group_for)
    partial_classes = len({x.class_id is None for x in population.rows.values()}) > 1
    linked_only = ["ClassNumber"] if partial_classes else []
    trajectories = {}
    if source.motion:
        tracks = source.tree.need(source.motion, "trajectory")
        trajectories = sta_pixels.tracks(
            tracks.locate(root, source.motion, verify=True)
        )
    common = {k: sta_pixels.basis(source, k, spec) for k in sorted(series)}
    dependencies = {}
    for uid, particle in population.rows.items():
        original = population.sources[particle.centre_from].frame
        current = source.geometry[particle.series].frame
        require(
            original.specimen == current.specimen
            and (
                original.specimen_hand == current.specimen_hand
                or "unknown" in (original.specimen_hand, current.specimen_hand)
            ),
            "incompatible specimen coordinate frame",
        )
        key = native[uid]["TomoParticleName"]
        require(
            not source.motion or key in trajectories, f"missing trajectory for {key}"
        )
        number = native[uid]["OpticsGroup"]
        require(number in available, f"unknown particle optics group {number}")
        group = available[number]
        relion_movie.check(group, TomoTiltSeriesPixelSize=current.pitch_crs_A[0])
        dependencies[uid] = sta_pixels.dependencies(
            common[particle.series], spec, particle, trajectories.get(key), group
        )
    reuse = sta_reuse.lookup(root, dependencies, spec.representation)
    unshared = {k: v for k, v in population.rows.items() if k not in reuse.entries}
    # Native 3D tables omit the visibility vector. A higher min_frames
    # changes membership even when the underlying pixels can be shared.
    evaluate = {
        k: v
        for k, v in population.rows.items()
        if k in unshared or reuse.entries[k].visible is None
    }
    required = source.required(series, images=bool(unshared))
    blocked = source.tree.preview(root, required)
    predictions = (
        {}
        if blocked
        else _predictions(root, source, evaluate, native, spec, trajectories)
    )
    for k in reuse.entries.keys() & predictions.keys():
        reuse.entries[k] = reuse.entries[k].model_copy(
            update={"visible": predictions[k]}
        )
    predicted = {**{k: v.visible for k, v in reuse.entries.items()}, **predictions}
    removed = {
        k: f"only {sum(v)} of {len(v)} tilts pass edge and dose limits, requires {spec.min_frames}"
        for k, v in predicted.items()
        if v is not None and sum(v) < spec.min_frames
    }
    reuse.exclude(removed.keys())
    # For a mixture of accepted and rejected rows the native extractor
    # receives both and its omissions must agree with the independent test.
    fresh = [k for k in unshared if k not in removed]
    rows = {k: native[k] for k in unshared}
    keep = [k for k in population.rows if k not in removed]
    if not keep:
        blocked.append("every particle is outside the requested tilt visibility limits")
    key_group = r.key([c.pins, spec.model_dump(mode="json")])[:20]
    folder = "Extract/" + key_group
    out = folder + "/particles.star"
    opt = folder + "/optimisation_set.star"
    calls = []
    if fresh and not blocked:
        opts = sta_options.Options(
            tool="tomo_subtomo",
            mpi=spec.ranks > 1,
            values={
                **spec.arguments(),
                "i": folder + "/Input/set.star",
                "o": folder + "/Native/",
            },
        )
        calls = [
            sta_devices.launcher(
                sta_native.native_arguments(opts), spec.ranks, spec.threads
            )
        ]
    per = 2 if spec.options.get("float16") else 4
    n = spec.crop
    estimate = sum(
        (
            1024
            + n
            * n
            * (
                sum(predictions[uid])
                if uid in predictions
                else len(source.geometry[population.rows[uid].series].views)
            )
            * per
        )
        if spec.flat
        else (2048 + n**3 * per + 2 * n * n * (n // 2 + 1) * 4)
        for uid in fresh
    )
    info = reuse.report(fresh, estimate)
    output_optics = _output_optics(groups, spec)

    def run(work: sta_files.Work) -> r.Dataset:
        work.bind(
            source.tree,
            required,
            copies=[
                k
                for k in required
                if source.tree.files[k].kind in ("trajectory", "table")
            ],
        )
        for name, ref in source.tree.files.items():
            if ref.kind not in ("image", "weights") and not name.startswith(
                folder + "/"
            ):
                work.files.setdefault(name, ref)
        reuse.retain(work)
        entries = reuse.entries.copy()
        if calls:
            entries.update(
                _raw(
                    work,
                    calls[0],
                    source,
                    folder,
                    rows,
                    groups,
                    spec,
                    predictions,
                    dependencies,
                )
            )
        tree = work.tree
        final = {}
        changes = {}
        general = {"TomoSubTomosAre2DStacks": str(int(spec.flat))}
        for uid in keep:
            item = entries[uid]
            particle = population.rows[uid]
            row = update(native[uid], particle, extract=spec)
            # Native loops need rectangular fields. Never invent a class
            # for an unassigned particle to complete a partially labelled set.
            for key in linked_only:
                row.pop(key, None)
            row["ImageName"] = item.row["ImageName"]
            if item.weights:
                row["CtfImage"] = item.row["CtfImage"]
            if spec.flat:
                row["TomoVisibleFrames"] = item.row["TomoVisibleFrames"]
            if uid in fresh:
                actual = r.pose(item.row) or p.Pose()
                coords, _ = r.coordinates(item.row)
                require(
                    math.dist(actual.position(coords), particle.position()) <= 0.001,
                    "native extraction changed the observation centre",
                )
                # Preserve the native Euler convention even at a gimbal lock.
                if spec.options.get("apply_orientations"):
                    _put(row, r.LOCAL, actual.subtomogram_deg or ZERO)
            changes[uid] = particle_change(
                row, particle, item.record(tree, spec.representation), spec
            )
            final[uid] = item.model_copy(
                update={"row": row, "native_id": row["TomoParticleName"]}
            )
        r.write(
            work.path / out,
            r.particle_table(
                [item.row for item in final.values()], output_optics, general
            ),
        )
        links = {r.PARTICLES: out, r.TOMOGRAMS: source.tomograms}
        if source.motion:
            links[r.MOTION] = source.motion
        r.write(work.path / opt, r.fields("", links))
        work.collect(out, "table")
        work.collect(opt, "table")
        revision = selections.Population(
            selection=p.Selection(
                population=population.population,
                parents=(parent,),
                ids=tuple(keep),
                inherited={uid: parent for uid in keep},
                changes=changes,
                excluded=tuple(
                    p.Exclusion(id=uid, reason=reason)
                    for uid, reason in removed.items()
                ),
                reason="Extract observations using the selected visibility and dose limits",
            )
        )
        selections.resolve(work.revision, revision, {parent: population})
        size = sum(
            tree.files[name].size for uid in fresh for name in final[uid].names()
        )
        return r.Dataset(
            tree=work.tree,
            origin="RELION tomo_subtomo",
            tomograms=source.tomograms,
            motion=source.motion,
            frames={name: g.frame for name, g in source.geometry.items()},
            history=source.history,
            detector=source.detector,
            optimisation_set=opt,
            particle_file=out,
            particles=revision,
            optics=tuple(output_optics),
            general=general,
            native_ids={uid: item.native_id for uid, item in final.items()},
            entries=final,
            representation=spec.representation,
            provenance={
                "series": c.pins["series"],
                "particles": parent,
                "partial_fields_kept_in_project": list(linked_only),
                "extraction": spec.model_dump(mode="json"),
                "applied": spec.effective(),
                "premultiplied": not spec.flat or not spec.options.get("no_ctf"),
            },
            reuse={**info, "incremental_image_bytes": size},
            next_operations=("relion-refine", "select", "relion-extract"),
        )

    peak = max(
        sum(source.tree.need(n).size for n in set(source.geometry[name].images()))
        for name in series
    )
    samples = spec.box**3 * 4
    frames = max(len(source.geometry[t].views) for t in series)
    per_thread = 12 * samples + 32 * spec.box**2 * frames
    # The qualified CPU reader assembles an RFLOAT stack before copying
    # to float32. Include the overlap while that stack is still live.
    per_rank = max(3 * peak, peak + spec.threads * per_thread)
    memory = 256 * MIB + (spec.ranks * per_rank if fresh else 0) + len(keep) * 16384
    return sta_native.step(
        dict(
            blocked=blocked,
            representation=spec.representation,
            extraction=spec.model_dump(mode="json"),
            accepted=len(keep),
            excluded=removed,
            source_revisions=c.pins,
            partial_fields_kept_in_project=linked_only,
            applied=list(source.history),
            detector=source.detector.model_dump(mode="json")
            if source.detector
            else None,
            reuse=info,
            route="RELION tomography using original calibrated projections, Warp needs a Warp processing revision",
            next=["relion-refine", "select"],
        ),
        calls,
        run,
        retained=estimate + len(keep) * 8192 + 16 * MIB,
        scratch=256 * MIB,
        memory=memory,
        threads=spec.threads,
    )
