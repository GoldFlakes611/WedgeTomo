"""WarpTools export and selected-result import in the same physical specimen frame.

Native paths are scoped to a writer. The published consumer table references
the original image payloads, including a mix of parents after partial reuse.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import mrcfile
import numpy as np
from pydantic import Field, JsonValue

from . import particles as p
from . import (
    relion_movie,
    relion_star,
    selections,
    sta_builds,
    sta_devices,
    sta_extraction,
    sta_files,
    sta_jobs,
    sta_movies,
    sta_native,
    sta_particles,
    sta_pixels,
    sta_reuse,
    sta_warp_tilt,
    storage,
    warp_geometry,
)
from . import science as s
from . import sta_relion as r
from . import sta_warp as w
from .capacity import MIB
from .geometry import require
from .measured import Name, Positive, Record, Sha, Size
from .recipes import Recipe


class Existing(Record):
    """A declared direct export. Identify both producer and input settings."""

    source: Name
    manager_sha256: Sha
    worker_sha256: Sha
    series_xml_sha256: Sha
    tomostar_sha256: Sha
    table: Name
    # Native relative name -> actual location and digest, including relinks.
    files: dict[Name, sta_movies.Input]
    # Optional explicit join for exports without project ParticleName labels.
    particle_ids: dict[Name, s.Identity] = {}


class Export(Record):
    representation: Literal["warp-stack2d", "warp-volume3d"]
    devices: sta_devices.Request | None = None
    box: Size
    pitch_A: Positive
    diameter_A: Size
    max_missing_tilts: int = Field(default=5, ge=0)
    n_tilts: Size | None = None
    normalize: bool = True
    premultiply: bool = True
    normalize_3d: bool = True
    existing: Existing | None = None

    @property
    def flat(self) -> bool:
        return self.representation == "warp-stack2d"

    def effective(self, *, views: int | None = None) -> storage.Record:
        return dict(
            representation=self.representation,
            box=self.box,
            pitch_A=self.pitch_A,
            diameter_A=self.diameter_A,
            normalize=self.normalize,
            **(
                {"n_tilts": self.n_tilts}
                if self.n_tilts and self.n_tilts != views
                else {}
            ),
            **(
                {"premultiply": self.premultiply}
                if self.flat
                else {"normalize_3d": self.normalize_3d}
            ),
        )


def selected_views(state: w.State, spec: Export) -> tuple[warp_geometry.Row, ...]:
    """Select by prior dose, then restore native row order before visibility."""
    if not state.geometry:
        raise ValueError("missing tilt model")
    rows = state.geometry.rows
    require(len(rows) == len(state.order), "incomplete Warp tilt associations")
    n = spec.n_tilts
    if n is None:
        return rows
    require(n <= len(rows), "requested more tilts than are available")
    # In the pinned 3D worker the limited-dose gate indexes UseTilt by
    # rank rather than by tilt ID. A disabled projection can gate another.
    require(
        spec.flat or all(row.enabled for row in rows),
        "limited-dose Warp volumes need all tilts enabled in this build",
    )
    if n == len(rows):
        return rows
    dose = [float(np.float32(row.source.prior_e_A2)) for row in rows]
    ranked = sorted(dose)
    # XML dose validation admits 0.00005 e-/A² on either side.
    require(ranked[n] - ranked[n - 1] > 0.0001, "ambiguous dose at the tilt cutoff")
    return tuple(row for row, d in zip(rows, dose, strict=True) if d <= ranked[n - 1])


def plan_inputs(state: w.State, spec: Export) -> dict[str, str]:
    if not state.geometry or not state.frame:
        raise ValueError(
            "complete the Warp CTF and frame registration before extraction"
        )
    require(
        spec.box >= 8
        and spec.box % 2 == 0
        and spec.box * spec.pitch_A > spec.diameter_A
        and spec.pitch_A >= state.acquisition.calibration.pitch_A,
        "use an even box larger than the physical diameter at a supported sampling",
    )
    require(
        (spec.flat and spec.normalize_3d)
        or (not spec.flat and spec.premultiply and spec.max_missing_tilts == 5),
        "premultiplication and missing-tilt filtering apply to stacks, volume normalization to 3D",
    )
    selected_views(state, spec)
    xml = state.tree.need(state.xml)
    stars = state.tree.need(state.tomostar)
    if old := spec.existing:
        require(
            not spec.devices
            and old.manager_sha256 == sta_builds.PINNED["WarpTools"]
            and old.worker_sha256 == sta_builds.PINNED["WarpWorker2"]
            and old.series_xml_sha256 == xml.sha256
            and old.tomostar_sha256 == stars.sha256,
            "Warp result needs the matching native builds, tilt fit and source associations",
        )
        require(
            old.table in old.files
            and old.table.endswith(".star")
            and "/" not in old.table,
            "register the exported particle STAR relative to its parent",
        )
        for name, src in old.files.items():
            sta_files.relative(name)
            src.source()
    # Tilt image identity, movie metadata, processing state and geometry jointly
    # capture motion, CTF, tilt selection, dose weighting and normalization.
    inputs = []
    for key in state.order:
        for path in w.frame_paths(key, image=True):
            item = state.tree.need(path)
            inputs.append((key, item.revision, item.sha256))
    return dict(
        manager=sta_builds.PINNED["WarpTools"],
        worker=sta_builds.PINNED["WarpWorker2"],
        settings=r.key(spec.effective(views=len(state.order))),
        views=r.key(inputs),
        tomostar=stars.sha256,
        tilt=xml.sha256,
        geometry=r.key(state.geometry.model_dump(mode="json")),
        grid=r.key(
            [state.grid_xyz, state.acquisition.calibration.model_dump(mode="json")]
        ),
    )


def coordinate(state: w.State, particle: p.Particle) -> r.Row:
    if not state.frame:
        raise ValueError("missing Warp frame")
    require(
        state.series == particle.series and state.frame.specimen == particle.specimen,
        "register the selection to this Warp series and specimen",
    )
    xyz = state.frame.voxel(particle.position())
    normalized = np.asarray(xyz) / (np.asarray(state.grid_xyz) - 1)
    require(
        np.all(np.isfinite(normalized) & (normalized >= 0) & (normalized <= 1)),
        f"{particle.id}: centre outside registered Warp volume",
    )
    pose = particle.pose
    angles = sta_extraction.ZERO
    if pose and (pose.subtomogram_deg or pose.angles_deg):
        angles = p.eulers(pose.matrix())
    row = dict(MicrographName=state.series + ".tomostar", ParticleName=particle.id)
    sta_extraction._put(row, r.POSITION, p.point(normalized))
    sta_extraction._put(row, r.ANGLES, angles)
    return row


def visibility(state: w.State, particle: p.Particle, spec: Export) -> tuple[bool, ...]:
    if not state.geometry:
        raise ValueError("missing Warp geometry")
    # Native comparison uses integer division for the diameter in Angstroms.
    radius = spec.diameter_A // 2
    xy = np.asarray(state.acquisition.grid_xy) * state.acquisition.calibration.pitch_A
    limits = xy / 2 - radius
    result = []
    for row in selected_views(state, spec):
        if not row.enabled:
            result.append(False)
            continue
        detector = state.geometry.project(row.source.id, particle.position()).detector_A
        result.append(bool(np.all(np.abs(detector) < limits)))
    return tuple(result)


def invocation(spec: Export) -> sta_native.Call:
    if not spec.devices:
        raise ValueError("new Warp extraction requires a GPU assignment")
    return w.call(
        (
            "ts_export_particles",
            "--settings",
            w.TILT,
            "--input_star",
            "input.star",
            "--normalized_coords",
            "--output_star",
            "particles.star",
            "--output_angpix",
            str(spec.pitch_A),
            "--diameter",
            str(spec.diameter_A),
            "--box",
            str(spec.box),
            # The STAR lives in the working directory, Warp's default base.
            # --relative_output_paths would resolve the particle file against
            # itself, writing an empty TomoParticlesFile scalar in this build.
            *(
                ["--2d", "--max_missing_tilts", str(spec.max_missing_tilts)]
                if spec.flat
                else ["--3d"]
            ),
            *([] if spec.normalize else ["--dont_normalize_input"]),
            *([] if spec.premultiply else ["--dont_premultiply"]),
            *(["--n_tilts", str(spec.n_tilts)] if spec.n_tilts else []),
            *([] if spec.normalize_3d else ["--dont_normalize_3d"]),
            "--device_list",
            "0",
            "--perdevice",
            "1",
            "--external_provisioner",
            "--task_dir",
            "tasks",
        ),
        spec.devices,
    )


def optics(state: w.State, spec: Export) -> r.Row:
    cal = state.acquisition.calibration
    return dict(
        OpticsGroup="1",
        OpticsGroupName="opticsGroup1",
        SphericalAberration=f"{cal.spherical_aberration_mm:.3f}",
        Voltage=f"{cal.voltage_kV:.3f}",
        ImageDimensionality="2" if spec.flat else "3",
        ImagePixelSize=f"{spec.pitch_A:.5f}",
        ImageSize=str(spec.box),
        AmplitudeContrast=f"{cal.amplitude_contrast:.3f}",
    )


def optical_values(view: warp_geometry.Row) -> dict[str, float]:
    if (
        view.mean_um is None
        or view.split_um is None
        or view.azimuth_deg is None
        or view.phase_pi is None
    ):
        raise ValueError("missing Warp tilt optical model")
    scale = math.cos(math.radians(view.tilt_deg)) * (1 if view.enabled else 0.0001)
    return {
        "MicrographPreExposure": view.source.prior_e_A2,
        "DefocusU": 10000 * view.mean_um + 5000 * view.split_um,
        "DefocusV": 10000 * view.mean_um - 5000 * view.split_um,
        "DefocusAngle": view.azimuth_deg,
        "PhaseShift": 180 * view.phase_pi,
        "CtfScalefactor": scale,
    }


def check_view(row: r.Row, view: warp_geometry.Row, level: tuple[float, float]) -> None:
    """Check the virtual projection after Warp has centred the stack images."""
    matrix = np.eye(4)
    matrix[:3, :3] = warp_geometry.camera(view.tilt_deg, view.axis_deg, level)
    actual = np.array([json.loads(row["TomoProj" + k]) for k in "XYZW"], dtype=float)
    require(
        actual.shape == (4, 4) and np.allclose(actual, matrix, atol=5e-6, rtol=0),
        f"incorrect virtual projection for {view.source.id}",
    )
    for name, expected in optical_values(view).items():
        # The pinned manager writes U,V with one decimal, other fields with three.
        limit = (
            0.051 + 1e-6 * abs(expected)
            if name in ("DefocusU", "DefocusV")
            else 0.00051 + 2e-7 * abs(expected)
        )
        require(
            abs(float(row[name]) - expected) <= limit,
            f"unexpected {name} for {view.source.id}, check the tilt series and CTF fit",
        )


def check_tomogram(path: Path, state: w.State, spec: Export) -> str:
    tables = relion_star.read(path)
    name = state.series + ".tomostar"
    if not state.geometry:
        raise ValueError("missing tilt model")
    views = selected_views(state, spec)
    require(
        set(tables) == {"global", name}
        and len(tables["global"]) == 1
        and len(tables[name]) == len(views),
        "incomplete Warp tomogram association",
    )
    info = tables["global"][0]
    cal = state.acquisition.calibration
    shape = [
        round(float(np.float32(x * cal.pitch_A) / np.float32(spec.pitch_A)))
        for x in state.grid_xyz
    ]
    relion_movie.check(
        info,
        TomoName=name,
        TomoFrameCount=len(views),
        TomoSizeX=shape[0],
        TomoSizeY=shape[1],
        TomoSizeZ=shape[2],
        TomoHand=1.0 if state.geometry.inverted else -1.0,
        TomoTiltSeriesPixelSize=spec.pitch_A,
        Voltage=cal.voltage_kV,
        SphericalAberration=cal.spherical_aberration_mm,
        AmplitudeContrast=cal.amplitude_contrast,
    )
    for row, view in zip(tables[name], views, strict=True):
        check_view(row, view, state.geometry.level_deg)
    return sta_files.relative(info["TomoTiltSeriesName"])


def check_row(
    row: r.Row, input_row: r.Row, uid: str, state: w.State, spec: Export
) -> None:
    # The native writer prints F3 coordinates in output pixels for both forms.
    require(
        row.get("ParticleName", uid) == uid
        and row.get("TomoName" if spec.flat else "MicrographName")
        == state.series + ".tomostar",
        "Warp output series or particle identity changed",
    )
    norm = np.asarray([float(input_row[k]) for k in r.POSITION], dtype=np.float32)
    xyz = norm * (np.asarray(state.grid_xyz, dtype=np.float32) - 1)
    expected = (
        xyz
        * np.float32(state.acquisition.calibration.pitch_A)
        / np.float32(spec.pitch_A)
    )
    actual = np.asarray([float(row[k]) for k in r.POSITION])
    require(
        np.allclose(actual, expected, atol=0.00051, rtol=2e-7),
        "unexpected Warp centre, check coordinate scaling or row order",
    )
    require(
        all(
            abs(math.remainder(float(row[k]) - float(input_row[k]), 360.0))
            <= max(0.00051, 2e-7 * abs(float(row[k])))
            for k in r.ANGLES
        ),
        "unexpected Warp pose",
    )
    require(
        not any(float(row.get(k, 0)) for k in r.ORIGIN), "unexpected Warp origin shift"
    )


def associate(
    inputs: dict[str, r.Row], rows: list[r.Row], mapping: dict[str, str]
) -> dict[str, r.Row]:
    """Join the native export to the selection even after a table reorder."""
    require(len(inputs) == len(rows), "unexpected Warp visible-particle count")
    found = {}
    for item in rows:
        name = (
            item.get("ParticleName")
            or item.get("TomoParticleName")
            or item["ImageName"]
        )
        uid = mapping.get(name, "") if mapping else name
        require(
            uid in inputs and uid not in found,
            f"unknown or repeated Warp particle {name}, supply one-to-one particle_ids",
        )
        # The unmodified table and explicit association stay in the revision.
        found[uid] = {**item, "ParticleName": uid}
    require(not mapping or len(mapping) == len(found), "unused Warp particle_ids")
    return found


def raw(
    work: sta_files.Work,
    state: w.State,
    spec: Export,
    launch: sta_native.Call | None,
    inputs: dict[str, r.Row],
    dependencies: dict[str, dict[str, str]],
    predicted: dict[str, tuple[bool, ...]],
    prefix: str,
) -> tuple[dict[str, r.Entry], r.Row, str | None, str | None]:
    original = spec.existing
    table = original.table if original else "particles.star"
    native = {}

    def path(name: str) -> Path:
        sta_files.relative(name)
        if original:
            require(name in original.files, f"relink missing Warp product {name}")
            return original.files[name].source()
        return work.path / name

    def preserve(name: str, kind: sta_files.Kind) -> str:
        saved = prefix + name
        require(name not in native, f"Warp output conflict at {name}")
        native[name] = kind
        if original:
            work.external(
                saved, path(name), kind, original.files[name].sha256, stage=False
            )
        else:
            work.collect(saved, kind, path=path(name))
        return saved

    if launch:
        r.write(work.path / "input.star", r.loop("", list(inputs.values())))
        launch.run(work)
        w.finish(work)
        preserve("input.star", "table")
    data = relion_star.read(path(table))
    group = optics(state, spec)
    tomos = dummy = None
    if spec.flat:
        require(
            len(data["optics"]) == 1
            and data["general"][0]["TomoSubTomosAre2DStacks"] == "1",
            "expected a single optics group of 2D stacks",
        )
        group = data["optics"][0]
        relion_movie.check(
            group,
            ImageSize=spec.box,
            ImagePixelSize=spec.pitch_A,
            ImageDimensionality=2,
            TomoTiltSeriesPixelSize=spec.pitch_A,
            TomoSubtomogramBinning=1.0,
            CtfDataAreCtfPremultiplied=int(spec.premultiply),
        )
        rows = data["particles"]
        opt = table.removesuffix(".star") + "_optimisation_set.star"
        links = r.single(relion_star.read(path(opt)))
        require(
            links[r.PARTICLES] == table,
            "Warp optimisation set references different particles",
        )
        tomo = links[r.TOMOGRAMS]
        image = check_tomogram(path(tomo), state, spec)
        # The pinned exporter emits a placeholder to support refinement of
        # existing stacks. Never offer it as input for projection extraction.
        dummy = preserve(image, "placeholder")
        tomos = preserve(tomo, "table")
        preserve(opt, "table")
    else:
        require(len(data) == 1, "expected the Warp 3D subtomogram table")
        rows = next(iter(data.values()))
    preserve(table, "table")
    linked = associate(inputs, rows, original.particle_ids if original else {})
    found = {}
    for uid, source in inputs.items():
        item = linked[uid]
        check_row(item, source, uid, state, spec)
        row = item.copy()
        if spec.flat:
            relion_movie.check(row, OpticsGroup=int(group["OpticsGroup"]))
        else:
            relion_movie.check(
                row, DetectorPixelSize=spec.pitch_A, PixelSize=spec.pitch_A
            )
            row["TomoParticleName"] = uid
        entry = sta_pixels.entry(row, uid, dependencies[uid], predicted.get(uid))
        names = entry.names()
        sta_pixels.inspect(
            entry,
            {n: path(n) for n in names},
            group,
            spec.representation,
            frames=spec.n_tilts or len(state.order),
        )
        for name in names:
            with mrcfile.mmap(path(name), mode="r") as image:
                require(
                    int(image.header.mode) == 12
                    and all(np.isfinite(z).all() for z in image.data),
                    f"expected a finite Warp float16 product {name}",
                )
        row["ImageName"] = preserve(entry.image, "image")
        if entry.weights:
            row["CtfImage"] = preserve(entry.weights, "weights")
        found[uid] = sta_pixels.entry(row, uid, dependencies[uid], entry.visible)
    if original:
        require(
            native.keys() == original.files.keys(),
            "unused files in the selected Warp result",
        )
    return found, group, tomos, dummy


def prepare(root: Path, c: Recipe, state: w.State, spec: Export) -> sta_jobs.Step:
    require(
        c.pins.keys() == {"series", "particles"},
        "pin one Warp reconstruction and a selection",
    )
    parent = c.pins["particles"]
    data = sta_particles.load(root, parent)
    if data.m_sources or "m_population" in state.parameters:
        from . import sta_m_return

        sta_m_return.check_extraction(root, data, c.pins["series"], state)
    common = plan_inputs(state, spec)
    selected: list[JsonValue] = [view.source.id for view in selected_views(state, spec)]
    assert state.frame
    frame = state.frame
    inputs = {}
    dependencies = {}
    predicted = {}
    removed = {}
    for uid, particle in data.rows.items():
        source = data.sources[particle.centre_from].frame
        require(
            source.specimen_hand == frame.specimen_hand
            or "unknown" in (source.specimen_hand, frame.specimen_hand),
            "incompatible particle and Warp volume handedness",
        )
        entry = coordinate(state, particle)
        if spec.flat:
            vis = visibility(state, particle, spec)
            if not any(vis) or vis.count(False) > spec.max_missing_tilts:
                removed[uid] = (
                    f"{sum(vis)} of {len(vis)} visible tilts with missing limit {spec.max_missing_tilts}"
                )
                continue
            predicted[uid] = vis
        inputs[uid] = entry
        dependencies[uid] = {
            **common,
            "particle": r.key(uid),
            "centre": r.key([entry[k] for k in r.POSITION]),
            "visibility": r.key(predicted.get(uid)),
        }
    require(inputs, "no particles to export after the Warp visibility test")
    reuse = (
        sta_reuse.Found()
        if spec.existing
        else sta_reuse.lookup(root, dependencies, spec.representation)
    )
    fresh = {uid: row for uid, row in inputs.items() if uid not in reuse.entries}
    files = (
        sta_warp_tilt.source(state, images=True) if fresh and not spec.existing else []
    )
    blocked = state.tree.preview(root, files)
    calls = [invocation(spec)] if fresh and not spec.existing and not blocked else []
    first = None
    if not fresh:
        first = r.load(root, next(iter(reuse.sources.values())))
        if spec.flat:
            require(
                first.tomograms and first.provenance.get("dummy"),
                "missing Warp export geometry",
            )
            blocked.extend(
                first.tree.preview(
                    root, [str(first.tomograms), str(first.provenance["dummy"])]
                )
            )
    count = len(fresh)
    estimate = 0
    if not spec.existing:
        estimate = (
            sum(1024 + 2 * spec.box**2 * sum(predicted[uid]) for uid in fresh)
            if spec.flat
            else count * (2048 + 4 * spec.box**3)
        )
    report = reuse.report(list(fresh), estimate)
    if spec.existing:
        report.update(write=0, imported=count)
    require(
        len({data.rows[uid].half is None for uid in inputs}) == 1,
        "complete the partial half-set assignment",
    )
    all_half = all(data.rows[uid].half for uid in inputs)
    all_class = all(data.rows[uid].class_id for uid in inputs)

    def run(work: sta_files.Work) -> r.Dataset:
        prefix = f"WarpExport/{work.revision}/"
        w.bind(work, state, files)
        reuse.retain(work)
        entries = reuse.entries.copy()
        if fresh:
            new, group, tomos, dummy = raw(
                work,
                state,
                spec,
                calls[0] if calls else None,
                fresh,
                dependencies,
                predicted,
                prefix,
            )
            entries.update(new)
        else:
            assert first
            group = first.optics[0]
            tomos = first.tomograms
            dummy = str(first.provenance["dummy"]) if spec.flat else None
            if tomos and dummy:
                work.bind(first.tree, [tomos, dummy])
        general = {"TomoSubTomosAre2DStacks": "1"} if spec.flat else {}
        out = prefix + "consumer.star"
        opt = None
        changes = {}
        final = {}
        consumer = []
        for i, (uid, source) in enumerate(inputs.items(), 1):
            particle = data.rows[uid]
            item = entries[uid]
            row = item.row.copy()
            # Extraction did not apply the prior. Reuse pixel data while
            # following the current selection's orientation and class.
            row.update({k: source[k] for k in r.ANGLES})
            row.update(ParticleName=uid)
            row.pop("ClassNumber", None)
            row.pop("RandomSubset", None)
            if all_class:
                row["ClassNumber"] = str(particle.class_id)
            if all_half:
                row["RandomSubset"] = str(particle.half)
            if spec.flat:
                row.update(
                    TomoParticleId=str(i),
                    TomoParticleName=state.series + "/" + uid,
                    OpticsGroup=group["OpticsGroup"],
                )
            else:
                row.pop("TomoParticleName", None)
            consumer.append(row)
            name = row.get("TomoParticleName", uid)
            changes[uid] = p.Delta(image=item.record(work.tree, spec.representation))
            final[uid] = item.model_copy(update={"row": row, "native_id": name})
        if tomos and dummy:
            # Keep the original pair intact and create a relocatable table
            # with project-relative links for every subsequent consumer.
            src = work.tree.need(tomos)
            if src.revision == work.revision and not src.external:
                path = work.output[src.role]
            elif src.revision == work.revision and spec.existing:
                path = work.ctx.sta_external[src.role]
            else:
                path = work.path / tomos
            tables = relion_star.read(path)
            tables["global"][0]["TomoTiltSeriesName"] = dummy
            tomos = prefix + "consumer_tomograms.star"
            r.write(
                work.path / tomos,
                b"".join(r.loop(k, rows) for k, rows in tables.items()),
            )
            work.collect(tomos, "table")
            opt = prefix + "consumer_optimisation_set.star"
            r.write(
                work.path / opt, r.fields("", {r.PARTICLES: out, r.TOMOGRAMS: tomos})
            )
            work.collect(opt, "table")
        r.write(
            work.path / out,
            r.particle_table(consumer, [group], general)
            if spec.flat
            else r.loop("", consumer),
        )
        work.collect(out, "table")
        membership = selections.Population(
            selection=p.Selection(
                population=data.population,
                parents=(parent,),
                ids=tuple(inputs),
                inherited={uid: parent for uid in inputs},
                excluded=tuple(
                    p.Exclusion(id=uid, reason=why) for uid, why in removed.items()
                ),
                changes=changes,
                reason="Warp export in original tilt order, with physical visibility and missing tilt limits",
            )
        )
        selections.resolve(work.revision, membership, {parent: data})
        size = sum(
            work.files[k].size
            for uid in fresh
            for k in entries[uid].names()
            if not work.files[k].external
        )
        return r.Dataset(
            tree=work.tree,
            origin="WarpTools ts_export_particles",
            tomograms=tomos,
            frames={state.series: frame},
            history=state.history,
            optimisation_set=opt,
            particle_file=out,
            particles=membership,
            optics=(group,),
            general=general,
            native_ids={uid: item.native_id for uid, item in final.items()},
            entries=final,
            representation=spec.representation,
            provenance=dict(
                series=c.pins["series"],
                particles=parent,
                dummy=dummy,
                source=spec.existing.source if spec.existing else None,
                selected_views=selected,
                extraction=spec.model_dump(mode="json"),
                applied=spec.effective(),
                premultiplied=spec.flat and spec.premultiply,
                frame="native XYZ in output pixels, virtual tomogram for RELION 2D only",
                pose_prior_unspecified=[u for u in inputs if not data.rows[u].pose],
            ),
            reuse={**report, "incremental_image_bytes": size},
            next_operations=("relion-refine", "select", "warp-extract")
            if spec.flat
            else ("relion-spa-refine", "select", "warp-extract"),
        )

    memory = (
        1536 * MIB
        + math.ceil(
            math.prod(state.acquisition.grid_xy)
            * (state.acquisition.calibration.pitch_A / spec.pitch_A) ** 2
            * len(state.order)
            * 8
        )
        + spec.box**3 * 128
    )
    return sta_native.step(
        dict(
            blocked=blocked,
            representation=spec.representation,
            applied=list(state.history),
            source_revisions=c.pins,
            extraction=spec.effective(),
            selected_views=selected,
            accepted=len(inputs),
            excluded=removed,
            reuse=report,
            route="Warp processing and calibrated averages. RELION extraction requires RELION projections.",
            next=[
                "relion-refine" if spec.flat else "relion-spa-refine",
                "select",
                "warp-extract",
            ],
        ),
        calls,
        run,
        retained=estimate + 32 * MIB,
        scratch=1024 * MIB if calls else 32 * MIB,
        memory=memory if calls else 512 * MIB,
    )
