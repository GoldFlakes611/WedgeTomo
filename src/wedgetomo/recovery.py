"""Resolve the science of one reconstruction from immutable project records.

A native result can contain several densities and a stack can have several
reconstructions. Selection is explicit in both dimensions. An optical fit is
independent of the treatment of the selected pixels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import JsonValue, model_validator

from . import (
    aretomo_products,
    imod_beads,
    mdoc,
    metadata,
    native_profiles,
    native_results,
    relion_align_at2,
    relion_geometry,
    relion_jobs,
    relion_tomogram,
    snapshot,
    storage,
    warp_jobs,
    warp_tomogram,
)
from . import science as s
from .fields import Detector
from .geometry import require
from .measured import Angle, Name, Positive, Record, Sha

Convention = Literal["start", "midpoint", "end"]
NATIVE = (
    *native_profiles.ARETOMO,
    "imod.bead-reconstruct",
    "relion.aretomo2-wbp",
    "relion.tomogram",
    "warp.tomogram",
)


def preserve(
    record: native_results.NativeResult, solution: imod_beads.Report | None = None
) -> s.ReconstructionEvidence | None:
    """Store the already checked scientific reader result, without logs or images."""
    if record.operation not in NATIVE:
        return None
    report, archive = native_profiles.products(record.operation)
    result = record.report
    if isinstance(result, imod_beads.Application):
        if not solution or result.report_sha256 != snapshot.fingerprint(
            solution.model_dump_json()
        ):
            raise ValueError(
                "IMOD bead reconstruction requires the original fitted geometry"
            )
    details = (
        result.details
        if isinstance(result, (relion_jobs.Result, warp_jobs.Result))
        else result
    )
    return s.ReconstructionEvidence(
        operation=record.operation,
        report_role=report,
        archive_role=archive,
        input_revision=record.input_revision,
        build=record.build,
        details=details.model_dump(mode="json"),
        sources=record.inputs,
        bead_model=solution.model.model_dump(mode="json") if solution else None,
    )


class Applied(Record):
    state: Literal["absent", "applied", "unknown"]
    model: Name | None
    evidence: Name
    settings: dict[str, JsonValue] = {}

    @model_validator(mode="after")
    def consistent(self) -> Self:
        require(
            (self.model is not None) == (self.state == "applied"),
            "name only an applied correction model",
        )
        return self


class View(Record):
    exposure: s.Exposure
    contributes: bool
    effective_deg: Angle
    start_e_A2: s.Nonnegative | None
    cumulative_e_A2: s.Nonnegative | None
    focus: s.Focus | None
    # The fitted rotation and centre shift can differ from the stage geometry.
    projection: relion_geometry.Projection | None = None
    geometry: dict[str, JsonValue] = {}


class Reconstruction(Record):
    format: Literal["wedge.reconstruction/1"] = "wedge.reconstruction/1"
    source: s.Source
    origin: s.Source
    series: Name
    operation: Name
    build: Name | None
    input_revision: s.Identity | None
    basis: Literal["project", "legacy WedgeTomo report", "amendment"]
    branch: Name
    archive: s.Resource | None
    sha256: Sha
    volume: s.Volume
    optics: s.Optics
    frame: Detector | None
    axis_deg: s.Rotation | None
    coordinates: Name
    history: tuple[s.Treatment, ...]
    ctf: Applied
    dose_weighting: Applied
    convention: Convention
    views: tuple[View, ...]
    inputs: dict[str, s.Resource]
    group: Name | None = None
    group_id: int | None = None
    original_pitch_A: float | None = None
    settings: dict[str, JsonValue] = {}
    issues: tuple[str, ...] = ()
    amendments: tuple[Name, ...] = ()

    @model_validator(mode="after")
    def identities(self) -> Self:
        by_id = {v.exposure.id: v for v in self.views}
        require(
            len(by_id) == len(self.views)
            and {k for k, v in by_id.items() if v.contributes}
            == set(self.volume.included),
            "inconsistent reconstruction contributor identities",
        )
        for view in self.views:
            require(
                not view.contributes or view.exposure.exclusion is None,
                f"excluded view {view.exposure.id} contributed to reconstruction",
            )
            if view.projection:
                require(
                    view.projection.view_id == view.exposure.id
                    and view.projection.section == view.exposure.section
                    and view.projection.acquisition == view.exposure.acquisition,
                    f"projection identity differs for {view.exposure.id}",
                )
        return self

    def contributors(self) -> tuple[View, ...]:
        by_id = {v.exposure.id: v for v in self.views}
        return tuple(by_id[key] for key in self.volume.included)


def chronology(
    views: tuple[s.Exposure, ...], convention: Convention
) -> dict[str, tuple[float | None, float | None]]:
    """Honor explicit pre-exposures, including extra irradiation between views.

    Never assume zero initial dose, fill an acquisition gap or drop an exclusion.
    A recorded pre-exposure can re-anchor a previously incomplete ledger.
    """
    require(convention in ("start", "midpoint", "end"), "unknown dose convention")
    factor = {"start": 0.0, "midpoint": 0.5, "end": 1.0}[convention]
    result: dict[str, tuple[float | None, float | None]] = {}
    previous = None
    through = None
    for v in sorted(views, key=lambda v: v.acquisition or 0):
        prior = v.prior_e_A2
        if prior is None and previous is not None and v.acquisition == previous + 1:
            prior = through
        dose = v.dose_e_A2
        through = None if prior is None or dose is None else prior + dose
        value = (
            prior
            if not factor
            else (
                prior + factor * dose
                if prior is not None and dose is not None
                else None
            )
        )
        result[v.id] = (prior, value)
        previous = v.acquisition
    return result


class ViewCorrection(Record):
    focus: s.Focus | None = None
    prior_e_A2: s.Nonnegative | None = None
    dose_e_A2: s.Nonnegative | None = None


class Correction(Record):
    """Explicit amendments to measurements. Preserve the original production history."""

    reason: Name
    operation: Name | None = None
    branch: Name | None = None
    views: dict[Name, ViewCorrection] = {}
    voltage_kV: Positive | None = None
    cs_mm: s.Nonnegative | None = None
    amplitude_contrast: s.Fraction | None = None
    defocus_hand: s.Hand | None = None
    specimen_hand: s.Hand | None = None
    ctf: Applied | None = None
    dose_weighting: Applied | None = None


def _timed(views: tuple[View, ...], convention: Convention) -> tuple[View, ...]:
    ledger = tuple(v.exposure for v in views)
    times = chronology(ledger, convention)
    return tuple(
        v.model_copy(
            update={
                "start_e_A2": times[v.exposure.id][0],
                "cumulative_e_A2": times[v.exposure.id][1],
            }
        )
        for v in views
    )


def correct(prior: Reconstruction, change: Correction) -> Reconstruction:
    require(bool(change.reason.strip()), "supply a correction reason")
    require(
        change.operation in (None, prior.operation)
        and change.branch in (None, prior.branch),
        "correction names a different reconstruction",
    )
    edits = change.model_dump(exclude_none=True, include=set(s.Optics.model_fields))
    optics = s.Optics.model_validate({**prior.optics.model_dump(), **edits})
    views = []
    extra = change.views.keys() - {v.exposure.id for v in prior.views}
    require(not extra, f"unknown correction views {sorted(extra)}")
    for v in prior.views:
        e = v.exposure
        if update := change.views.get(e.id):
            values = update.model_dump(exclude={"focus"}, exclude_none=True)
            amended = s.Exposure.model_validate({**e.model_dump(), **values})
            v = v.model_copy(
                update={"exposure": amended, "focus": update.focus or v.focus}
            )
        views.append(v)
    if any(v.exposure.acquisition is not None for v in views):
        mdoc.check_dose(
            sorted(
                (
                    v.exposure.acquisition or 0,
                    v.exposure.prior_e_A2,
                    v.exposure.dose_e_A2,
                )
                for v in views
            )
        )
    corrections = {}
    for key in ("ctf", "dose_weighting"):
        model = getattr(change, key)
        if model is not None:
            require(
                getattr(prior, key).state == "unknown" and model.state != "unknown",
                f"cannot replace recorded {key} treatment. Select a different reconstruction",
            )
            corrections[key] = model
    timed = _timed(tuple(views), prior.convention)
    require(
        corrections or optics != prior.optics or timed != prior.views,
        "empty reconstruction correction",
    )
    return prior.model_copy(
        update={
            "basis": "amendment",
            "amendments": (*prior.amendments, change.reason),
            "optics": optics,
            "views": timed,
            **corrections,
        }
    )


def _status(role: str, model: str | None, **settings: JsonValue) -> Applied:
    return Applied(
        state="applied" if model else "absent",
        model=model,
        evidence=role,
        settings=settings,
    )


def _history(m: s.Member, volume: s.Volume, op: str) -> tuple[Applied, Applied]:
    def treatment(name: str) -> Applied:
        applied = [
            t
            for t in m.history
            if t.operation == name
            and t.state == "applied"
            and t.branch in ("volume", "all", "unweighted")
        ]
        if len(applied) == 1:
            t = applied[0]
            return Applied(
                state="applied",
                model=t.model,
                evidence=t.evidence or op,
                settings={
                    item.name: item.model_dump(mode="json") for item in t.settings
                },
            )
        require(not applied, f"ambiguous {name} treatment in selected volume")
        # Positive evidence of bypass comes from the bounded writer contract.
        if op in (
            "imod.tilt",
            "imod.tilt-gpu",
            "relion.cpu",
            "imod",
            "relion",
            "measured-imod",
            "measured-relion",
            "aretomo3.global",
        ):
            return _status(op, None)
        if name == "dose" and volume.weighting == "unweighted":
            return _status(volume.asset, None)
        return Applied(state="unknown", model=None, evidence=volume.asset)

    return treatment("ctf"), treatment("dose")


def _choose(names: list[str], branch: str | None) -> str:
    if branch is None:
        if len(names) != 1:
            raise ValueError(f"select one reconstruction branch from {names}")
        return names[0]
    require(
        branch in names, f"unknown reconstruction branch {branch}, choose from {names}"
    )
    return branch


def resolve(
    data: snapshot.Selected,
    *,
    operation: str | None = None,
    branch: str | None = None,
    convention: Convention = "end",
    legacy: s.ReconstructionEvidence | None = None,
) -> Reconstruction:
    m = data.member
    p = data.header.provenance
    if m.analysis and m.analysis.operation == "correct-reconstruction":
        amended = Reconstruction.model_validate_json(storage.encode(m.analysis.result))
        require(
            operation in (None, amended.operation) and branch in (None, amended.branch),
            "amendment is for a different operation or density branch",
        )
        return amended.model_copy(
            update={
                "source": p.source,
                "convention": convention,
                "views": _timed(amended.views, convention),
            }
        )
    original = (*p.upstream, p.execution)[0]
    evidence = {v.operation: v for v in m.reconstructions}
    if legacy:
        evidence[legacy.operation] = legacy
    canonical = {
        v.asset: v for v in (*((m.volume,) if m.volume else ()), *m.associated)
    }
    choices = [*evidence, *canonical]
    if not choices:
        raise ValueError(
            f"revision {p.source.revision}, series {m.series}: no recorded reconstruction"
        )
    if operation is None:
        operation = (
            original.operation
            if original.operation in evidence
            else (m.volume.asset if m.volume else _choose(choices, None))
        )
    if operation == original.operation and m.volume and operation not in evidence:
        operation = m.volume.asset
    require(operation in choices, f"select a recorded reconstruction from {choices}")
    views = {v.id: v for v in m.views}
    exposure = chronology(m.views, convention)
    angles: dict[str, float] = {}
    geometry: dict[str, dict[str, JsonValue]] = {}
    projections: dict[str, relion_geometry.Projection] = {}
    fits: dict[str, s.Focus] = {}
    files = m.resources()
    optics = m.optics
    issues = list(m.gaps)
    group = None
    group_id = None
    original_pitch = None
    settings: dict[str, JsonValue] = {}
    archive = None
    parent = None
    build = None
    if operation in canonical:
        volume = canonical[operation]
        branch = _choose([volume.asset], branch)
        sha = files[volume.asset].sha256
        operation = (
            original.operation
            if volume == m.volume
            else (volume.producer or volume.asset)
        )
        ctf, dose = _history(m, volume, operation)
        settings = {i.name: i.model_dump(mode="json") for i in original.effective}
        build = next(
            (b.version for b in original.builds if b.name == original.producer), None
        )
        pins = (*p.upstream_pins, p.pins)[0]
        parent = pins[0].revision if len(pins) == 1 else None
    else:
        entry = evidence[operation]
        build = entry.build
        parent = entry.input_revision
        role = entry.report_role
        archive = files[entry.archive_role]
        details = storage.encode(entry.details)
        axes = (1, 2, 3)
        origin: tuple[float, float, float] | None
        weighting: str | None
        algorithm: str
        if operation == "relion.tomogram":
            rel = relion_tomogram.Result.model_validate_json(details)
            cal = rel.calibration
            opts = rel.options
            products: dict[str, relion_tomogram.Product] = {
                v.source: v for v in rel.products if v.kind == "density"
            }
            branch = _choose(list(products), branch)
            product = products[branch]
            path, sha = product.image.path, product.image.sha256
            pitch, shape = product.pitch_A, product.shape_xyz
            algorithm, weighting, included = rel.algorithm, rel.weighting, rel.view_ids
            origin = tuple(
                (a - n / 2) * cal.pitch_A
                for a, n in zip(opts.origin_px, (*cal.detector_xy, opts.d), strict=True)
            )  # type: ignore[assignment]
            projections = {r.view_id: r for r in cal.views}
            for uid, r in projections.items():
                v = views[uid]
                require(
                    v.image
                    and files[v.image].sha256 == r.image.sha256
                    and v.focus
                    and r.focus(v.focus.evidence) == v.focus,
                    f"RELION view {uid}: projection image or fitted defocus conflicts with intake",
                )
                angles[uid] = r.y_deg + opts.tiltangle_offset
            group, group_id, original_pitch = (
                cal.group,
                cal.group_id,
                cal.original_pitch_A,
            )
            settings = opts.model_dump(mode="json")
            ctf = _status(
                role,
                rel.weighting if opts.applies_ctf else None,
                first_peak_intact=(opts.ctf_intact_first_peak if opts.fourier else True)
                if opts.applies_ctf
                else None,
                scale=list(rel.ctf_scale) if rel.ctf_scale else None,
                algorithm=algorithm,
            )
            dose = _status(role, None)
        elif operation == "warp.tomogram":
            warp = warp_tomogram.TomogramResult.model_validate_json(details)
            maps: dict[str, warp_tomogram.Volume] = {
                r.role: r for r in warp.volumes if r.domain == "density"
            }
            branch = _choose(list(maps), branch)
            den = maps[branch]
            shape, pitch, origin = den.shape_xyz, den.header_pitch_A, den.origin_A
            path, sha = den.asset.path, den.asset.sha256
            algorithm = "Warp local Fourier backprojection"
            weighting = "cosine and exposure"
            included = tuple(
                vp.view_id
                for vp in warp.metadata.projections
                if warp.controls.halfmap != "tilts"
                or branch not in ("odd", "even")
                or vp.tilt_half == branch
            )
            settings = warp.controls.model_dump(mode="json")
            for vp in warp.metadata.projections:
                angles[vp.view_id] = vp.tilt_deg
                geometry[vp.view_id] = vp.model_dump(mode="json")
                mean = vp.defocus_at_warp_center_um
                fits[vp.view_id] = s.Focus(
                    u_A=(mean + vp.delta_um / 2) * 1e4,
                    v_A=(mean - vp.delta_um / 2) * 1e4,
                    azimuth_deg=vp.raw_azimuth_deg % 180,
                    phase_rad=vp.phase_rad,
                    gradient_A_per_A=None,
                    evidence=role,
                )
            ctf = _status(
                role,
                "Warp local phase correction",
                worker=warp.worker.model_dump(mode="json"),
                deconvolved=den.deconvolved,
            )
            dose = _status(
                role, "Warp exponential", convention="start", B_A2_per_e_A2=-4
            )
            optics = s.Optics(
                voltage_kV=warp.metadata.voltage_kV,
                cs_mm=warp.metadata.cs_mm,
                amplitude_contrast=warp.metadata.amplitude_contrast,
                defocus_hand=warp.metadata.ctf_hand,
                specimen_hand=m.optics.specimen_hand,
            )
        elif operation in native_profiles.ARETOMO:
            at = aretomo_products.Report.model_validate_json(details)
            volumes: dict[str, aretomo_products.Volume] = {
                v.branch: v for v in at.volumes
            }
            branch = _choose(list(volumes), branch)
            av = volumes[branch]
            shape, pitch, origin = av.shape_xyz, av.pitch_A, av.first_voxel_A
            path, sha, algorithm, weighting = av.path, av.sha256, av.algorithm, None
            fit = at.geometry.model
            lenses = at.optics.model
            included = tuple(fit.inputs.sections[k - 1].id for k in fit.secs)
            for row in fit.rows:
                name = fit.inputs.sections[row.sec - 1].id
                angles[name] = row.angle_deg
                geometry[name] = row.model_dump(mode="json")
            for f in lenses.fit:
                name = fit.inputs.sections[f.section - 1].id
                fits[name] = s.Focus(
                    u_A=f.maximum_A,
                    v_A=f.minimum_A,
                    azimuth_deg=f.azimuth_deg % 180,
                    phase_rad=f.phase_rad,
                    gradient_A_per_A=None,
                    evidence=role,
                )
            settings = dict(
                alpha_deg=fit.alpha_deg,
                beta_deg=fit.beta_deg,
                refined_hand=at.optics.qc.refined_hand,
                file_hand=lenses.fit[0].hand if lenses.fit else None,
            )
            optics = s.Optics(
                voltage_kV=lenses.voltage_kv,
                cs_mm=lenses.cs_mm,
                amplitude_contrast=lenses.amplitude,
                specimen_hand=m.optics.specimen_hand,
                defocus_hand=(
                    ("positive" if at.optics.qc.refined_hand == 1 else "negative")
                    if at.optics.qc.refined_hand
                    else "unknown"
                ),
            )
            ctf = _status(
                role,
                "AreTomo3 CorrCTF" if av.corrected else None,
                lowpass=at.correction_lowpass,
                mode=at.optics.correction,
            )
            dose = Applied(state="unknown", model=None, evidence=role)
        elif operation == "relion.aretomo2-wbp":
            at2 = relion_align_at2.WbpResult.model_validate_json(details)
            branch = _choose(["full"], branch)
            path = relion_align_at2.VOLUME
            sha = next(a.sha256 for a in at2.assets if a.path == path)
            shape, pitch, origin = (
                at2.volume.shape_xyz,
                at2.volume.pitch_A,
                at2.volume.centered_origin_A,
            )
            algorithm, weighting, included = "AreTomo2 WBP", "unweighted", at2.view_ids
            for aln in at2.model.aln:
                angles[aln.id] = aln.tilt_deg
                geometry[aln.id] = aln.model_dump(mode="json")
            ctf, dose = _status(role, None), _status(role, None)
        else:
            require(operation == "imod.bead-reconstruct", "unrecognized reconstruction")
            bead = imod_beads.Application.model_validate_json(details)
            branch = _choose(["full"], branch)
            path, sha = "tomogram.mrc", bead.volume_sha256
            height, depth, width = bead.volume_shape
            shape, pitch = (width, height, depth), bead.pitch_A
            origin, axes = None, (1, -3, 2)
            algorithm, weighting = "IMOD bead reconstruction", "unweighted"
            included = tuple(m.views[i].id for i in bead.applied_sections)
            settings = dict(local=bead.local, report_sha256=bead.report_sha256)
            model = imod_beads.Model.model_validate_json(
                storage.encode(entry.bead_model)
            )
            require(
                model.included == bead.applied_sections
                and model.source_sha256 == bead.source_sha256,
                "IMOD solution and selected sections disagree",
            )
            for i in bead.applied_sections:
                angles[m.views[i].id] = model.printed_angles_deg[i]
                geometry[m.views[i].id] = {
                    "global": model.transforms[i].model_dump(mode="json")
                }
            if model.local:
                settings["local_fit"] = model.local.model_dump(mode="json")
            ctf, dose = _status(role, None), _status(role, None)
        volume = s.Volume(
            asset=path,
            shape_xyz=shape,
            voxel_A=(pitch,) * 3,
            origin_A=origin,
            axes_crs=axes,
            producer=operation,
            algorithm=algorithm,
            filter=None,
            weighting=weighting,
            included=included,
            parents=tuple(dict.fromkeys(entry.sources.values())) or (archive.sha256,),
        )
    contributing = set(volume.included)
    require(
        contributing <= views.keys(),
        "missing contributing view in the acquisition ledger",
    )
    return Reconstruction(
        source=p.source,
        origin=(*p.transferred_from, p.source)[0],
        series=m.series,
        operation=operation,
        branch=branch,
        archive=archive,
        sha256=sha,
        volume=volume,
        input_revision=parent,
        build=build,
        basis="legacy WedgeTomo report" if legacy else "project",
        optics=optics,
        frame=m.frame,
        axis_deg=m.axis_deg,
        coordinates=m.coordinates,
        history=m.history,
        ctf=ctf,
        dose_weighting=dose,
        convention=convention,
        views=tuple(
            View(
                exposure=v,
                contributes=v.id in contributing,
                effective_deg=angles.get(v.id, v.effective_deg),
                start_e_A2=exposure[v.id][0],
                cumulative_e_A2=exposure[v.id][1],
                focus=fits.get(v.id, v.focus),
                projection=projections.get(v.id),
                geometry=geometry.get(v.id, {}),
            )
            for v in m.views
        ),
        inputs=files,
        group=group,
        group_id=group_id,
        original_pitch_A=original_pitch,
        settings=settings,
        issues=tuple(issues),
    )


def inspect(
    root: Path,
    revision: str,
    series: str,
    *,
    operation: str | None = None,
    branch: str | None = None,
    convention: Convention = "end",
) -> Reconstruction:
    """Read one member without scanning image data or parsing a producer project."""
    with storage.transaction(root, reading=True) as db:
        data = metadata.select(db, revision, series)
        selection = data.header.provenance.source
        # Follow local selection pins to the actual producer. A standalone
        # transferred selection can still carry all of its measured evidence.
        while data.header.provenance.execution.operation in (
            "wedge.results",
            "wedge.selection",
        ):
            values = {
                v.name: v.value for v in data.header.provenance.execution.requested
            }
            names = values.get("series")
            revisions = values.get("revisions")
            if (
                not isinstance(names, tuple)
                or not isinstance(revisions, tuple)
                or series not in names
            ):
                break
            rid = revisions[names.index(series)]
            if (
                not isinstance(rid, str)
                or not db.execute(
                    "SELECT 1 FROM revisions WHERE id=?", (rid,)
                ).fetchone()
            ):
                break
            data = metadata.select(db, rid, series)
    original = data.header.provenance
    key = operation or (*original.upstream, original.execution)[0].operation
    if (
        operation is None
        and key not in NATIVE
        and not data.member.volume
        and not data.member.reconstructions
    ):
        known = [
            op
            for op in NATIVE
            if native_profiles.products(op)[0] in data.member.resources()
        ]
        if len(known) == 1:
            key = known[0]
    legacy = None
    if key in NATIVE and not any(
        e.operation == key for e in data.member.reconstructions
    ):
        role = native_profiles.products(key)[0]
        if role in data.member.resources():
            try:
                solution = None
                if key == "imod.bead-reconstruct":
                    report = native_results.read(
                        root, data.member, "imod.beadtrack"
                    ).report
                    if isinstance(report, imod_beads.Report):
                        solution = report
                legacy = preserve(native_results.read(root, data.member, key), solution)
            except (OSError, ValueError) as e:
                raise ValueError(
                    f"{key}: restore the Stage 6 project report {role} for revision {revision}: {e}"
                ) from e
    return resolve(
        data, operation=operation, branch=branch, convention=convention, legacy=legacy
    ).model_copy(update={"source": selection})
