"""Per-field compatibility and immutable applicability receipts. No process launches."""

import math
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import (
    catalog,
    job_budget,
    metadata,
    native_profiles,
    preview_cache,
    profiles,
    schema,
    snapshot,
    storage,
)
from .geometry import require
from .profiles import Profile, Runtime
from .requests import POSTCHECKS, Assessment, Finding, Preview, Request, Target, receipt
from .science import Member, Resource, Verdict
from .storage import Record, availability, one, transaction

ORDER: tuple[Verdict, ...] = (
    "fully-supported",
    "partially-supported",
    "unverified",
    "unsupported",
)


def combine(items: Iterable[Verdict]) -> Verdict:
    return max(items, key=ORDER.index, default="fully-supported")


@dataclass
class Graph:
    db: sqlite3.Connection
    visited: set[str] = field(default_factory=set)
    hashes: dict[str, str] = field(default_factory=dict)
    bindings: dict[str, str] = field(default_factory=dict)
    checked: dict[tuple[str, str], str] = field(default_factory=dict)
    query: preview_cache.Query | None = None

    def verify(self, revision: str) -> str:
        """Walk immutable project edges, including secondary roles, exactly once."""
        from .canonical import check_links
        from .snapshot import Header, fingerprint, parse

        require(
            schema.has_metadata(self.db), "upgrade the project with metadata migrate"
        )
        active: set[str] = set()
        parents: dict[str, list[str]] = {}
        work = [(revision, False)]
        while work:
            rid, leave = work.pop()
            if leave:
                self.bindings[rid] = receipt(
                    [
                        self.hashes[rid],
                        self.bindings[rid],
                        [(p, self.bindings[p]) for p in sorted(parents.pop(rid))],
                    ]
                )
                self.visited.add(rid)
                active.remove(rid)
                continue
            if rid in self.visited:
                continue
            require(rid not in active, "cyclic scientific lineage")
            active.add(rid)
            row = one(
                self.db,
                """SELECT r.id,r.attempt,r.kind,r.parent,s.header,s.sha256,p.sha256 AS publication
                  FROM revisions r LEFT JOIN science_jobs s ON r.id=s.revision
                  LEFT JOIN publications p ON r.id=p.revision WHERE r.id=?""",
                rid,
            )
            if not row["attempt"]:
                require(
                    row["kind"] == "prepared" and row["parent"] is None,
                    "unknown unversioned input",
                )
                self.bindings[rid] = receipt([rid, row["kind"]])
                active.remove(rid)
                self.visited.add(rid)
                continue
            require(
                row["header"]
                and row["publication"]
                and fingerprint(row["header"]) == row["sha256"],
                "missing or damaged scientific parent",
            )
            source = parse(Header, row["header"]).provenance
            require(
                source.source == metadata._identity(self.db, rid),
                "input authority changed",
            )
            check_links(self.db, source)
            if row["kind"] not in catalog.LEGACY:
                sealed = catalog.history(self.db, rid)
                require(
                    sealed["profile"] == catalog.PROFILE,
                    "historical operation is read-only",
                )
                require(
                    catalog.current_input(sealed["kind"], sealed["metadata"]),
                    "historical processing profile is read-only",
                )
            self.hashes[rid] = row["publication"]
            children = [
                r[0]
                for r in self.db.execute(
                    "SELECT revision FROM dependencies WHERE child=?", (rid,)
                )
            ]
            require(
                set(children) == {x.revision for x in source.pins},
                "missing pinned role",
            )
            # A publication pins the original file. Bind the live canonical header
            # (including ordered member and block digests) at every dependency too.
            self.bindings[rid] = row["sha256"]
            parents[rid] = children
            work.append((rid, True))
            work.extend((x, False) for x in children)
        require(revision in self.hashes, "expected published scientific input")
        return self.hashes[revision]

    def file_state(self, root: Path, asset: Resource) -> str:
        if asset.locator == "unresolved":
            return "missing"
        path = asset.path.split("/")
        if len(path) != 3 or path[0] != "objects":
            return "unmanaged"
        row = self.db.execute(
            "SELECT * FROM artifacts WHERE revision=? AND role=?", (path[1], path[2])
        ).fetchone()
        if (
            not row
            or row["path"] != asset.path
            or row["sha256"] != asset.sha256
            or asset.size not in (None, row["size"])
        ):
            return "unmanaged"
        key = (asset.path, asset.sha256)
        if key not in self.checked:
            if self.query is not None:
                stamp = storage.version(storage.location(root, row))
                if stamp is not None:
                    self.query.observed[asset.path] = stamp
            state = availability(root, row)
            self.checked[key] = "verified" if state == "available" else state
        return self.checked[key]


def exclude(m: Member, parameters: Record) -> Member:
    p = profiles.Exclusions.model_validate(parameters)
    ids = set(p.ids)
    require(
        ids < set(m.included) and m.stage not in ("context", "volume"),
        "invalid exclusion",
    )
    invalidated = {
        role for vol in m.associated for role in (vol.asset, *(vol.halves or ()))
    }
    assets = tuple(a for a in m.assets if a.role not in invalidated)
    density = m.density
    if (
        density
        and density.values == "density"
        and not any(a.kind in ("reference", "volume") for a in assets)
    ):
        density = None
    return Member.model_validate(
        {
            **m.model_dump(),
            "views": tuple(
                v.model_copy(update={"exclusion": p.reason}) if v.id in ids else v
                for v in m.views
            ),
            "projection_ids": tuple(x for x in m.included if x not in ids),
            "associated": (),
            "density": density,
            "assets": assets,
        }
    )


def selected_branches(member: Member, operation: str) -> dict[str, str]:
    """Map each included exposure to the pixels this operation consumes."""
    files = member.resources()
    views = {v.id: v for v in member.views}
    result: dict[str, str] = {}
    for uid in member.included:
        row = views[uid]
        if operation == "motion":
            role = row.frames.movie if row.frames else None
        else:
            role = member.aligned or member.stack or row.image
        result[uid] = files[role].branch if role and role in files else "unknown"
    return result


def applied_to(member: Member, selected: dict[str, str]) -> dict[str, list[str]]:
    # Older records can name an unweighted correction without labelling
    # the primary branch. A weighted sibling has a separate history.
    result: dict[str, list[str]] = {}
    for uid, branch in selected.items():
        treatments = set(
            member.applied("unweighted" if branch == "unknown" else branch)
        )
        if branch == "weighted":
            treatments.add("dose")
        for name in treatments:
            result.setdefault(name, []).append(uid)
    return result


@dataclass
class Conversion:
    profile: Profile
    member: Member
    data: snapshot.Snapshot
    target: Target
    findings: list[Finding] = field(default_factory=list)

    def add(
        self,
        code: str,
        status: Verdict,
        component: str,
        consequence: str,
        mitigation: str,
        *,
        ids: Iterable[str] | None = None,
        values: Record | None = None,
        change: str = "none",
        lost: tuple[str, ...] = (),
        evidence: str | None = None,
    ) -> None:
        self.findings.append(
            Finding(
                code=code,
                status=status,
                field=component,
                source=f"{self.member.stage} {self.target.pins[self.profile.role]}",
                destination=self.profile.key,
                affected=list(self.member.included if ids is None else ids),
                preserved=values or {},
                transformation=change,
                discarded=list(lost),
                consequence=consequence,
                mitigation=mitigation,
                evidence=evidence or self.profile.evidence,
            )
        )

    def geometry(self, p: Record) -> None:
        m = self.member
        missing = [v.id for v in m.views if not v.exclusion and v.transform is None]
        if missing or not m.included:
            self.add(
                "FIT_REQUIRED",
                "unsupported",
                "geometry",
                "Mapping is undefined for selected projections.",
                "Supply an exact fitted revision.",
                ids=missing,
            )
        if self.profile.operation == "export" and not m.stack:
            self.add(
                "ORIGINALS_REQUIRED",
                "unsupported",
                "stack",
                "The original image stack is absent.",
                "Supply the unresampled source with its fitted transform.",
            )
        fields = {}
        outside = []
        for v in m.views:
            if v.exclusion or not v.transform:
                continue
            t = v.transform
            if t.local:
                k = t.local.block
                knots = self.data.blocks[k].decode().astype(np.float64)
                fields[v.id] = float(np.hypot(knots[..., 0], knots[..., 1]).max())
                if self.profile.operation == "evaluate" and p["direction"] == "forward":
                    try:
                        for pair in p["points_px"]:
                            t.forward(pair[0], pair[1], self.data.blocks[k])
                    except ValueError:
                        outside.append(v.id)
        if fields and self.profile.operation == "export":
            self.add(
                "LOCAL_FIELD_LOSS",
                "partially-supported",
                "transform.local",
                "The rigid table would omit a position-dependent offset.",
                "Evaluate the complete field with wedge.coordinates.",
                ids=fields,
                values={"maximum_displacement_A": fields},
                change="Keep only the rigid term",
                lost=("bilinear displacement field",),
            )
        if fields and p.get("direction") == "inverse":
            self.add(
                "LOCAL_INVERSE_UNDEFINED",
                "unsupported",
                "transform.local",
                "A unique inverse is not defined for this field.",
                "Use the forward direction.",
                ids=fields,
            )
        if outside:
            self.add(
                "OUTSIDE_FIELD",
                "unsupported",
                "points_px",
                "The declared knots do not cover every point.",
                "Use coordinates inside the closed field domain.",
                ids=outside,
            )
        if m.included and not missing:
            self.add(
                "FIT_COORDINATES",
                "fully-supported",
                "transform.rigid",
                "Frame centers and physical units are explicit.",
                "Retain the declared frame and pitch.",
                values={
                    "frame": m.frame.model_dump(mode="json") if m.frame else {},
                    "direction": p.get("direction"),
                },
                change="Center pixel indices and apply the physical rigid transform.",
            )
        if (
            fields
            and not outside
            and self.profile.operation == "evaluate"
            and p["direction"] == "forward"
        ):
            self.add(
                "BILINEAR_DOMAIN",
                "fully-supported",
                "transform.local",
                "The requested coordinates are inside the knot domain.",
                "Use the supplied forward map.",
                ids=fields,
                values={"maximum_displacement_A": fields},
                change="Interpolate in source Å before adding to the rigid output.",
            )

    def evaluate(self, p: Record) -> None:
        m = self.member
        profile = self.profile
        op = profile.operation
        if m.models:
            unsupported = [model.id for model in m.models.items if not model.known]
            self.add(
                "UNKNOWN_MODEL_REVISION" if unsupported else "MODEL_NOT_REPRESENTABLE",
                "unverified" if unsupported else "unsupported",
                "models",
                "The selected operation cannot preserve or evaluate the full model set.",
                "Inspect the named models and use the physical model evaluator for supported revisions.",
                values={
                    "models": [model.id for model in m.models.items],
                    "unknown": unsupported,
                },
            )
            return
        selected_pixels = selected_branches(m, op)
        branches = set(selected_pixels.values())
        applied = applied_to(m, selected_pixels)
        self.add(
            "PROFILE_SCOPE",
            profile.verdict,
            "build",
            profile.scope,
            "Use the exact qualified profile and build."
            if profile.verdict == "fully-supported"
            else "Select a qualified alternative or retain the source.",
            values={
                "build": profile.build,
                "producer": profile.producer,
                "requested_output": list(profile.products),
            },
        )
        if m.included:
            self.add(
                "VIEW_IDENTITIES",
                "fully-supported",
                "ordered_ids",
                "Repeated angles remain separate exposures.",
                "Join projections by identity.",
                values={
                    "ordered_ids": list(m.included),
                    "excluded": {v.id: v.exclusion for v in m.views if v.exclusion},
                },
                change="Preserve the declared projection order.",
            )
        if op in ("export", "evaluate"):
            self.geometry(p)
        if op == "exclude":
            try:
                exclude(m, p).check_blocks(self.data.blocks)
            except ValueError:
                self.add(
                    "INVALID_EXCLUSION",
                    "unsupported",
                    "ids",
                    "Exclusion would remove every projection or invalidate the input record.",
                    "Choose a proper subset of included views with valid remaining data.",
                    ids=p["ids"],
                )
            else:
                self.add(
                    "DOSE_LEDGER_RETAINED",
                    "fully-supported",
                    "acquisition",
                    "Earlier exposures still contribute to cumulative dose.",
                    "Keep the acquisition ledger.",
                    ids=p["ids"],
                    change="Change inclusion and record the reason without changing the source images.",
                )
        if op == "align":
            if not m.stack or m.stage != "unaligned":
                self.add(
                    "UNALIGNED_REQUIRED",
                    "unsupported",
                    "stack",
                    "An alignment cannot start from a resampled or previously fitted stack.",
                    "Use the original unaligned stack and its section ledger.",
                )
            if profile.key == "imod.bead" and not any(
                t.kind == "bead" for t in m.tracks
            ):
                self.add(
                    "BEAD_TRACKS_REQUIRED",
                    "unsupported",
                    "tracks",
                    "Bead positions are missing.",
                    "Provide measured bead tracks or select a patch workflow.",
                )
        if op == "motion":
            if m.stage not in ("acquisition", "movies"):
                self.add(
                    "MOVIES_REQUIRED",
                    "unsupported",
                    "frames",
                    "Motion requires original movie pixels.",
                    "Import the exact original movies.",
                )
            if "motion" in applied:
                self.add(
                    "REPEATED_MOTION",
                    "unsupported",
                    "history",
                    "Motion has already been applied.",
                    "Use raw movies.",
                    ids=applied["motion"],
                )
            if p["gain"] == "declared" and "gain" in applied:
                self.add(
                    "REPEATED_GAIN",
                    "unsupported",
                    "gain",
                    "Gain calibration is already applied to the movie.",
                    "Use the uncalibrated source or disable gain correction.",
                    ids=applied["gain"],
                )
            if p["gain"] == "declared" and m.gain is None:
                self.add(
                    "GAIN_ORIENTATION_UNKNOWN",
                    "unverified",
                    "gain",
                    "Detector orientation or the gain operation is unknown.",
                    "Record the verified gain convention.",
                )
            calibrated = (
                set(applied.get("gain", ()))
                if m.stage in ("acquisition", "movies")
                else set()
            )
            untreated = [uid for uid in m.included if uid not in calibrated]
            if (
                p["gain"] == "none"
                and m.gain is not None
                and (untreated or not m.included)
            ):
                self.add(
                    "GAIN_CONFLICT",
                    "unsupported",
                    "gain",
                    "Skipping the declared gain changes the correction history.",
                    "Use the declared calibration.",
                    ids=untreated,
                )
        if op == "estimate-ctf":
            if m.stage not in ("views", "unaligned", "fitted", "resampled"):
                self.add(
                    "VIEWS_REQUIRED",
                    "unsupported",
                    "views",
                    "CTF fitting needs integrated projections.",
                    "Use the motion-corrected views.",
                )
            selected = [v for v in m.views if not v.exclusion]
            missing = [
                v.id for v in selected if v.dose_e_A2 is None or v.dose_e_A2 <= 0
            ]
            if missing:
                self.add(
                    "MISSING_EXPOSURE",
                    "unverified",
                    "dose_e_A2",
                    "Exposure per projection is unavailable.",
                    "Provide a measured exposure for each included view.",
                    ids=missing,
                )
            if branches != {"unweighted"}:
                self.add(
                    "UNWEIGHTED_REQUIRED",
                    "unsupported" if "weighted" in branches else "unverified",
                    "views",
                    "The selected source must contain unweighted projections.",
                    "Select a verified unweighted source.",
                    ids=[
                        uid
                        for uid, branch in selected_pixels.items()
                        if branch != "unweighted"
                    ],
                    values={"branches": sorted(branches), "per_view": selected_pixels},
                )
            if "ctf" in applied:
                self.add(
                    "CTF_ALREADY_CORRECTED",
                    "unsupported",
                    "history",
                    "The selected pixels have already had a CTF correction.",
                    "Estimate CTF on the untreated source.",
                    ids=applied["ctf"],
                )
            for name in ("voltage_kV", "cs_mm", "amplitude_contrast"):
                recorded = getattr(m.optics, name)
                if recorded is not None and not math.isclose(p[name], recorded):
                    self.add(
                        "OPTICS_CONFLICT",
                        "unsupported",
                        name,
                        "Resolved optical parameter differs from the acquisition.",
                        "Use the recorded value.",
                        values={"recorded": recorded, "resolved": p[name]},
                    )
        if op in ("reconstruct", "import-alignment"):
            if m.stage not in ("fitted", "resampled"):
                self.add(
                    "ALIGNMENT_REQUIRED",
                    "unsupported",
                    "alignment",
                    "Reconstruction requires a fixed projection geometry.",
                    "Select a fitted or resampled alignment.",
                )
            if any(v.projection_A is None for v in m.views if not v.exclusion):
                self.add(
                    "PROJECTION_UNKNOWN",
                    "unverified",
                    "projection_A",
                    "Projection convention is incomplete.",
                    "Supply a calibrated projection ledger.",
                )
            if profile.key.startswith("warp.") and (
                not m.stack
                or any(
                    not v.frames or v.frames.movie not in m.resources()
                    for v in m.views
                    if not v.exclusion
                )
            ):
                self.add(
                    "ORIGINALS_REQUIRED",
                    "unsupported",
                    "movies",
                    "The original images or identities are missing.",
                    "Use the original acquisitions and exact fitted transforms.",
                )
        for parameter, correction in (("dose_weight", "dose"), ("ctf", "ctf")):
            if not p.get(parameter):
                continue
            if correction in applied:
                self.add(
                    "REPEATED_" + correction.upper(),
                    "unsupported",
                    correction,
                    "The correction has already been applied.",
                    "Choose the uncorrected branch.",
                    ids=applied[correction],
                )
            if "unknown" in branches:
                self.add(
                    "BRANCH_UNKNOWN",
                    "unverified",
                    correction,
                    "The treatment history of the selected pixels is ambiguous.",
                    "Identify the branch that supplied these pixels.",
                    ids=[
                        uid
                        for uid, branch in selected_pixels.items()
                        if branch == "unknown"
                    ],
                )
            absent = [
                v.id
                for v in m.views
                if not v.exclusion
                and (
                    (
                        correction == "dose"
                        and (v.prior_e_A2 is None or v.dose_e_A2 is None)
                    )
                    or (correction == "ctf" and v.focus is None)
                )
            ]
            if absent:
                self.add(
                    "MISSING_" + correction.upper(),
                    "unverified",
                    correction,
                    "Required per-view correction values are unknown.",
                    "Supply verified estimates or exposure history.",
                    ids=absent,
                )
            if correction == "ctf" and m.optics.defocus_hand == "unknown":
                self.add(
                    "DEFOCUS_HAND_UNKNOWN",
                    "unverified",
                    "defocus_hand",
                    "Tilt-dependent phase correction lacks a sign convention.",
                    "Resolve defocus hand independently.",
                )


def evaluate(
    root: Path,
    graph: Graph,
    target: Target,
    profile: Profile,
    build: str | None,
    runtime: Runtime,
    parameters: Record,
    costs: job_budget.Costs | None = None,
) -> Assessment:
    rid = target.pins[profile.role]
    digests = {profile.role: graph.verify(rid)}
    key = ""
    if graph.query is not None and costs is not None:
        key = graph.query.key(target, graph.bindings[rid])
        if prior := graph.query.lookup(key, costs):
            return prior
    data = metadata.load(graph.db, rid, target.series)
    member = data.members[target.series]
    test = Conversion(profile, member, data, target)
    test.evaluate(parameters)
    if (build and build != profile.build) or runtime.installation in (
        "different-build",
        "unusable",
    ):
        test.add(
            "UNVERIFIED_BUILD",
            "unverified",
            "build",
            "The selected build does not match the qualified identity.",
            "Install or configure the exact declared build.",
            values={"requested": build, "expected": profile.build},
        )
    assets = {a.role: graph.file_state(root, a) for a in member.assets}
    for role, state in assets.items():
        if state != "verified":
            test.add(
                "ASSET_UNAVAILABLE",
                "unsupported",
                "assets",
                "Referenced data cannot be verified.",
                "Restore the exact managed bytes or reimport the original with assets.",
                values={"role": role, "state": state},
                evidence=member.resources()[role].sha256,
            )
    if profile.operation in ("integrate", "stack", "resample"):
        from . import image_steps

        image_steps.assess(
            test, root, parameters, all(v == "verified" for v in assets.values())
        )
    if profile.key in profiles.TILT_SERIES:
        from . import ts_plan

        ts_plan.assess(
            test, root, parameters, all(v == "verified" for v in assets.values())
        )
    if profile.key in profiles.WARP_KEYS:
        from . import warp_plan

        warp_plan.assess(
            test, root, parameters, all(v == "verified" for v in assets.values())
        )
    if profile.key in native_profiles.KEYS:
        from . import native_jobs

        try:
            native_jobs.plan(root, member, profile.key, parameters)
        except (ValueError, OSError, KeyError) as exc:
            test.add(
                "NATIVE_INPUT_MISMATCH",
                "unsupported",
                "parameters",
                str(exc)[:1024] or "Native input or model unavailable.",
                "Check the source revision, selected views and profile settings.",
            )
    if profile.key in profiles.GLOBAL_KEYS:
        from . import fit_plan

        fit_plan.assess(
            test, root, parameters, all(v == "verified" for v in assets.values())
        )
    if profile.key == "relion.cpu":
        from . import relion_plan

        relion_plan.assess(
            test, root, parameters, all(v == "verified" for v in assets.values())
        )
    if profile.key in profiles.TILT_KEYS:
        from . import tilt_job

        tilt_job.assess(
            test, root, parameters, all(v == "verified" for v in assets.values())
        )
    status = combine(x.status for x in test.findings)
    if costs is not None and status == "fully-supported" and runtime.ready:
        costs.add(graph.db, profile, member, parameters, rid)
    report = dict(
        series=member.series,
        pins=target.pins,
        digests=digests,
        status=status,
        findings=[x.model_dump(mode="json") for x in test.findings],
        availability=assets,
        pending=list(POSTCHECKS),
        eligible=status == "fully-supported" and runtime.ready,
        included=list(member.included),
        loaded_blocks=len(data.blocks),
    )
    identity = receipt(
        [
            profiles.ADAPTER,
            profile.declaration(),
            parameters,
            runtime.model_dump(mode="json"),
            data.header.provenance.source.project,
            graph.bindings[rid],
            report,
        ]
    )
    result = Assessment.model_validate({**report, "receipt": identity})
    if graph.query is not None and costs is not None and result.eligible:
        graph.query.remember(key, member, result, costs.rows[member.series])
    return result


def latest(db: sqlite3.Connection, name: str, purpose: str = "selection") -> str | None:
    for row in db.execute(
        "SELECT r.id FROM revisions r JOIN catalog c ON c.revision=r.id WHERE r.kind=? ORDER BY r.rowid DESC",
        (f"science-{purpose}",),
    ):
        if catalog.history(db, row[0])["metadata"]["name"] == name:
            return str(row[0])
    return None


def targets(
    graph: Graph, request: Request, profile: Profile
) -> tuple[str | None, list[Target]]:
    pref = request.selection
    if pref is None:
        return None, request.inputs
    rid = pref.revision or latest(graph.db, pref.name)
    if rid is None:
        raise ValueError("no such named selection")
    graph.verify(rid)
    saved = catalog.history(graph.db, rid)
    require(
        saved["kind"] == "science-selection" and saved["metadata"]["name"] == pref.name,
        "selection name or revision mismatch",
    )
    return rid, [
        Target(series=item["series"], pins={profile.role: rid})
        for item in saved["metadata"]["choices"]
    ]


def assess(
    root: Path,
    db: sqlite3.Connection,
    request: Request,
    *,
    selected: list[str] | None = None,
    routine: bool = False,
) -> Preview:
    request = Request.model_validate(request.model_dump(warnings=False))
    profile = profiles.get(request.profile)
    runtime = profiles.runtime(profile)
    params = profile.parameters(request.parameters)
    graph = Graph(db)
    if routine:
        graph.query = preview_cache.Query.begin(root, request, profile, runtime)
    selection, inputs = targets(graph, request, profile)
    costs = job_budget.Costs()
    subset = set(selected) if selected is not None else None
    members = [
        evaluate(
            root,
            graph,
            t,
            profile,
            request.build,
            runtime,
            params,
            costs if subset is None or t.series in subset else None,
        )
        for t in inputs
    ]
    require(members, "empty science request")
    eligible = [m.series for m in members if m.eligible]
    verdict = combine(m.status for m in members)
    project = one(db, "SELECT id FROM project")[0]
    checksum = receipt(
        [
            request.model_dump(mode="json"),
            project,
            selection,
            [m.receipt for m in members],
        ]
    )
    summary = f"{len(eligible)} of {len(members)} eligible for {profile.key}. Scientific verdict {verdict}."
    if profile.key in native_profiles.ARETOMO:
        from .aretomo_jobs import explanation

        summary += " " + explanation(profile.key, params)
    if profile.key in native_profiles.WARP:
        from .warp_jobs import explanation as warp_explanation

        summary += " " + warp_explanation(profile.key)
    if profile.key in native_profiles.RELION:
        from .relion_profiles import explanation as relion_explanation

        summary += " " + relion_explanation(profile.key, params)
    return Preview(
        project=project,
        profile=profile.key,
        build=profile.build,
        adapter=profiles.ADAPTER,
        selection=selection,
        requested=request.parameters,
        effective=params,
        resources={**profile.demand(), "timeout_s": request.timeout_s},
        storage=costs.report(root),
        runtime=runtime,
        alternatives=list(profile.alternatives),
        members=members,
        status=verdict,
        eligible=eligible,
        receipt=checksum,
        summary=summary,
    )


def preview(root: Path, request: Request) -> Preview:
    root = root.resolve(strict=True)
    with transaction(root, reading=True) as db:
        return assess(root, db, request, routine=True)
