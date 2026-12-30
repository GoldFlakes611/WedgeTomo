"""Pinned, offline readers for native companions of explicit intake ledgers."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

from . import entry, fields, markerless, snapshot
from . import science as s
from .geometry import require
from .measured import Transform


def stage(doc: entry.Request) -> str:
    if doc.native and isinstance(doc.source, entry.Unaligned):
        return "fitted"
    return doc.source.kind


class MissingPartner(ValueError):
    """A named native sidecar was omitted from an otherwise readable request."""


@dataclass(frozen=True)
class Files:
    native: entry.Native
    root: Path
    sources: dict[str, s.Resource]

    def resource(self, name: str) -> s.Resource:
        matches = [
            self.native.role(i)
            for i, f in enumerate(self.native.files)
            if f.path == name or f.path.endswith("/" + name)
        ]
        if not matches:
            raise MissingPartner(name)
        require(len(matches) == 1, f"ambiguous native partner {name}")
        return self.sources[matches[0]]

    def read(self, name: str) -> bytes:
        resource = self.resource(name)
        with snapshot.open_asset(self.root, resource) as stream:
            raw = stream.read(fields.MAX_BLOCK + 1)
        require(
            len(raw) <= fields.MAX_BLOCK
            and hashlib.sha256(raw).hexdigest() == resource.sha256,
            f"oversized or changed native table {name}",
        )
        return raw

    def exact(self, names: tuple[str, ...]) -> str:
        expected = {self.resource(name).role: name for name in names}
        require(
            len(expected) == len(names) == len(self.native.files),
            "unexpected native companions",
        )
        roots = {
            file.path.removesuffix(expected[self.native.role(i)])
            for i, file in enumerate(self.native.files)
        }
        require(len(roots) == 1, "native sidecars need a common reader directory")
        return roots.pop()

    def require_path(self, role: str, path: str) -> None:
        resource = self.sources[role]
        require(
            (resource.origin or resource).path == path, f"reader needs {role} at {path}"
        )


def _fitted(
    m: s.Member, files: Files, transforms: dict[str, Transform], table: str
) -> s.Member:
    assert m.frame and m.axis_deg is not None
    role = files.resource(table).role
    fit = s.Fit(
        model="native global rigid",
        axis_deg=m.axis_deg,
        method="forward centered pixels",
        producer=files.native.profile,
        transforms=role,
    )
    history = s.Treatment(
        operation="alignment", state="estimated", model=fit.model, evidence=role
    )
    target = fields.Detector(name="aligned", xy=m.frame.xy, angpix=m.frame.angpix)
    views = []
    for row in m.views:
        transform = transforms.get(row.id)
        if transform is None:
            require(row.exclusion, "missing transform for selected view")
            views.append(row)
            continue
        mapping = fields.Mapping(source=m.frame, target=target, rigid=transform)
        views.append(
            row.model_copy(
                update=dict(
                    transform=mapping,
                    transform_state="known",
                    projection_A=fields.projection(row.effective_deg),
                )
            )
        )
    return s.Member.model_validate(
        m.model_copy(
            update=dict(
                stage="fitted",
                fit=fit,
                views=tuple(views),
                history=(*m.history, history),
            )
        )
    )


def _imod(m: s.Member, files: Files) -> s.Member:
    paths = [f.path for f in files.native.files]
    require(
        len(paths) == 2
        and paths[0].endswith(".xf")
        and paths[1] == paths[0][:-3] + ".tlt",
        "supply a matching IMOD .xf and .tlt pair in that order",
    )
    xf, tilts = (files.read(name).decode("ascii").splitlines() for name in paths)
    require(
        len(m.views) == len(xf) == len(tilts),
        "IMOD transform or tilt count differs from source",
    )
    assert m.axis_deg is not None
    matrix = markerless.rotation(m.axis_deg)
    transforms = {}
    for view, line, angle in zip(m.views, xf, tilts, strict=True):
        values = tuple(map(float, line.split()))
        require(
            len(values) == 6 and all(math.isfinite(x) for x in values), "invalid XF row"
        )
        require(
            abs(float(angle) - view.effective_deg) <= 0.005001,
            f"IMOD tilt mismatch for {view.id}",
        )
        a, b, c, d, x, y = values
        require(
            all(abs(u - v) <= 2e-6 for u, v in zip(values[:4], matrix, strict=True)),
            "XF direction or fixed tilt axis differs from the source",
        )
        transforms[view.id] = Transform(matrix=(a, b, c, d), shift_px=(x, y))
    return _fitted(m, files, transforms, paths[0])


def bind(
    m: s.Member,
    doc: entry.Request,
    root: Path,
    sources: dict[str, s.Resource],
    blocks: dict[str, fields.Block] | None = None,
) -> s.Member:
    if not doc.native:
        return m
    files = Files(doc.native, root, sources)
    if doc.native.profile == "wedge-applied-1":
        from . import applied_geometry

        return applied_geometry.recover(m, files, blocks)
    if doc.native.profile.startswith("warp-"):
        from . import native_warp

        if doc.native.profile == "warp-ctf-2.0.0dev41":
            return native_warp.ctf(m, files)
        if doc.native.profile == "warp-motion-2.0.0dev41":
            return native_warp.motion(m, files, blocks)
        return native_warp.tilts(m, files)
    if doc.native.profile == "relion-aligned-5.1.1-e7823d2":
        _relion(m, files)
        return m
    if doc.native.profile == "relion-projections-5.1.1-e7823d2":
        from . import relion_geometry

        return relion_geometry.bind(m, files)
    if doc.native.profile == "relion-serialem-5.1.1-e7823d2":
        from . import relion_import

        series = doc.native.files
        relion_import.validate(
            m,
            files.read(series[0].path),
            files.read(series[1].path) if len(series) == 2 else None,
        )
        return m
    if doc.native.profile == "imod-xf-5.1.12":
        return _imod(m, files)
    if doc.native.profile.startswith(("imod-patch", "aretomo3-global")):
        return _global(m, files, blocks)
    raise ValueError("unsupported native profile")


def retained(base: s.Member, m: s.Member) -> s.Member:
    """Keep the original sealed estimates inspectable if a companion is offline."""
    native = tuple(
        t for t in m.history if t.evidence and t.evidence.startswith("native-")
    )
    fitted = bool(m.fit and m.fit.transforms and m.fit.transforms.startswith("native-"))
    applied = any(t.operation == "resample" for t in native)
    rows = []
    for original, v in zip(base.views, m.views, strict=True):
        row = original
        if fitted or applied:
            row = row.model_copy(
                update=dict(
                    transform=v.transform,
                    transform_state=v.transform_state,
                    projection_A=v.projection_A,
                )
            )
        if v.frames and v.frames.movie.startswith("native-"):
            row = row.model_copy(
                update=dict(
                    frames=v.frames, motion=v.motion, motion_state=v.motion_state
                )
            )
        if v.focus and v.focus.evidence.startswith("native-"):
            row = row.model_copy(update=dict(focus=v.focus))
        rows.append(row)
    return s.Member.model_validate(
        base.model_copy(
            update=dict(
                stage="fitted" if fitted else base.stage,
                frame=m.frame if applied else base.frame,
                gaps=m.gaps
                if applied or fitted or any(r.motion for r in rows)
                else base.gaps,
                fit=m.fit if fitted else base.fit,
                tracks=m.tracks if fitted else base.tracks,
                metrics=m.metrics if fitted else base.metrics,
                views=tuple(rows),
                history=base.history + native,
            )
        )
    )


def _selected(m: s.Member) -> tuple[s.Exposure, ...]:
    return tuple(v for v in m.views if not v.exclusion)


def _relion(m: s.Member, files: Files) -> None:
    from . import pixelio, tilt_job
    from . import relion_plan as plan
    from .bundle import parse_json

    rows = _selected(m)
    assert m.frame
    cfg = plan.Run(
        tilt_job.Parameters(m.frame, tuple(v.effective_deg for v in rows), 128),
        rows,
        m.optics,
    )
    cfg.check()
    files.exact(
        (
            plan.LEDGER,
            plan.GLOBAL,
            plan.VIEWS,
            *(plan.name(i) for i in range(len(rows))),
        )
    )
    for name, expected in cfg.controls().items():
        actual = files.read(name).decode("ascii")
        # The pinned pair has one simple, unquoted loop per file.
        require(
            [line.split() for line in actual.splitlines() if line.strip()]
            == [line.split() for line in expected.splitlines() if line.strip()],
            f"RELION optics, view or signed projection differs in {name}",
        )
    ledger = parse_json(files.read(plan.LEDGER).decode("utf8"))
    require(
        isinstance(ledger, dict)
        and ledger.get("optics") == plan.INACTIVE
        and isinstance(ledger.get("views"), list),
        "unknown RELION optical correction history",
    )
    for i, (record, view) in enumerate(zip(ledger["views"], rows, strict=True)):
        require(
            isinstance(record, dict)
            and record.get("id") == view.id
            and record.get("exposure") == view.exposure
            and record.get("file") == plan.name(i)
            and record.get("acquisition") == view.acquisition
            and record.get("original_section") == view.section
            and record.get("angle_deg") == view.effective_deg
            and record.get("prior_e_A2") == view.prior_e_A2
            and record.get("aligned_plane_sha256") == view.plane_sha256,
            f"RELION section linkage differs for {view.id}",
        )
        with snapshot.open_asset(files.root, files.resource(plan.name(i))) as raw:
            plane = next(pixelio.mrc_planes(raw, m.frame.xy, 1, m.frame.angpix))
            require(
                pixelio.plane_sha256(plane) == view.plane_sha256,
                f"RELION image differs from its aligned section for {view.id}",
            )


def _global(
    m: s.Member, files: Files, blocks: dict[str, fields.Block] | None
) -> s.Member:
    """Read a full non-resampled G6 fit without calling either fitting program."""
    from . import fit_native, fit_plan, fit_tables, pixelio
    from .bundle import parse_json

    assert m.frame and m.axis_deg is not None
    require(
        m.stack_ids == m.included,
        "native stack must contain precisely the fitted sections",
    )
    aretomo = files.native.profile.startswith("aretomo3")
    key = markerless.ARETOMO if aretomo else markerless.PATCH
    series = markerless.Series(m.frame, m.axis_deg, _selected(m))
    series.check(key)
    controls = fit_plan.controls(series, key)
    for name, value in controls.items():
        require(
            files.read(name) == value.encode("ascii"),
            f"stale tilt or acquisition controls in {name}",
        )
    partners: dict[str, list[str]] = {}
    if aretomo:
        for tag, path in fit_plan.HALVES.items():
            resource = files.resource(path)
            with snapshot.open_asset(files.root, resource) as stream:
                partners[tag] = [
                    pixelio.plane_sha256(p)
                    for p in pixelio.mrc_planes(
                        stream, m.frame.xy, len(series.ids), m.frame.angpix
                    )
                ]
    ledger = parse_json(files.read(fit_native.SECTIONS).decode("utf8"))
    expected = parse_json(fit_native.manifest(series, key, partners).decode("utf8"))
    # The same detector grid may be named "detector" in the original project.
    if (
        isinstance(ledger, dict)
        and isinstance(ledger.get("frame"), dict)
        and ledger["frame"].get("name") == "detector"
    ):
        expected["frame"]["name"] = "detector"
    require(
        ledger == expected,
        "native sections, angles, dose or half-stack partners disagree",
    )
    paths = tuple(
        name for name in fit_native.inventory(series, key) if not name.endswith(".mrc")
    )
    directory = files.exact(
        (*paths, fit_native.SECTIONS, *(fit_plan.HALVES.values() if aretomo else ()))
    )
    assert m.stack
    files.require_path(
        m.stack, directory + ("input/scene.mrc" if aretomo else "raw.mrc")
    )
    documents: dict[str, bytes] = {}
    size = 0
    for name in paths:
        content = files.read(name)
        size += len(content)
        require(size <= snapshot.MAX_DOCS, "oversized native tables")
        documents[name.removeprefix("out/")] = content
    solution = (fit_tables.aretomo if aretomo else fit_tables.patch)(series, documents)
    transforms = {uid: t.rigid for uid, t in series.mappings(solution.fit).items()}
    member = _fitted(m, files, transforms, "out/scene.aln" if aretomo else "total.xf")
    tracks, arrays = fit_native.tracks(series, solution)
    if blocks is not None:
        blocks.update(arrays)
    if tracks:
        tracks = tuple(
            t.model_copy(update={"residual": files.resource("fit.resid").role})
            for t in tracks
        )
    result = s.Member.model_validate(
        member.model_copy(update=dict(tracks=tracks, metrics=solution.metrics))
    )
    result.check_blocks(arrays)
    return result
