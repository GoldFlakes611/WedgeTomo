"""Verify stored global fits and linked WBP samples on a CPU-only receiver."""

import hashlib
import zipfile
from pathlib import Path

from . import cuda_events, fit_native, gpu_record, pixelio, snapshot
from . import fit_plan as plan
from . import science as s
from .bundle import parse_json
from .geometry import require
from .markerless import ARETOMO, PATCH, Series
from .storage import Record


def metadata(m: s.Member) -> None:
    key = plan.stored(m)
    files = m.resources()
    if not key:
        require(
            not {
                plan.ALN,
                plan.ARCHIVE,
                plan.DIAGNOSTICS,
                plan.VOLUME,
                plan.XF,
            }.intersection(files),
            "native fit product without corresponding fit",
        )
        return
    cfg = plan.series(m, key, retained=True)
    coupled = key == ARETOMO and cfg.ids == m.included
    require(
        m.fit == fit_native.fit(cfg, key)
        and m.history.count(plan.history(key)) == 1
        and m.included == tuple(v.id for v in cfg.views if not v.exclusion)
        and all(v.transform_state == "known" and v.projection_A for v in cfg.views)
        and all(v.transform or not v.projection_A for v in m.views)
        and len(m.associated) == int(coupled)
        and (not coupled or m.associated[0].asset == plan.VOLUME)
        and len(m.tracks) == int(key == PATCH)
        and (
            not m.tracks
            or m.tracks[0].view_ids == cfg.ids
            and m.tracks[0].kind == "patch"
        )
        and len(m.metrics) == (4 if key == PATCH else 1)
        and all(
            n in files and (files[n].kind, files[n].branch) == value
            for n, value in plan.roles(key, volume=coupled).items()
        ),
        "inconsistent native alignment, views, tracks or reconstruction",
    )


def _report(
    root: Path,
    m: s.Member,
    cfg: Series,
    data: snapshot.Snapshot,
    measurements: Record | None,
) -> None:
    files = m.resources()
    report, trace = cuda_events.artifacts(ARETOMO, 1)
    with snapshot.open_asset(root, files[report]) as f:
        raw = f.read(snapshot.MAX_DOCS + 1)
    require(
        len(raw) <= snapshot.MAX_DOCS
        and hashlib.sha256(raw).hexdigest() == files[report].sha256,
        "incomplete AreTomo3 GPU report",
    )
    doc = parse_json(raw.decode("utf8"))
    p = data.header.provenance
    exe = (*p.upstream, p.execution)[0]
    attempt = None
    limit = None
    if exe.operation == ARETOMO:
        attempt = (*p.transferred_from, p.source)[0].attempt
        timeout = next((x.value for x in exe.resources if x.name == "timeout_s"), None)
        if type(timeout) is not int:
            raise ValueError("missing AreTomo3 time limit")
        limit = timeout
        if measurements is not None:
            require(
                measurements.get("gpu") == gpu_record.summary(doc),
                "inconsistent GPU usage",
            )
    with snapshot.open_asset(root, files[trace]) as f:
        gpu_record.verify(
            doc, f, len(cfg.ids), attempt, timeout_s=limit, profile=ARETOMO
        )


def _verify(
    root: Path,
    data: snapshot.Snapshot,
    m: s.Member,
    key: str,
    measurements: Record | None,
) -> None:
    cfg = plan.series(m, key, retained=True)
    files = m.resources()
    partners = {}
    if key == ARETOMO:
        _report(root, m, cfg, data, measurements)
        partners = plan.validate_partners(root, m, cfg, lambda: None)
    with snapshot.open_asset(root, files[plan.ARCHIVE]) as f, zipfile.ZipFile(f) as z:
        sol, table = fit_native.read(z, cfg, key, lambda: None, partners)
        role = plan.ALN if key == ARETOMO else plan.XF
        require(
            files[role].sha256 == hashlib.sha256(table).hexdigest()
            and files[plan.DIAGNOSTICS].sha256
            == hashlib.sha256(fit_native.report(cfg, sol)).hexdigest()
            and m.views == cfg.exposures(m.views, sol.fit)
            and m.metrics == sol.metrics,
            "native fit disagrees with physical mappings or diagnostics",
        )
        paths, blocks = fit_native.tracks(cfg, sol)
        require(
            m.tracks == paths
            and all(data.blocks.get(k) == b for k, b in blocks.items()),
            "patch observations differ from native models",
        )
        if key == ARETOMO:
            assert m.stack
            parents = tuple(files[k].sha256 for k in (m.stack, role, plan.ARCHIVE))
            vol = fit_native.volume(cfg, sol, parents)
            if m.associated:
                require(m.associated == (vol,), "wrong native WBP frame")
                sha, _ = pixelio.replay_stack(
                    cfg.frame.xy,
                    plan.DEPTH,
                    cfg.frame.angpix,
                    lambda: fit_native.planes(z, cfg, lambda: None),
                    origin_A=vol.origin_A,
                )
                require(
                    files[vol.asset].sha256 == sha,
                    "canonical WBP differs from native volume",
                )
            else:
                # The detached volume belongs to an earlier selection.
                for _ in fit_native.planes(z, cfg, lambda: None):
                    pass


def check(
    root: Path, data: snapshot.Snapshot, present: set[str], measurements: Record | None
) -> None:
    for m in data.members.values():
        key = plan.stored(m)
        if not key:
            continue
        metadata(m)
        files = m.resources()
        if not any(a.path in present for a in m.assets):
            continue
        require(
            all(files[n].path in present for n in plan.roles(key, volume=False)),
            "partial fit evidence cannot establish native geometry",
        )
        try:
            _verify(root, data, m, key, measurements)
        except (zipfile.BadZipFile, KeyError, EOFError, IndexError) as exc:
            raise ValueError("incomplete global fit evidence") from exc
