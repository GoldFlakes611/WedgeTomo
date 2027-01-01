"""Read global Warp estimates and fixed geometry on exact named inputs."""

import math
import threading
from xml.etree import ElementTree as ET

from . import (
    fields,
    markerless,
    pixelio,
    snapshot,
    ts_plan,
    ts_xml,
    warp_plan,
    warp_queue,
)
from . import science as s
from . import warp_native as warp
from .bundle import parse_json
from .geometry import require
from .measured import Transform
from .native_input import Files, _fitted, _selected
from .storage import encode

# Keep only successful numerical checks in this process. Never cache pixels or
# skip a file digest, XML validation, sample join or per-frame identity check.
_verified: dict[str, None] = {}
_guard = threading.Lock()


def _remember(key: str) -> None:
    with _guard:
        if len(_verified) >= 128:
            _verified.pop(next(iter(_verified)))
        _verified[key] = None


def _attributes(doc: ET.Element) -> None:
    warp.expect(
        doc.attrib,
        UnselectFilter=False,
        UnselectManual="null",
        Weight=1,
        MaskPercentage=-1,
        Bfactor=0,
        MagnificationCorrection="1, 0, 0, 1",
    )


def ctf(m: s.Member, files: Files) -> s.Member:
    """Global Warp frame estimates on selected, already corrected sums."""

    assert m.frame
    rows = _selected(m)
    resolved = "proc/ctf_movies.settings"
    summary = "proc/processed_items.json"
    directory = files.exact(
        (
            "frame.settings",
            resolved,
            "inputs.json",
            summary,
            *(f"proc/v{i:04}.xml" for i in range(len(rows))),
        )
    )
    linked = parse_json(files.read("inputs.json").decode("utf8"))
    items = parse_json(files.read(summary).decode("utf-8-sig"))
    pitch = m.frame.angpix
    amp = m.optics.amplitude_contrast
    require(
        m.optics.voltage_kV == 300 and m.optics.cs_mm == 2.7 and amp in (0.07, 0.1),
        "missing or inconsistent Warp acquisition optics",
    )
    require(
        isinstance(linked, dict)
        and linked.get("format") == "wedge.warp-input/1"
        and linked.get("series") == m.series
        and linked.get("mode") == "ctf"
        and linked.get("pitch_A") == pitch
        and linked.get("xy") == list(m.frame.xy)
        and linked.get("movie_dose") == 0
        and linked.get("gain_sha256") is None
        and isinstance(linked.get("views"), list)
        and isinstance(items, list)
        and len(items) == len(rows)
        and isinstance(linked.get("phase"), bool),
        "incomplete Warp CTF input ledger",
    )
    settings = warp.options(warp.xml(files.read(resolved), "Settings"), "CTF")
    window = int(settings.get("Window", "0"))
    maximum = int(settings.get("ZMax", "0"))
    require(
        window in (256, 512) and maximum in (5, 8),
        "unsupported Warp estimation settings",
    )
    assert amp is not None
    (run,) = warp_plan.runs(
        m,
        warp_plan.CTF,
        dict(
            fit_phase=linked["phase"],
            amplitude_contrast=amp,
            window_px=window,
            defocus_max_um=maximum,
            voltage_kV=300.0,
            cs_mm=2.7,
        ),
    )
    warp_queue.check_settings(files.read, run)
    summaries = {
        record.get("Path"): record
        for record in items
        if isinstance(record, dict) and isinstance(record.get("Path"), str)
    }
    estimates = {}
    for i, (view, ref) in enumerate(zip(rows, linked["views"], strict=True)):
        alias = f"v{i:04}.mrc"
        xml = f"proc/v{i:04}.xml"
        require(
            isinstance(ref, dict)
            and ref.get("id") == view.id
            and ref.get("exposure") == view.exposure
            and view.image
            and view.source_label == alias
            and ref.get("sha256") == m.resources()[view.image].sha256
            and ref.get("frames") == 1
            and ref.get("plane_sha256") == [view.plane_sha256]
            and ref.get("dose_e_A2") == view.dose_e_A2
            and alias in summaries
            and summaries[alias].get("ProcessingStatus") == 1,
            f"missing or stale Warp image association for {view.id}",
        )
        assert view.image
        files.require_path(view.image, directory + "movies/" + alias)
        doc = warp.xml(files.read(xml), "Movie")
        _attributes(doc)
        require(
            doc.find("OptionsMovieExport") is None
            and doc.find("OptionsMovement") is None,
            "unexpected Warp motion on a CTF input",
        )
        warp_queue.check_parameters(run, 1, "MovieProcessCTF", doc)
        focus, _ = warp.optics(doc, run)
        warp.summary(doc, summaries[alias], True)
        estimates[view.id] = focus.model_copy(
            update={"evidence": files.resource(xml).role}
        )
    history = s.Treatment(
        operation="ctf",
        state="estimated",
        model=files.native.profile,
        evidence=files.resource(resolved).role,
    )
    return s.Member.model_validate(
        m.model_copy(
            update={
                "views": tuple(
                    v.model_copy(update={"focus": estimates.get(v.id)}) for v in m.views
                ),
                "history": (*m.history, history),
            }
        )
    )


def _partners(m: s.Member, files: Files, cfg: ts_plan.Series) -> None:
    """Join the original movie and actual unweighted average to each stack plane."""
    assert m.stack
    linked = parse_json(files.read("inputs.json").decode("utf8"))
    require(
        isinstance(linked, dict)
        and linked.get("format") == "wedge.warp-tilts/2"
        and linked.get("series") == m.series
        and linked.get("pitch_A") == cfg.pitch
        and linked.get("stack_sha256") == m.resources()[m.stack].sha256
        and linked.get("fit_sha256") == files.resource(ts_plan.TABLE).sha256
        and isinstance(linked.get("views"), list),
        "missing or inconsistent Warp tilt input ledger",
    )
    seen = set()
    for record, alias, view in zip(linked["views"], cfg.movies, cfg.rows, strict=True):
        movie = files.resource("data/" + alias)
        average = files.resource("data/average/" + alias)
        require(
            isinstance(record, dict)
            and record.get("alias") == alias
            and record.get("average") == alias
            and record.get("view") == view.id
            and record.get("exposure") == view.exposure
            and record.get("section") == view.section
            and record.get("acquisition") == view.acquisition
            and record.get("prior_e_A2") == view.prior_e_A2
            and record.get("dose_e_A2") == view.dose_e_A2
            and record.get("movie_sha256") == movie.sha256
            and movie.sha256 not in seen
            and record.get("image_sha256") == average.sha256
            and record.get("plane_sha256") == view.plane_sha256
            and type(record.get("frames")) is int,
            f"stale Warp movie or average for {view.id}",
        )
        seen.add(movie.sha256)
        with snapshot.open_asset(files.root, movie) as raw:
            for _ in pixelio.mrc_planes(raw, cfg.frame.xy, record["frames"], cfg.pitch):
                pass
        with snapshot.open_asset(files.root, average) as raw:
            plane = next(pixelio.mrc_planes(raw, cfg.frame.xy, 1, cfg.pitch))
            require(
                pixelio.plane_sha256(plane) == view.plane_sha256,
                f"Warp average differs from stack plane for {view.id}",
            )


def tilts(m: s.Member, files: Files) -> s.Member:
    """Undo Warp's half-pixel center change, keeping the signed native rows."""
    assert m.frame and m.axis_deg is not None
    require(m.frame.xy == (512, 512), "Warp tilt import requires 512-square inputs")
    rows = _selected(m)
    table = files.read(ts_plan.TABLE).decode("ascii").splitlines()
    require(len(table) == len(rows), "missing Warp transform")
    matrix = markerless.rotation(m.axis_deg)
    transforms = {}
    for v, line in zip(rows, table, strict=True):
        values = tuple(map(float, line.split()))
        require(
            len(values) == 6
            and all(math.isfinite(t) for t in values)
            and all(
                abs(u - w) <= 5e-12 for u, w in zip(values[:4], matrix, strict=True)
            ),
            f"wrong Warp matrix or axis for {v.id}",
        )
        a, b, c, d, x, y = values
        t = math.radians(v.effective_deg)
        transforms[v.id] = Transform(
            matrix=(a, b, c, d),
            shift_px=(
                x - (a + b - math.cos(t) - math.sin(t)) / 2,
                y - (c + d - 1) / 2,
            ),
        )
    member = _fitted(m, files, transforms, ts_plan.TABLE)
    cfg = ts_plan.Series(m.frame, m.axis_deg, "mrc", _selected(member))
    summary = "proc/processed_items.json"
    controls = cfg.controls()
    files.exact(
        (
            *controls,
            "inputs.json",
            ts_plan.SETTINGS,
            ts_plan.XML,
            summary,
            *("data/" + name for name in cfg.movies),
            *("data/average/" + name for name in cfg.movies),
        )
    )
    for name in (ts_plan.STAR, ts_plan.TILTS):
        require(
            files.read(name) == controls[name], f"stale movie, angle or dose in {name}"
        )
    _partners(m, files, cfg)
    ts_xml.settings(files.read(ts_plan.SETTINGS), cfg)
    xml = files.read(ts_plan.XML)
    ts_xml.geometry(xml, cfg, corrected=False)
    ts_xml.summary(files.read(summary), cfg, xml)
    from . import intake_records

    gaps = tuple(g for g in m.gaps if g != intake_records.NO_MOVIES) + (
        "Named movie evidence retained without motion trajectories",
    )
    return member.model_copy(update={"gaps": gaps})


def motion(
    m: s.Member, files: Files, blocks: dict[str, fields.Block] | None
) -> s.Member:
    """Recover global trajectories on named, already gain-calibrated movies."""
    from . import intake_records, warp_replay

    assert m.frame
    xy, pitch = m.frame.xy, m.frame.angpix
    require(
        xy == (512, 512) and 0.5 <= pitch <= 4.5 and "gain" in m.applied("unweighted"),
        "Warp motion recovery requires calibrated 512-square inputs",
    )
    run = warp_plan.Run("motion", xy, pitch, m.views)
    summary = "proc/processed_items.json"
    names = ["inputs.json", "frame.settings", summary, warp_queue.resolved(run)]
    warp_queue.check_settings(files.read, run)
    data = parse_json(files.read("inputs.json").decode("utf8"))
    items = parse_json(files.read(summary).decode("utf-8-sig"))
    require(
        isinstance(data, dict)
        and data.get("format") == "wedge.warp-input/1"
        and data.get("series") == m.series
        and data.get("mode") == "motion"
        and data.get("pitch_A") == pitch
        and data.get("xy") == list(xy)
        and data.get("movie_dose") == 0
        and data.get("phase") is False
        and isinstance(data.get("gain_sha256"), str)
        and len(data["gain_sha256"]) == 64
        and isinstance(data.get("views"), list)
        and isinstance(items, list)
        and len(items) == len(m.views),
        "missing Warp motion ledger, gain identity or zero weighting history",
    )
    summaries = {
        row.get("Path"): row
        for row in items
        if isinstance(row, dict) and isinstance(row.get("Path"), str)
    }
    views = []
    arrays = {}
    for i, (v, ref) in enumerate(zip(m.views, data["views"], strict=True)):
        name = f"v{i:04}"
        alias = name + ".mrc"
        movie = "movies/" + alias
        xml = f"proc/{name}.xml"
        samples = f"proc/average/{name}_motion.json"
        averages = tuple(
            f"proc/average/{directory}{alias}" for directory in ("", "odd/", "even/")
        )
        names.extend([movie, xml, samples, *averages])
        require(
            isinstance(ref, dict)
            and ref.get("id") == v.id
            and ref.get("exposure") == v.exposure
            and ref.get("dose_e_A2") == v.dose_e_A2
            and type(ref.get("frames")) is int
            and 3 <= ref["frames"] <= 32
            and isinstance(ref.get("plane_sha256"), list)
            and alias in summaries
            and summaries[alias].get("ProcessingStatus") == 1,
            f"incomplete Warp movie binding for {v.id}",
        )
        count = ref["frames"]
        doc = warp.xml(files.read(xml), "Movie")
        _attributes(doc)
        require(
            doc.find("OptionsCTF") is None
            and warp.grid(doc, "DoseBfacs") == (0.0,)
            and warp.grid(doc, "DoseWeights") == (1.0,),
            "unexpected Warp CTF or dose profile",
        )
        for op in ("MovieProcessMovement", "MovieExportMovie"):
            warp_queue.check_parameters(run, count, op, doc)
        warp.summary(doc, summaries[alias], False)
        shift = warp.movement(doc, files.read(samples), count)
        full, odd, even = (
            warp.raster(files.read(path), xy, pitch, half=True) for path in averages
        )
        image, _, _ = warp.average(full, odd, even, count)
        require(
            pixelio.plane_sha256(image) == v.plane_sha256,
            f"Warp average differs from {v.id}",
        )
        resource = files.resource(movie)
        with snapshot.open_asset(files.root, resource) as raw:
            frames = pixelio.mrc_planes(raw, xy, count, pitch)
            hashes = ref["plane_sha256"]
            key = snapshot.fingerprint(
                encode(
                    [
                        xy,
                        pitch,
                        count,
                        resource.sha256,
                        hashes,
                        shift.path.block,
                        *(files.resource(path).sha256 for path in averages),
                    ]
                )
            )
            if key in _verified:
                require(
                    [pixelio.plane_sha256(p) for p in frames] == hashes,
                    f"wrong calibrated frames for {v.id}",
                )
            else:
                from .warp_products import _checked

                sums = warp_replay.predict(
                    _checked(frames, hashes), shift.xy_A, pitch, 0
                )
                warp_replay.compare(odd, sums.odd)
                warp_replay.compare(even, sums.even)
                warp_replay.compare(image, sums.odd + sums.even)
                _remember(key)
        arrays[shift.path.block] = shift.block
        views.append(
            v.model_copy(
                update=dict(
                    frames=s.Frames(movie=resource.role, count=count),
                    motion=shift.path,
                    motion_state="known",
                )
            )
        )
    files.exact(tuple(names))
    if blocks is not None:
        blocks.update(arrays)
    gaps = tuple(g for g in m.gaps if g != intake_records.NO_MOVIES) + (
        "Only calibrated movie frames supplied",
    )
    result = s.Member.model_validate(
        m.model_copy(update=dict(views=tuple(views), gaps=gaps))
    )
    result.check_blocks(arrays)
    return result
