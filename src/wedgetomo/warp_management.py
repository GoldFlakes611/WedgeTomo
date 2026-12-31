"""Read-only plans and product checks for isolated Warp manager operations.

Work on a private copy. The caller stages ordinary movies and metadata, runs
the manager in that directory, requires a successful exit and then calls read.
Selection and relocation write to *new* processing directories. QC membership
is independent of the user's three-state manual decision. The TOMOSTAR reader
covers single SerialEM series with known uniform exposures and unbinned images.
"""

import math
import os
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from xml.etree import ElementTree as ET

import mrcfile
import numpy as np
from PIL import Image

from . import mdoc, warp_native, warp_options
from .backend_settings import Settings
from .bundle import parse_json
from .geometry import require
from .measured import Asset, Name, Positive, Record, Size
from .warp_optics import asset
from .warp_options import Invocation

_TOOLS = ("change_selection", "filter_quality", "move_data", "ts_import")
_COLUMNS = (
    "wrpMovieName",
    "wrpAngleTilt",
    "wrpAxisAngle",
    "wrpDose",
    "wrpAverageIntensity",
    "wrpMaskedFraction",
)


class Quality(Record):
    """Native Movie attributes and CTF parameters, before summary rounding."""

    defocus_um: float | None
    astigmatism_um: float | None
    azimuth_deg: float | None
    phase_pi: float | None
    resolution_A: Positive | None
    mean_motion_A: float | None
    mask_percent: float | None


class Item(Record):
    movie: Asset
    xml: Asset
    unselect_manual: bool | None
    quality: Quality
    average: Asset | None = None


class Decision(Record):
    filename: Name
    unselect_manual: bool | None
    passes_qc: bool | None = None
    astigmatism_sd: float | None = None
    particles: int | None = None


class View(Record):
    """Expected export identity. Section starts at zero and acquisition at one."""

    filename: Name
    section: int
    acquisition: Size
    acquired_local: Name
    nominal_deg: float
    exposure_e_A2: Positive
    prior_e_A2: float
    tilt_deg: float
    axis_deg: float
    median: float
    mask_fraction: float | None
    omission: Literal["manual", "angle", "mask", "intensity"] | None


class Row(Record):
    """The six native TOMOSTAR columns, without filling missing source fields."""

    path: Name
    tilt_deg: float
    axis_deg: float
    prior_e_A2: float
    median: float
    mask_fraction: float


class Plan(Record):
    command: Invocation
    inputs: tuple[Asset, ...]
    originals: tuple[Item, ...]
    decisions: tuple[Decision, ...]
    output: Name
    # Relocated raw copies exist before move_data. That command moves no files.
    relocated: tuple[Asset, ...] = ()
    views: tuple[View, ...] = ()
    offset_deg: float | None = None


class Report(Record):
    plan: Plan
    products: tuple[Asset, ...]
    items: tuple[Item, ...]
    passed_qc: tuple[Name, ...] | None = None
    rows: tuple[Row, ...] = ()


def _local(root: Path, name: str) -> Path:
    parts = name.split("/")
    require(
        all(p not in ("", ".", "..") for p in parts)
        and "\\" not in name
        and ":" not in name,
        "expected a relative, private Warp path",
    )
    path = root / name
    require(path.resolve() == path, "use private Warp copies without redirected paths")
    return path


def _asset(root: Path, file: Path) -> Asset:
    name = file.relative_to(root).as_posix()
    require(_local(root, name).is_file(), f"missing Warp file {name}")
    return asset(root, name)


def _fresh(root: Path, name: str) -> Path:
    path = _local(root, name)
    require(
        not path.exists() and path.parent.is_dir(), f"need a fresh output path {name}"
    )
    return path


def _number(fields: dict[str, str], key: str) -> float | None:
    return warp_native.number(fields[key]) if key in fields else None


def _movie(root: Path, movie: Asset, xml: Path, average: Asset | None = None) -> Item:
    record = _asset(root, xml)
    doc = warp_native.xml(xml.read_bytes(), "Movie")
    raw = root / movie.path
    require(raw.stem == xml.stem, "movie and XML names disagree")
    directory = Path(doc.get("DataDirectory") or xml.parent)
    require(
        (root / directory).resolve() == raw.parent,
        f"stale DataDirectory for {raw.name}",
    )
    require(
        doc.get("UnselectFilter", "False") == "False",
        "native re-save would lose the existing automatic selection",
    )
    manual = doc.get("UnselectManual")
    require(manual in ("True", "False", "null"), "missing or invalid manual selection")
    fields = warp_native.options(doc, "CTF") if doc.find("CTF") is not None else {}
    resolution = _number(doc.attrib, "CTFResolutionEstimate")
    motion = _number(doc.attrib, "MeanFrameMovement")
    mask = _number(doc.attrib, "MaskPercentage")
    require(mask is None or mask == -1 or 0 <= mask <= 100, "invalid mask percentage")
    require(motion is None or motion >= 0, "invalid mean frame movement")
    quality = Quality(
        defocus_um=_number(fields, "Defocus"),
        astigmatism_um=_number(fields, "DefocusDelta"),
        azimuth_deg=_number(fields, "DefocusAngle"),
        phase_pi=_number(fields, "PhaseShift"),
        resolution_A=resolution or None,
        mean_motion_A=motion,
        mask_percent=None if mask == -1 else mask,
    )
    return Item(
        movie=movie,
        xml=record,
        unselect_manual=None if manual == "null" else manual == "True",
        quality=quality,
        average=average,
    )


def _table(path: Path) -> tuple[tuple[str, ...], list[list[str]]]:
    """One native unquoted STAR loop with one record per line."""
    lines = [
        line.split()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    require(lines[:2] == [["data_"], ["loop_"]], "expected a single native STAR loop")
    columns: list[str] = []
    for row in lines[2:]:
        if not row[0].startswith("_"):
            break
        require(
            row[1:] in ([], [f"#{len(columns) + 1}"]), "unexpected STAR column number"
        )
        columns.append(row[0][1:])
    rows = lines[2 + len(columns) :]
    require(
        columns
        and len(set(columns)) == len(columns)
        and all(len(r) == len(columns) for r in rows),
        "missing, duplicate or malformed STAR fields",
    )
    return tuple(columns), rows


def _counts(
    root: Path, items: tuple[Item, ...], paths: list[str], inputs: list[Asset]
) -> dict[str, int]:
    names = [Path(item.movie.path).name for item in items]
    counts = {name: 0 for name in names}
    require(len(paths) == len(set(paths)), "duplicate particle STAR")
    for name in paths:
        p = _local(root, name)
        inputs.append(_asset(root, p))
        columns, rows = _table(p)
        require("rlnMicrographName" in columns, "need an explicit rlnMicrographName")
        for row in rows:
            value = row[columns.index("rlnMicrographName")]
            basename = Path(value).name
            # FilterQuality.cs counts substring matches. Reject any input on
            # which that result would differ from exact movie identification.
            matches = [n for n in names if Path(n).stem in value]
            require(matches == [basename], "ambiguous particle-to-movie match")
            counts[basename] += 1
    return counts


def _inside(value: float | None, bounds: list[float], field: str) -> bool:
    if value is None:
        raise ValueError(f"missing measured {field} for QC")
    return bounds[0] <= value <= (bounds[1] if len(bounds) == 2 else math.inf)


def _filter(
    root: Path, items: tuple[Item, ...], v: dict[str, Any], inputs: list[Asset]
) -> tuple[Decision, ...]:
    require("ntilts" not in v, "pinned ntilts compares both bounds as minima")
    require(
        not v.get("histograms"), "histograms are display-only. Request an item list"
    )
    require(
        "particles_star" not in v or "particles" in v,
        "particle tables need a count threshold",
    )
    counts = _counts(root, items, v.get("particles_star", []), inputs)
    candidates = [
        item
        for item in items
        if "defocus" not in v
        or _inside(item.quality.defocus_um, v["defocus"], "defocus")
    ]
    require(candidates, "defocus limits leave no population for Warp statistics")
    deviations: dict[str, float] = {}
    if "astigmatism" in v:
        # Doubled astigmatism angle, then population RMS distance from the mean.
        # The reference population is taken after the defocus cut only.
        vectors = []
        for candidate in candidates:
            q = candidate.quality
            if q.astigmatism_um is None or q.azimuth_deg is None:
                raise ValueError("missing astigmatism vector")
            angle = math.radians(2 * q.azimuth_deg)
            vectors.append(q.astigmatism_um * complex(math.cos(angle), math.sin(angle)))
        center = sum(vectors) / len(vectors)
        radii = [abs(vec - center) for vec in vectors]
        sd = math.sqrt(sum(r * r for r in radii) / len(radii))
        require(sd > 0, "zero astigmatism spread")
        deviations = {
            c.movie.path: r / sd for c, r in zip(candidates, radii, strict=True)
        }
    remaining = {item.movie.path for item in candidates}
    decisions = []
    for item in items:
        q = item.quality
        name = Path(item.movie.path).name
        accepted = item.movie.path in remaining
        score = deviations.get(item.movie.path)
        particles = counts[name] if "particles" in v else None
        for key, value in (
            ("astigmatism", score),
            ("phase", q.phase_pi),
            ("resolution", q.resolution_A),
            ("motion", q.mean_motion_A),
            ("crap", q.mask_percent),
            ("particles", particles),
        ):
            if accepted and key in v:
                accepted = _inside(value, v[key], key)
        decisions.append(
            Decision(
                filename=name,
                unselect_manual=item.unselect_manual,
                passes_qc=accepted,
                astigmatism_sd=score,
                particles=particles,
            )
        )
    return tuple(decisions)


def _decision(item: Item, action: str) -> Decision:
    prior = item.unselect_manual
    state = {
        "select": False,
        "deselect": True,
        "null": None,
        "move_data": prior,
        "invert": None if prior is None else not prior,
    }[action]
    return Decision(filename=Path(item.movie.path).name, unselect_manual=state)


def _settings(root: Path, file: Path) -> dict[str, str]:
    _local(root, file.relative_to(root).as_posix())
    return warp_native.options(warp_native.xml(file.read_bytes(), "Settings"), "Import")


def _regular(root: Path, command: Invocation, v: dict[str, Any]) -> Plan:
    config = _local(root, v["settings"])
    inputs = [_asset(root, config)]
    saved = _settings(root, config)
    require(
        saved.get("DoRecursiveSearch") == "False"
        and not v.get("input_data_recursive")
        and not v.get("input_norawdata"),
        "verify movie identities from a single flat data directory",
    )
    raw = _local(
        root, (config.parent / saved["DataFolder"]).relative_to(root).as_posix()
    )
    proc = (
        _local(root, v["input_processing"])
        if "input_processing" in v
        else _local(
            root,
            (config.parent / saved["ProcessingFolder"]).relative_to(root).as_posix(),
        )
    )
    require(
        raw.is_dir() and proc.is_dir() and raw != proc,
        "separate input and processing folders required",
    )
    pattern = saved["Extension"]
    require("/" not in pattern and "\\" not in pattern, "use a filename pattern")
    files = sorted(f for f in raw.glob(pattern) if not f.name.startswith("."))
    moving = command.tool == "move_data"
    if "input_data" in v and not moving:
        selected = [_local(root, n) for n in v["input_data"]]
        require(set(selected) <= set(files), "input_data must name the original movies")
        files = sorted(selected)
    require(
        files and len(set(f.stem.casefold() for f in files)) == len(files),
        "missing or ambiguous movie stems",
    )
    items = tuple(
        _movie(root, _asset(root, f), proc / (f.stem + ".xml")) for f in files
    )
    relocated: tuple[Asset, ...] = ()
    if command.tool == "filter_quality":
        require("output_processing" not in v, "QC needs the input processing paths")
        decisions = _filter(root, items, v, inputs)
        output = v["output"]
    else:
        require(
            "output_processing" in v,
            "set a fresh output_processing to protect originals",
        )
        output = v["output_processing"]
        action = "move_data" if moving else str(command.derived["action"])
        decisions = tuple(_decision(item, action) for item in items)
    dest = _fresh(root, output)
    if moving:
        target = _fresh(root, v["new_settings"])
        moved_raw = _local(root, (target.parent / v["to"]).relative_to(root).as_posix())
        require(
            dest == target.parent / saved["ProcessingFolder"] and dest != target,
            "output_processing must match the new settings location",
        )
        require(
            raw != moved_raw and moved_raw.is_dir(),
            "stage the new raw directory in advance",
        )
        moved = sorted(moved_raw.glob(pattern))
        require(
            [f.name for f in moved] == [f.name for f in files],
            "relocation must preserve the full movie inventory",
        )
        require(
            sorted(v.get("input_data", []))
            == [f.relative_to(root).as_posix() for f in moved],
            "move_data must explicitly use the relocated raw files for XML rewriting",
        )
        relocated = tuple(_asset(root, f) for f in moved)
        require(
            all(
                a.movie.sha256 == b.sha256
                for a, b in zip(items, relocated, strict=True)
            ),
            "relocated movie differs from the original",
        )
    return Plan(
        command=command,
        inputs=tuple(inputs),
        originals=items,
        decisions=decisions,
        output=output,
        relocated=relocated,
    )


def _median(path: Path, xy: tuple[int, int], pitch: float) -> float:
    with mrcfile.mmap(path, mode="r", permissive=False) as average:
        header = average.header
        require(
            (int(header.mapc), int(header.mapr), int(header.maps)) == (1, 2, 3)
            and int(header.mode) in (2, 12)
            and average.data.shape == xy[::-1],
            "average dimensions, format or axes disagree with MDOC",
        )
        require(
            all(
                math.isclose(float(average.voxel_size[k]), pitch, rel_tol=1e-6)
                for k in ("x", "y")
            ),
            "average sampling disagrees with MDOC",
        )
        pixels = average.data.reshape(-1)
        n = len(pixels) // 10
        require(n > 0 and np.isfinite(pixels).all(), "invalid tilt intensity data")
        # ImportTiltseries.cs:333-354 samples floor(N/10) entries starting at
        # zero. MathHelper.Median chooses the upper middle for even counts.
        return float(np.partition(pixels[: n * 10 : 10], n // 2)[n // 2])


def _import_item(
    root: Path, proc: Path, meta: mdoc.Metadata, view: mdoc.Movie
) -> tuple[Item, float]:
    stem = Path(view.filename).stem
    xml = proc / (stem + ".xml")
    _local(root, xml.relative_to(root).as_posix())
    require(xml.is_file(), f"missing XML for {view.filename}")
    doc = warp_native.xml(xml.read_bytes(), "Movie")
    location = Path(doc.get("DataDirectory") or proc)
    raw = root / location / view.filename
    movie = _asset(root, raw)
    with Image.open(raw) as image:
        require(
            image.format == "TIFF"
            and image.size == meta.detector_xy
            and getattr(image, "n_frames", 1) == view.frames,
            "TIFF identity, detector size or frame count mismatch",
        )
    average = proc / "average" / (stem + ".mrc")
    item = _movie(root, movie, xml, _asset(root, average))
    return item, _median(average, meta.detector_xy, meta.angpix)


def _import(root: Path, command: Invocation, v: dict[str, Any]) -> Plan:
    location = _local(root, v["mdocs"])
    proc = _local(root, v["frameseries"])
    _fresh(root, v["output"])
    values: dict[str, Any] = command.defaults | v
    pattern = values["pattern"]
    require(
        "/" not in pattern and "\\" not in pattern, "expected MDOC filename pattern"
    )
    skip = values["exclude_pattern"].casefold()
    candidates = [
        f for f in location.glob(pattern) if not skip or skip not in str(f).casefold()
    ]
    require(
        len(candidates) == 1,
        "select exactly one MDOC and exclude duplicate or overlapping acquisitions",
    )
    source = _asset(root, candidates[0])
    meta = mdoc.read(candidates[0])
    require(
        len({Path(x.filename).stem.casefold() for x in meta.movies})
        == len(meta.movies),
        "duplicate XML root in MDOC",
    )
    items = []
    views = []
    exposure = values["tilt_exposure"]
    axis = values.get("override_axis")
    axis = meta.nominal_axis_deg if axis is None else axis
    for movie in meta.movies:
        rank = movie.acquisition - 1
        prior = rank * exposure
        require(
            movie.exposure_e_A2 is not None
            and movie.pre_exposure_e_A2 is not None
            and abs(movie.exposure_e_A2 - exposure) <= 1e-5
            and abs(movie.pre_exposure_e_A2 - prior) <= 1e-5,
            "native uniform dose cannot preserve this exposure history",
        )
        item, median = _import_item(root, proc, meta, movie)
        items.append(item)
        mask = item.quality.mask_percent
        require(
            mask is not None or values["max_mask"] == 1,
            "active mask filtering needs a measured mask fraction",
        )
        fraction = None if mask is None else mask / 100
        tilt = round(movie.nominal_deg, 2)
        omitted: Literal["manual", "angle", "mask"] | None = None
        if item.unselect_manual:
            omitted = "manual"
        elif abs(tilt) > values["max_tilt"] + 0.05:
            omitted = "angle"
        elif fraction is not None and fraction > values["max_mask"]:
            omitted = "mask"
        views.append(
            View(
                filename=movie.filename,
                section=movie.section,
                acquisition=movie.acquisition,
                acquired_local=movie.acquired_local,
                nominal_deg=movie.nominal_deg,
                exposure_e_A2=exposure,
                prior_e_A2=prior,
                tilt_deg=tilt,
                axis_deg=axis,
                median=median,
                mask_fraction=fraction,
                omission=omitted,
            )
        )
    ordered = sorted((x for x in views if x.omission is None), key=lambda x: x.tilt_deg)
    require(
        ordered and len({x.tilt_deg for x in ordered}) == len(ordered),
        "empty or ambiguous native angle order after culling",
    )
    nearby = sorted(ordered, key=lambda x: abs(x.tilt_deg))[:10]
    zero = max(nearby, key=lambda x: x.median)
    require(zero.median > 0, "positive reference intensity required")
    if values["auto_zero"] or values["min_intensity"]:
        require(
            sum(x.median == zero.median for x in nearby) == 1,
            "ambiguous reference image",
        )
    offset = zero.tilt_deg if values["auto_zero"] else values["tilt_offset"] or 0.0
    center = ordered.index(zero)
    keep = {zero.section}
    # Retain a *contiguous* interval about the intensity reference in the
    # already culled angle order. The prior exposure still includes omissions.
    for side in (reversed(ordered[:center]), iter(ordered[center + 1 :])):
        for view in side:
            threshold = (
                values["min_intensity"]
                * math.cos(math.radians(view.tilt_deg - offset))
                * zero.median
                * 0.999
            )
            if view.median < threshold:
                break
            keep.add(view.section)
    require(len(keep) >= values["min_ntilts"], "too few retained tilts")
    sign = 1 if values["dont_invert"] else -1
    predictions = tuple(
        view.model_copy(
            update={
                "tilt_deg": sign * (view.tilt_deg - offset),
                "omission": None
                if view.section in keep
                else view.omission or "intensity",
            }
        )
        for view in views
    )
    return Plan(
        command=command,
        inputs=(source,),
        originals=tuple(items),
        decisions=(),
        output=v["output"] + "/" + meta.series_id + ".tomostar",
        views=predictions,
        offset_deg=offset,
    )


def plan(folder: Path, settings: Settings) -> Plan:
    """Predict one supported manager operation without writing any files."""
    root = folder.resolve()
    require(root.is_dir(), "stage the manager inputs first")
    command = warp_options.compile(settings)
    require(command.tool in _TOOLS, "expected a Warp management operation")
    if command.tool == "ts_import":
        return _import(root, command, command.canonical)
    return _regular(root, command, command.canonical)


def _summary(path: Path) -> list[dict[str, Any]]:
    require(
        not (path.parent / "failed_items.json").exists(), "Warp recorded failed items"
    )
    records = parse_json(path.read_text(encoding="utf-8-sig"))
    require(
        isinstance(records, list) and all(isinstance(row, dict) for row in records),
        "invalid Warp processing summary",
    )
    return list(records)


def check_measurements(
    filename: str, targets: Sequence[float], numbers: Sequence[float]
) -> None:
    """Compare the decimal TOMOSTAR fields, including the printed threshold."""
    # The float32 product 27 * 2.64 prints as 71.28001. Subtracting 71.28
    # in binary64 rounds the exact 0.00001 difference just above the limit.
    for key, want, got, limit in zip(
        ("tilt", "axis", "prior dose", "median intensity", "mask fraction"),
        targets,
        numbers,
        ("0.0051", "0.00051", "0.00001", "0.00051", "0.00051"),
        strict=True,
    ):
        require(
            abs(Decimal(str(want)) - Decimal(str(got))) <= Decimal(limit),
            f"TOMOSTAR {key} differs for {filename}: expected {want}, read {got}",
        )


def _read_import(root: Path, request: Plan, path: Path) -> Report:
    info = path.parent / "processed_items.json"
    products = (_asset(root, path), _asset(root, info))
    fields, table = _table(path)
    require(fields == _COLUMNS, "missing or reordered TOMOSTAR columns")
    expected = sorted(
        (v for v in request.views if v.omission is None), key=lambda v: v.nominal_deg
    )
    require(len(expected) == len(table) > 0, "wrong TOMOSTAR row count")
    measured = []
    for view, line in zip(expected, table, strict=True):
        folder = (root / request.originals[view.section].xml.path).parent
        relative = os.path.relpath(folder / view.filename, path.parent)
        require(line[0] == relative, "wrong TOMOSTAR movie association or order")
        numbers = [warp_native.number(x) for x in line[1:]]
        targets = (
            view.tilt_deg,
            view.axis_deg,
            view.prior_e_A2,
            view.median,
            view.mask_fraction or 0.0,
        )
        # Two angle decimals, three for axis, intensity and mask, full native
        # single-precision prior dose. A missing source mask remains unknown.
        check_measurements(view.filename, targets, numbers)
        tilt, axis, dose, median, mask = numbers
        measured.append(
            Row(
                path=relative,
                tilt_deg=tilt,
                axis_deg=axis,
                prior_e_A2=dose,
                median=median,
                mask_fraction=mask,
            )
        )
    summary = _summary(info)
    require(
        len(summary) == 1
        and summary[0].get("Path") == path.name
        and summary[0].get("Tilts") == [v.path for v in measured],
        "Warp item summary disagrees with TOMOSTAR",
    )
    return Report(
        plan=request, products=products, items=request.originals, rows=tuple(measured)
    )


def _read_filter(root: Path, request: Plan, path: Path) -> Report:
    product = _asset(root, path)
    if path.suffix.lower() == ".star":
        columns, rows = _table(path)
        require(columns == ("rlnMicrographPath",), "expected Warp QC list column")
        output = [row[0] for row in rows]
    else:
        output = path.read_text(encoding="utf-8-sig").splitlines()
    expected = [
        str((root / item.xml.path).parent / d.filename)
        for d, item in zip(request.decisions, request.originals, strict=True)
        if d.passes_qc
    ]
    require(
        output == expected,
        "QC list differs from the original movie identities or thresholds",
    )
    return Report(
        plan=request,
        products=(product,),
        items=request.originals,
        passed_qc=tuple(Path(p).name for p in output),
    )


def _read_changes(root: Path, request: Plan, dest: Path) -> Report:
    info = dest / "processed_items.json"
    products = [_asset(root, info)]
    summary = _summary(info)
    names = [decision.filename for decision in request.decisions]
    require(
        sorted(row.get("Path", "") for row in summary) == sorted(names)
        and all(row.get("ProcessingStatus") == 1 for row in summary),
        "Warp did not finish all requested movies",
    )
    require(
        {p.stem for p in dest.glob("*.xml")} == {Path(n).stem for n in names},
        "processed movie XML inventory differs",
    )
    if request.relocated:
        config = request.command.canonical["new_settings"]
        assert isinstance(config, str)
        moved = _local(root, config)
        products.append(_asset(root, moved))
        expected = _settings(root, root / request.inputs[0].path)
        expected["DataFolder"] = str(request.command.canonical["to"])
        require(
            _settings(root, moved) == expected,
            "relocated settings changed the acquisition",
        )
    items = []
    for index, (old, decision) in enumerate(
        zip(request.originals, request.decisions, strict=True)
    ):
        xml = dest / Path(old.xml.path).name
        raw = request.relocated[index] if request.relocated else old.movie
        item = _movie(root, raw, xml)
        require(
            item.unselect_manual == decision.unselect_manual,
            "wrong manual selection after reload",
        )
        require(item.quality == old.quality, "Warp changed the measured QC")
        before = warp_native.xml((root / old.xml.path).read_bytes(), "Movie")
        after = warp_native.xml(xml.read_bytes(), "Movie")
        if before.find("CTF") is not None:
            active = warp_native.options(after, "CTF")
            for key, value in warp_native.options(before, "CTF").items():
                actual = active.get(key)
                if actual != value:
                    require(
                        warp_native.number(actual) == warp_native.number(value),
                        f"native rewrite changed CTF {key}",
                    )
        for node in before:
            if node.tag.startswith(("Grid", "Options")) or node.tag in (
                "PS1D",
                "SimulatedBackground",
                "SimulatedScale",
            ):
                previous = ET.tostring(node, encoding="unicode").strip()
                observed = ET.tostring(
                    warp_native.child(after, node.tag), encoding="unicode"
                ).strip()
                require(previous == observed, f"native rewrite changed {node.tag}")
        products.append(item.xml)
        items.append(item)
    return Report(plan=request, products=tuple(products), items=tuple(items))


def read(folder: Path, request: Plan) -> Report:
    """Recheck source identity and compare actual products after a clean reload."""
    request = Plan.model_validate(request)
    root = folder.resolve()
    assets = list(request.inputs + request.relocated)
    for item in request.originals:
        assets.extend((item.movie, item.xml))
        if item.average:
            assets.append(item.average)
    for original in assets:
        require(
            _asset(root, root / original.path) == original,
            f"input changed during Warp operation: {original.path}",
        )
    path = _local(root, request.output)
    if request.command.tool == "ts_import":
        return _read_import(root, request, path)
    if request.command.tool == "filter_quality":
        return _read_filter(root, request, path)
    return _read_changes(root, request, path)
